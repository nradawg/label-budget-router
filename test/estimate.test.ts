import { describe, expect, it } from 'vitest';
import {
  LabelBudgetError,
  LabelCampaign,
  estimatePoolMean,
  estimatePoolTotal,
  estimateRatio,
  unweightedLabeledMean,
} from '../src/index.js';
import { mean, syntheticPool, variance } from './helpers.js';

const codeOf = (fn: () => unknown): string => {
  try {
    fn();
  } catch (error) {
    if (error instanceof LabelBudgetError) return error.code;
    throw error;
  }
  throw new Error('expected a refusal but the call returned normally');
};

const labelIs = (_id: string, label: number): number => label;

describe('the bug this library exists for', () => {
  const { ids, confidence, truth, trueMean } = syntheticPool(1000, 1234);
  const uncertainty = (id: string): number => 1 - (confidence.get(id) as number);

  it('the naive answer over the most uncertain items is far below the truth', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 42 });
    const greedy = campaign.drawTopK({ count: 200, priority: uncertainty });
    for (const id of greedy.selected) campaign.label(id, truth.get(id) as number);

    const naive = unweightedLabeledMean(campaign, labelIs);
    expect(naive.count).toBe(200);
    expect(trueMean - naive.mean).toBeGreaterThan(0.25);
    // The number is not wrong about the labeled set. It is wrong as a claim
    // about the pool, and nothing in the arithmetic says so.
    expect(naive.isPoolEstimate).toBe(false);
  });

  it('refuses to turn that labeled set into a pool estimate', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 42 });
    const greedy = campaign.drawTopK({ count: 200, priority: uncertainty });
    for (const id of greedy.selected) campaign.label(id, truth.get(id) as number);

    try {
      estimatePoolMean(campaign, { value: labelIs });
      throw new Error('expected a refusal');
    } catch (error) {
      expect(error).toBeInstanceOf(LabelBudgetError);
      expect((error as LabelBudgetError).code).toBe('NO_POSITIVITY');
      expect((error as LabelBudgetError).message).toMatch(/inclusion probability of zero/);
      expect((error as LabelBudgetError).message).toMatch(/800/);
    }
  });

  it('a randomized sweep after the greedy round recovers the pool mean', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 42 });
    const greedy = campaign.drawTopK({ count: 200, priority: uncertainty });
    for (const id of greedy.selected) campaign.label(id, truth.get(id) as number);
    const sweep = campaign.drawRound({ budget: 300, floor: 0.15, priority: uncertainty });
    for (const id of sweep.selected) campaign.label(id, truth.get(id) as number);

    const estimate = estimatePoolMean(campaign, { value: labelIs });
    expect(estimate.certaintyCount).toBe(200);
    expect(estimate.sampleCount).toBe(sweep.selected.length);
    expect(Math.abs(estimate.estimate - trueMean)).toBeLessThan(0.05);

    const naive = unweightedLabeledMean(campaign, labelIs);
    expect(trueMean - naive.mean).toBeGreaterThan(0.1);
  });
});

describe('unbiasedness under adaptive routing', () => {
  const { ids, confidence, truth, trueMean } = syntheticPool(400, 55);
  const priority = (id: string): number => {
    const u = 1 - (confidence.get(id) as number);
    return u * u;
  };

  const replicate = (
    seed: number,
  ): { horvitzThompson: number; naive: number; varianceEstimate: number } => {
    const campaign = new LabelCampaign({ pool: ids, seed });
    const round = campaign.drawRound({ budget: 120, floor: 0.05, priority });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    const estimate = estimatePoolMean(campaign, { value: labelIs });
    const naive = unweightedLabeledMean(campaign, labelIs);
    return {
      horvitzThompson: estimate.estimate,
      naive: naive.mean,
      varianceEstimate: estimate.standardError * estimate.standardError,
    };
  };

  const replications = Array.from({ length: 400 }, (_, seed) => replicate(seed + 1));
  const htValues = replications.map((r) => r.horvitzThompson);
  const naiveValues = replications.map((r) => r.naive);

  it('averages to the pool mean over many draws', () => {
    expect(Math.abs(mean(htValues) - trueMean)).toBeLessThan(0.02);
  });

  it('the unweighted average of the same draws is biased downward', () => {
    expect(trueMean - mean(naiveValues)).toBeGreaterThan(0.1);
  });

  it('the reported standard error tracks the real spread of the estimator', () => {
    const empirical = variance(htValues);
    const reported = mean(replications.map((r) => r.varianceEstimate));
    expect(reported / empirical).toBeGreaterThan(0.75);
    expect(reported / empirical).toBeLessThan(1.35);
  });

  it('an equal-probability design leaves the unweighted average unbiased too', () => {
    // The control case. Weighting matters because the probabilities are
    // unequal, not because weighting is intrinsically virtuous.
    const flat = Array.from({ length: 300 }, (_, seed) => {
      const campaign = new LabelCampaign({ pool: ids, seed: seed + 5000 });
      const round = campaign.drawRound({ budget: 120, floor: 0.3, priority: () => 1 });
      for (const id of round.selected) campaign.label(id, truth.get(id) as number);
      return unweightedLabeledMean(campaign, labelIs).mean;
    });
    expect(Math.abs(mean(flat) - trueMean)).toBeLessThan(0.02);
  });
});

describe('estimating over a census', () => {
  it('returns the exact mean with zero standard error', () => {
    const { ids, truth, trueMean } = syntheticPool(40, 3);
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    const round = campaign.drawTopK({ count: 40, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);

    const estimate = estimatePoolMean(campaign, { value: labelIs });
    expect(estimate.estimate).toBeCloseTo(trueMean, 12);
    expect(estimate.standardError).toBe(0);
  });

  it('finishing a greedy campaign with a census of the remainder is also exact', () => {
    const { ids, truth, trueMean } = syntheticPool(40, 3);
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    const greedy = campaign.drawTopK({ count: 10, priority: (id) => Number(id.slice(5)) });
    for (const id of greedy.selected) campaign.label(id, truth.get(id) as number);
    const rest = campaign.drawTopK({ count: 30, priority: () => 1 });
    for (const id of rest.selected) campaign.label(id, truth.get(id) as number);

    const estimate = estimatePoolMean(campaign, { value: labelIs });
    expect(estimate.estimate).toBeCloseTo(trueMean, 12);
    expect(estimate.standardError).toBe(0);
  });
});

describe('refusals from the estimators', () => {
  const { ids, truth, confidence } = syntheticPool(200, 12);
  const uncertainty = (id: string): number => 1 - (confidence.get(id) as number);

  it('refuses a campaign with no rounds', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    expect(codeOf(() => estimatePoolMean(campaign, { value: labelIs }))).toBe('NO_ROUNDS');
  });

  it('refuses a round index that does not exist', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    const round = campaign.drawRound({ budget: 40, floor: 0.1, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    expect(codeOf(() => estimatePoolMean(campaign, { value: labelIs, throughRound: 7 }))).toBe(
      'INVALID_ROUND_INDEX',
    );
    expect(codeOf(() => estimatePoolMean(campaign, { value: labelIs, throughRound: -1 }))).toBe(
      'INVALID_ROUND_INDEX',
    );
  });

  it('refuses when a selected item has not been labeled', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    const round = campaign.drawRound({ budget: 40, floor: 0.1, priority: () => 1 });
    for (const id of round.selected.slice(1)) campaign.label(id, truth.get(id) as number);
    try {
      estimatePoolMean(campaign, { value: labelIs });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('UNLABELED_SELECTION');
      expect((error as LabelBudgetError).message).toMatch(/annotators skip the hard cases/);
    }
  });

  it('points at the last usable round when the campaign ends on a greedy one', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    const sweep = campaign.drawRound({ budget: 50, floor: 0.1, priority: uncertainty });
    for (const id of sweep.selected) campaign.label(id, truth.get(id) as number);
    const greedy = campaign.drawTopK({ count: 20, priority: uncertainty });
    for (const id of greedy.selected) campaign.label(id, truth.get(id) as number);

    try {
      estimatePoolMean(campaign, { value: labelIs });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('NO_POSITIVITY');
      expect((error as LabelBudgetError).message).toMatch(/throughRound: 0/);
    }

    // And the suggested cut point works.
    const rescued = estimatePoolMean(campaign, { value: labelIs, throughRound: 0 });
    expect(rescued.throughRound).toBe(0);
    expect(Number.isFinite(rescued.estimate)).toBe(true);
  });

  it('refuses a value function that returns a non-finite number', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    const round = campaign.drawRound({ budget: 40, floor: 0.1, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    expect(codeOf(() => estimatePoolMean(campaign, { value: () => Number.NaN }))).toBe('INVALID_VALUE');
  });

  it('refuses a domain that matches nothing in the pool', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    const round = campaign.drawRound({ budget: 40, floor: 0.1, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    expect(codeOf(() => estimatePoolMean(campaign, { value: labelIs, domain: () => false }))).toBe(
      'EMPTY_DOMAIN',
    );
  });

  it('refuses an unweighted average before anything is labeled', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 1 });
    expect(codeOf(() => unweightedLabeledMean(campaign, labelIs))).toBe('EMPTY_CALIBRATION');
  });
});

describe('domains', () => {
  const { ids, confidence, truth } = syntheticPool(600, 91);
  const uncertainty = (id: string): number => 1 - (confidence.get(id) as number);
  const isHardHalf = (id: string): boolean => Number(id.slice(5)) < 300;

  const domainTruth = ((): number => {
    let sum = 0;
    let count = 0;
    for (const id of ids) {
      if (!isHardHalf(id)) continue;
      sum += truth.get(id) as number;
      count += 1;
    }
    return sum / count;
  })();

  it('divides by the domain size taken from the pool, not from the sample', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 7 });
    const round = campaign.drawRound({ budget: 200, floor: 0.2, priority: uncertainty });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    const estimate = estimatePoolMean(campaign, { value: labelIs, domain: isHardHalf });
    expect(estimate.domainSize).toBe(300);
    expect(estimate.poolSize).toBe(600);
  });

  it('averages to the domain mean over many draws', () => {
    const values = Array.from({ length: 250 }, (_, seed) => {
      const campaign = new LabelCampaign({ pool: ids, seed: seed + 900 });
      const round = campaign.drawRound({ budget: 200, floor: 0.1, priority: uncertainty });
      for (const id of round.selected) campaign.label(id, truth.get(id) as number);
      return estimatePoolMean(campaign, { value: labelIs, domain: isHardHalf }).estimate;
    });
    expect(Math.abs(mean(values) - domainTruth)).toBeLessThan(0.02);
  });

  it('the total is the mean multiplied back up by the domain size', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 7 });
    const round = campaign.drawRound({ budget: 200, floor: 0.2, priority: uncertainty });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    const meanEstimate = estimatePoolMean(campaign, { value: labelIs, domain: isHardHalf });
    const totalEstimate = estimatePoolTotal(campaign, { value: labelIs, domain: isHardHalf });
    expect(totalEstimate.estimate).toBeCloseTo(meanEstimate.estimate * 300, 8);
    expect(totalEstimate.standardError).toBeCloseTo(meanEstimate.standardError * 300, 8);
  });
});

describe('ratios with a label-defined denominator', () => {
  // Label encoding: 0 means the item was not relevant, 1 means relevant and the
  // model got it wrong, 2 means relevant and the model got it right. The
  // denominator therefore depends on the label, so the pool count is unknown
  // and the Horvitz-Thompson mean is unavailable.
  const n = 500;
  const ids = Array.from({ length: n }, (_, i) => `item-${i}`);
  const label = new Map<string, number>();
  const priorityOf = new Map<string, number>();
  for (let i = 0; i < n; i += 1) {
    const id = `item-${i}`;
    const relevant = i % 3 !== 0;
    const correct = i % 5 !== 0;
    label.set(id, relevant ? (correct ? 2 : 1) : 0);
    priorityOf.set(id, 1 + (n - i) / n);
  }
  let relevantCount = 0;
  let correctCount = 0;
  for (const id of ids) {
    const value = label.get(id) as number;
    if (value >= 1) relevantCount += 1;
    if (value === 2) correctCount += 1;
  }
  const trueRatio = correctCount / relevantCount;

  const numerator = (_id: string, value: number): number => (value === 2 ? 1 : 0);
  const denominator = (_id: string, value: number): number => (value >= 1 ? 1 : 0);

  it('averages close to the true conditional rate', () => {
    const values = Array.from({ length: 300 }, (_, seed) => {
      const campaign = new LabelCampaign({ pool: ids, seed: seed + 1 });
      const round = campaign.drawRound({
        budget: 150,
        floor: 0.1,
        priority: (id) => priorityOf.get(id) as number,
      });
      for (const id of round.selected) campaign.label(id, label.get(id) as number);
      return estimateRatio(campaign, { numerator, denominator }).estimate;
    });
    expect(Math.abs(mean(values) - trueRatio)).toBeLessThan(0.02);
  });

  it('says on the result that it is not unbiased', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 5 });
    const round = campaign.drawRound({
      budget: 150,
      floor: 0.1,
      priority: (id) => priorityOf.get(id) as number,
    });
    for (const id of round.selected) campaign.label(id, label.get(id) as number);
    const result = estimateRatio(campaign, { numerator, denominator });
    expect(result.unbiased).toBe(false);
    expect(result.estimator).toBe('hajek-ratio');
    expect(result.standardError).toBeGreaterThan(0);
  });

  it('refuses when the weighted denominator is zero', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 5 });
    const round = campaign.drawRound({ budget: 150, floor: 0.1, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, label.get(id) as number);
    expect(
      codeOf(() => estimateRatio(campaign, { numerator, denominator: () => 0 })),
    ).toBe('ZERO_DENOMINATOR');
  });
});

describe('effective sample size', () => {
  const { ids, confidence, truth } = syntheticPool(400, 17);

  it('falls below the label count when the weights are unequal', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 2 });
    const round = campaign.drawRound({
      budget: 100,
      floor: 0.02,
      priority: (id) => Math.pow(1 - (confidence.get(id) as number), 3),
    });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    const estimate = estimatePoolMean(campaign, { value: labelIs });
    expect(estimate.effectiveSampleSize).toBeLessThan(estimate.sampleCount);
    expect(estimate.effectiveSampleSize).toBeGreaterThan(0);
  });

  it('equals the label count when every weight is the same', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 2 });
    const round = campaign.drawRound({ budget: 100, floor: 0.25, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, truth.get(id) as number);
    const estimate = estimatePoolMean(campaign, { value: labelIs });
    expect(estimate.effectiveSampleSize).toBeCloseTo(estimate.sampleCount, 8);
  });
});
