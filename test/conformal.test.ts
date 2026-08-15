import { describe, expect, it } from 'vitest';
import {
  LabelBudgetError,
  LabelCampaign,
  calibrateThreshold,
  weightedQuantile,
} from '../src/index.js';
import { mean, naiveConformalThreshold } from './helpers.js';

const codeOf = (fn: () => unknown): string => {
  try {
    fn();
  } catch (error) {
    if (error instanceof LabelBudgetError) return error.code;
    throw error;
  }
  throw new Error('expected a refusal but the call returned normally');
};

/**
 * A pool whose nonconformity score rises linearly across the items. Labels
 * alternate and the predicted probability is set so that the residual, which is
 * the score the calibrator sees, comes out monotone in the item index.
 */
const N = 600;
const ids = Array.from({ length: N }, (_, i) => `item-${i}`);
const residual = new Map<string, number>();
const label = new Map<string, number>();
const predicted = new Map<string, number>();
for (let i = 0; i < N; i += 1) {
  const id = `item-${i}`;
  const r = i / (N - 1);
  residual.set(id, r);
  if (i % 2 === 0) {
    label.set(id, 1);
    predicted.set(id, 1 - r);
  } else {
    label.set(id, 0);
    predicted.set(id, r);
  }
}
const score = (id: string, value: number): number =>
  Math.abs((predicted.get(id) as number) - value);

const poolCoverage = (threshold: number): number => {
  let covered = 0;
  for (const id of ids) if ((residual.get(id) as number) <= threshold) covered += 1;
  return covered / N;
};

describe('weightedQuantile', () => {
  it('matches the ordinary quantile when every weight is equal', () => {
    const values = [5, 1, 4, 2, 3];
    const points = values.map((value) => ({ value, weight: 1 }));
    expect(weightedQuantile(points, 0.2)).toBe(1);
    expect(weightedQuantile(points, 0.6)).toBe(3);
    expect(weightedQuantile(points, 1)).toBe(5);
  });

  it('lets a heavy point move the quantile', () => {
    const points = [
      { value: 1, weight: 9 },
      { value: 100, weight: 1 },
    ];
    expect(weightedQuantile(points, 0.5)).toBe(1);
    expect(weightedQuantile(points, 0.95)).toBe(100);
  });

  it('is unchanged by rescaling every weight', () => {
    const base = [
      { value: 2, weight: 1 },
      { value: 7, weight: 3 },
      { value: 9, weight: 2 },
    ];
    const scaled = base.map((p) => ({ ...p, weight: p.weight * 1000 }));
    for (const level of [0.1, 0.4, 0.8, 1]) {
      expect(weightedQuantile(scaled, level)).toBe(weightedQuantile(base, level));
    }
  });

  it('refuses an empty set of points', () => {
    expect(codeOf(() => weightedQuantile([], 0.5))).toBe('EMPTY_CALIBRATION');
  });

  it('refuses a level outside the interval it can invert', () => {
    const points = [{ value: 1, weight: 1 }];
    expect(codeOf(() => weightedQuantile(points, 0))).toBe('INVALID_ALPHA');
    expect(codeOf(() => weightedQuantile(points, 1.2))).toBe('INVALID_ALPHA');
    expect(codeOf(() => weightedQuantile(points, Number.NaN))).toBe('INVALID_ALPHA');
  });

  it('refuses a non-finite value or a non-positive weight', () => {
    expect(codeOf(() => weightedQuantile([{ value: Number.NaN, weight: 1 }], 0.5))).toBe(
      'INVALID_SCORE',
    );
    expect(codeOf(() => weightedQuantile([{ value: 1, weight: 0 }], 0.5))).toBe(
      'INVALID_PROBABILITY',
    );
  });
});

describe('a threshold calibrated on a budget routed toward easy items', () => {
  // This is the dangerous direction. The calibration set is easier than the
  // pool, so the unweighted quantile lands too low and real coverage falls
  // below the level that was requested, with nothing in the arithmetic to say
  // so.
  const priority = (id: string): number => 1.05 - (residual.get(id) as number);
  const alpha = 0.1;

  const run = (
    seed: number,
  ): { naive: number; weighted: number } => {
    const campaign = new LabelCampaign({ pool: ids, seed });
    const round = campaign.drawRound({ budget: 150, floor: 0.05, priority });
    for (const id of round.selected) campaign.label(id, label.get(id) as number);
    const scores = round.selected.map((id) => score(id, label.get(id) as number));
    return {
      naive: poolCoverage(naiveConformalThreshold(scores, alpha)),
      weighted: poolCoverage(calibrateThreshold(campaign, { score, alpha }).threshold),
    };
  };

  const runs = Array.from({ length: 120 }, (_, seed) => run(seed + 1));

  it('the unweighted threshold under-covers the pool badly', () => {
    expect(mean(runs.map((r) => r.naive))).toBeLessThan(0.78);
  });

  it('the unweighted threshold misses the requested coverage on every single draw', () => {
    // Not a tail event that a rerun would shake off. The calibration set is
    // systematically easier than the pool, so the quantile is systematically
    // too low, and no amount of extra labeling fixes it.
    expect(runs.filter((r) => r.naive < 0.9)).toHaveLength(runs.length);
  });

  it('the design-weighted threshold lands on the requested coverage', () => {
    expect(Math.abs(mean(runs.map((r) => r.weighted)) - 0.9)).toBeLessThan(0.02);
  });
});

describe('a threshold calibrated on a budget routed toward hard items', () => {
  // The other direction, which wastes capacity rather than breaking a promise:
  // the calibration set is harder than the pool, so the unweighted threshold
  // comes out too high and the prediction sets are wider than they need to be.
  const priority = (id: string): number => 0.01 + Math.pow(residual.get(id) as number, 2);
  const alpha = 0.1;

  const runs = Array.from({ length: 120 }, (_, seed) => {
    const campaign = new LabelCampaign({ pool: ids, seed: seed + 2000 });
    const round = campaign.drawRound({ budget: 150, floor: 0.03, priority });
    for (const id of round.selected) campaign.label(id, label.get(id) as number);
    const scores = round.selected.map((id) => score(id, label.get(id) as number));
    return {
      naive: poolCoverage(naiveConformalThreshold(scores, alpha)),
      weighted: poolCoverage(calibrateThreshold(campaign, { score, alpha }).threshold),
    };
  });

  it('the unweighted threshold over-covers and wastes capacity', () => {
    expect(mean(runs.map((r) => r.naive))).toBeGreaterThan(0.96);
  });

  it('the design-weighted threshold meets the request without the overshoot', () => {
    const weighted = mean(runs.map((r) => r.weighted));
    expect(weighted).toBeGreaterThanOrEqual(0.9);
    // Some conservatism survives, because the finite-sample adjustment divides
    // by an effective sample size that heavy weights have shrunk. That is the
    // intended direction to err in, and it is far smaller than the unweighted
    // threshold's overshoot.
    expect(weighted).toBeLessThan(0.94);
  });
});

describe('calibrateThreshold reporting and refusals', () => {
  const build = (seed = 3, budget = 150, floor = 0.05): LabelCampaign => {
    const campaign = new LabelCampaign({ pool: ids, seed });
    const round = campaign.drawRound({
      budget,
      floor,
      priority: (id) => 1.05 - (residual.get(id) as number),
    });
    for (const id of round.selected) campaign.label(id, label.get(id) as number);
    return campaign;
  };

  it('reports the method and refuses to call the guarantee exact', () => {
    const result = calibrateThreshold(build(), { score, alpha: 0.1 });
    expect(result.method).toBe('design-weighted split conformal');
    expect(result.guarantee).toBe('approximate');
    expect(result.level).toBeGreaterThan(0.9);
  });

  it('reports an effective sample size below the raw label count', () => {
    const result = calibrateThreshold(build(), { score, alpha: 0.1 });
    expect(result.effectiveSampleSize).toBeLessThan(result.calibrationSize);
    expect(result.effectiveSampleSize).toBeGreaterThan(1);
  });

  it('reports a weight sum in the neighbourhood of the pool size', () => {
    const result = calibrateThreshold(build(), { score, alpha: 0.1 });
    expect(result.weightSum).toBeGreaterThan(0.6 * N);
    expect(result.weightSum).toBeLessThan(1.6 * N);
  });

  it('moves the threshold up as alpha falls', () => {
    const campaign = build();
    const loose = calibrateThreshold(campaign, { score, alpha: 0.3 }).threshold;
    const tight = calibrateThreshold(campaign, { score, alpha: 0.05 }).threshold;
    expect(tight).toBeGreaterThan(loose);
  });

  it('refuses an alpha outside the open unit interval', () => {
    const campaign = build();
    for (const alpha of [0, 1, -0.1, 1.5, Number.NaN]) {
      expect(codeOf(() => calibrateThreshold(campaign, { score, alpha }))).toBe('INVALID_ALPHA');
    }
  });

  it('refuses a coverage level the effective sample size cannot certify', () => {
    const campaign = build();
    try {
      calibrateThreshold(campaign, { score, alpha: 0.001 });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('LEVEL_UNATTAINABLE');
      expect((error as LabelBudgetError).message).toMatch(/effective sample size/);
      expect((error as LabelBudgetError).message).toMatch(/flattening the routing/);
    }
  });

  it('accepts that same alpha once the sample is large and evenly weighted', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 8 });
    const round = campaign.drawRound({ budget: 590, floor: 0.9, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, label.get(id) as number);
    const result = calibrateThreshold(campaign, { score, alpha: 0.01 });
    expect(result.threshold).toBeGreaterThan(0.9);
    expect(result.effectiveSampleSize).toBeGreaterThan(500);
  });

  it('refuses a non-finite nonconformity score', () => {
    const campaign = build();
    expect(codeOf(() => calibrateThreshold(campaign, { score: () => Number.NaN, alpha: 0.1 }))).toBe(
      'INVALID_SCORE',
    );
  });

  it('refuses a campaign that ended on a greedy round', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 4 });
    const greedy = campaign.drawTopK({
      count: 100,
      priority: (id) => residual.get(id) as number,
    });
    for (const id of greedy.selected) campaign.label(id, label.get(id) as number);
    expect(codeOf(() => calibrateThreshold(campaign, { score, alpha: 0.1 }))).toBe('NO_POSITIVITY');
  });

  it('refuses a campaign with an unlabeled selection', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 4 });
    const round = campaign.drawRound({ budget: 100, floor: 0.1, priority: () => 1 });
    for (const id of round.selected.slice(2)) campaign.label(id, label.get(id) as number);
    expect(codeOf(() => calibrateThreshold(campaign, { score, alpha: 0.1 }))).toBe(
      'UNLABELED_SELECTION',
    );
  });

  it('treats a census as a plain unweighted quantile', () => {
    const campaign = new LabelCampaign({ pool: ids, seed: 6 });
    const round = campaign.drawTopK({ count: N, priority: () => 1 });
    for (const id of round.selected) campaign.label(id, label.get(id) as number);
    const result = calibrateThreshold(campaign, { score, alpha: 0.1 });
    expect(result.effectiveSampleSize).toBeCloseTo(N, 6);
    expect(poolCoverage(result.threshold)).toBeGreaterThanOrEqual(0.9);
    expect(poolCoverage(result.threshold)).toBeLessThan(0.92);
  });

  it('weights items from earlier rounds at 1 rather than at their old probability', () => {
    // Those items are in the labeled set with certainty by the time the final
    // round is drawn, so reusing the probability they were originally selected
    // at would count each of them several times over.
    const campaign = new LabelCampaign({ pool: ids, seed: 10 });
    const first = campaign.drawRound({ budget: 100, floor: 0.1, priority: () => 1 });
    for (const id of first.selected) campaign.label(id, label.get(id) as number);
    const second = campaign.drawRound({ budget: 100, floor: 0.1, priority: () => 1 });
    for (const id of second.selected) campaign.label(id, label.get(id) as number);

    const result = calibrateThreshold(campaign, { score, alpha: 0.1 });
    const expectedWeight = first.selected.length + second.selected.length / (100 / (N - first.selected.length));
    expect(result.weightSum).toBeCloseTo(expectedWeight, 6);
  });
});
