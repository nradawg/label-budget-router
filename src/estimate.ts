import { LabelBudgetError, fmt } from './errors.js';
import type { ItemId } from './design.js';
import type { LabelCampaign } from './campaign.js';

/**
 * A value to be averaged over the pool, derived from an item and its label.
 *
 * The label is passed in rather than looked up so that the mapping from label
 * to number is visible at the call site: "did the annotator agree with the
 * model" is a different quantity from "what did the annotator say", and the two
 * should not be distinguishable only by which map the caller closed over.
 */
export type ValueFn = (id: ItemId, label: number) => number;

/**
 * A subpopulation defined by information known for every pool item before any
 * labeling happened.
 *
 * Note what is missing from the signature: the label. That omission is load
 * bearing. A domain defined by the label ("items the annotator marked
 * relevant") has an unknown size in the pool, so dividing a weighted total by a
 * known count is not available and the correct estimator is a ratio. Making the
 * label unreachable here means the wrong estimator cannot be reached by
 * accident; `estimateRatio` is where label-defined domains live.
 */
export type DomainFn = (id: ItemId) => boolean;

export interface EstimateOptions {
  readonly value: ValueFn;
  readonly domain?: DomainFn;
  /**
   * Estimate as of the end of this round instead of the last one. Useful when
   * the newest batch is still being labeled, or when the campaign ended on a
   * greedy round that cannot carry an estimate.
   */
  readonly throughRound?: number;
}

export interface PoolEstimate {
  /** Mean of the value over the domain, or over the whole pool by default. */
  readonly estimate: number;
  /** The weighted total the mean was formed from. */
  readonly total: number;
  /** Square root of the unbiased Horvitz-Thompson variance estimate. */
  readonly standardError: number;
  readonly estimator: 'horvitz-thompson';
  readonly unbiased: true;
  readonly poolSize: number;
  /** Number of pool items in the domain. The denominator of the mean. */
  readonly domainSize: number;
  /** Items labeled before the final round, which enter at face value. */
  readonly certaintyCount: number;
  /** Items drawn in the final round, which enter weighted by 1/pi. */
  readonly sampleCount: number;
  /** Kish effective sample size of the weights over the domain. */
  readonly effectiveSampleSize: number;
  readonly throughRound: number;
}

export interface RatioOptions {
  readonly numerator: ValueFn;
  readonly denominator: ValueFn;
  readonly throughRound?: number;
}

export interface RatioEstimate {
  readonly estimate: number;
  readonly standardError: number;
  readonly estimator: 'hajek-ratio';
  /** Ratio estimators are consistent but carry a bias of order 1/n. */
  readonly unbiased: false;
  readonly numeratorTotal: number;
  readonly denominatorTotal: number;
  readonly certaintyCount: number;
  readonly sampleCount: number;
  readonly effectiveSampleSize: number;
  readonly throughRound: number;
}

export interface LabeledSetSummary {
  readonly mean: number;
  readonly count: number;
  /** Always false. The unweighted mean describes the labeled items and nothing else. */
  readonly isPoolEstimate: false;
  readonly appliesTo: 'the labeled items only';
}

/**
 * The state the estimators actually run on: the labeled items that are known
 * with certainty as of the cut, and the probability sample of everything else.
 */
export interface CutPoint {
  readonly throughRound: number;
  readonly certainty: readonly ItemId[];
  readonly sample: readonly ItemId[];
  readonly probabilities: ReadonlyMap<ItemId, number>;
  readonly labels: ReadonlyMap<ItemId, number>;
}

/**
 * Works out whether the campaign supports a pool-level estimate, and refuses
 * with a specific reason when it does not.
 *
 * The rule is narrower than it looks. Adaptivity in earlier rounds is fine, and
 * so is outright greedy selection: at the moment round R starts, everything
 * chosen before it is a known quantity, so the pool total splits into a part
 * that is simply summed and a part that round R has to estimate. Formally, with
 * L the items selected before round R and F the items still unselected,
 *
 *     That = sum_{i in L} y_i + sum_{i in S_R} y_i / pi_i
 *
 * has conditional expectation sum_{i in L} y_i + sum_{i in F} y_i = T given the
 * history at the start of round R, whatever produced that history. So the
 * estimator is exactly unbiased for the pool total no matter how the earlier
 * rounds chose, and the entire burden falls on the last round: it has to be a
 * probability sample of everything that is left.
 *
 * That is why the only structural refusal here is positivity on the final
 * round. Ending on a greedy top-k leaves items that had no chance of selection,
 * and no amount of weighting recovers a quantity nothing in the sample carries
 * information about.
 */
export function resolveCut(campaign: LabelCampaign, throughRound?: number): CutPoint {
  const rounds = campaign.rounds;

  if (rounds.length === 0) {
    throw new LabelBudgetError(
      'NO_ROUNDS',
      'This campaign has no selection rounds, so there is nothing to estimate from. Draw a round before asking for an estimate: the inclusion probabilities recorded by a round are what connect the labeled items back to the pool.',
    );
  }

  const cut = throughRound ?? rounds.length - 1;
  if (!Number.isInteger(cut) || cut < 0 || cut >= rounds.length) {
    throw new LabelBudgetError(
      'INVALID_ROUND_INDEX',
      `There is no round ${fmt(cut)} in this campaign. Rounds are numbered from 0 through ${rounds.length - 1}.`,
    );
  }

  const finalRound = rounds[cut] as (typeof rounds)[number];

  const certainty: ItemId[] = [];
  const probabilities = new Map<ItemId, number>();
  const labels = campaign.labels();
  let unlabeled = 0;
  let firstUnlabeled: ItemId | null = null;

  for (let r = 0; r <= cut; r += 1) {
    const round = rounds[r] as (typeof rounds)[number];
    for (const id of round.selected) {
      if (!labels.has(id)) {
        unlabeled += 1;
        if (firstUnlabeled === null) firstUnlabeled = id;
      }
      if (r < cut) certainty.push(id);
    }
  }

  if (unlabeled > 0) {
    throw new LabelBudgetError(
      'UNLABELED_SELECTION',
      `${unlabeled} of the items selected through round ${cut} have no label yet, starting with "${String(firstUnlabeled)}". Dropping them and averaging the rest would treat missingness as if it were another stage of random selection, and it is not: annotators skip the hard cases, which are exactly the ones a routed budget concentrates on. Either finish labeling them, or estimate through an earlier fully labeled round by passing throughRound.`,
    );
  }

  // Positivity on the final round. Items with probability zero are not merely
  // under-sampled: their contribution to the total is not identified at all, so
  // there is no weighting that repairs this and no warning worth emitting in
  // place of a refusal.
  if (finalRound.zeroProbabilityCount > 0) {
    let lastValid: number | undefined;
    for (let r = cut; r >= 0; r -= 1) {
      const round = rounds[r];
      if (round !== undefined && round.zeroProbabilityCount === 0) {
        lastValid = r;
        break;
      }
    }
    const remedy =
      lastValid === undefined
        ? 'Draw a randomized round over the remaining frame with a positive floor, then estimate again.'
        : `Draw a randomized round over the remaining frame with a positive floor, or pass throughRound: ${lastValid} to estimate as of the last round that covered its whole frame.`;
    throw new LabelBudgetError(
      'NO_POSITIVITY',
      `Round ${cut} left ${finalRound.zeroProbabilityCount} of its ${finalRound.frameSize} frame items with an inclusion probability of zero, so this campaign cannot support an estimate about the pool. The labeled set was chosen by the same quantity you are trying to measure, and the unselected items are unrepresented by construction rather than by chance, which is why the arithmetic would run and the answer would be wrong. ${remedy}`,
    );
  }

  for (const [id, p] of finalRound.probabilities) probabilities.set(id, p);

  return {
    throughRound: cut,
    certainty,
    sample: finalRound.selected,
    probabilities,
    labels,
  };
}

function readValue(value: ValueFn, id: ItemId, label: number, role: string): number {
  const y = value(id, label);
  if (typeof y !== 'number' || !Number.isFinite(y)) {
    throw new LabelBudgetError(
      'INVALID_VALUE',
      `The ${role} function returned ${String(y)} for item "${id}" with label ${fmt(label)}. Values are summed under weights that can be large, so a single non-finite value propagates to the total, the variance, and every comparison made against them. Return a finite number for every labeled item, using 0 for items that should not contribute.`,
    );
  }
  return y;
}

/**
 * Horvitz-Thompson mean of `value` over the pool, or over a domain of it.
 *
 * The naive alternative is to average the labels. That is what almost every
 * evaluation script does, and on a routed budget it is not an estimate of
 * anything: the labeled items were picked because the model was unsure about
 * them, so the average agreement over them sits far below the pool's. Weighting
 * each sampled item by the reciprocal of the chance it had of being here undoes
 * exactly that distortion.
 */
export function estimatePoolMean(campaign: LabelCampaign, options: EstimateOptions): PoolEstimate {
  const { value, domain, throughRound } = options;
  const cut = resolveCut(campaign, throughRound);

  let domainSize = 0;
  for (const id of campaign.pool) {
    if (domain === undefined || domain(id)) domainSize += 1;
  }
  if (domainSize === 0) {
    throw new LabelBudgetError(
      'EMPTY_DOMAIN',
      'The domain predicate matched no items in the pool, so the mean would divide by zero. A domain is a subpopulation of the declared pool and its size is counted over the pool rather than over the labeled set, so an empty match usually means the predicate is reading a field the pool ids do not carry.',
    );
  }

  let total = 0;
  let variance = 0;
  let weightSum = 0;
  let weightSquareSum = 0;
  let certaintyCount = 0;
  let sampleCount = 0;

  for (const id of cut.certainty) {
    if (domain !== undefined && !domain(id)) continue;
    certaintyCount += 1;
    // Weight 1: conditional on the history at the start of the final round,
    // these items are in the labeled set with probability 1 and contribute no
    // sampling variance at all.
    total += readValue(value, id, cut.labels.get(id) as number, 'value');
    weightSum += 1;
    weightSquareSum += 1;
  }

  for (const id of cut.sample) {
    if (domain !== undefined && !domain(id)) continue;
    sampleCount += 1;
    const p = cut.probabilities.get(id) as number;
    const w = 1 / p;
    const y = readValue(value, id, cut.labels.get(id) as number, 'value');
    total += y * w;
    // Unbiased Horvitz-Thompson variance under Poisson sampling. Items drawn at
    // probability 1 contribute a zero term, which is correct: they were never
    // in doubt.
    variance += (1 - p) * (y * w) * (y * w);
    weightSum += w;
    weightSquareSum += w * w;
  }

  return {
    estimate: total / domainSize,
    total,
    standardError: Math.sqrt(variance) / domainSize,
    estimator: 'horvitz-thompson',
    unbiased: true,
    poolSize: campaign.poolSize,
    domainSize,
    certaintyCount,
    sampleCount,
    effectiveSampleSize: weightSum === 0 ? 0 : (weightSum * weightSum) / weightSquareSum,
    throughRound: cut.throughRound,
  };
}

/** Horvitz-Thompson total, which is the mean before dividing by the domain size. */
export function estimatePoolTotal(campaign: LabelCampaign, options: EstimateOptions): PoolEstimate {
  const mean = estimatePoolMean(campaign, options);
  return { ...mean, estimate: mean.total, standardError: mean.standardError * mean.domainSize };
}

/**
 * Ratio of two weighted totals, for the case where the denominator is only
 * known on labeled items.
 *
 * "Agreement among the items the annotator marked relevant" is this case: pool
 * membership in the denominator depends on the label, so the count of relevant
 * items in the pool is unknown and has to be estimated alongside the numerator.
 * The result is consistent rather than unbiased, and its standard error comes
 * from a linearisation, so it should be read as approximate on small samples.
 * Both facts are on the returned object rather than in the documentation alone.
 */
export function estimateRatio(campaign: LabelCampaign, options: RatioOptions): RatioEstimate {
  const { numerator, denominator, throughRound } = options;
  const cut = resolveCut(campaign, throughRound);

  let numeratorTotal = 0;
  let denominatorTotal = 0;
  let weightSum = 0;
  let weightSquareSum = 0;

  const contributions: { y: number; x: number; p: number }[] = [];

  for (const id of cut.certainty) {
    const label = cut.labels.get(id) as number;
    numeratorTotal += readValue(numerator, id, label, 'numerator');
    denominatorTotal += readValue(denominator, id, label, 'denominator');
    weightSum += 1;
    weightSquareSum += 1;
  }

  for (const id of cut.sample) {
    const label = cut.labels.get(id) as number;
    const p = cut.probabilities.get(id) as number;
    const w = 1 / p;
    const y = readValue(numerator, id, label, 'numerator');
    const x = readValue(denominator, id, label, 'denominator');
    numeratorTotal += y * w;
    denominatorTotal += x * w;
    weightSum += w;
    weightSquareSum += w * w;
    contributions.push({ y, x, p });
  }

  if (denominatorTotal === 0) {
    throw new LabelBudgetError(
      'ZERO_DENOMINATOR',
      'The weighted denominator came out as exactly zero, so the ratio is undefined. This usually means no labeled item satisfied the condition the denominator encodes, in which case the honest answer is that the campaign has not yet found any members of that subpopulation rather than any particular rate. Spend more budget on the region where you expect them, or widen the condition.',
    );
  }

  const ratio = numeratorTotal / denominatorTotal;

  // Linearised variance: only the sampled part varies, because everything in
  // the certainty stratum is fixed once the final round's frame is fixed. The
  // residual y - ratio * x is the usual Taylor term for a ratio of two totals.
  let variance = 0;
  for (const { y, x, p } of contributions) {
    const residual = (y - ratio * x) / p;
    variance += (1 - p) * residual * residual;
  }

  return {
    estimate: ratio,
    standardError: Math.sqrt(variance) / Math.abs(denominatorTotal),
    estimator: 'hajek-ratio',
    unbiased: false,
    numeratorTotal,
    denominatorTotal,
    certaintyCount: cut.certainty.length,
    sampleCount: cut.sample.length,
    effectiveSampleSize: weightSum === 0 ? 0 : (weightSum * weightSum) / weightSquareSum,
    throughRound: cut.throughRound,
  };
}

/**
 * Plain unweighted average of the labeled items.
 *
 * This exists because it is sometimes the thing you actually want ("how did the
 * annotators do on the batch we sent them"), and because pretending it is
 * unavailable would only push people to compute it by hand. It does not run
 * through resolveCut, it makes no claim about the pool, and the returned object
 * says so in a field rather than in a comment: nothing in this library will
 * turn this number into a pool estimate.
 */
export function unweightedLabeledMean(campaign: LabelCampaign, value: ValueFn): LabeledSetSummary {
  const labels = campaign.labels();
  let sum = 0;
  let count = 0;
  for (const [id, label] of labels) {
    sum += readValue(value, id, label, 'value');
    count += 1;
  }
  if (count === 0) {
    throw new LabelBudgetError(
      'EMPTY_CALIBRATION',
      'No items have been labeled yet, so there is no average to take. Draw a round and record some labels first.',
    );
  }
  return { mean: sum / count, count, isPoolEstimate: false, appliesTo: 'the labeled items only' };
}
