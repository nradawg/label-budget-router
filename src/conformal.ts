import { LabelBudgetError, fmt } from './errors.js';
import type { ItemId } from './design.js';
import type { LabelCampaign } from './campaign.js';
import { resolveCut } from './estimate.js';

export interface WeightedPoint {
  readonly value: number;
  readonly weight: number;
}

/**
 * Nonconformity score for a labeled item. Larger means the prediction fitted
 * the observed label worse.
 */
export type ScoreFn = (id: ItemId, label: number) => number;

export interface ThresholdOptions {
  readonly score: ScoreFn;
  /** Target miscoverage rate. A threshold aiming at 90 percent coverage passes 0.1. */
  readonly alpha: number;
  readonly throughRound?: number;
}

export interface ThresholdResult {
  /** Scores at or below this value are inside the prediction set. */
  readonly threshold: number;
  readonly alpha: number;
  /** The quantile level actually taken, after the finite-sample adjustment. */
  readonly level: number;
  /** Kish effective sample size of the calibration weights. */
  readonly effectiveSampleSize: number;
  readonly calibrationSize: number;
  /** Sum of the calibration weights. Estimates the pool size, and drifts from it. */
  readonly weightSum: number;
  readonly poolSize: number;
  readonly method: 'design-weighted split conformal';
  /**
   * Always 'approximate'. Weighting restores the right target distribution but
   * not the exact finite-sample guarantee. See the README.
   */
  readonly guarantee: 'approximate';
  readonly throughRound: number;
}

/**
 * Weighted empirical quantile, normalised by the total weight.
 *
 * Ties are handled by taking the smallest value whose cumulative weight reaches
 * the level, which keeps the result inside the observed support and makes the
 * function agree with the unweighted quantile when all weights are equal.
 */
export function weightedQuantile(points: readonly WeightedPoint[], level: number): number {
  if (points.length === 0) {
    throw new LabelBudgetError(
      'EMPTY_CALIBRATION',
      'Cannot take a quantile of an empty set of points. A threshold has to be calibrated on something.',
    );
  }
  if (!Number.isFinite(level) || level <= 0 || level > 1) {
    throw new LabelBudgetError(
      'INVALID_ALPHA',
      `The quantile level must be greater than 0 and at most 1, and ${fmt(level)} is not. A level above 1 is what an unadjusted split conformal formula produces on a sample too small for the requested coverage, and returning the largest observed score in that case would report a guarantee the data cannot support.`,
    );
  }

  let totalWeight = 0;
  for (const point of points) {
    if (!Number.isFinite(point.value)) {
      throw new LabelBudgetError(
        'INVALID_SCORE',
        `A calibration point has the non-finite score ${String(point.value)}. Scores are sorted and compared, and a NaN silently defeats both, since every comparison against it is false and the sort leaves the array in an arbitrary order.`,
      );
    }
    if (!Number.isFinite(point.weight) || point.weight <= 0) {
      throw new LabelBudgetError(
        'INVALID_PROBABILITY',
        `A calibration point has the weight ${fmt(point.weight)}, which is not a positive finite number. Weights here are reciprocals of inclusion probabilities, so a non-positive weight means a probability of zero or worse.`,
      );
    }
    totalWeight += point.weight;
  }

  const sorted = [...points].sort((a, b) => a.value - b.value);
  const target = level * totalWeight;
  let cumulative = 0;
  for (const point of sorted) {
    cumulative += point.weight;
    // The tolerance absorbs the accumulated floating point error in the running
    // sum, which would otherwise push the answer one point too high whenever
    // the level lands exactly on a boundary, for example level 1 with equal
    // weights.
    if (cumulative >= target - 1e-12 * totalWeight) return point.value;
  }
  return (sorted[sorted.length - 1] as WeightedPoint).value;
}

/**
 * Split conformal threshold calibrated on an adaptively collected labeled set.
 *
 * The failure this replaces is quiet. Split conformal takes the
 * ceil((n+1)(1-alpha))/n empirical quantile of the calibration scores and gets
 * marginal coverage from exchangeability between the calibration points and the
 * next test point. A budget routed toward uncertain items destroys that
 * exchangeability: the calibration scores are drawn from a tilted version of
 * the pool's score distribution, not from the pool's. Nothing in the quantile
 * arithmetic notices. If the routing favoured hard items the threshold comes
 * out too high and the prediction sets are needlessly wide; if it favoured easy
 * items the threshold comes out too low and coverage silently falls below the
 * level that was asked for, which is the direction that matters.
 *
 * The fix is to take the quantile against the design weights, so the empirical
 * distribution being inverted is an estimate of the pool's score distribution
 * rather than of the labeled set's. Two honest caveats come with it, both
 * surfaced on the result: the weighted quantile is consistent rather than
 * exact, so the guarantee is asymptotic in the effective sample size, and the
 * effective sample size is what the finite-sample adjustment uses in place of a
 * count, because a hundred labels carrying wildly unequal weights do not do the
 * work of a hundred equally weighted ones.
 */
export function calibrateThreshold(
  campaign: LabelCampaign,
  options: ThresholdOptions,
): ThresholdResult {
  const { score, alpha, throughRound } = options;

  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) {
    throw new LabelBudgetError(
      'INVALID_ALPHA',
      `Alpha must be strictly between 0 and 1, and ${fmt(alpha)} is not. Alpha is the miscoverage rate you are willing to accept, so 0.1 asks for 90 percent coverage. An alpha of 0 asks for a threshold that covers everything, which only the largest possible score can do, and no finite sample identifies it.`,
    );
  }

  const cut = resolveCut(campaign, throughRound);

  const points: WeightedPoint[] = [];
  let weightSum = 0;
  let weightSquareSum = 0;

  const push = (id: ItemId, weight: number): void => {
    const label = cut.labels.get(id) as number;
    const s = score(id, label);
    if (typeof s !== 'number' || !Number.isFinite(s)) {
      throw new LabelBudgetError(
        'INVALID_SCORE',
        `The score function returned ${String(s)} for item "${id}" with label ${fmt(label)}. A nonconformity score has to be a finite number for the quantile to be well defined. If the score is meant to be unbounded above for some outcomes, use a large finite sentinel so the ordering stays intact.`,
      );
    }
    points.push({ value: s, weight });
    weightSum += weight;
    weightSquareSum += weight * weight;
  };

  // Certainty items carry weight 1: conditional on the history at the start of
  // the final round they represent themselves and nobody else.
  for (const id of cut.certainty) push(id, 1);
  for (const id of cut.sample) push(id, 1 / (cut.probabilities.get(id) as number));

  if (points.length === 0) {
    throw new LabelBudgetError(
      'EMPTY_CALIBRATION',
      'The calibration set is empty even though the campaign has rounds, which means the final round selected nothing. A Poisson round can come back empty when the budget is small relative to the frame; draw another round before calibrating.',
    );
  }

  const effectiveSampleSize = (weightSum * weightSum) / weightSquareSum;

  // The continuous analogue of split conformal's (n+1)/n inflation, with the
  // effective sample size standing in for n. When the requested coverage is out
  // of reach the adjusted level exceeds 1, which is precisely the situation
  // where an unadjusted implementation returns the largest observed score and
  // reports it as a 99 percent threshold.
  const level = ((1 - alpha) * (effectiveSampleSize + 1)) / effectiveSampleSize;
  if (level > 1) {
    const needed = (1 - alpha) / alpha;
    throw new LabelBudgetError(
      'LEVEL_UNATTAINABLE',
      `An alpha of ${fmt(alpha)} asks for ${fmt((1 - alpha) * 100)} percent coverage, which split conformal cannot certify from an effective sample size of ${fmt(effectiveSampleSize)}: it needs at least ${fmt(needed)}. The ${points.length} labeled items lose effective size because their design weights are unequal, so raising the raw count helps less than flattening the routing does. Either raise alpha, raise the inclusion floor on the next round so the weights are closer together, or label more items.`,
    );
  }

  return {
    threshold: weightedQuantile(points, level),
    alpha,
    level,
    effectiveSampleSize,
    calibrationSize: points.length,
    weightSum,
    poolSize: campaign.poolSize,
    method: 'design-weighted split conformal',
    guarantee: 'approximate',
    throughRound: cut.throughRound,
  };
}
