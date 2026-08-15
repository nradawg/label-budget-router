import { LabelBudgetError, fmt } from './errors.js';

/** Identifier for one item in the labeling pool. */
export type ItemId = string;

/**
 * Slack allowed when comparing a solved sum of probabilities against the
 * requested budget. The solver bisects on a real-valued scale factor, so exact
 * equality is not available and a hard equality check would reject feasible
 * designs for floating point reasons alone.
 */
const TOLERANCE = 1e-9;

/**
 * 100 bisection steps halve the bracket 100 times, which is far past double
 * precision. Fixing the count rather than looping until convergence keeps the
 * planner's cost independent of the priority values, so a pathological input
 * cannot turn into a hang.
 */
const BISECTION_STEPS = 100;

export interface InclusionPlanOptions {
  /** The items eligible for selection in this round. */
  readonly frame: readonly ItemId[];
  /** Expected number of labels to spend this round. May be fractional. */
  readonly budget: number;
  /**
   * Smallest inclusion probability any frame item may receive. Must be above
   * zero. There is no default, on purpose: see the note in the README.
   */
  readonly floor: number;
  /**
   * How much labeling this item is expected to move the estimate. Any
   * non-negative finite number. Only the ratios matter, not the units.
   */
  readonly priority: (id: ItemId) => number;
}

export interface InclusionPlan {
  /** Inclusion probability for every item in the frame, in frame order. */
  readonly probabilities: ReadonlyMap<ItemId, number>;
  /** Sum of the probabilities. Equals the budget up to solver tolerance. */
  readonly expectedSize: number;
  /** How many items were held up to the floor because their priority was low. */
  readonly atFloor: number;
  /** How many items were held down to 1 because their priority was high. */
  readonly atCeiling: number;
  /** The solved scale factor. Unclipped items have probability scale * priority. */
  readonly scale: number;
}

/**
 * Turns priorities into inclusion probabilities that sum to the budget.
 *
 * The naive version of this function is one line:
 *
 *     pi_i = budget * s_i / sum(s)
 *
 * and it is wrong in two ways that do not announce themselves. First, when the
 * priorities are concentrated (which is the whole point of routing a budget)
 * that expression returns values above 1 for the top items. A probability above
 * 1 means the draw always selects the item, so the number recorded in the
 * ledger is not the probability that actually applied, and every 1/pi weight
 * downstream is too small. Second, clamping those values at 1 without giving
 * the surplus back to the other items quietly under-spends the budget.
 *
 * So this solves for the scale factor instead: find lambda with
 *
 *     sum_i clip(lambda * s_i, floor, 1) = budget
 *
 * The left side is continuous and non-decreasing in lambda, which makes
 * bisection exact enough and monotone, and clipping is applied before the sum
 * so the budget constraint holds on the numbers that are actually recorded.
 */
export function planInclusionProbabilities(options: InclusionPlanOptions): InclusionPlan {
  const { frame, budget, floor, priority } = options;
  const n = frame.length;

  if (n === 0) {
    throw new LabelBudgetError(
      'EMPTY_FRAME',
      'Cannot plan a labeling round over an empty frame. Every item in the pool has already been selected by an earlier round, so there is nothing left to sample and no probability to record. Check the remaining frame before planning a round and stop the campaign when it is empty.',
    );
  }

  if (!Number.isFinite(budget) || budget <= 0) {
    throw new LabelBudgetError(
      'INVALID_BUDGET',
      `The budget must be a finite number greater than zero, and ${fmt(budget)} is not. The budget is the expected number of labels this round will consume, and it is the quantity the inclusion probabilities are solved to match, so a non-positive or non-finite value leaves the whole design undefined. Pass the number of labels you are willing to pay for.`,
    );
  }

  if (!Number.isFinite(floor) || floor <= 0 || floor > 1) {
    throw new LabelBudgetError(
      'INVALID_FLOOR',
      `The inclusion probability floor must be greater than zero and at most 1, and ${fmt(floor)} is not. A floor of zero would let the router assign some items no chance of selection at all, which is the failure this library exists to prevent: an item with probability zero contributes an infinite weight if it is somehow labeled and is silently unrepresented if it is not, so no estimate over the pool is identified. Pick the smallest chance you are willing to give the least interesting item, for example 0.02.`,
    );
  }

  if (budget > n) {
    throw new LabelBudgetError(
      'BUDGET_EXCEEDS_FRAME',
      `The budget of ${fmt(budget)} labels is larger than the frame of ${n} items. Each item can be selected at most once in a round, so the largest expected batch this frame can produce is ${n}. Lower the budget, or select the whole frame with a census round.`,
    );
  }

  if (floor * n > budget + TOLERANCE) {
    throw new LabelBudgetError(
      'FLOOR_EXCEEDS_BUDGET',
      `A floor of ${fmt(floor)} across ${n} frame items already costs ${fmt(floor * n)} labels in expectation, which is more than the budget of ${fmt(budget)}. Positivity is not free: every item you keep reachable consumes part of the budget. Either raise the budget to at least ${fmt(floor * n)}, lower the floor to at most ${fmt(budget / n)}, or shrink the frame by restricting the round to a stratum you actually intend to cover.`,
    );
  }

  const seen = new Set<ItemId>();
  const scores = new Float64Array(n);
  let minPositive = Number.POSITIVE_INFINITY;
  let reachable = 0;
  let zeroPriority = 0;

  for (let i = 0; i < n; i += 1) {
    const id = frame[i];
    if (id === undefined) {
      throw new LabelBudgetError('DUPLICATE_FRAME_ITEM', 'The frame contains an empty slot, which means it is not a dense array of item ids.');
    }
    if (seen.has(id)) {
      throw new LabelBudgetError(
        'DUPLICATE_FRAME_ITEM',
        `The frame lists the item "${id}" more than once. A duplicated item would be given two independent chances of selection while the ledger records a single probability for it, so its 1/pi weight would understate how often it can appear. Deduplicate the frame before planning the round.`,
      );
    }
    seen.add(id);

    const s = priority(id);
    if (typeof s !== 'number' || !Number.isFinite(s) || s < 0) {
      throw new LabelBudgetError(
        'INVALID_PRIORITY',
        `The priority function returned ${String(s)} for item "${id}". Priorities must be finite numbers of at least zero because they are turned into probabilities by scaling, and a negative or non-finite priority has no meaning as a share of the budget. Return zero for items you do not want to spend extra budget on; they still receive the floor.`,
      );
    }

    scores[i] = s;
    if (s > 0) {
      reachable += 1;
      if (s < minPositive) minPositive = s;
    } else {
      reachable += floor;
      zeroPriority += 1;
    }
  }

  // A zero priority caps an item at the floor no matter how large lambda gets,
  // so the design has a ceiling below the frame size whenever such items exist.
  // Detecting that here produces a specific message instead of a solver that
  // silently returns the closest thing it can reach.
  if (budget > reachable + TOLERANCE) {
    throw new LabelBudgetError(
      'BUDGET_UNREACHABLE',
      `This design cannot spend ${fmt(budget)} labels. ${zeroPriority} of the ${n} frame items have priority zero, which caps them at the floor of ${fmt(floor)}, so the largest expected batch reachable here is ${fmt(reachable)}. Give those items a positive priority, raise the floor, or lower the budget.`,
    );
  }

  const probabilities = new Map<ItemId, number>();

  // All priorities equal (including all zero) is a uniform design, and solving
  // for lambda in that case is both unnecessary and numerically awkward when
  // the common value is zero. Handling it directly also makes the equal-weight
  // case exactly self-weighting rather than self-weighting to within 1e-15.
  let allEqual = true;
  const first = scores[0] ?? 0;
  for (let i = 1; i < n; i += 1) {
    if (scores[i] !== first) {
      allEqual = false;
      break;
    }
  }
  if (allEqual) {
    const uniform = budget / n;
    for (const id of frame) probabilities.set(id, uniform);
    return {
      probabilities,
      expectedSize: uniform * n,
      atFloor: Math.abs(uniform - floor) <= TOLERANCE ? n : 0,
      atCeiling: Math.abs(uniform - 1) <= TOLERANCE ? n : 0,
      scale: first > 0 ? uniform / first : 0,
    };
  }

  const sumClipped = (lambda: number): number => {
    let total = 0;
    for (let i = 0; i < n; i += 1) {
      const raw = lambda * (scores[i] ?? 0);
      total += raw < floor ? floor : raw > 1 ? 1 : raw;
    }
    return total;
  };

  // Bracketing lambda exactly rather than doubling until the sum is large
  // enough: at lambda = 1 / minPositive every positive-priority item is pinned
  // at 1, which is the maximum the design can reach, and the feasibility check
  // above already proved the budget sits at or below it.
  let lo = 0;
  let hi = minPositive === Number.POSITIVE_INFINITY ? 0 : 1 / minPositive;
  if (!Number.isFinite(hi)) {
    throw new LabelBudgetError(
      'PRIORITY_UNDERFLOW',
      'The smallest positive priority in the frame is so close to zero that the scale factor needed to lift it overflows to infinity. Priorities are only meaningful up to their ratios, so rescale them, or floor the tiny values at exactly zero and accept that those items ride on the inclusion floor.',
    );
  }

  for (let step = 0; step < BISECTION_STEPS; step += 1) {
    const mid = (lo + hi) / 2;
    if (sumClipped(mid) < budget) lo = mid;
    else hi = mid;
  }
  const scale = (lo + hi) / 2;

  let expectedSize = 0;
  let atFloor = 0;
  let atCeiling = 0;
  for (let i = 0; i < n; i += 1) {
    const id = frame[i] as ItemId;
    const raw = scale * (scores[i] ?? 0);
    let p = raw;
    if (raw < floor) {
      p = floor;
      atFloor += 1;
    } else if (raw > 1) {
      p = 1;
      atCeiling += 1;
    }
    probabilities.set(id, p);
    expectedSize += p;
  }

  // The bisection is a numerical method applied to a constraint the rest of the
  // library treats as exact, so it is checked rather than trusted. A silent
  // miss here would show up much later as a budget overrun or as weights that
  // do not integrate to the pool size.
  if (Math.abs(expectedSize - budget) > 1e-6 * Math.max(1, budget)) {
    throw new LabelBudgetError(
      'SOLVER_FAILED',
      `The inclusion probability solver converged to an expected batch of ${fmt(expectedSize)} against a budget of ${fmt(budget)}, which is outside its tolerance. This is a bug in this library rather than a problem with your input. Please report the frame size, budget, floor, and the range of priorities.`,
    );
  }

  return { probabilities, expectedSize, atFloor, atCeiling, scale };
}

/**
 * Seeded generator, so that a campaign can be replayed from its ledger and an
 * auditor can check that the recorded selection is the one the recorded
 * probabilities and seed produce. Math.random would make the design
 * unreproducible, which defeats the purpose of writing the probabilities down.
 */
export function makeRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x9e3779b9) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 16), 0x21f0aaad);
    t = Math.imul(t ^ (t >>> 15), 0x735a2d97);
    t = (t ^ (t >>> 15)) >>> 0;
    return t / 4294967296;
  };
}

/**
 * Rounds get independent streams derived from the campaign seed rather than
 * sharing one generator. Sharing would make round r's draw depend on how many
 * items round r-1 happened to consider, so replaying a campaign after changing
 * an early frame would silently change every later draw.
 */
export function deriveSeed(seed: number, round: number): number {
  let h = (seed ^ 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ (round + 0x85ebca6b), 0xcc9e2d51) >>> 0;
  h = Math.imul((h << 13) | (h >>> 19), 0x1b873593) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return h >>> 0;
}

/**
 * Independent Bernoulli draw per item, which is Poisson sampling.
 *
 * A fixed-size design would give a tidier batch, but the unbiased variance of a
 * Horvitz-Thompson total under a fixed-size design needs the joint inclusion
 * probability of every pair of items, and for a general unequal-probability
 * fixed-size design those are not available in closed form. Poisson sampling
 * makes the units independent, so the variance estimator is a plain sum over
 * the selected items and is exactly unbiased. The price is that the realised
 * batch size varies around the budget, which the round record reports.
 */
export function drawPoissonSample(
  probabilities: ReadonlyMap<ItemId, number>,
  rng: () => number,
): ItemId[] {
  const selected: ItemId[] = [];
  for (const [id, p] of probabilities) {
    // rng() returns a value in [0, 1), so p = 1 always selects and p = 0 never
    // does. The floor rules out p = 0 for planned rounds; the comparison is
    // written this way so externally recorded designs behave the same.
    if (rng() < p) selected.push(id);
  }
  return selected;
}
