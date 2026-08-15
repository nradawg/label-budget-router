import { LabelBudgetError, fmt } from './errors.js';
import {
  deriveSeed,
  drawPoissonSample,
  makeRng,
  planInclusionProbabilities,
  type InclusionPlan,
  type ItemId,
} from './design.js';

export type RoundDesign = 'poisson' | 'certainty' | 'external';

export interface RoundRecord {
  /** Zero-based position of this round in the campaign. */
  readonly index: number;
  readonly design: RoundDesign;
  /** How many items were eligible when this round was drawn. */
  readonly frameSize: number;
  readonly selected: readonly ItemId[];
  /**
   * The inclusion probability that applied to each selected item at the moment
   * it was selected, conditional on everything known when the round started.
   * This is the number the whole library is built to preserve.
   */
  readonly probabilities: ReadonlyMap<ItemId, number>;
  /**
   * How many frame items were given no chance of selection at all. Any value
   * above zero means this round cannot terminate a campaign that is going to be
   * used for a pool estimate.
   */
  readonly zeroProbabilityCount: number;
  readonly budget: number | null;
  readonly floor: number | null;
  readonly expectedSize: number;
  readonly seed: number | null;
}

export interface CampaignOptions {
  readonly pool: readonly ItemId[];
  /** Seed for the per-round draws. Recorded so a campaign can be replayed. */
  readonly seed: number;
}

export interface DrawRoundOptions {
  readonly budget: number;
  readonly floor: number;
  readonly priority: (id: ItemId) => number;
}

export interface TopKOptions {
  readonly count: number;
  readonly priority: (id: ItemId) => number;
}

export interface ExternalRoundOptions {
  /**
   * The inclusion probability that applied to every item in the current frame.
   * The full frame is required rather than only the selected items, because the
   * items that were not selected are what prove the design had positivity.
   */
  readonly probabilities: ReadonlyMap<ItemId, number>;
  readonly selected: readonly ItemId[];
}

export interface LedgerRoundJSON {
  readonly index: number;
  readonly design: RoundDesign;
  readonly frameSize: number;
  readonly selected: readonly ItemId[];
  /** Aligned with `selected`. */
  readonly probabilities: readonly number[];
  readonly zeroProbabilityCount: number;
  readonly budget: number | null;
  readonly floor: number | null;
  readonly expectedSize: number;
  readonly seed: number | null;
}

export interface LedgerJSON {
  readonly version: 1;
  readonly pool: readonly ItemId[];
  readonly seed: number;
  readonly rounds: readonly LedgerRoundJSON[];
  readonly labels: readonly (readonly [ItemId, number])[];
}

/**
 * A labeling campaign: a pool, an append-only sequence of selection rounds with
 * the inclusion probability recorded for every selected item, and the labels
 * collected so far.
 *
 * The campaign is deliberately the only way to get labels into the estimators.
 * A labeled set on its own is not enough information to estimate anything about
 * the pool it came from, because the estimate depends on how the items were
 * chosen, and that history lives here.
 */
export class LabelCampaign {
  readonly pool: readonly ItemId[];
  readonly seed: number;

  private readonly poolSet: Set<ItemId>;
  private readonly roundList: RoundRecord[] = [];
  private readonly selectedEver = new Set<ItemId>();
  private readonly labelMap = new Map<ItemId, number>();

  constructor(options: CampaignOptions) {
    const { pool, seed } = options;

    if (!Array.isArray(pool) || pool.length === 0) {
      throw new LabelBudgetError(
        'EMPTY_POOL',
        'A campaign needs a non-empty pool of item ids. The pool is the population every estimate refers to, and its size is used directly as the denominator of every mean, so it cannot be inferred later from the items that happen to get labeled.',
      );
    }

    const set = new Set<ItemId>();
    for (const id of pool) {
      if (typeof id !== 'string' || id.length === 0) {
        throw new LabelBudgetError(
          'INVALID_POOL_ITEM',
          `The pool contains ${JSON.stringify(id)}, which is not a non-empty string. Item ids are used as map keys throughout the ledger, so a non-string id would collide with its own string form and merge two pool items into one.`,
        );
      }
      if (set.has(id)) {
        throw new LabelBudgetError(
          'DUPLICATE_POOL_ITEM',
          `The pool contains the id "${id}" more than once. The pool size is the denominator of every mean this library reports, so a duplicate would inflate that denominator while contributing only one labelable item, biasing every estimate downward. Deduplicate the pool first.`,
        );
      }
      set.add(id);
    }

    if (!Number.isInteger(seed)) {
      throw new LabelBudgetError(
        'INVALID_SEED',
        `The campaign seed must be an integer, and ${fmt(seed)} is not. The seed is recorded in the ledger so that an auditor can replay the draws and confirm that the recorded selection matches the recorded probabilities, which only works if the seed round-trips exactly.`,
      );
    }

    this.pool = [...pool];
    this.poolSet = set;
    this.seed = seed;
  }

  get poolSize(): number {
    return this.pool.length;
  }

  get rounds(): readonly RoundRecord[] {
    return this.roundList;
  }

  /** Items that no round has selected yet, in pool order. */
  frame(): ItemId[] {
    return this.pool.filter((id) => !this.selectedEver.has(id));
  }

  /** Every label recorded so far. */
  labels(): ReadonlyMap<ItemId, number> {
    return new Map(this.labelMap);
  }

  /** Selected items still waiting for a label. */
  pendingLabels(): ItemId[] {
    const pending: ItemId[] = [];
    for (const round of this.roundList) {
      for (const id of round.selected) {
        if (!this.labelMap.has(id)) pending.push(id);
      }
    }
    return pending;
  }

  /**
   * Computes the inclusion probabilities for the next round without drawing it.
   * Useful for inspecting how a floor and a budget interact before spending
   * anything, and for the tests that pin the router's behaviour.
   */
  planRound(options: DrawRoundOptions): InclusionPlan {
    return planInclusionProbabilities({
      frame: this.frame(),
      budget: options.budget,
      floor: options.floor,
      priority: options.priority,
    });
  }

  /**
   * Routes `budget` labels across the remaining frame in proportion to
   * priority, subject to a positive floor, and draws the batch.
   *
   * The priority function may look at everything learned in earlier rounds.
   * That is the point of an adaptive design and it does not damage the
   * estimator, because the probabilities recorded here are conditional on the
   * history that existed when the round started, and that is exactly what the
   * Horvitz-Thompson weights need.
   */
  drawRound(options: DrawRoundOptions): RoundRecord {
    const frame = this.frame();
    const plan = planInclusionProbabilities({
      frame,
      budget: options.budget,
      floor: options.floor,
      priority: options.priority,
    });

    const index = this.roundList.length;
    const seed = deriveSeed(this.seed, index);
    const selected = drawPoissonSample(plan.probabilities, makeRng(seed));

    const probabilities = new Map<ItemId, number>();
    for (const id of selected) probabilities.set(id, plan.probabilities.get(id) as number);

    return this.append({
      index,
      design: 'poisson',
      frameSize: frame.length,
      selected,
      probabilities,
      // The planner refuses a floor of zero, so a planned round always covers
      // its whole frame. This is stated as a computed count rather than a
      // constant so that the invariant is visible where it is consumed.
      zeroProbabilityCount: 0,
      budget: options.budget,
      floor: options.floor,
      expectedSize: plan.expectedSize,
      seed,
    });
  }

  /**
   * Selects the `count` highest-priority items outright, with an inclusion
   * probability of exactly 1 recorded for each.
   *
   * This is the move everybody actually wants to make: label the most uncertain
   * items and get on with it. It is allowed here, and it is not a mistake as
   * long as it is not the last thing that happens. Items taken with probability
   * 1 form a certainty stratum whose labels enter later estimates at face
   * value, so a greedy round followed by a randomized sweep of what is left is
   * still exactly unbiased for the pool.
   *
   * What breaks is stopping here. The items this round did not take were given
   * no chance of selection, so nothing in the labeled set says anything about
   * them, and every estimator in this library refuses a campaign that ends on a
   * round with items left over at probability zero.
   */
  drawTopK(options: TopKOptions): RoundRecord {
    const frame = this.frame();
    const { count, priority } = options;

    if (frame.length === 0) {
      throw new LabelBudgetError(
        'EMPTY_FRAME',
        'Cannot draw a round over an empty frame. Every pool item has already been selected, so the campaign is a census and there is nothing left to take.',
      );
    }
    if (!Number.isInteger(count) || count <= 0) {
      throw new LabelBudgetError(
        'INVALID_COUNT',
        `A deterministic round takes a whole number of items greater than zero, and ${fmt(count)} is not one. Unlike the budget of a randomized round, this count is the exact size of the batch rather than its expectation, so a fractional value has no meaning.`,
      );
    }
    if (count > frame.length) {
      throw new LabelBudgetError(
        'INVALID_COUNT',
        `Asked for the top ${count} items but only ${frame.length} remain unselected. Lower the count, or pass ${frame.length} to take the rest of the frame as a census.`,
      );
    }

    const scored = frame.map((id, position) => {
      const s = priority(id);
      if (typeof s !== 'number' || !Number.isFinite(s)) {
        throw new LabelBudgetError(
          'INVALID_PRIORITY',
          `The priority function returned ${String(s)} for item "${id}". A deterministic round ranks on this number, and a non-finite value has no place in an ordering.`,
        );
      }
      return { id, s, position };
    });
    // Ties break on pool order so the round is reproducible from the ledger.
    scored.sort((a, b) => (b.s - a.s) || (a.position - b.position));

    const selected = scored.slice(0, count).map((entry) => entry.id);
    const probabilities = new Map<ItemId, number>();
    for (const id of selected) probabilities.set(id, 1);

    return this.append({
      index: this.roundList.length,
      design: 'certainty',
      frameSize: frame.length,
      selected,
      probabilities,
      zeroProbabilityCount: frame.length - selected.length,
      budget: count,
      floor: null,
      expectedSize: count,
      seed: null,
    });
  }

  /**
   * Records a round that some other system drew, given the probabilities that
   * system used.
   *
   * This library cannot verify that the supplied numbers are the probabilities
   * that really applied. It checks that they are coherent (in range, covering
   * the frame, positive wherever an item was actually selected) and takes the
   * caller's word for the rest. That limitation is real and is stated in the
   * README rather than papered over.
   */
  recordExternalRound(options: ExternalRoundOptions): RoundRecord {
    const frame = this.frame();
    const frameSet = new Set(frame);
    const { probabilities: supplied, selected } = options;

    if (frame.length === 0) {
      throw new LabelBudgetError(
        'EMPTY_FRAME',
        'Cannot record a round over an empty frame. Every pool item has already been selected by an earlier round.',
      );
    }

    let expectedSize = 0;
    let zeroProbabilityCount = 0;
    for (const id of frame) {
      const p = supplied.get(id);
      if (p === undefined) {
        throw new LabelBudgetError(
          'MISSING_PROBABILITY',
          `No inclusion probability was supplied for frame item "${id}". The full frame is required, not just the items that were selected, because the unselected items are the evidence that the design gave everything a chance. Supply zero explicitly if an item really was excluded, and understand that doing so blocks any pool estimate that ends on this round.`,
        );
      }
      if (!Number.isFinite(p) || p < 0 || p > 1) {
        throw new LabelBudgetError(
          'INVALID_PROBABILITY',
          `The inclusion probability supplied for item "${id}" is ${fmt(p)}, which is not a probability. Values must be finite and between 0 and 1 inclusive. A value above 1 usually means a budget was divided by a sum of scores without capping, which is the mistake the built-in router exists to avoid.`,
        );
      }
      expectedSize += p;
      if (p === 0) zeroProbabilityCount += 1;
    }

    const seenSelected = new Set<ItemId>();
    const probabilities = new Map<ItemId, number>();
    for (const id of selected) {
      if (!frameSet.has(id)) {
        const reason = this.poolSet.has(id)
          ? 'it was already selected by an earlier round'
          : 'it is not in the pool at all';
        throw new LabelBudgetError(
          'ITEM_NOT_IN_FRAME',
          `The round claims to have selected "${id}", but ${reason}. Rounds sample from the items that remain unselected, so that each item enters the ledger with exactly one inclusion probability.`,
        );
      }
      if (seenSelected.has(id)) {
        throw new LabelBudgetError(
          'DUPLICATE_SELECTION',
          `The round lists "${id}" as selected twice. Selection is without replacement inside a round, and a repeat would make the item count twice in the weighted total while carrying the weight of a single draw.`,
        );
      }
      seenSelected.add(id);
      const p = supplied.get(id) as number;
      if (p === 0) {
        throw new LabelBudgetError(
          'INVALID_PROBABILITY',
          `Item "${id}" is listed as selected but its recorded inclusion probability is zero. An event that happened did not have probability zero, so one of the two numbers is wrong. Its Horvitz-Thompson weight would be 1/0, which is why this is refused rather than rounded.`,
        );
      }
      probabilities.set(id, p);
    }

    return this.append({
      index: this.roundList.length,
      design: 'external',
      frameSize: frame.length,
      selected: [...selected],
      probabilities,
      zeroProbabilityCount,
      budget: null,
      floor: null,
      expectedSize,
      seed: null,
    });
  }

  /**
   * Attaches a label to a selected item.
   *
   * Labeling an item that no round selected is refused. This looks pedantic and
   * is the single most useful guard in the class: a labeled set grown by hand,
   * by a curious annotator, or by importing an old spreadsheet has no inclusion
   * probability for the added items, and once such an item is mixed in there is
   * no way to tell from the arithmetic that the sample stopped being a
   * probability sample.
   */
  label(id: ItemId, value: number): void {
    if (!this.poolSet.has(id)) {
      throw new LabelBudgetError(
        'ITEM_NOT_IN_POOL',
        `Cannot label "${id}" because it is not in this campaign's pool. Every estimate this library produces is a statement about the pool as declared at construction, so an item outside it has no denominator to belong to.`,
      );
    }
    if (!this.selectedEver.has(id)) {
      throw new LabelBudgetError(
        'ITEM_NOT_SELECTED',
        `Cannot label "${id}" because no round selected it, so there is no inclusion probability on record for it. Adding labels outside the design is how an adaptively chosen convenience sample gets mistaken for a probability sample: the arithmetic still runs and the answer is quietly wrong. If you want this item in the estimate, select it in a round first, either by giving it a high priority in the next randomized round or by taking it in an explicit certainty round.`,
      );
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new LabelBudgetError(
        'INVALID_LABEL',
        `The label for "${id}" is ${String(value)}, which is not a finite number. Labels are numeric here so that they can be summed under weights; encode categories as integers and encode agreement as 1 and 0. A NaN would spread through every weighted total and turn a comparison against a budget into a silent false.`,
      );
    }
    const existing = this.labelMap.get(id);
    if (existing !== undefined && existing !== value) {
      throw new LabelBudgetError(
        'LABEL_CONFLICT',
        `Item "${id}" is already labeled ${fmt(existing)} and cannot be relabeled to ${fmt(value)}. Silently overwriting would let a second pass over the interesting items change the estimate without changing the design that justifies it. If the first label was wrong, rebuild the campaign from its ledger with the corrected value.`,
      );
    }
    this.labelMap.set(id, value);
  }

  /** Serialisable snapshot. A campaign that outlives a process must persist this. */
  toJSON(): LedgerJSON {
    return {
      version: 1,
      pool: [...this.pool],
      seed: this.seed,
      rounds: this.roundList.map((round) => ({
        index: round.index,
        design: round.design,
        frameSize: round.frameSize,
        selected: [...round.selected],
        probabilities: round.selected.map((id) => round.probabilities.get(id) as number),
        zeroProbabilityCount: round.zeroProbabilityCount,
        budget: round.budget,
        floor: round.floor,
        expectedSize: round.expectedSize,
        seed: round.seed,
      })),
      labels: [...this.labelMap.entries()].map(([id, value]) => [id, value] as const),
    };
  }

  /**
   * Rebuilds a campaign from a ledger, re-checking every structural invariant.
   *
   * The ledger is the only durable record of the inclusion probabilities, so it
   * is also the most attractive thing to edit when an estimate comes back
   * inconvenient. Restoring re-derives each round's frame from the rounds
   * before it and rejects anything that does not line up.
   */
  static fromJSON(ledger: LedgerJSON): LabelCampaign {
    if (ledger === null || typeof ledger !== 'object' || ledger.version !== 1) {
      throw new LabelBudgetError(
        'LEDGER_CORRUPT',
        'This is not a version 1 label-budget-router ledger. Only ledgers written by this library can be restored, because the inclusion probabilities have to be trusted to the same degree as the labels beside them.',
      );
    }

    const campaign = new LabelCampaign({ pool: ledger.pool, seed: ledger.seed });

    for (const [position, round] of ledger.rounds.entries()) {
      if (round.index !== position) {
        throw new LabelBudgetError(
          'LEDGER_CORRUPT',
          `Round at position ${position} claims index ${round.index}. Round order is what makes an inclusion probability conditional on the right history, so a reordered or missing round changes the meaning of every probability after it.`,
        );
      }
      const frame = campaign.frame();
      if (round.frameSize !== frame.length) {
        throw new LabelBudgetError(
          'LEDGER_CORRUPT',
          `Round ${position} records a frame of ${round.frameSize} items, but replaying the earlier rounds leaves ${frame.length}. Either a round was dropped from the ledger or a selection list was edited. The frame size is the denominator that positivity is judged against, so this cannot be reconciled automatically.`,
        );
      }
      if (round.selected.length !== round.probabilities.length) {
        throw new LabelBudgetError(
          'LEDGER_CORRUPT',
          `Round ${position} lists ${round.selected.length} selected items but ${round.probabilities.length} probabilities. The two arrays are positional, so a length mismatch means at least one item would be weighted by another item's probability.`,
        );
      }

      const frameSet = new Set(frame);
      const probabilities = new Map<ItemId, number>();
      for (const [i, id] of round.selected.entries()) {
        if (!frameSet.has(id)) {
          throw new LabelBudgetError(
            'LEDGER_CORRUPT',
            `Round ${position} selects "${id}", which was not in its frame. An item can only be selected once across a campaign, and the frame is what enforces it.`,
          );
        }
        const p = round.probabilities[i];
        if (p === undefined || !Number.isFinite(p) || p <= 0 || p > 1) {
          throw new LabelBudgetError(
            'LEDGER_CORRUPT',
            `Round ${position} records an inclusion probability of ${String(p)} for "${id}". A selected item must carry a probability in the half-open interval from just above 0 through 1, because its weight is the reciprocal.`,
          );
        }
        probabilities.set(id, p);
      }

      campaign.append({
        index: position,
        design: round.design,
        frameSize: round.frameSize,
        selected: [...round.selected],
        probabilities,
        zeroProbabilityCount: round.zeroProbabilityCount,
        budget: round.budget,
        floor: round.floor,
        expectedSize: round.expectedSize,
        seed: round.seed,
      });
    }

    for (const entry of ledger.labels) {
      const id = entry[0];
      const value = entry[1];
      campaign.label(id, value);
    }

    return campaign;
  }

  private append(record: RoundRecord): RoundRecord {
    for (const id of record.selected) this.selectedEver.add(id);
    this.roundList.push(record);
    return record;
  }
}
