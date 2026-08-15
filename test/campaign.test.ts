import { describe, expect, it } from 'vitest';
import { LabelBudgetError, LabelCampaign, estimatePoolMean } from '../src/index.js';
import { syntheticPool } from './helpers.js';

const pool = (n: number): string[] => Array.from({ length: n }, (_, i) => `item-${i}`);

const codeOf = (fn: () => unknown): string => {
  try {
    fn();
  } catch (error) {
    if (error instanceof LabelBudgetError) return error.code;
    throw error;
  }
  throw new Error('expected a refusal but the call returned normally');
};

describe('constructing a campaign', () => {
  it('refuses an empty pool', () => {
    expect(codeOf(() => new LabelCampaign({ pool: [], seed: 1 }))).toBe('EMPTY_POOL');
  });

  it('refuses a duplicated pool item', () => {
    expect(codeOf(() => new LabelCampaign({ pool: ['a', 'b', 'a'], seed: 1 }))).toBe('DUPLICATE_POOL_ITEM');
  });

  it('refuses a non-string pool item', () => {
    expect(codeOf(() => new LabelCampaign({ pool: ['a', 4 as unknown as string], seed: 1 }))).toBe(
      'INVALID_POOL_ITEM',
    );
  });

  it('refuses a non-integer seed', () => {
    expect(codeOf(() => new LabelCampaign({ pool: ['a'], seed: 1.5 }))).toBe('INVALID_SEED');
  });

  it('starts with the whole pool in the frame', () => {
    const campaign = new LabelCampaign({ pool: pool(10), seed: 4 });
    expect(campaign.frame()).toHaveLength(10);
    expect(campaign.poolSize).toBe(10);
    expect(campaign.rounds).toHaveLength(0);
  });
});

describe('drawing rounds', () => {
  it('removes selected items from the frame', () => {
    const campaign = new LabelCampaign({ pool: pool(100), seed: 4 });
    const round = campaign.drawRound({ budget: 20, floor: 0.05, priority: () => 1 });
    expect(campaign.frame()).toHaveLength(100 - round.selected.length);
    for (const id of round.selected) expect(campaign.frame()).not.toContain(id);
  });

  it('records an inclusion probability for every selected item', () => {
    const campaign = new LabelCampaign({ pool: pool(200), seed: 9 });
    const round = campaign.drawRound({
      budget: 40,
      floor: 0.05,
      priority: (id) => Number(id.slice(5)) + 1,
    });
    expect(round.selected.length).toBeGreaterThan(0);
    for (const id of round.selected) {
      const p = round.probabilities.get(id);
      expect(p).toBeDefined();
      expect(p as number).toBeGreaterThan(0);
      expect(p as number).toBeLessThanOrEqual(1);
    }
    expect(round.zeroProbabilityCount).toBe(0);
    expect(round.expectedSize).toBeCloseTo(40, 6);
  });

  it('is reproducible from the campaign seed', () => {
    const build = (): LabelCampaign => {
      const campaign = new LabelCampaign({ pool: pool(150), seed: 77 });
      campaign.drawRound({ budget: 30, floor: 0.05, priority: (id) => Number(id.slice(5)) + 1 });
      return campaign;
    };
    const first = build().rounds[0] as { selected: readonly string[] };
    const second = build().rounds[0] as { selected: readonly string[] };
    expect(second.selected).toEqual(first.selected);
  });

  it('gives successive rounds different draws', () => {
    const campaign = new LabelCampaign({ pool: pool(400), seed: 5 });
    const a = campaign.drawRound({ budget: 40, floor: 0.05, priority: () => 1 });
    const b = campaign.drawRound({ budget: 40, floor: 0.05, priority: () => 1 });
    expect(a.selected).not.toEqual(b.selected);
  });

  it('lets a later round route on what earlier labels revealed', () => {
    const { ids, truth } = syntheticPool(300, 21);
    const campaign = new LabelCampaign({ pool: ids, seed: 3 });
    const first = campaign.drawRound({ budget: 60, floor: 0.05, priority: () => 1 });
    for (const id of first.selected) campaign.label(id, truth.get(id) as number);

    // The second round's priority reads the first round's labels. This is the
    // adaptivity the library is built to survive, not to prevent.
    let observed = 0;
    for (const id of first.selected) observed += campaign.labels().get(id) as number;
    const observedRate = observed / first.selected.length;
    expect(observedRate).toBeGreaterThan(0);
    const second = campaign.drawRound({
      budget: 40,
      floor: 0.05,
      priority: (id) => (Number(id.slice(5)) < 150 ? 1 + observedRate : 1),
    });
    expect(second.frameSize).toBe(300 - first.selected.length);
    expect(second.zeroProbabilityCount).toBe(0);
  });
});

describe('deterministic rounds', () => {
  it('takes the highest-priority items at probability 1', () => {
    const campaign = new LabelCampaign({ pool: pool(50), seed: 1 });
    const round = campaign.drawTopK({ count: 5, priority: (id) => Number(id.slice(5)) });
    expect(round.selected).toEqual(['item-49', 'item-48', 'item-47', 'item-46', 'item-45']);
    for (const p of round.probabilities.values()) expect(p).toBe(1);
  });

  it('breaks ties on pool order so the round replays identically', () => {
    const campaign = new LabelCampaign({ pool: pool(10), seed: 1 });
    const round = campaign.drawTopK({ count: 3, priority: () => 1 });
    expect(round.selected).toEqual(['item-0', 'item-1', 'item-2']);
  });

  it('counts the frame items it left at probability zero', () => {
    const campaign = new LabelCampaign({ pool: pool(50), seed: 1 });
    const round = campaign.drawTopK({ count: 5, priority: (id) => Number(id.slice(5)) });
    expect(round.zeroProbabilityCount).toBe(45);
  });

  it('taking the whole frame leaves nothing at probability zero', () => {
    const campaign = new LabelCampaign({ pool: pool(8), seed: 1 });
    const round = campaign.drawTopK({ count: 8, priority: () => 1 });
    expect(round.zeroProbabilityCount).toBe(0);
  });

  it('refuses a fractional or non-positive count', () => {
    const campaign = new LabelCampaign({ pool: pool(8), seed: 1 });
    expect(codeOf(() => campaign.drawTopK({ count: 2.5, priority: () => 1 }))).toBe('INVALID_COUNT');
    expect(codeOf(() => campaign.drawTopK({ count: 0, priority: () => 1 }))).toBe('INVALID_COUNT');
  });

  it('refuses a count larger than the frame', () => {
    const campaign = new LabelCampaign({ pool: pool(8), seed: 1 });
    expect(codeOf(() => campaign.drawTopK({ count: 9, priority: () => 1 }))).toBe('INVALID_COUNT');
  });

  it('refuses an empty frame', () => {
    const campaign = new LabelCampaign({ pool: pool(3), seed: 1 });
    campaign.drawTopK({ count: 3, priority: () => 1 });
    expect(codeOf(() => campaign.drawTopK({ count: 1, priority: () => 1 }))).toBe('EMPTY_FRAME');
  });
});

describe('externally drawn rounds', () => {
  const base = (): LabelCampaign => new LabelCampaign({ pool: ['a', 'b', 'c'], seed: 1 });

  it('accepts a coherent design and records the selected probabilities', () => {
    const campaign = base();
    const round = campaign.recordExternalRound({
      probabilities: new Map([
        ['a', 0.5],
        ['b', 0.25],
        ['c', 0.25],
      ]),
      selected: ['a', 'c'],
    });
    expect(round.probabilities.get('a')).toBe(0.5);
    expect(round.probabilities.get('b')).toBeUndefined();
    expect(round.zeroProbabilityCount).toBe(0);
    expect(round.expectedSize).toBeCloseTo(1, 12);
  });

  it('refuses a design that omits a frame item', () => {
    const campaign = base();
    expect(
      codeOf(() =>
        campaign.recordExternalRound({
          probabilities: new Map([
            ['a', 0.5],
            ['b', 0.5],
          ]),
          selected: ['a'],
        }),
      ),
    ).toBe('MISSING_PROBABILITY');
  });

  it('refuses a probability outside the unit interval', () => {
    const campaign = base();
    expect(
      codeOf(() =>
        campaign.recordExternalRound({
          probabilities: new Map([
            ['a', 1.4],
            ['b', 0.5],
            ['c', 0.5],
          ]),
          selected: ['a'],
        }),
      ),
    ).toBe('INVALID_PROBABILITY');
  });

  it('refuses a selected item whose recorded probability is zero', () => {
    const campaign = base();
    const code = codeOf(() =>
      campaign.recordExternalRound({
        probabilities: new Map([
          ['a', 0],
          ['b', 0.5],
          ['c', 0.5],
        ]),
        selected: ['a'],
      }),
    );
    expect(code).toBe('INVALID_PROBABILITY');
  });

  it('records explicit zeros as a positivity failure rather than rejecting them', () => {
    const campaign = base();
    const round = campaign.recordExternalRound({
      probabilities: new Map([
        ['a', 0.5],
        ['b', 0],
        ['c', 0],
      ]),
      selected: ['a'],
    });
    expect(round.zeroProbabilityCount).toBe(2);
  });

  it('refuses an item that is not in the frame', () => {
    const campaign = base();
    campaign.drawTopK({ count: 1, priority: (id) => (id === 'a' ? 2 : 1) });
    expect(
      codeOf(() =>
        campaign.recordExternalRound({
          probabilities: new Map([
            ['b', 0.5],
            ['c', 0.5],
          ]),
          selected: ['a'],
        }),
      ),
    ).toBe('ITEM_NOT_IN_FRAME');
  });

  it('refuses the same item selected twice in one round', () => {
    const campaign = base();
    expect(
      codeOf(() =>
        campaign.recordExternalRound({
          probabilities: new Map([
            ['a', 0.5],
            ['b', 0.5],
            ['c', 0.5],
          ]),
          selected: ['a', 'a'],
        }),
      ),
    ).toBe('DUPLICATE_SELECTION');
  });
});

describe('labeling', () => {
  const drawn = (): LabelCampaign => {
    const campaign = new LabelCampaign({ pool: pool(20), seed: 2 });
    campaign.drawTopK({ count: 4, priority: (id) => Number(id.slice(5)) });
    return campaign;
  };

  it('refuses an item no round selected', () => {
    const campaign = drawn();
    const code = codeOf(() => campaign.label('item-0', 1));
    expect(code).toBe('ITEM_NOT_SELECTED');
  });

  it('explains why a hand-added label is refused', () => {
    const campaign = drawn();
    try {
      campaign.label('item-0', 1);
    } catch (error) {
      expect((error as LabelBudgetError).message).toMatch(/no inclusion probability on record/);
    }
  });

  it('refuses an item outside the pool', () => {
    const campaign = drawn();
    expect(codeOf(() => campaign.label('nope', 1))).toBe('ITEM_NOT_IN_POOL');
  });

  it('refuses a non-finite label', () => {
    const campaign = drawn();
    expect(codeOf(() => campaign.label('item-19', Number.NaN))).toBe('INVALID_LABEL');
  });

  it('refuses a conflicting relabel but accepts an identical one', () => {
    const campaign = drawn();
    campaign.label('item-19', 1);
    campaign.label('item-19', 1);
    expect(codeOf(() => campaign.label('item-19', 0))).toBe('LABEL_CONFLICT');
  });

  it('lists the selected items still waiting for a label', () => {
    const campaign = drawn();
    campaign.label('item-19', 1);
    expect(campaign.pendingLabels().sort()).toEqual(['item-16', 'item-17', 'item-18']);
  });
});

describe('the ledger', () => {
  const built = (): LabelCampaign => {
    const { ids, truth, confidence } = syntheticPool(120, 8);
    const campaign = new LabelCampaign({ pool: ids, seed: 31 });
    const greedy = campaign.drawTopK({
      count: 20,
      priority: (id) => 1 - (confidence.get(id) as number),
    });
    for (const id of greedy.selected) campaign.label(id, truth.get(id) as number);
    const sweep = campaign.drawRound({
      budget: 40,
      floor: 0.1,
      priority: (id) => 1 - (confidence.get(id) as number),
    });
    for (const id of sweep.selected) campaign.label(id, truth.get(id) as number);
    return campaign;
  };

  it('round-trips through JSON and reproduces the same estimate', () => {
    const original = built();
    const restored = LabelCampaign.fromJSON(JSON.parse(JSON.stringify(original.toJSON())));
    const before = estimatePoolMean(original, { value: (_id, label) => label });
    const after = estimatePoolMean(restored, { value: (_id, label) => label });
    expect(after.estimate).toBe(before.estimate);
    expect(after.standardError).toBe(before.standardError);
    expect(restored.rounds).toHaveLength(original.rounds.length);
  });

  it('refuses a ledger from another format', () => {
    const ledger = { ...built().toJSON(), version: 2 as unknown as 1 };
    expect(codeOf(() => LabelCampaign.fromJSON(ledger))).toBe('LEDGER_CORRUPT');
  });

  it('refuses a ledger whose frame size was edited', () => {
    const ledger = built().toJSON();
    const rounds = ledger.rounds.map((round, i) => (i === 1 ? { ...round, frameSize: 999 } : round));
    expect(codeOf(() => LabelCampaign.fromJSON({ ...ledger, rounds }))).toBe('LEDGER_CORRUPT');
  });

  it('refuses a ledger whose inclusion probability was lowered to inflate a weight', () => {
    const ledger = built().toJSON();
    const rounds = ledger.rounds.map((round, i) =>
      i === 1 ? { ...round, probabilities: round.probabilities.map(() => 0) } : round,
    );
    expect(codeOf(() => LabelCampaign.fromJSON({ ...ledger, rounds }))).toBe('LEDGER_CORRUPT');
  });

  it('refuses a ledger whose rounds were reordered', () => {
    const ledger = built().toJSON();
    const rounds = [...ledger.rounds].reverse();
    expect(codeOf(() => LabelCampaign.fromJSON({ ...ledger, rounds }))).toBe('LEDGER_CORRUPT');
  });

  it('refuses a ledger with more probabilities than selected items', () => {
    const ledger = built().toJSON();
    const first = ledger.rounds[0] as (typeof ledger.rounds)[number];
    const rounds = [{ ...first, probabilities: [...first.probabilities, 0.5] }, ...ledger.rounds.slice(1)];
    expect(codeOf(() => LabelCampaign.fromJSON({ ...ledger, rounds }))).toBe('LEDGER_CORRUPT');
  });

  it('refuses a ledger carrying a label for an item no round selected', () => {
    const ledger = built().toJSON();
    const unselected = ledger.pool.find(
      (id) => !ledger.rounds.some((round) => round.selected.includes(id)),
    ) as string;
    const labels = [...ledger.labels, [unselected, 1] as const];
    expect(codeOf(() => LabelCampaign.fromJSON({ ...ledger, labels }))).toBe('ITEM_NOT_SELECTED');
  });
});
