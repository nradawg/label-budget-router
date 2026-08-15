import { describe, expect, it } from 'vitest';
import {
  LabelBudgetError,
  deriveSeed,
  drawPoissonSample,
  makeRng,
  planInclusionProbabilities,
} from '../src/index.js';

const frameOf = (n: number): string[] => Array.from({ length: n }, (_, i) => `item-${i}`);

describe('planInclusionProbabilities', () => {
  it('spends the whole budget when priorities are uniform', () => {
    const frame = frameOf(100);
    const plan = planInclusionProbabilities({ frame, budget: 25, floor: 0.05, priority: () => 1 });
    expect(plan.expectedSize).toBeCloseTo(25, 10);
    for (const p of plan.probabilities.values()) expect(p).toBeCloseTo(0.25, 12);
  });

  it('keeps probabilities proportional to priority where nothing is clipped', () => {
    const frame = ['a', 'b', 'c', 'd'];
    const priorities = new Map([
      ['a', 1],
      ['b', 2],
      ['c', 3],
      ['d', 4],
    ]);
    const plan = planInclusionProbabilities({
      frame,
      budget: 1,
      floor: 0.01,
      priority: (id) => priorities.get(id) as number,
    });
    const a = plan.probabilities.get('a') as number;
    const d = plan.probabilities.get('d') as number;
    expect(d / a).toBeCloseTo(4, 8);
    expect(plan.expectedSize).toBeCloseTo(1, 10);
  });

  it('never returns a probability above 1, where naive normalisation would', () => {
    const frame = ['hot', 'cold-1', 'cold-2', 'cold-3'];
    const priorities = new Map([
      ['hot', 1000],
      ['cold-1', 1],
      ['cold-2', 1],
      ['cold-3', 1],
    ]);
    const budget = 2;
    const totalPriority = 1003;
    // The one-line version of this function assigns budget * s / sum(s).
    expect((budget * 1000) / totalPriority).toBeGreaterThan(1);

    const plan = planInclusionProbabilities({
      frame,
      budget,
      floor: 0.05,
      priority: (id) => priorities.get(id) as number,
    });
    for (const p of plan.probabilities.values()) expect(p).toBeLessThanOrEqual(1);
    expect(plan.probabilities.get('hot')).toBe(1);
    expect(plan.atCeiling).toBe(1);
    // The surplus is handed back to the other items rather than lost, so the
    // budget is still fully spent.
    expect(plan.expectedSize).toBeCloseTo(2, 9);
  });

  it('holds low-priority items up to the floor and high-priority items down to 1', () => {
    // One item far above everything else, ten in the middle, thirty-nine that
    // the routing has no interest in. The floor is what keeps the last group
    // reachable, and it costs 39 * 0.05 of the budget to do it.
    const frame = frameOf(50);
    const priority = (id: string): number => {
      const i = Number(id.slice(5));
      if (i === 0) return 100;
      if (i <= 10) return 1;
      return 0.00001;
    };
    const plan = planInclusionProbabilities({ frame, budget: 10, floor: 0.05, priority });

    expect(plan.atCeiling).toBe(1);
    expect(plan.atFloor).toBe(39);
    expect(plan.probabilities.get('item-0')).toBe(1);
    expect(plan.probabilities.get('item-49')).toBeCloseTo(0.05, 12);
    expect(plan.probabilities.get('item-5') as number).toBeCloseTo((10 - 1 - 39 * 0.05) / 10, 8);
    for (const p of plan.probabilities.values()) expect(p).toBeGreaterThanOrEqual(0.05 - 1e-12);
    expect(plan.expectedSize).toBeCloseTo(10, 9);
  });

  it('hits the budget exactly across a range of shapes', () => {
    for (const exponent of [0, 1, 2, 4]) {
      for (const budget of [5, 40, 120, 199]) {
        const frame = frameOf(200);
        const plan = planInclusionProbabilities({
          frame,
          budget,
          floor: 0.01,
          priority: (id) => Math.pow(Number(id.slice(5)) + 1, exponent),
        });
        expect(plan.expectedSize).toBeCloseTo(budget, 6);
        for (const p of plan.probabilities.values()) {
          expect(p).toBeGreaterThanOrEqual(0.01 - 1e-12);
          expect(p).toBeLessThanOrEqual(1);
        }
      }
    }
  });

  it('handles a budget equal to the frame size by selecting everything', () => {
    const frame = frameOf(12);
    const plan = planInclusionProbabilities({
      frame,
      budget: 12,
      floor: 0.5,
      priority: (id) => Number(id.slice(5)) + 1,
    });
    for (const p of plan.probabilities.values()) expect(p).toBeCloseTo(1, 9);
  });

  it('refuses an empty frame', () => {
    expect(() =>
      planInclusionProbabilities({ frame: [], budget: 1, floor: 0.1, priority: () => 1 }),
    ).toThrow(/empty frame/i);
  });

  it('refuses a non-positive or non-finite budget', () => {
    const frame = frameOf(10);
    for (const budget of [0, -3, Number.NaN, Number.POSITIVE_INFINITY]) {
      const call = () => planInclusionProbabilities({ frame, budget, floor: 0.1, priority: () => 1 });
      expect(call).toThrow(LabelBudgetError);
      try {
        call();
      } catch (error) {
        expect((error as LabelBudgetError).code).toBe('INVALID_BUDGET');
      }
    }
  });

  it('refuses a floor of zero and explains why positivity matters', () => {
    const frame = frameOf(10);
    try {
      planInclusionProbabilities({ frame, budget: 4, floor: 0, priority: () => 1 });
      throw new Error('expected a refusal');
    } catch (error) {
      expect(error).toBeInstanceOf(LabelBudgetError);
      expect((error as LabelBudgetError).code).toBe('INVALID_FLOOR');
      expect((error as LabelBudgetError).message).toMatch(/no chance of selection/);
    }
  });

  it('refuses a floor above 1', () => {
    const frame = frameOf(10);
    expect(() =>
      planInclusionProbabilities({ frame, budget: 4, floor: 1.5, priority: () => 1 }),
    ).toThrow(/at most 1/);
  });

  it('refuses a budget larger than the frame', () => {
    const frame = frameOf(10);
    try {
      planInclusionProbabilities({ frame, budget: 11, floor: 0.1, priority: () => 1 });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('BUDGET_EXCEEDS_FRAME');
    }
  });

  it('refuses when the floor alone costs more than the budget', () => {
    const frame = frameOf(100);
    try {
      planInclusionProbabilities({ frame, budget: 5, floor: 0.2, priority: () => 1 });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('FLOOR_EXCEEDS_BUDGET');
      expect((error as LabelBudgetError).message).toMatch(/Positivity is not free/);
    }
  });

  it('refuses a budget the design cannot reach because of zero priorities', () => {
    const frame = frameOf(100);
    // Ten items can reach 1, the other ninety are pinned at the floor of 0.02,
    // so the largest expected batch is 10 + 1.8 = 11.8.
    try {
      planInclusionProbabilities({
        frame,
        budget: 20,
        floor: 0.02,
        priority: (id) => (Number(id.slice(5)) < 10 ? 1 : 0),
      });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('BUDGET_UNREACHABLE');
      expect((error as LabelBudgetError).message).toMatch(/priority zero/);
    }
  });

  it('refuses negative and non-finite priorities', () => {
    const frame = frameOf(5);
    for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
      try {
        planInclusionProbabilities({
          frame,
          budget: 2,
          floor: 0.1,
          priority: (id) => (id === 'item-3' ? bad : 1),
        });
        throw new Error('expected a refusal');
      } catch (error) {
        expect((error as LabelBudgetError).code).toBe('INVALID_PRIORITY');
        expect((error as LabelBudgetError).message).toMatch(/item-3/);
      }
    }
  });

  it('refuses a frame that lists an item twice', () => {
    try {
      planInclusionProbabilities({
        frame: ['a', 'b', 'a'],
        budget: 1,
        floor: 0.1,
        priority: () => 1,
      });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('DUPLICATE_FRAME_ITEM');
    }
  });

  it('refuses priorities too small to scale without overflowing', () => {
    try {
      planInclusionProbabilities({
        frame: ['a', 'b'],
        budget: 1,
        floor: 0.1,
        priority: (id) => (id === 'a' ? 1 : Number.MIN_VALUE),
      });
      throw new Error('expected a refusal');
    } catch (error) {
      expect((error as LabelBudgetError).code).toBe('PRIORITY_UNDERFLOW');
    }
  });

  it('treats all-zero priorities as a uniform design when the budget allows it', () => {
    const frame = frameOf(20);
    const plan = planInclusionProbabilities({ frame, budget: 4, floor: 0.2, priority: () => 0 });
    for (const p of plan.probabilities.values()) expect(p).toBeCloseTo(0.2, 12);
  });
});

describe('the seeded generator', () => {
  it('produces the same stream for the same seed', () => {
    const a = makeRng(12345);
    const b = makeRng(12345);
    for (let i = 0; i < 50; i += 1) expect(a()).toBe(b());
  });

  it('produces different streams for different seeds', () => {
    const a = makeRng(1);
    const b = makeRng(2);
    let differences = 0;
    for (let i = 0; i < 50; i += 1) if (a() !== b()) differences += 1;
    expect(differences).toBeGreaterThan(45);
  });

  it('stays inside the unit interval', () => {
    const rng = makeRng(99);
    for (let i = 0; i < 10_000; i += 1) {
      const u = rng();
      expect(u).toBeGreaterThanOrEqual(0);
      expect(u).toBeLessThan(1);
    }
  });

  it('gives each round an independent seed', () => {
    const seeds = new Set<number>();
    for (let round = 0; round < 100; round += 1) seeds.add(deriveSeed(7, round));
    expect(seeds.size).toBe(100);
  });
});

describe('drawPoissonSample', () => {
  it('always takes items recorded at probability 1', () => {
    const probabilities = new Map([
      ['a', 1],
      ['b', 1],
      ['c', 0.5],
    ]);
    const selected = drawPoissonSample(probabilities, makeRng(3));
    expect(selected).toContain('a');
    expect(selected).toContain('b');
  });

  it('never takes items recorded at probability 0', () => {
    const probabilities = new Map([
      ['a', 0],
      ['b', 0.9],
    ]);
    for (let seed = 0; seed < 200; seed += 1) {
      expect(drawPoissonSample(probabilities, makeRng(seed))).not.toContain('a');
    }
  });

  it('draws a batch whose average size matches the budget', () => {
    const frame = frameOf(300);
    const plan = planInclusionProbabilities({
      frame,
      budget: 60,
      floor: 0.02,
      priority: (id) => Number(id.slice(5)) + 1,
    });
    let total = 0;
    const replications = 400;
    for (let seed = 0; seed < replications; seed += 1) {
      total += drawPoissonSample(plan.probabilities, makeRng(deriveSeed(11, seed))).length;
    }
    expect(total / replications).toBeCloseTo(60, 0);
  });
});
