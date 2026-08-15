import { makeRng } from '../src/index.js';

export interface SyntheticPool {
  readonly ids: string[];
  /** Model confidence. Rises linearly across the pool, so item-0 is the hardest. */
  readonly confidence: Map<string, number>;
  /** 1 when the annotator agreed with the model. Drawn once, then fixed. */
  readonly truth: Map<string, number>;
  readonly trueMean: number;
}

/**
 * A pool where the model is unsure about the early items and confident about
 * the late ones, and agreement tracks confidence. This is the shape that makes
 * uncertainty routing worth doing and makes the naive estimate wrong.
 */
export function syntheticPool(n: number, seed: number, lo = 0.15, hi = 0.95): SyntheticPool {
  const rng = makeRng(seed);
  const ids: string[] = [];
  const confidence = new Map<string, number>();
  const truth = new Map<string, number>();
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    const id = `item-${i}`;
    const c = lo + ((hi - lo) * i) / (n - 1);
    const y = rng() < c ? 1 : 0;
    ids.push(id);
    confidence.set(id, c);
    truth.set(id, y);
    sum += y;
  }
  return { ids, confidence, truth, trueMean: sum / n };
}

/** The split conformal threshold an implementation that ignores the design produces. */
export function naiveConformalThreshold(scores: readonly number[], alpha: number): number {
  const sorted = [...scores].sort((a, b) => a - b);
  const k = Math.min(sorted.length, Math.ceil((sorted.length + 1) * (1 - alpha)));
  return sorted[k - 1] as number;
}

export function mean(values: readonly number[]): number {
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

export function variance(values: readonly number[]): number {
  const m = mean(values);
  let total = 0;
  for (const v of values) total += (v - m) * (v - m);
  return total / (values.length - 1);
}
