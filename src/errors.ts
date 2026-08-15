/**
 * Every refusal in this library carries a machine-readable code alongside the
 * sentence-level explanation. The codes exist because the interesting failures
 * here are statistical rather than syntactic: a caller who catches
 * NO_POSITIVITY needs to react differently (draw another round) than a caller
 * who catches UNLABELED_SELECTION (finish labeling), and matching on message
 * text to tell those apart is exactly the kind of guessing this library exists
 * to prevent.
 */
export type LabelBudgetErrorCode =
  | 'EMPTY_POOL'
  | 'DUPLICATE_POOL_ITEM'
  | 'INVALID_POOL_ITEM'
  | 'INVALID_SEED'
  | 'EMPTY_FRAME'
  | 'DUPLICATE_FRAME_ITEM'
  | 'INVALID_BUDGET'
  | 'INVALID_FLOOR'
  | 'BUDGET_EXCEEDS_FRAME'
  | 'FLOOR_EXCEEDS_BUDGET'
  | 'BUDGET_UNREACHABLE'
  | 'INVALID_PRIORITY'
  | 'PRIORITY_UNDERFLOW'
  | 'SOLVER_FAILED'
  | 'ITEM_NOT_IN_POOL'
  | 'ITEM_NOT_IN_FRAME'
  | 'ITEM_NOT_SELECTED'
  | 'DUPLICATE_SELECTION'
  | 'INVALID_COUNT'
  | 'INVALID_LABEL'
  | 'LABEL_CONFLICT'
  | 'NO_ROUNDS'
  | 'INVALID_ROUND_INDEX'
  | 'UNLABELED_SELECTION'
  | 'NO_POSITIVITY'
  | 'INVALID_PROBABILITY'
  | 'MISSING_PROBABILITY'
  | 'EMPTY_DOMAIN'
  | 'INVALID_VALUE'
  | 'ZERO_DENOMINATOR'
  | 'INVALID_ALPHA'
  | 'LEVEL_UNATTAINABLE'
  | 'INVALID_SCORE'
  | 'EMPTY_CALIBRATION'
  | 'LEDGER_CORRUPT';

export class LabelBudgetError extends Error {
  readonly code: LabelBudgetErrorCode;

  constructor(code: LabelBudgetErrorCode, message: string) {
    super(message);
    this.name = 'LabelBudgetError';
    this.code = code;
  }
}

/** Formats a number for an error message without exponent noise on ordinary values. */
export function fmt(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  if (Number.isInteger(value)) return String(value);
  return value.toPrecision(6).replace(/0+$/, '').replace(/\.$/, '');
}
