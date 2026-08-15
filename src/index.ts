export { LabelBudgetError, type LabelBudgetErrorCode } from './errors.js';

export {
  planInclusionProbabilities,
  drawPoissonSample,
  makeRng,
  deriveSeed,
  type ItemId,
  type InclusionPlan,
  type InclusionPlanOptions,
} from './design.js';

export {
  LabelCampaign,
  type CampaignOptions,
  type DrawRoundOptions,
  type ExternalRoundOptions,
  type LedgerJSON,
  type LedgerRoundJSON,
  type RoundDesign,
  type RoundRecord,
  type TopKOptions,
} from './campaign.js';

export {
  estimatePoolMean,
  estimatePoolTotal,
  estimateRatio,
  unweightedLabeledMean,
  resolveCut,
  type CutPoint,
  type DomainFn,
  type EstimateOptions,
  type LabeledSetSummary,
  type PoolEstimate,
  type RatioEstimate,
  type RatioOptions,
  type ValueFn,
} from './estimate.js';

export {
  calibrateThreshold,
  weightedQuantile,
  type ScoreFn,
  type ThresholdOptions,
  type ThresholdResult,
  type WeightedPoint,
} from './conformal.js';
