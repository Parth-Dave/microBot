// Public entry point for microbot.
export * from './pack.js';
export * from './graph.js';
export { JsMicroKernel } from './js-kernel.js';
export { MicroBot, compileWasm, composeChips, loadMicroBotAsync } from './runtime.js';
export { createAgent, mulberry32, softmaxSample } from './agent.js';
export { loadMicroBotBundle, clearMicroBotCache, supportsWasmSimd } from './loader.js';
export { aggregateMetrics, createRunLogger, listRuns, readRun, readControl, writeControl, waitWhilePaused } from './telemetry.js';
export {
  buildTrainableState,
  materializeSpec,
  trainES,
  trainPersonality,
  alignWithHumanData,
} from './train-es.js';
export {
  createDiffState,
  forwardDiff,
  backwardDiff,
  evaluateDataset,
  trainBC,
} from './train-bc.js';
export { trainRL, trainLeague, trainPPO } from './train-rl.js';
export { createWorkerPool, parallelMap } from './parallel.js';
export { importFloatModel } from './importer.js';
export {
  DEFAULT_TRAIT_SPACE,
  defineTraitSpace,
  embedText,
  textToFilmInit,
  textToDials,
  textToRewardWeights,
  scoreMetrics,
  createBotFromText,
} from './text-align.js';
export { createPerceptionGate, createFeatureSchema } from './perception.js';
export { defineStateSchema, quantI8, readPath } from './schema.js';
export { checkRotationSensitivity, checkDatasetBalance, checkScenarioAssertions } from './checks.js';
export { createModelPort, createScriptLayer, MODEL_ROLES } from './model-port.js';
export { createPipelineAgent } from './pipeline.js';
export { createFastPredictor } from './fast-predictor.js';
export { scoreGoals, selectFeatures, recommendArchitectures, autoTrain } from './auto.js';
export {
  normalizeMetricStats,
  promptToStyleVector,
  projectStyleToFilm,
  applyStyleVector,
  trainStyleTranslator,
  evaluateZeroShotStyle,
} from './style-space.js';
