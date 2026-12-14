export { createDecisionEngine } from './client.ts';
export {
  applyPriorDebiasing,
  canonicalizeState,
  computeConfidence,
  computeOrdinalScore,
  fastHash,
  logSumExp,
  softmax,
  validateQuestions,
} from './calibration.ts';
export { compactJsonState, type JsonCompactorOptions } from './json-compactor.ts';
export { DEFAULT_PROFILE_ID, MODEL_PROFILES, resolveModelProfile } from './profiles.ts';
export { detectBestDevice, type DecisionBackend } from './backends/base.ts';
export { disposeTensors, LruKvCache } from './backends/kv-cache.ts';
export type {
  AnswerFor,
  BackendKind,
  ChoiceAnswer,
  ChoiceQuestion,
  CustomModelConfig,
  DecideAnswers,
  DecideMetrics,
  DecideOptions,
  DecideRequest,
  DecideResponse,
  DecisionEngine,
  DecisionState,
  DevicePreference,
  EngineInfo,
  EngineInitOptions,
  LoadProgressEvent,
  ModelDtype,
  ModelProfile,
  ModelProfileId,
  NoulAnswer,
  NoulCriteria,
  NoulQuestion,
  QuestionMap,
  QuestionSpec,
  ResolvedDevice,
  ScoreAnswer,
  ScoreQuestion,
} from './types.ts';
