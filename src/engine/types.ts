export type DecisionState = string | Record<string, unknown> | readonly unknown[];

export interface NoulCriteria {
  readonly true?: string;
  readonly false?: string;
}

export interface NoulQuestion {
  readonly type: 'noul';
  readonly instructions: string;
  /** Optional explicit True/False criteria definitions matching TypeSafe System One */
  readonly criteria?: NoulCriteria;
}

export interface ChoiceQuestion<
  TCriteria extends Readonly<Record<string, string>> = Readonly<Record<string, string>>,
> {
  readonly type: 'choice';
  readonly instructions: string;
  readonly criteria: TCriteria;
}

export interface ScoreQuestion<
  TCriteria extends readonly string[] = readonly string[],
> {
  readonly type: 'score';
  readonly instructions: string;
  readonly criteria: TCriteria;
}

export type QuestionSpec = NoulQuestion | ChoiceQuestion | ScoreQuestion;
export type QuestionMap = Readonly<Record<string, QuestionSpec>>;

export interface NoulAnswer {
  readonly type: 'noul';
  /** Calibrated probability (0..1) matching TypeSafe Jev's `noul` field */
  readonly noul: number;
  /** Alias for `noul` */
  readonly probability: number;
  /** Uncalibrated raw probability before prior debiasing */
  readonly rawProbability: number;
}

export interface ChoiceAnswer<TChoice extends string = string> {
  readonly type: 'choice';
  readonly choice: TChoice;
  readonly probabilities: Record<TChoice, number>;
  readonly rawProbabilities: Record<TChoice, number>;
  /** Normalized entropy-based confidence in [0, 1] */
  readonly confidence: number;
}

export interface ScoreAnswer<TLegend extends string = string> {
  readonly type: 'score';
  /** Probability-weighted continuous score normalized to [0, 1] */
  readonly score: number;
  /** Index of the highest-probability rubric level */
  readonly levelIndex: number;
  /** Rubric description for `levelIndex` */
  readonly legend: TLegend;
  readonly probabilities: readonly number[];
  readonly rawProbabilities: readonly number[];
  /** Normalized entropy-based confidence in [0, 1] */
  readonly confidence: number;
}

export type AnswerFor<Q extends QuestionSpec> =
  Q extends NoulQuestion
    ? NoulAnswer
    : Q extends ChoiceQuestion<infer TCriteria>
      ? ChoiceAnswer<Extract<keyof TCriteria, string>>
      : Q extends ScoreQuestion<infer TCriteria>
        ? ScoreAnswer<TCriteria[number]>
        : never;

export type DecideAnswers<TQuestions extends QuestionMap> = {
  readonly [K in keyof TQuestions]: AnswerFor<TQuestions[K]>;
};

export type BackendKind = 'slm-logits' | 'nli-encoder' | 'native-cross';
export type DevicePreference = 'auto' | 'webgpu' | 'wasm';
export type ResolvedDevice = 'webgpu' | 'wasm';

export type ModelProfileId =
  | 'blink-v6-core'
  | 'blink-v6-nano'
  | 'blink-native-v2'
  | 'blink-native-10mb'
  | 'blink-v5'
  | 'blink-v4'
  | 'blink-v3'
  | 'blink-v2-pro'
  | 'blink-v2-nano'
  | 'blink-v1'
  | 'slm-balanced'
  | 'slm-qwen3'
  | 'slm-turbo'
  | 'slm-smart'
  | 'nli-fast'
  | 'nli-multi';

export type ModelDtype = 'fp32' | 'fp16' | 'q8' | 'int8' | 'uint8' | 'q4' | 'bnb4' | 'q4f16';

export interface ModelProfile {
  readonly id: ModelProfileId;
  readonly label: string;
  readonly description: string;
  readonly modelId: string;
  readonly backend: BackendKind;
  readonly webgpuDtype: ModelDtype;
  readonly wasmDtype: ModelDtype;
  readonly approxSizeMb: number;
  readonly languages: string;
  readonly defaultTemperature: number;
  /** Optional per-primitive frozen temperatures (`noul`, `choice`, `score`); falls back to `defaultTemperature` */
  readonly defaultTemperatures?: Readonly<Partial<Record<'noul' | 'choice' | 'score', number>>>;
  /** Optional local URL prefix (e.g. '/models/') to serve custom fine-tuned weights offline */
  readonly localModelPath?: string;
  /** Whether contextual prior debiasing should default to on (false for natively calibrated models) */
  readonly defaultCalibrate?: boolean;
  /** Maximum supported context length in tokens (e.g. 4096 or 8192 for v6 RoPE 8k models) */
  readonly maxContextTokens?: number;
}

export interface CustomModelConfig {
  readonly modelId: string;
  readonly backend: BackendKind;
  readonly webgpuDtype?: ModelDtype;
  readonly wasmDtype?: ModelDtype;
  readonly defaultTemperature?: number;
  readonly defaultTemperatures?: Readonly<Partial<Record<'noul' | 'choice' | 'score', number>>>;
}

export interface LoadProgressEvent {
  readonly status: 'initiate' | 'download' | 'progress' | 'done' | 'ready' | 'warmup' | 'info';
  readonly file?: string;
  readonly progress?: number;
  readonly loaded?: number;
  readonly total?: number;
  readonly message?: string;
}

export interface EngineInitOptions {
  readonly profile?: ModelProfileId;
  readonly customModel?: CustomModelConfig;
  readonly device?: DevicePreference;
  /** Run inference inside a dedicated Web Worker (default: true in browser) */
  readonly useWorker?: boolean;
  /** Maximum cached state KV-Cache entries in GPU VRAM (default: 4) */
  readonly maxStateCacheEntries?: number;
  /** Run a warmup pass on init to precompile WebGPU shaders (default: true) */
  readonly warmup?: boolean;
  readonly onProgress?: (event: LoadProgressEvent) => void;
}

export interface DecideOptions {
  /** Apply contextual prior debiasing + temperature scaling (default: true) */
  readonly calibrate?: boolean;
  /** Override softmax temperature (> 0) */
  readonly temperature?: number;
  /** Strength of prior logit subtraction in [0, 1] (default: 0.85) */
  readonly priorAlpha?: number;
  /** For SLM `choice`, evaluate forward + reversed option order to remove position bias */
  readonly permutationDebias?: boolean;
  /**
   * Lightweight high-entropy selective debiasing (0 extra weight bytes):
   * only triggers a second KV-cached pass when normalized entropy exceeds `selectiveDebiasEntropyThreshold`
   * (reversed option order for `choice`; swapped True/False complement for `noul` with explicit criteria).
   */
  readonly selectiveDebias?: boolean;
  /** Normalized entropy threshold in [0, 1] for `selectiveDebias` (default: 0.72) */
  readonly selectiveDebiasEntropyThreshold?: number;
  /** Structurally compact JSON states to fit long 8k-token payloads without mid-object truncation */
  readonly compactJson?: boolean;
  /** Maximum context tokens for state + question (defaults to model's max_position_embeddings, up to 8192) */
  readonly maxContextTokens?: number;
  /** Force recomputing state prefill even if state is in LRU KV-cache */
  readonly bypassStateCache?: boolean;
}

export interface DecideRequest<TQuestions extends QuestionMap> {
  readonly state: DecisionState;
  readonly questions: TQuestions;
  readonly options?: DecideOptions;
}

export interface DecideMetrics {
  readonly modelId: string;
  readonly backend: BackendKind;
  readonly device: ResolvedDevice;
  readonly prefillMs: number;
  readonly questionsMs: number;
  readonly totalMs: number;
  readonly stateCacheHit: boolean;
  readonly stateTokens: number;
  readonly questionCount: number;
  readonly perQuestionMs: Readonly<Record<string, number>>;
  readonly calibrated: boolean;
}

export interface DecideResponse<TQuestions extends QuestionMap> {
  readonly answers: DecideAnswers<TQuestions>;
  readonly metrics: DecideMetrics;
}

export interface EngineInfo {
  readonly modelId: string;
  readonly backend: BackendKind;
  readonly device: ResolvedDevice;
  readonly dtype: ModelDtype;
  readonly loadMs: number;
  readonly warmupMs: number;
}

export interface DecisionEngine {
  readonly info: EngineInfo;
  decide<const TQuestions extends QuestionMap>(
    request: DecideRequest<TQuestions>,
  ): Promise<DecideResponse<TQuestions>>;
  clearCache(): Promise<void>;
  dispose(): Promise<void>;
}
