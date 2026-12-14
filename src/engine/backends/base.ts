import type {
  BackendKind,
  DecideMetrics,
  LoadProgressEvent,
  ModelDtype,
  ModelProfile,
  QuestionMap,
  ResolvedDevice,
} from '../types.ts';

export interface BackendInitConfig {
  readonly profile: ModelProfile;
  readonly device: ResolvedDevice;
  readonly dtype: ModelDtype;
  readonly maxStateCacheEntries: number;
  readonly onProgress?: (event: LoadProgressEvent) => void;
}

export interface BackendInitResult {
  readonly modelId: string;
  readonly backend: BackendKind;
  readonly device: ResolvedDevice;
  readonly dtype: ModelDtype;
}

export interface BackendDecisionResult {
  readonly answers: Record<string, unknown>;
  readonly metrics: DecideMetrics;
}

export interface ResolvedDecideOptions {
  readonly calibrate: boolean;
  /** Explicit per-call override; when undefined, backend uses `profile.defaultTemperatures?.[kind] ?? profile.defaultTemperature` */
  readonly temperature?: number;
  readonly priorAlpha: number;
  readonly permutationDebias: boolean;
  readonly selectiveDebias?: boolean;
  readonly selectiveDebiasEntropyThreshold?: number;
  readonly maxContextTokens?: number;
  readonly bypassStateCache: boolean;
}

export interface DecisionBackend {
  readonly kind: BackendKind;
  init(config: BackendInitConfig): Promise<BackendInitResult>;
  warmup(): Promise<number>;
  decide(
    canonicalState: string,
    questions: QuestionMap,
    options: ResolvedDecideOptions,
  ): Promise<BackendDecisionResult>;
  clearCache(): void;
  dispose(): Promise<void>;
}

/**
 * Resolves the best available runtime device (`webgpu` with graceful fallback to `wasm`).
 */
export async function detectBestDevice(
  preference: 'auto' | 'webgpu' | 'wasm' = 'auto',
): Promise<ResolvedDevice> {
  if (preference === 'wasm') return 'wasm';

  const hasNavigatorGpu =
    typeof navigator !== 'undefined' &&
    'gpu' in navigator &&
    navigator.gpu !== undefined;

  if (hasNavigatorGpu) {
    try {
      const adapter = await (
        navigator as Navigator & { gpu: { requestAdapter(): Promise<unknown> } }
      ).gpu.requestAdapter();
      if (adapter) {
        return 'webgpu';
      }
    } catch {
      // Fall back to WASM when WebGPU adapter negotiation fails
    }
  }

  if (preference === 'webgpu') {
    // Allow explicit override in environments where WebGPU is provided natively (e.g. Node/Deno v4)
    if (typeof navigator === 'undefined') {
      return 'webgpu';
    }
    throw new Error(
      'WebGPU was explicitly requested, but this browser has no WebGPU adapter available.',
    );
  }

  return 'wasm';
}
