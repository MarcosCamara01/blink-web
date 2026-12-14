import { canonicalizeState, validateQuestions } from './calibration.ts';
import { compactJsonState } from './json-compactor.ts';
import {
  type BackendInitConfig,
  type DecisionBackend,
  detectBestDevice,
} from './backends/base.ts';
import { resolveModelProfile } from './profiles.ts';
import type {
  DecideRequest,
  DecideResponse,
  DecisionEngine,
  EngineInfo,
  EngineInitOptions,
  LoadProgressEvent,
  QuestionMap,
} from './types.ts';
import type { WorkerMessage, WorkerRequest } from './worker.ts';

type WorkerRequestWithoutId = WorkerRequest extends infer U
  ? U extends WorkerRequest
    ? Omit<U, 'id'>
    : never
  : never;

interface PendingRpc {
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
  onProgress?: (event: LoadProgressEvent) => void;
}

class WorkerDecisionEngine implements DecisionEngine {
  readonly info: EngineInfo;
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingRpc>();
  private disposed = false;

  private constructor(worker: Worker, info: EngineInfo) {
    this.worker = worker;
    this.info = info;
  }

  static async create(options: EngineInitOptions): Promise<WorkerDecisionEngine> {
    const worker = new Worker(new URL('./worker.ts', import.meta.url), {
      type: 'module',
    });

    const instance = new WorkerDecisionEngine(worker, {
      modelId: '',
      backend: 'slm-logits',
      device: 'wasm',
      dtype: 'q4',
      loadMs: 0,
      warmupMs: 0,
    });

    worker.addEventListener('message', (event: MessageEvent<WorkerMessage>) => {
      const msg = event.data;
      const entry = instance.pending.get(msg.id);
      if (!entry) return;

      if (msg.type === 'progress') {
        entry.onProgress?.(msg.payload);
      } else if (msg.type === 'result') {
        instance.pending.delete(msg.id);
        entry.resolve(msg.payload);
      } else if (msg.type === 'error') {
        instance.pending.delete(msg.id);
        entry.reject(new Error(msg.error));
      }
    });

    worker.addEventListener('error', (err) => {
      const error = new Error(err.message || 'Inference Web Worker crashed');
      for (const entry of instance.pending.values()) {
        entry.reject(error);
      }
      instance.pending.clear();
    });

    try {
      const info = (await instance.call(
        {
          type: 'init',
          payload: {
            profile: options.profile,
            customModel: options.customModel,
            device: options.device,
            maxStateCacheEntries: options.maxStateCacheEntries,
            warmup: options.warmup,
          },
        },
        options.onProgress,
      )) as EngineInfo;

      (instance as { info: EngineInfo }).info = info;
      return instance;
    } catch (err) {
      worker.terminate();
      throw err;
    }
  }

  private call(
    req: WorkerRequestWithoutId,
    onProgress?: (event: LoadProgressEvent) => void,
  ): Promise<unknown> {
    if (this.disposed) {
      return Promise.reject(new Error('DecisionEngine has been disposed.'));
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.worker.postMessage({ ...req, id });
    });
  }

  async decide<const TQuestions extends QuestionMap>(
    request: DecideRequest<TQuestions>,
  ): Promise<DecideResponse<TQuestions>> {
    validateQuestions(request.questions);
    const result = await this.call({
      type: 'decide',
      payload: {
        state: request.state,
        questions: request.questions,
        options: request.options,
      },
    });
    return result as DecideResponse<TQuestions>;
  }

  async clearCache(): Promise<void> {
    await this.call({ type: 'clearCache' });
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    try {
      await this.call({ type: 'dispose' });
    } finally {
      this.disposed = true;
      this.worker.terminate();
      this.pending.clear();
    }
  }
}

class DirectDecisionEngine implements DecisionEngine {
  readonly info: EngineInfo;
  private backend: DecisionBackend;
  private readonly defaultCalibrate: boolean;
  private disposed = false;

  constructor(
    backend: DecisionBackend,
    info: EngineInfo,
    defaultCalibrate = true,
  ) {
    this.backend = backend;
    this.info = info;
    this.defaultCalibrate = defaultCalibrate;
  }

  static async create(
    options: EngineInitOptions,
    injectedBackend?: DecisionBackend,
  ): Promise<DirectDecisionEngine> {
    const loadStart = performance.now();
    const profile = resolveModelProfile(options.profile, options.customModel);
    const device = await detectBestDevice(options.device ?? 'auto');
    const dtype = device === 'webgpu' ? profile.webgpuDtype : profile.wasmDtype;

    if (!injectedBackend) {
      const { env } = await import('@huggingface/transformers');
      if (profile.localModelPath) {
        env.localModelPath = profile.localModelPath;
        env.allowLocalModels = true;
        env.allowRemoteModels = false;
        env.useBrowserCache = false;
      } else {
        env.allowLocalModels = false;
        env.allowRemoteModels = true;
        env.useBrowserCache = true;
      }
    }

    let backend: DecisionBackend;
    if (injectedBackend) {
      backend = injectedBackend;
    } else if (profile.backend === 'slm-logits') {
      const { SlmLogitsBackend } = await import('./backends/slm-logits.ts');
      backend = new SlmLogitsBackend();
    } else {
      const { NliEncoderBackend } = await import('./backends/nli-encoder.ts');
      backend = new NliEncoderBackend();
    }

    const initConfig: BackendInitConfig = {
      profile,
      device,
      dtype,
      maxStateCacheEntries: options.maxStateCacheEntries ?? 4,
      onProgress: options.onProgress,
    };

    const res = await backend.init(initConfig);
    const loadMs = Number((performance.now() - loadStart).toFixed(1));

    let warmupMs = 0;
    if (options.warmup !== false) {
      options.onProgress?.({
        status: 'warmup',
        message: 'Precompiling shaders and warming up the pipeline...',
      });
      warmupMs = Number((await backend.warmup()).toFixed(1));
    }

    const info: EngineInfo = {
      modelId: res.modelId,
      backend: res.backend,
      device: res.device,
      dtype: res.dtype,
      loadMs,
      warmupMs,
    };

    options.onProgress?.({
      status: 'ready',
      message: `Ready (${device.toUpperCase()}, load ${loadMs} ms, warmup ${warmupMs} ms)`,
    });

    return new DirectDecisionEngine(
      backend,
      info,
      profile.defaultCalibrate ?? true,
    );
  }

  async decide<const TQuestions extends QuestionMap>(
    request: DecideRequest<TQuestions>,
  ): Promise<DecideResponse<TQuestions>> {
    if (this.disposed) {
      throw new Error('DecisionEngine has been disposed.');
    }
    validateQuestions(request.questions);
    const canonical = request.options?.compactJson
      ? compactJsonState(request.state)
      : canonicalizeState(request.state);
    const resolvedOptions = {
      calibrate: request.options?.calibrate ?? this.defaultCalibrate,
      temperature: request.options?.temperature,
      priorAlpha: request.options?.priorAlpha ?? 0.5,
      permutationDebias: request.options?.permutationDebias ?? false,
      selectiveDebias: request.options?.selectiveDebias ?? false,
      selectiveDebiasEntropyThreshold: request.options?.selectiveDebiasEntropyThreshold,
      maxContextTokens: request.options?.maxContextTokens,
      bypassStateCache: request.options?.bypassStateCache ?? false,
    };
    const res = await this.backend.decide(canonical, request.questions, resolvedOptions);
    return {
      answers: res.answers as DecideResponse<TQuestions>['answers'],
      metrics: res.metrics,
    };
  }

  async clearCache(): Promise<void> {
    this.backend.clearCache();
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    await this.backend.dispose();
  }
}

/**
 * Creates a strictly typed, zero-API System 1 decision engine running locally in the browser.
 */
export async function createDecisionEngine(
  options: EngineInitOptions = {},
  injectedBackend?: DecisionBackend,
): Promise<DecisionEngine> {
  const canUseWorker =
    !injectedBackend &&
    options.useWorker !== false &&
    typeof Worker !== 'undefined' &&
    typeof window !== 'undefined';

  if (canUseWorker) {
    return WorkerDecisionEngine.create(options);
  }
  return DirectDecisionEngine.create(options, injectedBackend);
}
