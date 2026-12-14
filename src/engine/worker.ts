import { env } from '@huggingface/transformers';
import { canonicalizeState, validateQuestions } from './calibration.ts';
import { compactJsonState } from './json-compactor.ts';
import {
  type BackendInitConfig,
  type DecisionBackend,
  detectBestDevice,
} from './backends/base.ts';
import { NativeCrossBackend } from './backends/native-cross.ts';
import { NliEncoderBackend } from './backends/nli-encoder.ts';
import { SlmLogitsBackend } from './backends/slm-logits.ts';
import { resolveModelProfile } from './profiles.ts';
import type {
  CustomModelConfig,
  DecideOptions,
  DecideResponse,
  DecisionState,
  DevicePreference,
  EngineInfo,
  LoadProgressEvent,
  ModelProfileId,
  QuestionMap,
} from './types.ts';

export type WorkerRequest =
  | {
      id: number;
      type: 'init';
      payload: {
        profile?: ModelProfileId;
        customModel?: CustomModelConfig;
        device?: DevicePreference;
        maxStateCacheEntries?: number;
        warmup?: boolean;
      };
    }
  | {
      id: number;
      type: 'decide';
      payload: {
        state: DecisionState;
        questions: QuestionMap;
        options?: DecideOptions;
      };
    }
  | { id: number; type: 'clearCache' }
  | { id: number; type: 'dispose' };

export type WorkerMessage =
  | { id: number; type: 'progress'; payload: LoadProgressEvent }
  | { id: number; type: 'result'; payload: unknown }
  | { id: number; type: 'error'; error: string };

let backend: DecisionBackend | null = null;
let activeDefaultCalibrate = true;
let queue: Promise<void> = Promise.resolve();

function post(msg: WorkerMessage): void {
  self.postMessage(msg);
}

function enqueue(task: () => Promise<void>): void {
  queue = queue.then(task, task);
}

async function handleInit(
  id: number,
  payload: Extract<WorkerRequest, { type: 'init' }>['payload'],
): Promise<EngineInfo> {
  if (backend) {
    await backend.dispose();
    backend = null;
  }

  const loadStart = performance.now();
  const profile = resolveModelProfile(payload.profile, payload.customModel);
  const device = await detectBestDevice(payload.device ?? 'auto');
  const dtype = device === 'webgpu' ? profile.webgpuDtype : profile.wasmDtype;

  // Route local custom models (e.g. /models/blink-v1) vs remote Hugging Face models
  if (profile.localModelPath) {
    env.localModelPath = profile.localModelPath;
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    // Avoid stale Cache-API copies when updating local /models/*.onnx files (localhost loads in ~2s)
    env.useBrowserCache = false;
  } else {
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
    env.useBrowserCache = true;
  }

  // Prefer discrete / high-performance GPU adapter when WebGPU is active
  if (device === 'webgpu') {
    const onnxEnv = env.backends?.onnx as
      | { webgpu?: { powerPreference?: string } }
      | undefined;
    if (onnxEnv?.webgpu) {
      onnxEnv.webgpu.powerPreference = 'high-performance';
    }
  }

  const onProgress = (event: LoadProgressEvent) => {
    post({ id, type: 'progress', payload: event });
  };

  onProgress({
    status: 'info',
    message: `Initializing ${profile.modelId} on ${device.toUpperCase()} (${dtype})...`,
  });

  const instance: DecisionBackend =
    profile.backend === 'slm-logits'
      ? new SlmLogitsBackend()
      : profile.backend === 'native-cross'
        ? new NativeCrossBackend()
        : new NliEncoderBackend();

  const initConfig: BackendInitConfig = {
    profile,
    device,
    dtype,
    maxStateCacheEntries: payload.maxStateCacheEntries ?? 4,
    onProgress,
  };

  const info = await instance.init(initConfig);
  const loadMs = Number((performance.now() - loadStart).toFixed(1));

  let warmupMs = 0;
  if (payload.warmup !== false) {
    onProgress({
      status: 'warmup',
      message: 'Precompiling shaders and warming up the pipeline...',
    });
    warmupMs = Number((await instance.warmup()).toFixed(1));
  }

  backend = instance;
  activeDefaultCalibrate = profile.defaultCalibrate ?? true;
  onProgress({
    status: 'ready',
    message: `Ready (${device.toUpperCase()}, load ${loadMs} ms, warmup ${warmupMs} ms)`,
  });

  return {
    modelId: info.modelId,
    backend: info.backend,
    device: info.device,
    dtype: info.dtype,
    loadMs,
    warmupMs,
  };
}

async function handleDecide(
  payload: Extract<WorkerRequest, { type: 'decide' }>['payload'],
): Promise<DecideResponse<QuestionMap>> {
  if (!backend) {
    throw new Error('Decision engine is not initialized.');
  }
  validateQuestions(payload.questions);
  const canonical = payload.options?.compactJson
    ? compactJsonState(payload.state)
    : canonicalizeState(payload.state);
  const resolvedOptions = {
    calibrate: payload.options?.calibrate ?? activeDefaultCalibrate,
    temperature: payload.options?.temperature,
    priorAlpha: payload.options?.priorAlpha ?? 0.5,
    permutationDebias: payload.options?.permutationDebias ?? false,
    selectiveDebias: payload.options?.selectiveDebias ?? false,
    selectiveDebiasEntropyThreshold: payload.options?.selectiveDebiasEntropyThreshold,
    maxContextTokens: payload.options?.maxContextTokens,
    bypassStateCache: payload.options?.bypassStateCache ?? false,
  };

  const res = await backend.decide(canonical, payload.questions, resolvedOptions);
  return {
    answers: res.answers as DecideResponse<QuestionMap>['answers'],
    metrics: res.metrics,
  };
}

self.addEventListener('message', (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  enqueue(async () => {
    try {
      if (req.type === 'init') {
        const info = await handleInit(req.id, req.payload);
        post({ id: req.id, type: 'result', payload: info });
      } else if (req.type === 'decide') {
        const result = await handleDecide(req.payload);
        post({ id: req.id, type: 'result', payload: result });
      } else if (req.type === 'clearCache') {
        backend?.clearCache();
        post({ id: req.id, type: 'result', payload: true });
      } else if (req.type === 'dispose') {
        if (backend) {
          await backend.dispose();
          backend = null;
        }
        post({ id: req.id, type: 'result', payload: true });
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      post({ id: req.id, type: 'error', error: message });
    }
  });
});
