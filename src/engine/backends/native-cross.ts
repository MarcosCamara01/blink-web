import {
  AutoTokenizer,
  PreTrainedModel,
  Tensor,
} from '@huggingface/transformers';
import {
  applyPriorDebiasing,
  computeConfidence,
  computeOrdinalScore,
  fastHash,
  softmax,
} from '../calibration.ts';
import type {
  ChoiceAnswer,
  ChoiceQuestion,
  DecideMetrics,
  NoulAnswer,
  NoulQuestion,
  QuestionMap,
  ResolvedDevice,
  ScoreAnswer,
  ScoreQuestion,
} from '../types.ts';
import type {
  BackendDecisionResult,
  BackendInitConfig,
  BackendInitResult,
  DecisionBackend,
  ResolvedDecideOptions,
} from './base.ts';
import { LruKvCache } from './kv-cache.ts';

export interface OrtTensorLike {
  dims?: readonly number[];
  data?: ArrayLike<number | bigint>;
  location?: string;
  getData?: () => Promise<ArrayLike<number>>;
  dispose?: () => void;
}

export interface OrtSessionLike {
  inputNames: readonly string[];
  outputNames: readonly string[];
  inputMetadata?: Record<string, { type?: string; shape?: readonly (number | string)[] }>;
  run(feeds: Record<string, unknown>, fetches?: readonly string[]): Promise<Record<string, OrtTensorLike>>;
}

export interface NativeTokenizerLike {
  encode(text: string, options?: Record<string, unknown>): number[];
  pad_token_id?: number | null;
  bos_token_id?: number | null;
  cls_token_id?: number | null;
  eos_token_id?: number | null;
}

export interface NativeModelLike {
  sessions?: Record<string, OrtSessionLike>;
  config?: NativeConfig;
  dispose?: () => Promise<void> | void;
}

export interface NativeCrossRuntimeDeps {
  loadTokenizer?: (
    modelId: string,
    options: Record<string, unknown>,
  ) => Promise<NativeTokenizerLike>;
  loadModel?: (
    modelId: string,
    options: Record<string, unknown>,
  ) => Promise<NativeModelLike>;
}

interface NativeConfig {
  model_version?: number;
  num_layers?: number;
  num_virtual_layers?: number;
  num_kv_heads?: number;
  head_dim?: number;
  hidden_size?: number;
  use_hypernet?: boolean;
  hyp_strip_bos?: boolean;
  max_position_embeddings?: number;
}

interface CachedNativeState {
  stateLen: number;
  kvEntries: Record<string, OrtTensorLike>;
}

const MAX_STATE_TOKENS = 2048;
const MAX_HYP_TOKENS = 96;

/** Float16 bit patterns for 0.0 and 1.0 (IEEE 754 binary16). */
const FP16_ZERO = 0x0000;
const FP16_ONE = 0x3c00;

export function canonicalNoulHypotheses(
  instructions: string,
  criteria?: { readonly true?: string; readonly false?: string },
): readonly [string, string | null] {
  const q = instructions.trim();
  if (criteria && (criteria.true || criteria.false)) {
    const tDesc = (criteria.true ?? '').trim();
    const fDesc = (criteria.false ?? '').trim();
    if (tDesc && fDesc) {
      return [
        q ? `${q}\nCandidate: ${tDesc}` : `Candidate: ${tDesc}`,
        q ? `${q}\nCandidate: ${fDesc}` : `Candidate: ${fDesc}`,
      ];
    }
  }
  return [q, null];
}

export function canonicalChoiceHypotheses(
  instructions: string,
  orderedEntries: ReadonlyArray<readonly [string, string]>,
): string[] {
  const q = instructions.trim();
  return orderedEntries.map(([key, desc]) => {
    const semantic = desc && desc.trim().length > 0 ? desc.trim() : key.trim();
    return q ? `${q}\nCandidate: ${semantic}` : `Candidate: ${semantic}`;
  });
}

export function canonicalScoreHypotheses(
  instructions: string,
  criteria: readonly string[],
): string[] {
  const q = instructions.trim();
  return criteria.map((c) => (q ? `${q}\nCandidate: ${c.trim()}` : `Candidate: ${c.trim()}`));
}

async function readFloatData(tensor: OrtTensorLike): Promise<Float32Array> {
  if (typeof tensor.getData === 'function') {
    const raw = await tensor.getData();
    return Float32Array.from(raw);
  }
  if (tensor.data) {
    return Float32Array.from(tensor.data as ArrayLike<number>);
  }
  throw new Error('ONNX output tensor has no readable data.');
}

function makeScalarFlagTensor(val: 0 | 1, isFp16: boolean): unknown {
  if (isFp16) {
    const t = new Tensor('float16', new Uint16Array([val ? FP16_ONE : FP16_ZERO]), [1]);
    return t.ort_tensor;
  }
  const t = new Tensor('float32', new Float32Array([val ? 1.0 : 0.0]), [1]);
  return t.ort_tensor;
}

function makeEmptyKvTensor(nKv: number, headDim: number, isFp16: boolean): unknown {
  if (isFp16) {
    const t = new Tensor('float16', new Uint16Array(0), [1, nKv, 0, headDim]);
    return t.ort_tensor;
  }
  const t = new Tensor('float32', new Float32Array(0), [1, nKv, 0, headDim]);
  return t.ort_tensor;
}

function makeZeroStatePoolTensor(hiddenSize: number, isFp16: boolean): unknown {
  if (isFp16) {
    const t = new Tensor('float16', new Uint16Array(hiddenSize), [1, hiddenSize]);
    return t.ort_tensor;
  }
  const t = new Tensor('float32', new Float32Array(hiddenSize), [1, hiddenSize]);
  return t.ort_tensor;
}

/**
 * Native browser backend for `Blink-Native-10MB` (Symmetric Relaxed-Looped
 * Prefix-Bidirectional Cross-Scorer with Question/Criteria Hypernetwork FiLM).
 *
 * Guarantees exact permutation invariance, Luce IIA, and batch isolation by
 * construction while running 100% locally in WebGPU (`8.62 MiB`) or WASM (`9.91 MiB`).
 */
export class NativeCrossBackend implements DecisionBackend {
  readonly kind = 'native-cross' as const;

  private readonly deps: NativeCrossRuntimeDeps;
  private tokenizer: NativeTokenizerLike | null = null;
  private model: NativeModelLike | null = null;
  private session: OrtSessionLike | null = null;
  private numVirtualLayers = 14;
  private numKvHeads = 6;
  private headDim = 64;
  private hiddenSize = 384;
  private maxStateTokens = MAX_STATE_TOKENS;
  private useHypernet = true;
  private hasHyperFilmIo = true;
  private hasStatePoolIo = false;
  private hypStripBos = false;
  private isFp16Io = false;
  private padId = 0;
  private bosId: number | null = null;
  private eosId = 1;

  private modelId = '';
  private device: ResolvedDevice = 'wasm';
  private defaultTemp = 2.3;
  private defaultTempsByType?: Readonly<Partial<Record<'noul' | 'choice' | 'score', number>>>;

  private stateCache = new LruKvCache<Record<string, OrtTensorLike>>(6);

  constructor(deps: NativeCrossRuntimeDeps = {}) {
    this.deps = deps;
  }

  async init(config: BackendInitConfig): Promise<BackendInitResult> {
    this.stateCache.clear();
    this.stateCache = new LruKvCache<Record<string, OrtTensorLike>>(
      Math.max(1, config.maxStateCacheEntries),
    );
    this.modelId = config.profile.modelId;
    this.device = config.device;
    this.defaultTemp = config.profile.defaultTemperature;
    this.defaultTempsByType = config.profile.defaultTemperatures;

    const validStatuses = new Set(['initiate', 'download', 'progress', 'done', 'ready', 'warmup', 'info']);
    const progressCallback = (raw: Record<string, unknown>) => {
      const s = String(raw.status ?? 'progress');
      config.onProgress?.({
        status: (validStatuses.has(s) ? s : 'progress') as 'initiate' | 'download' | 'progress' | 'done' | 'ready' | 'warmup' | 'info',
        file: typeof raw.file === 'string' ? raw.file : undefined,
        progress: typeof raw.progress === 'number' ? raw.progress : undefined,
        loaded: typeof raw.loaded === 'number' ? raw.loaded : undefined,
        total: typeof raw.total === 'number' ? raw.total : undefined,
      });
    };

    const loadTokenizer =
      this.deps.loadTokenizer ??
      ((id, opts) =>
        AutoTokenizer.from_pretrained(id, opts) as unknown as Promise<NativeTokenizerLike>);
    const loadModel =
      this.deps.loadModel ??
      ((id, opts) =>
        PreTrainedModel.from_pretrained(id, opts) as unknown as Promise<NativeModelLike>);

    const tokenizer = await loadTokenizer(config.profile.modelId, {
      progress_callback: progressCallback,
    });
    const padTokenId = tokenizer.pad_token_id;
    this.padId = typeof padTokenId === 'number' && Number.isFinite(padTokenId) ? padTokenId : 0;
    const bosCandidate = tokenizer.bos_token_id ?? tokenizer.cls_token_id;
    this.bosId = typeof bosCandidate === 'number' && Number.isFinite(bosCandidate) ? bosCandidate : null;
    const eosCandidate = tokenizer.eos_token_id;
    this.eosId = typeof eosCandidate === 'number' && Number.isFinite(eosCandidate) ? eosCandidate : 1;

    const model = await loadModel(config.profile.modelId, {
      device: config.device,
      dtype: config.dtype,
      progress_callback: progressCallback,
    });

    const sessions = model.sessions;
    const sess = sessions?.model;
    if (!sess) {
      throw new Error(`NativeCrossBackend: ONNX session 'model' not found for ${config.profile.modelId}.`);
    }

    const cfg = (model.config ?? {}) as NativeConfig;
    this.numVirtualLayers = cfg.num_layers ?? cfg.num_virtual_layers ?? 14;
    this.numKvHeads = cfg.num_kv_heads ?? 6;
    this.headDim = cfg.head_dim ?? 64;
    this.hiddenSize = cfg.hidden_size ?? this.numKvHeads * this.headDim;
    this.hasStatePoolIo = sess.inputNames.includes('past_state_pool');
    this.hasHyperFilmIo = sess.inputNames.includes('use_hyper_film');
    this.useHypernet = cfg.use_hypernet ?? this.hasHyperFilmIo;
    this.hypStripBos = Boolean(cfg.hyp_strip_bos ?? this.hasStatePoolIo);
    const maxPos = cfg.max_position_embeddings ?? MAX_STATE_TOKENS + MAX_HYP_TOKENS;
    this.maxStateTokens = Math.min(MAX_STATE_TOKENS, Math.max(64, maxPos - MAX_HYP_TOKENS));

    // Detect FP16 vs FP32 graph I/O (WebGPU model_q4f16 uses float16 KV / pool / flag)
    const metaType =
      sess.inputMetadata?.past_state_pool?.type ??
      sess.inputMetadata?.use_hyper_film?.type ??
      '';
    this.isFp16Io = metaType.includes('float16') || config.dtype === 'q4f16';

    this.tokenizer = tokenizer;
    this.model = model;
    this.session = sess;

    return {
      modelId: config.profile.modelId,
      backend: this.kind,
      device: config.device,
      dtype: config.dtype,
    };
  }

  async warmup(): Promise<number> {
    const t0 = performance.now();
    const { entry } = await this.getOrPrefillState('warmup');
    await this.scoreHypotheses(entry, ['ok']);
    this.stateCache.clear();
    return performance.now() - t0;
  }

  private encodeIds(text: string, maxLen: number, stripBos = false): number[] {
    if (!this.tokenizer) throw new Error('NativeCrossBackend not initialized.');
    let raw = this.tokenizer.encode(text, { add_special_tokens: true });
    if (!raw || raw.length === 0) return [this.eosId];
    if (stripBos && this.bosId !== null && raw.length > 1 && raw[0] === this.bosId) {
      raw = raw.slice(1);
    }
    if (raw.length > maxLen) {
      // Preserve trailing EOS token to match Python `truncation=True` exact parity
      const last = raw[raw.length - 1]!;
      raw = last === this.eosId ? [...raw.slice(0, maxLen - 1), last] : raw.slice(0, maxLen);
    }
    return raw;
  }

  private async getOrPrefillState(
    canonicalState: string,
    bypassCache = false,
  ): Promise<{
    entry: CachedNativeState;
    cacheHit: boolean;
    prefillMs: number;
  }> {
    if (!this.session) throw new Error('NativeCrossBackend not initialized.');

    const cacheKey = fastHash(canonicalState);
    const cached = bypassCache ? undefined : this.stateCache.get(cacheKey);
    if (cached) {
      return {
        entry: { stateLen: cached.seqLength, kvEntries: cached.pastKeyValues },
        cacheHit: true,
        prefillMs: 0,
      };
    }

    const t0 = performance.now();
    const stIds = this.encodeIds(canonicalState, this.maxStateTokens, false);
    const ls = stIds.length;

    const feeds: Record<string, unknown> = {
      input_ids: new Tensor('int64', BigInt64Array.from(stIds.map(BigInt)), [1, ls]).ort_tensor,
      attention_mask: new Tensor('int64', new BigInt64Array(ls).fill(1n), [1, ls]).ort_tensor,
      position_ids: new Tensor(
        'int64',
        BigInt64Array.from({ length: ls }, (_, i) => BigInt(i)),
        [1, ls],
      ).ort_tensor,
    };
    if (this.hasHyperFilmIo) {
      feeds.use_hyper_film = makeScalarFlagTensor(0, this.isFp16Io);
    }
    if (this.hasStatePoolIo) {
      feeds.past_state_pool = makeZeroStatePoolTensor(this.hiddenSize, this.isFp16Io);
    }

    for (let l = 0; l < this.numVirtualLayers; l++) {
      feeds[`past_key_values.${l}.key`] = makeEmptyKvTensor(this.numKvHeads, this.headDim, this.isFp16Io);
      feeds[`past_key_values.${l}.value`] = makeEmptyKvTensor(this.numKvHeads, this.headDim, this.isFp16Io);
    }

    const outputs = await this.session.run(feeds);
    const kvEntries: Record<string, OrtTensorLike> = {};
    if (this.hasStatePoolIo) {
      const spOut = outputs.present_state_pool;
      if (!spOut) {
        throw new Error('NativeCrossBackend: missing present_state_pool output for v2 model.');
      }
      kvEntries.past_state_pool = spOut;
    }
    for (let l = 0; l < this.numVirtualLayers; l++) {
      const kOut = outputs[`present.${l}.key`];
      const vOut = outputs[`present.${l}.value`];
      if (!kOut || !vOut) {
        throw new Error(`NativeCrossBackend: missing present.${l} KV outputs.`);
      }
      kvEntries[`past_key_values.${l}.key`] = kOut;
      kvEntries[`past_key_values.${l}.value`] = vOut;
    }
    if (outputs.logits?.dispose) {
      outputs.logits.dispose();
    }

    const entry: CachedNativeState = { stateLen: ls, kvEntries };
    if (!bypassCache) {
      this.stateCache.set(cacheKey, kvEntries, ls);
    }
    return { entry, cacheHit: false, prefillMs: performance.now() - t0 };
  }

  private async scoreHypotheses(
    stateEntry: CachedNativeState,
    hypotheses: readonly string[],
  ): Promise<number[]> {
    if (!this.session) throw new Error('NativeCrossBackend not initialized.');

    const seqs = hypotheses.map((h) => this.encodeIds(h, MAX_HYP_TOKENS, this.hypStripBos));
    const m = seqs.length;
    const lh = Math.max(...seqs.map((s) => s.length));
    const ls = stateEntry.stateLen;

    const hIds = new BigInt64Array(m * lh).fill(BigInt(this.padId));
    const fullMask = new BigInt64Array(m * (ls + lh));
    const posIds = new BigInt64Array(m * lh);

    for (let i = 0; i < m; i++) {
      const seq = seqs[i]!;
      for (let t = 0; t < ls; t++) {
        fullMask[i * (ls + lh) + t] = 1n;
      }
      for (let t = 0; t < lh; t++) {
        posIds[i * lh + t] = BigInt(ls + t);
        if (t < seq.length) {
          hIds[i * lh + t] = BigInt(seq[t]!);
          fullMask[i * (ls + lh) + ls + t] = 1n;
        }
      }
    }

    const feeds: Record<string, unknown> = {
      input_ids: new Tensor('int64', hIds, [m, lh]).ort_tensor,
      attention_mask: new Tensor('int64', fullMask, [m, ls + lh]).ort_tensor,
      position_ids: new Tensor('int64', posIds, [m, lh]).ort_tensor,
      ...stateEntry.kvEntries,
    };
    if (this.hasHyperFilmIo) {
      feeds.use_hyper_film = makeScalarFlagTensor(this.useHypernet ? 1 : 0, this.isFp16Io);
    }

    const outs = await this.session.run(feeds, ['logits']);
    const logitsTensor = outs.logits;
    if (!logitsTensor) {
      throw new Error('NativeCrossBackend: missing logits output.');
    }
    const flat = await readFloatData(logitsTensor);
    if (logitsTensor.dispose) logitsTensor.dispose();

    const hlo: number[] = new Array(m);
    for (let i = 0; i < m; i++) {
      const contra = flat[i * 2] ?? 0;
      const entail = flat[i * 2 + 1] ?? 0;
      hlo[i] = 0.5 * (entail - contra);
    }
    return hlo;
  }

  private resolveTemp(
    kind: 'noul' | 'choice' | 'score',
    options: ResolvedDecideOptions,
  ): number {
    return options.temperature ?? this.defaultTempsByType?.[kind] ?? this.defaultTemp;
  }

  async decide(
    canonicalState: string,
    questions: QuestionMap,
    options: ResolvedDecideOptions,
  ): Promise<BackendDecisionResult> {
    const totalStart = performance.now();
    const { entry: stateEntry, cacheHit, prefillMs } = await this.getOrPrefillState(
      canonicalState,
      options.bypassStateCache,
    );

    const scoreStart = performance.now();
    let emptyStateEntry: CachedNativeState | null = null;
    const getEmptyState = async (): Promise<CachedNativeState> => {
      if (!emptyStateEntry) {
        const res = await this.getOrPrefillState('');
        emptyStateEntry = res.entry;
      }
      return emptyStateEntry;
    };

    const answers: Record<string, NoulAnswer | ChoiceAnswer | ScoreAnswer> = {};
    const perQuestionMs: Record<string, number> = {};
    let questionCount = 0;

    for (const [key, q] of Object.entries(questions)) {
      const qStart = performance.now();
      questionCount++;
      const temp = Math.max(this.resolveTemp(q.type, options), 1e-4);

      if (q.type === 'noul') {
        const nq = q as NoulQuestion;
        const [hPos, hNeg] = canonicalNoulHypotheses(nq.instructions, nq.criteria);
        const hyps = hNeg !== null ? [hPos, hNeg] : [hPos];
        const hlo = await this.scoreHypotheses(stateEntry, hyps);
        const rawLogits: [number, number] =
          hNeg !== null ? [hlo[1]!, hlo[0]!] : [-hlo[0]!, hlo[0]!];
        const rawProb = softmax(rawLogits, temp)[1]!;

        let calibratedProb = rawProb;
        if (options.calibrate) {
          const empty = await getEmptyState();
          const hloPrior = await this.scoreHypotheses(empty, hyps);
          const priorLogits: [number, number] =
            hNeg !== null ? [hloPrior[1]!, hloPrior[0]!] : [-hloPrior[0]!, hloPrior[0]!];
          const debiasedLogits = applyPriorDebiasing(rawLogits, priorLogits, options.priorAlpha);
          calibratedProb = softmax(debiasedLogits, temp)[1]!;
        }

        answers[key] = {
          type: 'noul',
          noul: calibratedProb,
          probability: calibratedProb,
          rawProbability: rawProb,
        };
      } else if (q.type === 'choice') {
        const cq = q as ChoiceQuestion;
        const entries = Object.entries(cq.criteria) as Array<[string, string]>;
        const hyps = canonicalChoiceHypotheses(cq.instructions, entries);
        const hlo = await this.scoreHypotheses(stateEntry, hyps);
        const rawProbs = softmax(hlo, temp);

        let finalProbs = rawProbs;
        if (options.calibrate) {
          const empty = await getEmptyState();
          const hloPrior = await this.scoreHypotheses(empty, hyps);
          const debiasedLogits = applyPriorDebiasing(hlo, hloPrior, options.priorAlpha);
          finalProbs = softmax(debiasedLogits, temp);
        }

        let bestIdx = 0;
        for (let i = 1; i < finalProbs.length; i++) {
          if (finalProbs[i]! > finalProbs[bestIdx]!) bestIdx = i;
        }
        const probabilities: Record<string, number> = {};
        const rawProbabilities: Record<string, number> = {};
        entries.forEach(([k], i) => {
          probabilities[k] = finalProbs[i]!;
          rawProbabilities[k] = rawProbs[i]!;
        });

        answers[key] = {
          type: 'choice',
          choice: entries[bestIdx]![0],
          probabilities,
          rawProbabilities,
          confidence: computeConfidence(finalProbs),
        };
      } else if (q.type === 'score') {
        const sq = q as ScoreQuestion;
        const hyps = canonicalScoreHypotheses(sq.instructions, sq.criteria);
        const hlo = await this.scoreHypotheses(stateEntry, hyps);
        const rawProbs = softmax(hlo, temp);

        let finalProbs = rawProbs;
        if (options.calibrate) {
          const empty = await getEmptyState();
          const hloPrior = await this.scoreHypotheses(empty, hyps);
          const debiasedLogits = applyPriorDebiasing(hlo, hloPrior, options.priorAlpha);
          finalProbs = softmax(debiasedLogits, temp);
        }

        const ord = computeOrdinalScore(finalProbs);
        answers[key] = {
          type: 'score',
          score: ord.score,
          levelIndex: ord.levelIndex,
          legend: sq.criteria[ord.levelIndex]!,
          probabilities: finalProbs,
          rawProbabilities: rawProbs,
          confidence: computeConfidence(finalProbs),
        };
      }
      perQuestionMs[key] = performance.now() - qStart;
    }

    const questionsMs = performance.now() - scoreStart;
    const totalMs = performance.now() - totalStart;
    const metrics: DecideMetrics = {
      modelId: this.modelId,
      backend: this.kind,
      device: this.device,
      totalMs,
      prefillMs,
      questionsMs,
      stateCacheHit: cacheHit,
      stateTokens: stateEntry.stateLen,
      questionCount,
      perQuestionMs,
      calibrated: options.calibrate,
    };
    return { answers, metrics };
  }

  clearCache(): void {
    this.stateCache.clear();
  }

  async dispose(): Promise<void> {
    this.stateCache.clear();
    if (this.model?.dispose) {
      await this.model.dispose();
    }
    this.model = null;
    this.session = null;
    this.tokenizer = null;
  }
}
