import {
  AutoModelForCausalLM,
  AutoTokenizer,
  DynamicCache,
  Tensor,
} from '@huggingface/transformers';
import {
  applyPriorDebiasing,
  computeConfidence,
  computeOrdinalScore,
  fastHash,
  logSumExp,
  softmax,
} from '../calibration.ts';
import type {
  ChoiceAnswer,
  ChoiceQuestion,
  DecideMetrics,
  NoulAnswer,
  NoulQuestion,
  QuestionMap,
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
import { disposeTensors, LruKvCache } from './kv-cache.ts';

export interface TensorLike {
  dims: number[];
  data: ArrayLike<number | bigint>;
  ort_tensor?: {
    location?: string;
    getData?: () => Promise<ArrayLike<number>>;
  };
  dispose?: () => void;
}

export interface SlmTokenizerLike {
  (
    text: string,
    options?: Record<string, unknown>,
  ):
    | { input_ids: TensorLike; attention_mask?: TensorLike }
    | Promise<{ input_ids: TensorLike; attention_mask?: TensorLike }>;
  encode(text: string, options?: Record<string, unknown>): number[];
  apply_chat_template?: (
    conversation: Array<{ role: string; content: string }>,
    options?: Record<string, unknown>,
  ) => string | number[];
}

export interface SlmModelLike {
  (inputs: Record<string, unknown>): Promise<Record<string, unknown>>;
  config?: {
    blink_decision_token_ids?: readonly number[];
    browser_jev_decision_token_ids?: readonly number[];
    [key: string]: unknown;
  };
  dispose?: () => Promise<void> | void;
}

export interface SlmRuntimeDeps {
  loadTokenizer?: (
    modelId: string,
    options: Record<string, unknown>,
  ) => Promise<SlmTokenizerLike>;
  loadModel?: (
    modelId: string,
    options: Record<string, unknown>,
  ) => Promise<SlmModelLike>;
  createTensor?: (
    type: 'int64',
    data: BigInt64Array,
    dims: number[],
  ) => unknown;
  createCache?: (entries: Record<string, unknown>) => unknown;
}

const OPTION_ALPHABET =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';

interface ChatFraming {
  readonly prefix: string;
  readonly suffix: string;
}

/**
 * Auto-detects the model's native user→assistant chat template (ChatML for Qwen2.5/Qwen3,
 * Gemma turn tags, etc.) WITHOUT a verbose system prompt that dilutes attention on short inputs,
 * while preserving 100% shared KV-Cache prefix for the STATE.
 */
function resolveChatFraming(
  tokenizer: SlmTokenizerLike,
  modelId: string,
): ChatFraming {
  const MARKER = '__BLINK_SPLIT__';
  if (typeof tokenizer.apply_chat_template === 'function') {
    try {
      const rendered = tokenizer.apply_chat_template(
        [{ role: 'user', content: MARKER }],
        {
          tokenize: false,
          add_generation_prompt: true,
          enable_thinking: false,
        },
      );
      if (typeof rendered === 'string') {
        const splitIdx = rendered.indexOf(MARKER);
        if (splitIdx !== -1) {
          const prefix = rendered.slice(0, splitIdx);
          let suffix = rendered.slice(splitIdx + MARKER.length);
          // For Qwen3 models, ensure thinking block is closed if template didn't insert it
          if (
            (modelId.toLowerCase().includes('qwen3') ||
              modelId.toLowerCase().includes('blink-v6-core')) &&
            !suffix.includes('</think>')
          ) {
            suffix += '<think>\n\n</think>\n';
          }
          return { prefix, suffix };
        }
      }
    } catch {
      // Fall back to plain framing
    }
  }

  return {
    prefix: '',
    suffix: '\nAnswer:',
  };
}

function buildStatePrefix(framing: ChatFraming, canonicalState: string): string {
  return `${framing.prefix}Input: ${canonicalState}`;
}

function buildNoulSuffix(framing: ChatFraming, q: NoulQuestion): string {
  const trueDesc = q.criteria?.true?.trim() ?? '';
  const falseDesc = q.criteria?.false?.trim() ?? '';

  if (!trueDesc && !falseDesc) {
    return `\nQuestion: ${q.instructions} (Answer Yes or No)\nAnswer:${framing.suffix}`;
  }

  const lines: string[] = [
    q.instructions.trim()
      ? `\nQuestion: ${q.instructions}`
      : '\nQuestion: Evaluate the criteria below.',
  ];
  if (trueDesc) {
    lines.push(`True: ${trueDesc}`);
  }
  if (falseDesc) {
    lines.push(`False: ${falseDesc}`);
  }
  return `${lines.join('\n')}\n(Answer Yes or No)\nAnswer:${framing.suffix}`;
}

function buildChoiceSuffix(
  framing: ChatFraming,
  instructions: string,
  orderedEntries: Array<[string, string]>,
  labels: string[],
): string {
  const lines = orderedEntries.map(
    ([key, desc], idx) => `${labels[idx]}) ${key}: ${desc}`,
  );
  const labelHint =
    labels.length <= 6
      ? labels.join('/')
      : `${labels[0]}..${labels[labels.length - 1]}`;
  return (
    `\nQuestion: ${instructions}\n` +
    `${lines.join('\n')}\n` +
    `Answer with one letter (${labelHint}):${framing.suffix}`
  );
}

function buildScoreLabels(count: number): string[] {
  if (count <= 9) {
    return Array.from({ length: count }, (_, i) => String(i + 1));
  }
  if (count === 10) {
    return Array.from({ length: 10 }, (_, i) => String(i));
  }
  return Array.from({ length: count }, (_, i) => OPTION_ALPHABET[i] ?? String(i + 1));
}

function buildScoreSuffix(framing: ChatFraming, q: ScoreQuestion, labels: readonly string[]): string {
  const n = q.criteria.length;
  const lines = q.criteria.map((desc, idx) => `${labels[idx]}) ${desc}`);
  const hint =
    n <= 9
      ? `one number (1-${n})`
      : n === 10
        ? 'one number (0-9)'
        : `one letter (${labels[0]}..${labels[labels.length - 1]})`;
  return (
    `\nQuestion: ${q.instructions}\n` +
    `${lines.join('\n')}\n` +
    `Answer with ${hint}:${framing.suffix}`
  );
}

/**
 * Extracts single-token IDs for all surface variants of a decision symbol
 * (e.g. " Yes", "Yes", " yes", "yes") so BPE/SentencePiece spacing differences are handled cleanly.
 */
function resolveVariantTokenIds(
  tokenizer: SlmTokenizerLike,
  variants: readonly string[],
): number[] {
  const ids = new Set<number>();
  for (const variant of variants) {
    try {
      const encoded = tokenizer.encode(variant, { add_special_tokens: false });
      if (encoded.length === 1 && typeof encoded[0] === 'number') {
        ids.add(encoded[0]);
      }
    } catch {
      // Ignore unencodable variants
    }
  }

  // Fallback: if no single-token variant matched, take the first token of the primary variant
  if (ids.size === 0 && variants.length > 0) {
    const fallback = tokenizer.encode(variants[0]!, { add_special_tokens: false });
    if (fallback.length > 0 && typeof fallback[0] === 'number') {
      ids.add(fallback[0]);
    }
  }
  return Array.from(ids);
}

/**
 * Normalizes `present.*` output tensors from ONNX CausalLM forward passes into `past_key_values.*` entries.
 */
function extractPastKeyValues(
  outputs: Record<string, unknown>,
  createCache: (entries: Record<string, unknown>) => unknown,
): unknown {
  const existing = outputs.past_key_values;
  if (existing && typeof existing === 'object' && Object.keys(existing).length > 0) {
    const clonedEntries: Record<string, unknown> = Object.create(null);
    for (const [k, v] of Object.entries(existing as Record<string, unknown>)) {
      clonedEntries[k] = v;
    }
    return createCache(clonedEntries);
  }

  const pkvs: Record<string, unknown> = Object.create(null);
  for (const name of Object.keys(outputs)) {
    if (name.startsWith('present')) {
      const newName = name
        .replace('present_ssm', 'past_ssm')
        .replace('present_conv', 'past_conv')
        .replace('present_recurrent', 'past_recurrent')
        .replace('present_compressor', 'past_compressor')
        .replace('present_indexer', 'past_indexer')
        .replace('present', 'past_key_values');
      pkvs[newName] = outputs[name];
    }
  }
  return createCache(pkvs);
}

async function readLogitsData(logitsTensor: TensorLike): Promise<ArrayLike<number>> {
  if (
    logitsTensor.ort_tensor?.location === 'gpu-buffer' &&
    typeof logitsTensor.ort_tensor.getData === 'function'
  ) {
    return await logitsTensor.ort_tensor.getData();
  }
  return logitsTensor.data as ArrayLike<number>;
}

/**
 * Extracts aggregated logits (via logSumExp over token variants) at the final sequence position.
 * Supports both full-vocabulary lm_head and compact Decision Head models via `decisionHeadMap`.
 */
async function extractCandidateLogits(
  logitsTensor: TensorLike,
  candidateTokenGroups: readonly (readonly number[])[],
  decisionHeadMap?: ReadonlyMap<number, number> | null,
): Promise<number[]> {
  const dims = logitsTensor.dims;
  const seqLen = dims.length === 3 ? dims[1]! : 1;
  const vocabSize = dims[dims.length - 1]!;
  const offset = (seqLen - 1) * vocabSize;
  const data = await readLogitsData(logitsTensor);

  const scores = new Array<number>(candidateTokenGroups.length);
  for (let i = 0; i < candidateTokenGroups.length; i++) {
    const rawGroup = candidateTokenGroups[i]!;
    let indices: readonly number[];
    if (decisionHeadMap) {
      const mapped: number[] = [];
      for (let j = 0; j < rawGroup.length; j++) {
        const headIdx = decisionHeadMap.get(rawGroup[j]!);
        if (headIdx !== undefined && headIdx >= 0 && headIdx < vocabSize) {
          mapped.push(headIdx);
        }
      }
      indices = mapped;
    } else {
      indices = rawGroup;
    }

    if (indices.length === 0) {
      scores[i] = -100;
    } else if (indices.length === 1) {
      scores[i] = Number(data[offset + indices[0]!] ?? -100);
    } else {
      const vals = indices.map((idx) => Number(data[offset + idx] ?? -100));
      scores[i] = logSumExp(vals);
    }
  }
  return scores;
}

/**
 * High-power System 1 SLM backend using Prefill-Only + Shared VRAM KV-Cache.
 * Zero autoregressive decoding: 1 prefill pass for the state (cached in LRU VRAM),
 * then 1 single forward pass per question reading only the final token's candidate logits.
 */
export class SlmLogitsBackend implements DecisionBackend {
  readonly kind = 'slm-logits' as const;

  private readonly deps: SlmRuntimeDeps;
  private tokenizer: SlmTokenizerLike | null = null;
  private model: SlmModelLike | null = null;
  private config: BackendInitConfig | null = null;
  private stateKvCache = new LruKvCache<unknown>(4);
  private emptyStateKv: { kv: unknown; seqLength: number } | null = null;
  private priorLogitCache = new Map<string, number[]>();

  private yesTokenIds: number[] = [];
  private noTokenIds: number[] = [];
  private labelTokenCache = new Map<string, number[]>();
  private decisionHeadMap: Map<number, number> | null = null;
  private maxPositionEmbeddings = 8192;
  private chatFraming: ChatFraming = {
    prefix: '',
    suffix: '\nAnswer:',
  };

  constructor(deps: SlmRuntimeDeps = {}) {
    this.deps = deps;
  }

  private makeInt64Tensor(data: BigInt64Array, dims: number[]): unknown {
    if (this.deps.createTensor) {
      return this.deps.createTensor('int64', data, dims);
    }
    return new Tensor('int64', data, dims);
  }

  private makeCache(entries: Record<string, unknown>): unknown {
    if (this.deps.createCache) {
      return this.deps.createCache(entries);
    }
    return new DynamicCache(entries as Record<string, Tensor>);
  }

  async init(config: BackendInitConfig): Promise<BackendInitResult> {
    this.config = config;
    this.stateKvCache = new LruKvCache<unknown>(config.maxStateCacheEntries);
    this.emptyStateKv = null;
    this.priorLogitCache.clear();
    this.labelTokenCache.clear();
    this.decisionHeadMap = null;

    const progress_callback = config.onProgress
      ? (info: Record<string, unknown>) => {
          config.onProgress?.({
            status: (info.status as 'progress') ?? 'progress',
            file: typeof info.file === 'string' ? info.file : undefined,
            progress: typeof info.progress === 'number' ? info.progress : undefined,
            loaded: typeof info.loaded === 'number' ? info.loaded : undefined,
            total: typeof info.total === 'number' ? info.total : undefined,
          });
        }
      : undefined;

    const loadTokenizer =
      this.deps.loadTokenizer ??
      ((id, opts) =>
        AutoTokenizer.from_pretrained(id, opts) as unknown as Promise<SlmTokenizerLike>);

    const loadModel =
      this.deps.loadModel ??
      ((id, opts) =>
        AutoModelForCausalLM.from_pretrained(id, opts) as unknown as Promise<SlmModelLike>);

    this.tokenizer = await loadTokenizer(config.profile.modelId, {
      progress_callback,
    });

    this.model = await loadModel(config.profile.modelId, {
      device: config.device,
      dtype: config.dtype,
      progress_callback,
    });

    const decisionIds =
      this.model.config?.blink_decision_token_ids ??
      this.model.config?.browser_jev_decision_token_ids;
    if (Array.isArray(decisionIds) && decisionIds.length > 0) {
      const map = new Map<number, number>();
      for (let idx = 0; idx < decisionIds.length; idx++) {
        map.set(Number(decisionIds[idx]), idx);
      }
      this.decisionHeadMap = map;
    }

    this.chatFraming = resolveChatFraming(this.tokenizer, config.profile.modelId);
    const cfgMaxPos = Number(this.model.config?.max_position_embeddings);
    this.maxPositionEmbeddings =
      config.profile.maxContextTokens ??
      (Number.isFinite(cfgMaxPos) && cfgMaxPos > 0 ? Math.min(cfgMaxPos, 8192) : 8192);

    // Pre-resolve clean case-matched single-token IDs (avoiding ALL-CAPS structural noise like "NO")
    this.yesTokenIds = resolveVariantTokenIds(this.tokenizer, [
      'Yes',
      ' Yes',
      'yes',
      ' yes',
    ]);
    this.noTokenIds = resolveVariantTokenIds(this.tokenizer, [
      'No',
      ' No',
      'no',
      ' no',
    ]);

    return {
      modelId: config.profile.modelId,
      backend: this.kind,
      device: config.device,
      dtype: config.dtype,
    };
  }

  private getLabelTokenIds(symbol: string): number[] {
    let cached = this.labelTokenCache.get(symbol);
    if (!cached && this.tokenizer) {
      cached = resolveVariantTokenIds(this.tokenizer, [` ${symbol}`, symbol]);
      this.labelTokenCache.set(symbol, cached);
    }
    return cached ?? [];
  }

  private buildOptionLabels(count: number): string[] {
    const labels: string[] = [];
    for (let i = 0; i < count; i++) {
      if (i < OPTION_ALPHABET.length) {
        labels.push(OPTION_ALPHABET[i]!);
      } else {
        labels.push(String(i + 1));
      }
    }
    return labels;
  }

  private async prefillPrefix(
    prefixText: string,
    maxStateTokens?: number,
  ): Promise<{ kv: unknown; seqLength: number }> {
    if (!this.model || !this.tokenizer) {
      throw new Error('SlmLogitsBackend not initialized');
    }

    let encoded = await this.tokenizer(prefixText, {
      return_tensors: 'pt',
    });
    let seqLength = encoded.input_ids.dims[1] ?? 0;

    // Safely clamp oversized states to the model's RoPE budget (e.g. 8192 minus suffix headroom)
    if (maxStateTokens !== undefined && maxStateTokens > 0 && seqLength > maxStateTokens) {
      const src = encoded.input_ids.data;
      const trimmedIds = new BigInt64Array(maxStateTokens);
      const trimmedMask = new BigInt64Array(maxStateTokens);
      for (let i = 0; i < maxStateTokens; i++) {
        trimmedIds[i] = BigInt(src[i]!);
        trimmedMask[i] = 1n;
      }
      disposeTensors(encoded);
      encoded = {
        input_ids: this.makeInt64Tensor(trimmedIds, [1, maxStateTokens]) as TensorLike,
        attention_mask: this.makeInt64Tensor(trimmedMask, [1, maxStateTokens]) as TensorLike,
      };
      seqLength = maxStateTokens;
    }

    const numLogitsToKeep = this.makeInt64Tensor(BigInt64Array.from([1n]), []);
    const outputs = await this.model({
      ...encoded,
      num_logits_to_keep: numLogitsToKeep,
    });

    const kv = extractPastKeyValues(outputs, (entries) => this.makeCache(entries));

    // Dispose prefill logits and input tensors immediately, preserving only the KV-cache tensors
    disposeTensors(outputs, kv);
    disposeTensors(encoded);
    disposeTensors(numLogitsToKeep);

    return { kv, seqLength };
  }

  /**
   * Evaluates a single question suffix reusing an immutable GPU-resident `stateKV`.
   * Disposes all temporary output tensors immediately so VRAM never grows.
   */
  private async evalSuffixWithKv(
    stateKv: unknown,
    stateSeqLen: number,
    suffixText: string,
    candidateTokenGroups: readonly (readonly number[])[],
  ): Promise<number[]> {
    if (!this.model || !this.tokenizer) {
      throw new Error('SlmLogitsBackend not initialized');
    }

    const suffixIds = this.tokenizer.encode(suffixText, {
      add_special_tokens: false,
    });
    const qLen = suffixIds.length;
    const totalLen = stateSeqLen + qLen;

    const inputIdsArr = new BigInt64Array(qLen);
    for (let i = 0; i < qLen; i++) {
      inputIdsArr[i] = BigInt(suffixIds[i]!);
    }

    const attnMaskArr = new BigInt64Array(totalLen);
    attnMaskArr.fill(1n);

    const input_ids = this.makeInt64Tensor(inputIdsArr, [1, qLen]);
    const attention_mask = this.makeInt64Tensor(attnMaskArr, [1, totalLen]);
    const num_logits_to_keep = this.makeInt64Tensor(BigInt64Array.from([1n]), []);

    const outputs = await this.model({
      input_ids,
      attention_mask,
      past_key_values: stateKv,
      num_logits_to_keep,
    });

    const logitsTensor = outputs.logits as TensorLike;
    const candidateLogits = await extractCandidateLogits(
      logitsTensor,
      candidateTokenGroups,
      this.decisionHeadMap,
    );

    // Crucial: release all temporary output tensors (logits + new present.* KV tensors),
    // while explicitly preserving the shared `stateKv` tensors untouched!
    disposeTensors(outputs, stateKv);
    disposeTensors(input_ids);
    disposeTensors(attention_mask);
    disposeTensors(num_logits_to_keep);

    return candidateLogits;
  }

  private async getOrComputeEmptyStateKv(): Promise<{ kv: unknown; seqLength: number }> {
    if (!this.emptyStateKv) {
      this.emptyStateKv = await this.prefillPrefix(
        buildStatePrefix(this.chatFraming, '(empty)'),
      );
    }
    return this.emptyStateKv;
  }

  private async getOrComputePriorLogits(
    suffixText: string,
    candidateTokenGroups: readonly (readonly number[])[],
  ): Promise<number[]> {
    const cacheKey = fastHash(suffixText);
    const cached = this.priorLogitCache.get(cacheKey);
    if (cached) return cached;

    const empty = await this.getOrComputeEmptyStateKv();
    const prior = await this.evalSuffixWithKv(
      empty.kv,
      empty.seqLength,
      suffixText,
      candidateTokenGroups,
    );
    this.priorLogitCache.set(cacheKey, prior);
    return prior;
  }

  async warmup(): Promise<number> {
    if (!this.model || !this.tokenizer) {
      throw new Error('SlmLogitsBackend not initialized');
    }
    const start = performance.now();
    // Pre-warm both prefill and cached-KV question pipelines across short + medium token lengths
    // so WebGPU/Dawn finishes WGSL shader compilation during warmup instead of on the first user call.
    const empty = await this.getOrComputeEmptyStateKv();
    const warmupSuffixShort = buildNoulSuffix(this.chatFraming, {
      type: 'noul',
      instructions: 'Warmup check.',
    });
    await this.evalSuffixWithKv(empty.kv, empty.seqLength, warmupSuffixShort, [
      this.noTokenIds,
      this.yesTokenIds,
    ]);

    const extraPrefill = await this.prefillPrefix(buildStatePrefix(this.chatFraming, 'a'));
    const warmupSuffixMed = buildNoulSuffix(this.chatFraming, {
      type: 'noul',
      instructions: 'Does this item belong to the target category?',
    });
    await this.evalSuffixWithKv(extraPrefill.kv, extraPrefill.seqLength, warmupSuffixMed, [
      this.noTokenIds,
      this.yesTokenIds,
    ]);
    disposeTensors(extraPrefill.kv);
    return performance.now() - start;
  }

  async decide(
    canonicalState: string,
    questions: QuestionMap,
    options: ResolvedDecideOptions,
  ): Promise<BackendDecisionResult> {
    if (!this.config || !this.model || !this.tokenizer) {
      throw new Error('SlmLogitsBackend not initialized');
    }

    const totalStart = performance.now();
    const stateHash = fastHash(canonicalState);

    const maxContext = Math.min(
      options.maxContextTokens ?? this.maxPositionEmbeddings,
      this.maxPositionEmbeddings,
    );
    const maxStateTokens = Math.max(64, maxContext - 384);
    const stateCacheKey = `${stateHash}:${maxStateTokens}`;

    // 1. State Prefill (or instant VRAM KV-Cache HIT)
    let stateCacheHit = false;
    let stateKv: unknown;
    let stateTokens = 0;
    let prefillMs = 0;

    const cachedEntry = options.bypassStateCache
      ? undefined
      : this.stateKvCache.get(stateCacheKey);

    if (cachedEntry) {
      stateCacheHit = true;
      stateKv = cachedEntry.pastKeyValues;
      stateTokens = cachedEntry.seqLength;
    } else {
      const prefillStart = performance.now();
      const prefill = await this.prefillPrefix(
        buildStatePrefix(this.chatFraming, canonicalState),
        maxStateTokens,
      );
      prefillMs = performance.now() - prefillStart;
      stateKv = prefill.kv;
      stateTokens = prefill.seqLength;
      if (!options.bypassStateCache) {
        this.stateKvCache.set(stateCacheKey, stateKv, stateTokens);
      }
    }

    // 2. Evaluate all typed questions reusing `stateKv`
    const resolveTemp = (kind: 'noul' | 'choice' | 'score'): number =>
      options.temperature ??
      this.config?.profile.defaultTemperatures?.[kind] ??
      this.config?.profile.defaultTemperature ??
      1.0;
    const answers: Record<string, unknown> = {};
    const perQuestionMs: Record<string, number> = {};
    const questionsStart = performance.now();
    const questionEntries = Object.entries(questions);

    for (const [qKey, q] of questionEntries) {
      const qStart = performance.now();

      const selectiveThreshold = options.selectiveDebiasEntropyThreshold ?? 0.72;

      if (q.type === 'noul') {
        const tempNoul = resolveTemp('noul');
        const suffix = buildNoulSuffix(this.chatFraming, q);
        const groups = [this.noTokenIds, this.yesTokenIds];
        const rawLogits = await this.evalSuffixWithKv(
          stateKv,
          stateTokens,
          suffix,
          groups,
        );
        let rawProbs = softmax(rawLogits, tempNoul);

        let finalProbs = rawProbs;
        if (options.calibrate) {
          const prior = await this.getOrComputePriorLogits(suffix, groups);
          const debiased = applyPriorDebiasing(rawLogits, prior, options.priorAlpha);
          finalProbs = softmax(debiased, tempNoul);
        }

        // High-entropy selective complement symmetrization for `noul` with explicit True/False criteria:
        // swaps True <-> False definitions reusing GPU stateKv and averages p_fwd with (1 - p_swapped).
        const normEntropy = 1 - computeConfidence(finalProbs);
        if (
          options.selectiveDebias &&
          normEntropy > selectiveThreshold &&
          q.criteria?.true?.trim() &&
          q.criteria?.false?.trim()
        ) {
          const swappedQ: NoulQuestion = {
            type: 'noul',
            instructions: q.instructions,
            criteria: { true: q.criteria.false, false: q.criteria.true },
          };
          const swappedSuffix = buildNoulSuffix(this.chatFraming, swappedQ);
          const rawLogitsSwap = await this.evalSuffixWithKv(
            stateKv,
            stateTokens,
            swappedSuffix,
            groups,
          );
          const rawProbsSwap = softmax(rawLogitsSwap, tempNoul);
          let finalProbsSwap = rawProbsSwap;
          if (options.calibrate) {
            const priorSwap = await this.getOrComputePriorLogits(swappedSuffix, groups);
            const debiasedSwap = applyPriorDebiasing(
              rawLogitsSwap,
              priorSwap,
              options.priorAlpha,
            );
            finalProbsSwap = softmax(debiasedSwap, tempNoul);
          }
          const pRawSym = 0.5 * (rawProbs[1]! + (1 - rawProbsSwap[1]!));
          const pFinalSym = 0.5 * (finalProbs[1]! + (1 - finalProbsSwap[1]!));
          rawProbs = [1 - pRawSym, pRawSym];
          finalProbs = [1 - pFinalSym, pFinalSym];
        }

        const ans: NoulAnswer = {
          type: 'noul',
          noul: finalProbs[1]!,
          probability: finalProbs[1]!,
          rawProbability: rawProbs[1]!,
        };
        answers[qKey] = ans;
      } else if (q.type === 'choice') {
        const tempChoice = resolveTemp('choice');
        const cq = q as ChoiceQuestion;
        const entries = Object.entries(cq.criteria);
        const k = entries.length;
        const labels = this.buildOptionLabels(k);
        const groups = labels.map((sym) => this.getLabelTokenIds(sym));

        const forwardSuffix = buildChoiceSuffix(
          this.chatFraming,
          cq.instructions,
          entries,
          labels,
        );
        const rawLogitsFwd = await this.evalSuffixWithKv(
          stateKv,
          stateTokens,
          forwardSuffix,
          groups,
        );
        let rawProbsArr = softmax(rawLogitsFwd, tempChoice);
        let finalLogits = rawLogitsFwd;

        if (options.calibrate) {
          const priorFwd = await this.getOrComputePriorLogits(forwardSuffix, groups);
          finalLogits = applyPriorDebiasing(rawLogitsFwd, priorFwd, options.priorAlpha);
        }

        let finalProbsArr = softmax(finalLogits, tempChoice);

        // Permutation debiasing: always when `permutationDebias` is true, or selectively when
        // `selectiveDebias` is enabled and normalized entropy exceeds `selectiveThreshold`.
        const choiceEntropy = 1 - computeConfidence(finalProbsArr);
        const runReversedPass =
          k >= 2 &&
          (options.permutationDebias ||
            (Boolean(options.selectiveDebias) && choiceEntropy > selectiveThreshold));
        if (runReversedPass) {
          const reversedEntries = [...entries].reverse();
          const revSuffix = buildChoiceSuffix(
            this.chatFraming,
            cq.instructions,
            reversedEntries,
            labels,
          );
          const rawLogitsRev = await this.evalSuffixWithKv(
            stateKv,
            stateTokens,
            revSuffix,
            groups,
          );
          const rawProbsRev = softmax(rawLogitsRev, tempChoice).reverse();

          let finalLogitsRev = rawLogitsRev;
          if (options.calibrate) {
            const priorRev = await this.getOrComputePriorLogits(revSuffix, groups);
            finalLogitsRev = applyPriorDebiasing(rawLogitsRev, priorRev, options.priorAlpha);
          }
          const finalProbsRev = softmax(finalLogitsRev, tempChoice).reverse();

          rawProbsArr = rawProbsArr.map((p, i) => (p + rawProbsRev[i]!) / 2);
          finalProbsArr = finalProbsArr.map((p, i) => (p + finalProbsRev[i]!) / 2);
        }

        const probabilities: Record<string, number> = {};
        const rawProbabilities: Record<string, number> = {};
        let bestIdx = 0;
        let bestProb = -1;

        for (let i = 0; i < k; i++) {
          const optionKey = entries[i]![0];
          const p = finalProbsArr[i]!;
          probabilities[optionKey] = p;
          rawProbabilities[optionKey] = rawProbsArr[i]!;
          if (p > bestProb) {
            bestProb = p;
            bestIdx = i;
          }
        }

        const ans: ChoiceAnswer = {
          type: 'choice',
          choice: entries[bestIdx]![0],
          probabilities,
          rawProbabilities,
          confidence: computeConfidence(finalProbsArr),
        };
        answers[qKey] = ans;
      } else if (q.type === 'score') {
        const tempScore = resolveTemp('score');
        const sq = q as ScoreQuestion;
        const n = sq.criteria.length;
        const labels = buildScoreLabels(n);
        const suffix = buildScoreSuffix(this.chatFraming, sq, labels);
        const groups = labels.map((lbl) => this.getLabelTokenIds(lbl));

        const rawLogits = await this.evalSuffixWithKv(
          stateKv,
          stateTokens,
          suffix,
          groups,
        );
        const rawProbsArr = softmax(rawLogits, tempScore);

        let finalProbsArr = rawProbsArr;
        if (options.calibrate) {
          const prior = await this.getOrComputePriorLogits(suffix, groups);
          const debiased = applyPriorDebiasing(rawLogits, prior, options.priorAlpha);
          finalProbsArr = softmax(debiased, tempScore);
        }

        const { score, levelIndex } = computeOrdinalScore(finalProbsArr);
        const ans: ScoreAnswer = {
          type: 'score',
          score,
          levelIndex,
          legend: sq.criteria[levelIndex]!,
          probabilities: finalProbsArr,
          rawProbabilities: rawProbsArr,
          confidence: computeConfidence(finalProbsArr),
        };
        answers[qKey] = ans;
      }

      perQuestionMs[qKey] = Number((performance.now() - qStart).toFixed(2));
    }

    const questionsMs = performance.now() - questionsStart;

    // If caller bypassed cache, dispose this transient stateKV immediately
    if (options.bypassStateCache) {
      disposeTensors(stateKv);
    }

    const totalMs = performance.now() - totalStart;
    const metrics: DecideMetrics = {
      modelId: this.config.profile.modelId,
      backend: this.kind,
      device: this.config.device,
      prefillMs: Number(prefillMs.toFixed(2)),
      questionsMs: Number(questionsMs.toFixed(2)),
      totalMs: Number(totalMs.toFixed(2)),
      stateCacheHit,
      stateTokens,
      questionCount: questionEntries.length,
      perQuestionMs,
      calibrated: options.calibrate,
    };

    return { answers, metrics };
  }

  clearCache(): void {
    this.stateKvCache.clear();
    this.priorLogitCache.clear();
    if (this.emptyStateKv) {
      disposeTensors(this.emptyStateKv.kv);
      this.emptyStateKv = null;
    }
  }

  async dispose(): Promise<void> {
    this.clearCache();
    if (this.model?.dispose) {
      await this.model.dispose();
    }
    this.model = null;
    this.tokenizer = null;
  }
}
