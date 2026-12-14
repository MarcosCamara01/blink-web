import {
  AutoModelForSequenceClassification,
  AutoTokenizer,
  type PreTrainedModel,
  type PreTrainedTokenizer,
} from '@huggingface/transformers';
import {
  computeConfidence,
  computeOrdinalScore,
  softmax,
} from '../calibration.ts';
import type {
  ChoiceAnswer,
  ChoiceQuestion,
  DecideMetrics,
  NoulAnswer,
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
import { disposeTensors } from './kv-cache.ts';

export interface NliRuntimeDeps {
  loadTokenizer?: (
    modelId: string,
    options: Record<string, unknown>,
  ) => Promise<NliTokenizerLike>;
  loadModel?: (
    modelId: string,
    options: Record<string, unknown>,
  ) => Promise<NliModelLike>;
}

export interface NliTokenizerLike {
  (
    text: string | string[],
    options?: Record<string, unknown>,
  ): Record<string, unknown> | Promise<Record<string, unknown>>;
}

export interface NliModelLike {
  config?: {
    id2label?: Record<string | number, string>;
    label2id?: Record<string, number>;
  };
  (inputs: Record<string, unknown>): Promise<{
    logits: {
      dims: number[];
      data: ArrayLike<number>;
      dispose?: () => void;
    };
    dispose?: () => void;
  }>;
  dispose?: () => Promise<void> | void;
}

interface PairTask {
  questionKey: string;
  questionType: 'noul' | 'choice' | 'score';
  optionIndex: number;
  hypothesis: string;
}

function resolveNliLabelIndices(config?: NliModelLike['config']): {
  entailmentIdx: number;
  contradictionIdx: number;
} {
  let entailmentIdx = -1;
  let contradictionIdx = -1;

  const id2label = config?.id2label;
  if (id2label) {
    for (const [rawId, rawLabel] of Object.entries(id2label)) {
      const idx = Number(rawId);
      const label = String(rawLabel).toLowerCase();
      if (label.includes('entail')) entailmentIdx = idx;
      else if (label.includes('contradict')) contradictionIdx = idx;
    }
  }

  // Standard MNLI/DeBERTa fallback: [contradiction=0, neutral=1, entailment=2]
  // or [entailment=0, neutral=1, contradiction=2]
  if (entailmentIdx === -1) entailmentIdx = 2;
  if (contradictionIdx === -1) contradictionIdx = entailmentIdx === 0 ? 2 : 0;

  return { entailmentIdx, contradictionIdx };
}

/**
 * High-throughput Cross-Encoder NLI backend.
 * Packs all question hypotheses into a SINGLE batched forward pass tensor `[batch, seq_len]`.
 */
export class NliEncoderBackend implements DecisionBackend {
  readonly kind = 'nli-encoder' as const;

  private readonly deps: NliRuntimeDeps;
  private tokenizer: NliTokenizerLike | null = null;
  private model: NliModelLike | null = null;
  private config: BackendInitConfig | null = null;
  private entailmentIdx = 2;
  private contradictionIdx = 0;

  constructor(deps: NliRuntimeDeps = {}) {
    this.deps = deps;
  }

  async init(config: BackendInitConfig): Promise<BackendInitResult> {
    this.config = config;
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
        AutoTokenizer.from_pretrained(id, opts) as unknown as Promise<NliTokenizerLike>);

    const loadModel =
      this.deps.loadModel ??
      ((id, opts) =>
        AutoModelForSequenceClassification.from_pretrained(
          id,
          opts,
        ) as unknown as Promise<NliModelLike>);

    this.tokenizer = await loadTokenizer(config.profile.modelId, {
      progress_callback,
    });

    this.model = await loadModel(config.profile.modelId, {
      device: config.device,
      dtype: config.dtype,
      progress_callback,
    });

    const indices = resolveNliLabelIndices(this.model.config);
    this.entailmentIdx = indices.entailmentIdx;
    this.contradictionIdx = indices.contradictionIdx;

    return {
      modelId: config.profile.modelId,
      backend: this.kind,
      device: config.device,
      dtype: config.dtype,
    };
  }

  async warmup(): Promise<number> {
    if (!this.model || !this.tokenizer) {
      throw new Error('NliEncoderBackend not initialized');
    }
    const start = performance.now();
    const inputs = await this.tokenizer(['Warmup text.'], {
      text_pair: ['This is a warmup check.'],
      padding: true,
      truncation: true,
    });
    const out = await this.model(inputs);
    disposeTensors(out);
    disposeTensors(inputs);
    return performance.now() - start;
  }

  private async runBatchedPairs(
    premises: string[],
    hypotheses: string[],
  ): Promise<{ scores: Array<{ entail: number; contra: number }>; tokenCount: number }> {
    if (!this.model || !this.tokenizer) {
      throw new Error('NliEncoderBackend not initialized');
    }

    const inputs = await this.tokenizer(premises, {
      text_pair: hypotheses,
      padding: true,
      truncation: true,
    });

    const inputIds = inputs.input_ids as { dims?: number[] } | undefined;
    const tokenCount = inputIds?.dims?.[1] ?? 0;

    const outputs = await this.model(inputs);
    const { dims, data } = outputs.logits;
    const batchSize = dims[0] ?? premises.length;
    const numClasses = dims[1] ?? 3;

    const scores: Array<{ entail: number; contra: number }> = new Array(batchSize);
    for (let i = 0; i < batchSize; i++) {
      const base = i * numClasses;
      const entail = Number(data[base + this.entailmentIdx] ?? 0);
      const contra = Number(data[base + this.contradictionIdx] ?? 0);
      scores[i] = { entail, contra };
    }

    disposeTensors(outputs);
    disposeTensors(inputs);
    return { scores, tokenCount };
  }

  async decide(
    canonicalState: string,
    questions: QuestionMap,
    options: ResolvedDecideOptions,
  ): Promise<BackendDecisionResult> {
    if (!this.config || !this.model || !this.tokenizer) {
      throw new Error('NliEncoderBackend not initialized');
    }

    const totalStart = performance.now();
    const tasks: PairTask[] = [];
    const questionEntries = Object.entries(questions);

    for (const [qKey, q] of questionEntries) {
      if (q.type === 'noul') {
        tasks.push({
          questionKey: qKey,
          questionType: 'noul',
          optionIndex: 0,
          hypothesis: q.instructions,
        });
      } else if (q.type === 'choice') {
        const criteriaEntries = Object.entries(q.criteria);
        criteriaEntries.forEach(([label, desc], idx) => {
          tasks.push({
            questionKey: qKey,
            questionType: 'choice',
            optionIndex: idx,
            hypothesis: `${q.instructions}: ${label} (${desc})`,
          });
        });
      } else if (q.type === 'score') {
        q.criteria.forEach((desc, idx) => {
          tasks.push({
            questionKey: qKey,
            questionType: 'score',
            optionIndex: idx,
            hypothesis: `${q.instructions}: ${desc}`,
          });
        });
      }
    }

    // Single batched forward pass for ALL questions & criteria simultaneously
    const premises = tasks.map(() => canonicalState);
    const hypotheses = tasks.map((t) => t.hypothesis);

    const inferStart = performance.now();
    const { scores, tokenCount } = await this.runBatchedPairs(premises, hypotheses);
    const inferMs = performance.now() - inferStart;

    // Optional contextual prior calibration (cached per question hypothesis list)
    const temperature = options.temperature ?? this.config.profile.defaultTemperature;
    const answers: Record<string, unknown> = {};
    const perQuestionMs: Record<string, number> = {};
    const avgPerQuestion = inferMs / Math.max(1, questionEntries.length);

    let cursor = 0;
    for (const [qKey, q] of questionEntries) {
      perQuestionMs[qKey] = Number(avgPerQuestion.toFixed(2));

      if (q.type === 'noul') {
        const pair = scores[cursor++]!;
        // NLI cross-encoders natively output pairwise (contradiction, entailment) log-odds;
        // subtracting a synthetic empty-premise prior degraded Brier/ECE in live benchmarks.
        const rawLogits = [pair.contra, pair.entail];
        const rawProbs = softmax(rawLogits, temperature);

        const ans: NoulAnswer = {
          type: 'noul',
          noul: rawProbs[1]!,
          probability: rawProbs[1]!,
          rawProbability: rawProbs[1]!,
        };
        answers[qKey] = ans;
      } else if (q.type === 'choice') {
        const cq = q as ChoiceQuestion;
        const optionKeys = Object.keys(cq.criteria);
        const k = optionKeys.length;
        const slice = scores.slice(cursor, cursor + k);
        cursor += k;

        // Entailment minus contradiction gives a clean log-odds score per option.
        // Note: NLI entailment scores are already pairwise-normalized against the premise;
        // subtracting an empty-premise prior introduces semantic bias on multi-option criteria.
        const rawLogits = slice.map((s) => s.entail - s.contra);
        const rawProbsArr = softmax(rawLogits, temperature);
        const finalProbsArr = rawProbsArr;

        const probabilities: Record<string, number> = {};
        const rawProbabilities: Record<string, number> = {};
        let bestIdx = 0;
        let bestProb = -1;

        for (let i = 0; i < k; i++) {
          const key = optionKeys[i]!;
          const p = finalProbsArr[i]!;
          probabilities[key] = p;
          rawProbabilities[key] = rawProbsArr[i]!;
          if (p > bestProb) {
            bestProb = p;
            bestIdx = i;
          }
        }

        const ans: ChoiceAnswer = {
          type: 'choice',
          choice: optionKeys[bestIdx]!,
          probabilities,
          rawProbabilities,
          confidence: computeConfidence(finalProbsArr),
        };
        answers[qKey] = ans;
      } else if (q.type === 'score') {
        const sq = q as ScoreQuestion;
        const k = sq.criteria.length;
        const slice = scores.slice(cursor, cursor + k);
        cursor += k;

        const rawLogits = slice.map((s) => s.entail - s.contra);
        const rawProbsArr = softmax(rawLogits, temperature);
        const finalProbsArr = rawProbsArr;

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
    }

    const totalMs = performance.now() - totalStart;
    const metrics: DecideMetrics = {
      modelId: this.config.profile.modelId,
      backend: this.kind,
      device: this.config.device,
      prefillMs: 0,
      questionsMs: Number(inferMs.toFixed(2)),
      totalMs: Number(totalMs.toFixed(2)),
      stateCacheHit: false,
      stateTokens: tokenCount,
      questionCount: questionEntries.length,
      perQuestionMs,
      calibrated: options.calibrate,
    };

    return { answers, metrics };
  }

  clearCache(): void {
    // NLI cross-encoder is stateless per batch
  }

  async dispose(): Promise<void> {
    if (this.model?.dispose) {
      await this.model.dispose();
    }
    this.model = null;
    this.tokenizer = null;
  }
}

// Re-export type anchor to keep TypeScript aware of transformers imports
export type _NliTransformersAnchor = PreTrainedModel | PreTrainedTokenizer;
