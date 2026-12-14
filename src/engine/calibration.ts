import type { DecisionState, QuestionMap } from './types.ts';

/**
 * Numerically stable log-sum-exp over an array of log-weights / logits.
 */
export function logSumExp(values: readonly number[]): number {
  if (values.length === 0) return -Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (v > maxVal) maxVal = v;
  }
  if (!Number.isFinite(maxVal)) return maxVal;

  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += Math.exp(values[i]! - maxVal);
  }
  return maxVal + Math.log(sum);
}

/**
 * Numerically stable softmax with temperature scaling.
 */
export function softmax(
  logits: ArrayLike<number>,
  temperature = 1.0,
): number[] {
  const n = logits.length;
  if (n === 0) return [];
  const invTemp = 1 / Math.max(temperature, 1e-6);

  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const scaled = logits[i]! * invTemp;
    if (scaled > maxVal) maxVal = scaled;
  }

  const exps = new Array<number>(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i]! * invTemp - maxVal);
    exps[i] = e;
    sum += e;
  }

  if (sum <= 0 || !Number.isFinite(sum)) {
    const uniform = 1 / n;
    return exps.fill(uniform);
  }

  for (let i = 0; i < n; i++) {
    exps[i] = exps[i]! / sum;
  }
  return exps;
}

/**
 * Contextual calibration (prior debiasing): subtracts the empty-state prior logits
 * scaled by `alpha` so intrinsic token bias (e.g. model preferring "Yes" or "A") is removed.
 */
export function applyPriorDebiasing(
  logits: readonly number[],
  priorLogits: readonly number[],
  alpha = 0.85,
): number[] {
  if (logits.length !== priorLogits.length) {
    throw new Error(
      `Logits length (${logits.length}) does not match priorLogits length (${priorLogits.length})`,
    );
  }
  const clampedAlpha = Math.max(0, Math.min(1, alpha));
  const result = new Array<number>(logits.length);
  for (let i = 0; i < logits.length; i++) {
    result[i] = logits[i]! - clampedAlpha * priorLogits[i]!;
  }
  return result;
}

/**
 * Normalized entropy-based confidence score in [0, 1].
 * 1.0 = completely certain (one-hot distribution), 0.0 = maximum entropy (uniform).
 */
export function computeConfidence(probabilities: readonly number[]): number {
  const k = probabilities.length;
  if (k <= 1) return 1;

  let entropy = 0;
  for (let i = 0; i < k; i++) {
    const p = probabilities[i]!;
    if (p > 1e-12) {
      entropy -= p * Math.log(p);
    }
  }
  const maxEntropy = Math.log(k);
  const confidence = 1 - entropy / maxEntropy;
  return Math.max(0, Math.min(1, confidence));
}

/**
 * Computes the probability-weighted continuous ordinal score in [0, 1]
 * and the winning discrete level index.
 */
export function computeOrdinalScore(probabilities: readonly number[]): {
  score: number;
  levelIndex: number;
} {
  const k = probabilities.length;
  if (k === 0) return { score: 0, levelIndex: 0 };
  if (k === 1) return { score: 1, levelIndex: 0 };

  let weighted = 0;
  let bestIdx = 0;
  let bestProb = -1;

  for (let i = 0; i < k; i++) {
    const p = probabilities[i]!;
    weighted += p * (i / (k - 1));
    if (p > bestProb) {
      bestProb = p;
      bestIdx = i;
    }
  }

  return {
    score: Math.max(0, Math.min(1, weighted)),
    levelIndex: bestIdx,
  };
}

function sortJsonValue(value: unknown): unknown {
  if (value === null || typeof value !== 'object') {
    return value;
  }
  if (Array.isArray(value)) {
    return value.map(sortJsonValue);
  }
  const sorted: Record<string, unknown> = {};
  const keys = Object.keys(value as Record<string, unknown>).sort();
  for (const key of keys) {
    const v = (value as Record<string, unknown>)[key];
    if (v !== undefined) {
      sorted[key] = sortJsonValue(v);
    }
  }
  return sorted;
}

/**
 * Deterministic state serialization so structurally identical objects hit the same KV-cache entry.
 */
export function canonicalizeState(state: DecisionState): string {
  if (typeof state === 'string') {
    return state;
  }
  return JSON.stringify(sortJsonValue(state));
}

/**
 * Fast synchronous 64-bit FNV-1a (dual 32-bit lane) hash for cache keys.
 */
export function fastHash(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

/**
 * Validates question definitions before running inference.
 */
export function validateQuestions(questions: QuestionMap): void {
  const entries = Object.entries(questions);
  if (entries.length === 0) {
    throw new Error('At least one question must be provided.');
  }
  for (const [name, q] of entries) {
    const hasNoulCriteria =
      q.type === 'noul' &&
      Boolean(q.criteria?.true?.trim() || q.criteria?.false?.trim());
    if ((!q.instructions || q.instructions.trim().length === 0) && !hasNoulCriteria) {
      throw new Error(`Question "${name}" must have non-empty instructions.`);
    }
    if (q.type === 'choice') {
      const keys = Object.keys(q.criteria);
      if (keys.length < 2 || keys.length > 255) {
        throw new Error(
          `Choice question "${name}" must define between 2 and 255 criteria options (got ${keys.length}).`,
        );
      }
    } else if (q.type === 'score') {
      if (q.criteria.length < 2 || q.criteria.length > 10) {
        throw new Error(
          `Score question "${name}" must define between 2 and 10 rubric levels (got ${q.criteria.length}).`,
        );
      }
    }
  }
}
