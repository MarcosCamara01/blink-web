export interface BinaryPrediction {
  readonly prob: number; // predicted P(y = 1) in [0, 1]
  readonly expected: 0 | 1;
}

export interface MultiClassPrediction {
  readonly probs: readonly number[];
  readonly predictedIdx: number;
  readonly expectedIdx: number;
}

export interface OrdinalPrediction {
  readonly predictedScore: number; // continuous 0..1
  readonly predictedLevel: number;
  readonly expectedLevel: number;
  readonly numLevels: number;
}

export interface BinaryMetrics {
  readonly count: number;
  readonly accuracy: number;
  readonly precision: number;
  readonly recall: number;
  readonly f1: number;
  readonly brier: number;
  readonly ece: number;
}

export interface MultiClassMetrics {
  readonly count: number;
  readonly accuracy: number;
  readonly brier: number;
  readonly ece: number;
}

export interface OrdinalMetrics {
  readonly count: number;
  readonly mae: number;
  readonly exactAccuracy: number;
  readonly adjacentAccuracy: number;
}

export interface LatencyStats {
  readonly min: number;
  readonly p50: number;
  readonly p95: number;
  readonly max: number;
  readonly mean: number;
}

export function computeEce(
  confidenceCorrectPairs: ReadonlyArray<{ confidence: number; correct: 0 | 1 }>,
  numBins = 10,
): number {
  const n = confidenceCorrectPairs.length;
  if (n === 0) return 0;

  const binTotals = new Array<number>(numBins).fill(0);
  const binConfSum = new Array<number>(numBins).fill(0);
  const binAccSum = new Array<number>(numBins).fill(0);

  for (const item of confidenceCorrectPairs) {
    const c = Math.max(0, Math.min(1, item.confidence));
    const idx = Math.min(numBins - 1, Math.floor(c * numBins));
    binTotals[idx]! += 1;
    binConfSum[idx]! += c;
    binAccSum[idx]! += item.correct;
  }

  let ece = 0;
  for (let b = 0; b < numBins; b++) {
    const count = binTotals[b]!;
    if (count > 0) {
      const avgConf = binConfSum[b]! / count;
      const avgAcc = binAccSum[b]! / count;
      ece += (count / n) * Math.abs(avgAcc - avgConf);
    }
  }
  return ece;
}

export function computeBinaryMetrics(
  predictions: readonly BinaryPrediction[],
  threshold = 0.5,
): BinaryMetrics {
  const n = predictions.length;
  if (n === 0) {
    return { count: 0, accuracy: 0, precision: 0, recall: 0, f1: 0, brier: 0, ece: 0 };
  }

  let tp = 0;
  let fp = 0;
  let fn = 0;
  let correct = 0;
  let brierSum = 0;
  const ecePairs: Array<{ confidence: number; correct: 0 | 1 }> = [];

  for (const p of predictions) {
    const pred: 0 | 1 = p.prob >= threshold ? 1 : 0;
    const isCorrect: 0 | 1 = pred === p.expected ? 1 : 0;
    if (isCorrect) correct++;
    if (pred === 1 && p.expected === 1) tp++;
    if (pred === 1 && p.expected === 0) fp++;
    if (pred === 0 && p.expected === 1) fn++;

    const diff = p.prob - p.expected;
    brierSum += diff * diff;

    // Confidence in the predicted class
    const conf = pred === 1 ? p.prob : 1 - p.prob;
    ecePairs.push({ confidence: conf, correct: isCorrect });
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    count: n,
    accuracy: correct / n,
    precision,
    recall,
    f1,
    brier: brierSum / n,
    ece: computeEce(ecePairs, 10),
  };
}

export function computeMultiClassMetrics(
  predictions: readonly MultiClassPrediction[],
): MultiClassMetrics {
  const n = predictions.length;
  if (n === 0) {
    return { count: 0, accuracy: 0, brier: 0, ece: 0 };
  }

  let correct = 0;
  let brierSum = 0;
  const ecePairs: Array<{ confidence: number; correct: 0 | 1 }> = [];

  for (const p of predictions) {
    const isCorrect: 0 | 1 = p.predictedIdx === p.expectedIdx ? 1 : 0;
    if (isCorrect) correct++;

    let rowBrier = 0;
    for (let k = 0; k < p.probs.length; k++) {
      const y = k === p.expectedIdx ? 1 : 0;
      const diff = (p.probs[k] ?? 0) - y;
      rowBrier += diff * diff;
    }
    // Normalized multi-class Brier score in [0, 2], divided by 2 -> [0, 1] (matches standard scaling)
    brierSum += rowBrier / 2;

    const topProb = p.probs[p.predictedIdx] ?? 0;
    ecePairs.push({ confidence: topProb, correct: isCorrect });
  }

  return {
    count: n,
    accuracy: correct / n,
    brier: brierSum / n,
    ece: computeEce(ecePairs, 10),
  };
}

export function computeOrdinalMetrics(
  predictions: readonly OrdinalPrediction[],
): OrdinalMetrics {
  const n = predictions.length;
  if (n === 0) {
    return { count: 0, mae: 0, exactAccuracy: 0, adjacentAccuracy: 0 };
  }

  let maeSum = 0;
  let exact = 0;
  let adjacent = 0;

  for (const p of predictions) {
    const expectedNorm =
      p.numLevels > 1 ? p.expectedLevel / (p.numLevels - 1) : 0;
    maeSum += Math.abs(p.predictedScore - expectedNorm);
    const levelDiff = Math.abs(p.predictedLevel - p.expectedLevel);
    if (levelDiff === 0) exact++;
    if (levelDiff <= 1) adjacent++;
  }

  return {
    count: n,
    mae: maeSum / n,
    exactAccuracy: exact / n,
    adjacentAccuracy: adjacent / n,
  };
}

export function computeLatencyStats(values: readonly number[]): LatencyStats {
  if (values.length === 0) {
    return { min: 0, p50: 0, p95: 0, max: 0, mean: 0 };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const sum = sorted.reduce((a, b) => a + b, 0);
  const pick = (q: number) =>
    sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))]!;
  return {
    min: Number(sorted[0]!.toFixed(2)),
    p50: Number(pick(0.5).toFixed(2)),
    p95: Number(pick(0.95).toFixed(2)),
    max: Number(sorted[sorted.length - 1]!.toFixed(2)),
    mean: Number((sum / sorted.length).toFixed(2)),
  };
}
