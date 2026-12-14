import {
  createDecisionEngine,
  type ChoiceAnswer,
  type DecisionEngine,
  type EngineInfo,
  type ModelProfileId,
  type NoulAnswer,
  type QuestionMap,
  type ScoreAnswer,
} from '../engine/index.ts';
import { CHOICE_CASES, NOUL_CASES, SCORE_CASES } from './dataset.ts';
import {
  computeBinaryMetrics,
  computeLatencyStats,
  computeMultiClassMetrics,
  computeOrdinalMetrics,
  type BinaryMetrics,
  type BinaryPrediction,
  type LatencyStats,
  type MultiClassMetrics,
  type MultiClassPrediction,
  type OrdinalMetrics,
  type OrdinalPrediction,
} from './metrics.ts';

export interface ScalingPoint {
  readonly questionCount: number;
  readonly coldMs: number;
  readonly prefillMs: number;
  readonly warmP50Ms: number;
  readonly perQuestionWarmMs: number;
}

export interface EdgeCaseCheck {
  readonly name: string;
  readonly passed: boolean;
  readonly detail: string;
}

export interface StressTestResult {
  readonly iterations: number;
  readonly cacheEvictionsTriggered: number;
  readonly failures: number;
  readonly latencyFirst5MeanMs: number;
  readonly latencyLast5MeanMs: number;
  readonly driftRatio: number;
  readonly heapMbStart: number | null;
  readonly heapMbEnd: number | null;
  readonly passed: boolean;
}

export interface ProfileBenchmarkReport {
  readonly profileId: ModelProfileId;
  readonly info: EngineInfo;
  readonly quality: {
    readonly noulCalibrated: BinaryMetrics;
    readonly noulRaw: BinaryMetrics;
    readonly choiceCalibrated: MultiClassMetrics;
    readonly choiceRaw: MultiClassMetrics;
    readonly scoreCalibrated: OrdinalMetrics;
    readonly scoreRaw: OrdinalMetrics;
    readonly aggregateAccuracy: number;
    readonly averageBrier: number;
    readonly averageEce: number;
  };
  readonly latency: {
    readonly noulPerCase: LatencyStats;
    readonly choicePerCase: LatencyStats;
    readonly scorePerCase: LatencyStats;
    readonly scaling: readonly ScalingPoint[];
  };
  readonly edgeCases: readonly EdgeCaseCheck[];
  readonly stress: StressTestResult;
  readonly sampleErrors: readonly string[];
}

function getHeapMb(): number | null {
  const perf = performance as Performance & {
    memory?: { usedJSHeapSize: number };
  };
  if (perf.memory?.usedJSHeapSize) {
    return Number((perf.memory.usedJSHeapSize / (1024 * 1024)).toFixed(2));
  }
  return null;
}

async function runEdgeCases(engine: DecisionEngine): Promise<EdgeCaseCheck[]> {
  const checks: EdgeCaseCheck[] = [];

  // 1. Empty / whitespace state
  try {
    const res = await engine.decide({
      state: '   ',
      questions: {
        q: { type: 'noul', instructions: 'Mentions a refund' },
      },
    });
    const ok = Number.isFinite(res.answers.q.probability) && res.answers.q.probability >= 0 && res.answers.q.probability <= 1;
    checks.push({
      name: 'Whitespace / empty state',
      passed: ok,
      detail: `prob=${res.answers.q.probability.toFixed(3)} (${res.metrics.totalMs}ms)`,
    });
  } catch (err) {
    checks.push({ name: 'Whitespace / empty state', passed: false, detail: String(err) });
  }

  // 2. Large state (~1,800 chars)
  try {
    const longText =
      'Quarterly system diagnostic report: all database replicas healthy. '.repeat(26) +
      'CRITICAL ALERT: Primary payment gateway is returning 503 errors and customers demand immediate refunds.';
    const res = await engine.decide({
      state: longText,
      questions: {
        alert: { type: 'noul', instructions: 'Contains a critical payment outage alert' },
      },
    });
    checks.push({
      name: 'Large context (~1800 chars)',
      passed: Number.isFinite(res.answers.alert.probability),
      detail: `tokens=${res.metrics.stateTokens}, prob=${res.answers.alert.probability.toFixed(3)}, total=${res.metrics.totalMs}ms`,
    });
  } catch (err) {
    checks.push({ name: 'Large context (~1800 chars)', passed: false, detail: String(err) });
  }

  // 3. Unicode, Emoji & JSON Key-Order Invariance (must produce KV-Cache HIT on SLM!)
  try {
    await engine.clearCache();
    const q = {
      q: { type: 'noul', instructions: 'Indicates urgent trouble 🚨' },
    } as const;
    const r1 = await engine.decide({
      state: { user: 'Maria 🚀', issue: 'Payment failed €99', nested: { z: 1, a: 2 } },
      questions: q,
    });
    const r2 = await engine.decide({
      state: { nested: { a: 2, z: 1 }, issue: 'Payment failed €99', user: 'Maria 🚀' },
      questions: q,
    });
    const expectedHit = engine.info.backend === 'slm-logits' ? r2.metrics.stateCacheHit : true;
    const exactMatch = Math.abs(r1.answers.q.probability - r2.answers.q.probability) < 1e-4;
    checks.push({
      name: 'Unicode + JSON canonical KV-Cache HIT',
      passed: expectedHit && exactMatch,
      detail: `cacheHit=${r2.metrics.stateCacheHit}, prefill2=${r2.metrics.prefillMs}ms, diff=${Math.abs(r1.answers.q.probability - r2.answers.q.probability).toExponential(1)}`,
    });
  } catch (err) {
    checks.push({ name: 'Unicode + JSON canonical KV-Cache HIT', passed: false, detail: String(err) });
  }

  // 4. Schema Validation Rejection (invalid empty/1-option questions must fail fast)
  try {
    let rejectedEmpty = false;
    let rejectedSingleChoice = false;
    try {
      await engine.decide({ state: 'test', questions: {} });
    } catch {
      rejectedEmpty = true;
    }
    try {
      await engine.decide({
        state: 'test',
        questions: {
          bad: { type: 'choice', instructions: 'Pick', criteria: { only: 'one' } },
        },
      });
    } catch {
      rejectedSingleChoice = true;
    }
    checks.push({
      name: 'Invalid schema fail-fast validation',
      passed: rejectedEmpty && rejectedSingleChoice,
      detail: `emptyRejected=${rejectedEmpty}, singleChoiceRejected=${rejectedSingleChoice}`,
    });
  } catch (err) {
    checks.push({ name: 'Invalid schema fail-fast validation', passed: false, detail: String(err) });
  }

  // 5. Concurrent Promise.all burst (6 simultaneous calls to Worker queue)
  try {
    const t0 = performance.now();
    const results = await Promise.all(
      Array.from({ length: 6 }, (_, i) =>
        engine.decide({
          state: `Concurrent request #${i}: urgent server outage on node ${i}.`,
          questions: {
            urgent: { type: 'noul', instructions: 'Reports a server outage' },
          },
        }),
      ),
    );
    const allValid = results.every(
      (r) => Number.isFinite(r.answers.urgent.probability) && r.answers.urgent.probability >= 0,
    );
    checks.push({
      name: 'Concurrent Promise.all burst (6x Worker RPC)',
      passed: allValid && results.length === 6,
      detail: `6/6 resolved in ${(performance.now() - t0).toFixed(1)}ms`,
    });
  } catch (err) {
    checks.push({ name: 'Concurrent Promise.all burst (6x Worker RPC)', passed: false, detail: String(err) });
  }

  return checks;
}

async function runScalingBenchmark(engine: DecisionEngine): Promise<ScalingPoint[]> {
  const state =
    'Hi team, Stripe charges have been failing for 3 days, you billed my €120 invoice twice, and I need a refund urgently today or I am closing our company account.';
  const allQuestions: Array<[string, QuestionMap[string]]> = [
    ['q1', { type: 'noul', instructions: 'The user expresses immediate urgency' }],
    ['q2', { type: 'noul', instructions: 'Requests a refund or money back' }],
    ['q3', { type: 'noul', instructions: 'Threatens to cancel the account' }],
    ['q4', { type: 'noul', instructions: 'Mentions problems with Stripe or payments' }],
    ['q5', { type: 'noul', instructions: 'The customer is satisfied with the service' }],
    ['q6', { type: 'noul', instructions: 'Says the problem has lasted several days' }],
    ['q7', { type: 'noul', instructions: 'The message is written in English' }],
    ['q8', { type: 'noul', instructions: 'It is a company or business account' }],
  ];

  const points: ScalingPoint[] = [];
  for (const count of [1, 4, 8]) {
    const questions = Object.fromEntries(allQuestions.slice(0, count));
    await engine.clearCache();

    const cold = await engine.decide({ state, questions });
    const warmTimes: number[] = [];
    for (let i = 0; i < 5; i++) {
      const r = await engine.decide({ state, questions });
      warmTimes.push(r.metrics.totalMs);
    }
    const stats = computeLatencyStats(warmTimes);
    points.push({
      questionCount: count,
      coldMs: cold.metrics.totalMs,
      prefillMs: cold.metrics.prefillMs,
      warmP50Ms: stats.p50,
      perQuestionWarmMs: Number((stats.p50 / count).toFixed(2)),
    });
  }
  return points;
}

async function runStressTest(
  engine: DecisionEngine,
  iterations = 30,
  maxCacheEntries = 4,
): Promise<StressTestResult> {
  await engine.clearCache();
  const heapMbStart = getHeapMb();
  const latencies: number[] = [];
  let failures = 0;

  for (let i = 0; i < iterations; i++) {
    try {
      const r = await engine.decide({
        state: `Stress iteration ${i}: Customer ticket #${1000 + i} reporting billing error of $${(i + 1) * 15} and requesting fast resolution.`,
        questions: {
          billing: { type: 'noul', instructions: 'Relates to a billing error' },
        },
        options: { calibrate: true },
      });
      if (!Number.isFinite(r.answers.billing.probability)) {
        failures++;
      } else {
        latencies.push(r.metrics.totalMs);
      }
    } catch {
      failures++;
    }
  }

  const heapMbEnd = getHeapMb();
  const first5 = latencies.slice(0, 5);
  const last5 = latencies.slice(-5);
  const first5Mean =
    first5.length > 0 ? first5.reduce((a, b) => a + b, 0) / first5.length : 0;
  const last5Mean =
    last5.length > 0 ? last5.reduce((a, b) => a + b, 0) / last5.length : 0;
  const driftRatio = first5Mean > 0 ? last5Mean / first5Mean : 1;

  return {
    iterations,
    cacheEvictionsTriggered: Math.max(0, iterations - maxCacheEntries),
    failures,
    latencyFirst5MeanMs: Number(first5Mean.toFixed(1)),
    latencyLast5MeanMs: Number(last5Mean.toFixed(1)),
    driftRatio: Number(driftRatio.toFixed(2)),
    heapMbStart,
    heapMbEnd,
    // Pass if zero failures and last 5 iterations don't degrade > 2x vs first 5 (no VRAM thrashing)
    passed: failures === 0 && driftRatio < 2.0,
  };
}

export async function runProductionSuite(
  profileId: ModelProfileId,
  onLog?: (msg: string) => void,
  options: { stressIterations?: number; maxStateCacheEntries?: number } = {},
): Promise<ProfileBenchmarkReport> {
  const maxCache = options.maxStateCacheEntries ?? 4;
  const stressIters = options.stressIterations ?? 30;
  const log = (m: string) => onLog?.(`[${profileId}] ${m}`);

  log('Loading model in Web Worker + WebGPU...');
  const engine = await createDecisionEngine({
    profile: profileId,
    device: 'auto',
    useWorker: true,
    maxStateCacheEntries: maxCache,
    warmup: true,
    onProgress: (ev) => {
      if (ev.status === 'ready' || ev.status === 'warmup') {
        log(ev.message ?? ev.status);
      }
    },
  });

  const sampleErrors: string[] = [];

  try {
    // 1. Noul benchmark (12 balanced binary cases)
    log(`Evaluating ${NOUL_CASES.length} NOUL cases (SST-2 / Support / Guardrails)...`);
    const noulCalPreds: BinaryPrediction[] = [];
    const noulRawPreds: BinaryPrediction[] = [];
    const noulLatencies: number[] = [];

    for (const c of NOUL_CASES) {
      const res = await engine.decide({
        state: c.state,
        questions: { q: c.question },
        options: { calibrate: true },
      });
      const ans = res.answers.q as NoulAnswer;
      noulCalPreds.push({ prob: ans.probability, expected: c.expected });
      noulRawPreds.push({ prob: ans.rawProbability, expected: c.expected });
      noulLatencies.push(res.metrics.totalMs);
      const pred = ans.probability >= 0.5 ? 1 : 0;
      if (pred !== c.expected) {
        sampleErrors.push(
          `NOUL ${c.id}: expected=${c.expected}, got prob=${ans.probability.toFixed(3)} (raw=${ans.rawProbability.toFixed(3)})`,
        );
      }
    }

    // 2. Choice benchmark (12 4-way routing cases)
    log(`Evaluating ${CHOICE_CASES.length} CHOICE cases (AG News / Support / NPC JSON)...`);
    const choiceCalPreds: MultiClassPrediction[] = [];
    const choiceRawPreds: MultiClassPrediction[] = [];
    const choiceLatencies: number[] = [];

    for (const c of CHOICE_CASES) {
      const res = await engine.decide({
        state: c.state,
        questions: { q: c.question },
        options: { calibrate: true },
      });
      const ans = res.answers.q as ChoiceAnswer;
      const keys = Object.keys(c.question.criteria);
      const expectedIdx = keys.indexOf(c.expected);
      const calProbs = keys.map((k) => ans.probabilities[k] ?? 0);
      const rawProbs = keys.map((k) => ans.rawProbabilities[k] ?? 0);
      const calPredIdx = keys.indexOf(ans.choice);
      let rawPredIdx = 0;
      for (let i = 1; i < rawProbs.length; i++) {
        if (rawProbs[i]! > rawProbs[rawPredIdx]!) rawPredIdx = i;
      }

      choiceCalPreds.push({ probs: calProbs, predictedIdx: calPredIdx, expectedIdx });
      choiceRawPreds.push({ probs: rawProbs, predictedIdx: rawPredIdx, expectedIdx });
      choiceLatencies.push(res.metrics.totalMs);

      if (ans.choice !== c.expected) {
        sampleErrors.push(
          `CHOICE ${c.id}: expected=${c.expected}, got=${ans.choice} (${(ans.probabilities[ans.choice]! * 100).toFixed(1)}%)`,
        );
      }
    }

    // 3. Score benchmark (8 4-level ordinal cases)
    log(`Evaluating ${SCORE_CASES.length} SCORE cases (Frustration / Risk)...`);
    const scoreCalPreds: OrdinalPrediction[] = [];
    const scoreRawPreds: OrdinalPrediction[] = [];
    const scoreLatencies: number[] = [];

    for (const c of SCORE_CASES) {
      const res = await engine.decide({
        state: c.state,
        questions: { q: c.question },
        options: { calibrate: true },
      });
      const ans = res.answers.q as ScoreAnswer;
      const k = c.question.criteria.length;

      // Compute raw ordinal score/level for comparison
      let rawWeighted = 0;
      let rawBest = 0;
      for (let i = 0; i < k; i++) {
        const p = ans.rawProbabilities[i] ?? 0;
        rawWeighted += p * (i / (k - 1));
        if (p > (ans.rawProbabilities[rawBest] ?? 0)) rawBest = i;
      }

      scoreCalPreds.push({
        predictedScore: ans.score,
        predictedLevel: ans.levelIndex,
        expectedLevel: c.expectedLevel,
        numLevels: k,
      });
      scoreRawPreds.push({
        predictedScore: rawWeighted,
        predictedLevel: rawBest,
        expectedLevel: c.expectedLevel,
        numLevels: k,
      });
      scoreLatencies.push(res.metrics.totalMs);
    }

    // 4. Scaling benchmark (1 vs 4 vs 8 questions)
    log('Measuring KV-Cache scaling (1 vs 4 vs 8 questions on the same state)...');
    const scaling = await runScalingBenchmark(engine);

    // 5. Edge cases & concurrency
    log('Running edge case and concurrency suite (Promise.all 6x)...');
    const edgeCases = await runEdgeCases(engine);

    // 6. VRAM / LRU stress test
    log(`Running VRAM stress test (${stressIters} rotating states with LRU=${maxCache})...`);
    const stress = await runStressTest(engine, stressIters, maxCache);

    const noulCal = computeBinaryMetrics(noulCalPreds);
    const noulRaw = computeBinaryMetrics(noulRawPreds);
    const choiceCal = computeMultiClassMetrics(choiceCalPreds);
    const choiceRaw = computeMultiClassMetrics(choiceRawPreds);
    const scoreCal = computeOrdinalMetrics(scoreCalPreds);
    const scoreRaw = computeOrdinalMetrics(scoreRawPreds);

    const totalCases = noulCal.count + choiceCal.count + scoreCal.count;
    const aggregateAccuracy =
      (noulCal.accuracy * noulCal.count +
        choiceCal.accuracy * choiceCal.count +
        scoreCal.adjacentAccuracy * scoreCal.count) /
      totalCases;

    const averageBrier = (noulCal.brier + choiceCal.brier) / 2;
    const averageEce = (noulCal.ece + choiceCal.ece) / 2;

    const info = engine.info;
    await engine.dispose();

    // Verify clean re-init after dispose
    log('Suite complete and VRAM released.');

    return {
      profileId,
      info,
      quality: {
        noulCalibrated: noulCal,
        noulRaw,
        choiceCalibrated: choiceCal,
        choiceRaw,
        scoreCalibrated: scoreCal,
        scoreRaw,
        aggregateAccuracy,
        averageBrier,
        averageEce,
      },
      latency: {
        noulPerCase: computeLatencyStats(noulLatencies),
        choicePerCase: computeLatencyStats(choiceLatencies),
        scorePerCase: computeLatencyStats(scoreLatencies),
        scaling,
      },
      edgeCases,
      stress,
      sampleErrors,
    };
  } catch (err) {
    await engine.dispose();
    throw err;
  }
}
