import { useEffect, useState } from 'preact/hooks';
import type { ModelProfileId } from '../engine/index.ts';
import { runProductionSuite, type ProfileBenchmarkReport } from '../bench/runner.ts';

type BenchState = 'idle' | 'running' | 'done' | 'error';

const PROFILES: ReadonlyArray<{ id: ModelProfileId; label: string; note: string }> = [
  {
    id: 'blink-native-10mb',
    label: 'Blink Native · 9–10 MiB (included)',
    note: 'Bundled directly with this site. Recommended default.',
  },
  {
    id: 'blink-native-v2',
    label: 'Blink Native v2 · <= 15 MB (self-hosted weights)',
    note: 'Requires public/models/blink-native-v2 weights when running locally.',
  },
  {
    id: 'blink-v3',
    label: 'blink-v3 · 160–171 MiB (self-hosted weights)',
    note: 'Reference 10.4 ms model. Requires local public/models/blink-v3 weights.',
  },
];

export default function BenchApp() {
  const [profile, setProfile] = useState<ModelProfileId>('blink-native-10mb');
  const [state, setState] = useState<BenchState>('idle');
  const [statusText, setStatusText] = useState<string>('Ready to run local benchmark.');
  const [logs, setLogs] = useState<string[]>([]);
  const [report, setReport] = useState<ProfileBenchmarkReport | null>(null);
  const [runtimeLine, setRuntimeLine] = useState<string>('');
  const [userAgent, setUserAgent] = useState<string>('');

  useEffect(() => {
    setUserAgent(navigator.userAgent);
  }, []);

  async function runBenchmark() {
    if (state === 'running') return;
    setState('running');
    setStatusText(`Running ${profile}…`);
    setLogs([]);
    setReport(null);
    setRuntimeLine('');

    const appendLog = (line: string) => {
      const stamped = `${new Date().toISOString().slice(11, 23)} ${line}`;
      setLogs((prev) => [...prev, stamped]);
    };

    try {
      const result = await runProductionSuite(profile, appendLog);
      let device = 'CPU · WebAssembly';
      if (result.info.device === 'webgpu') {
        const gpuNav = navigator as Navigator & {
          gpu?: {
            requestAdapter: () => Promise<{
              info?: { description?: string; vendor?: string; architecture?: string };
            } | null>;
          };
        };
        const adapter = await gpuNav.gpu?.requestAdapter().catch(() => null);
        const info = adapter?.info;
        const desc =
          info?.description ||
          [info?.vendor, info?.architecture].filter(Boolean).join(' ') ||
          'GPU details unavailable';
        device = `WebGPU · ${desc}`;
      }

      setRuntimeLine(
        `${device} · Model load ${result.info.loadMs} ms · Warmup ${result.info.warmupMs} ms`,
      );
      setReport(result);
      setState('done');
      setStatusText(`Done · ${profile}`);
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      appendLog(`ERROR: ${msg}`);
      setState('error');
      setStatusText(
        msg.includes('GatherBlockQuantized')
          ? 'This runtime cannot load the selected model. Try a browser with WebGPU enabled.'
          : `Benchmark failed: ${msg}`,
      );
    }
  }

  const selectedMeta = PROFILES.find((p) => p.id === profile);
  const edgeFailures = report ? report.edgeCases.filter((c) => !c.passed).length : 0;

  return (
    <div class="space-y-8">
      <section
        aria-label="Local benchmark"
        class="rounded-lg border border-[var(--line)] bg-white p-6 sm:p-9"
      >
        <div class="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
          <div class="flex-1">
            <label for="profile" class="block text-sm font-semibold text-[var(--ink)]">
              Model profile
            </label>
            <select
              id="profile"
              disabled={state === 'running'}
              value={profile}
              onChange={(e) => setProfile((e.currentTarget as HTMLSelectElement).value as ModelProfileId)}
              class="mt-2 w-full max-w-md rounded-md border border-[var(--line)] bg-[var(--well)] px-3.5 py-2.5 text-[15px] text-[var(--ink)] focus-visible:outline-[var(--violet)]"
            >
              {PROFILES.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
            {selectedMeta && (
              <p class="mt-2 text-sm text-[var(--ink3)]">{selectedMeta.note}</p>
            )}
          </div>

          <button
            id="run"
            type="button"
            disabled={state === 'running'}
            onClick={runBenchmark}
            class="pill pill-dark"
          >
            {state === 'running'
              ? 'Running…'
              : state === 'done'
                ? 'Run again'
                : state === 'error'
                  ? 'Retry benchmark'
                  : 'Run benchmark'}
          </button>
        </div>

        <div
          id="bench-status"
          role="status"
          data-state={state}
          class={`mt-5 text-[15px] font-medium ${
            state === 'error'
              ? 'text-[#9c2a0a]'
              : state === 'done'
                ? 'text-[#5324c6]'
                : 'text-[var(--ink2)]'
          }`}
        >
          {statusText}
        </div>

        {report && (
          <div id="results" class="mt-8 border-t border-[var(--line)] pt-6">
            <p id="runtime" class="font-mono text-sm text-[var(--ink2)]">
              {runtimeLine}
            </p>

            <div class="mt-6 overflow-x-auto">
              <table class="w-full border-collapse text-right text-[15px] tabular-nums">
                <caption class="mb-3 text-left text-sm font-semibold text-[var(--ink)]">
                  Inference time in milliseconds
                </caption>
                <thead>
                  <tr class="border-b border-[var(--line)] text-xs font-semibold uppercase tracking-wide text-[var(--ink3)]">
                    <th class="py-2.5 text-left">Questions</th>
                    <th class="py-2.5">Cold</th>
                    <th class="py-2.5">Warm</th>
                    <th class="py-2.5">Warm / question</th>
                  </tr>
                </thead>
                <tbody>
                  {report.latency.scaling.map((point) => (
                    <tr key={point.questionCount} class="border-b border-[var(--soft)]">
                      <td class="py-3 text-left font-medium">{point.questionCount}</td>
                      <td class="py-3 font-mono">{point.coldMs.toFixed(2)}</td>
                      <td class="py-3 font-mono">{point.warmP50Ms.toFixed(2)}</td>
                      <td class="py-3 font-mono font-semibold text-[#5324c6]">
                        {point.perQuestionWarmMs.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p class="mt-4 text-xs leading-relaxed text-[var(--ink3)]">
              Cold includes reading the message after clearing the input cache. Warm is the median
              of five repeats with the same message. Both exclude model loading and warmup.
            </p>

            <p id="checks" class="mt-5 text-sm text-[var(--ink2)]">
              {edgeFailures} of {report.edgeCases.length} edge checks failed. Stress test{' '}
              {report.stress.passed ? 'passed' : 'failed'} with {report.stress.failures} failures in{' '}
              {report.stress.iterations} runs. Aggregate accuracy:{' '}
              <strong>{(report.quality.aggregateAccuracy * 100).toFixed(1)}%</strong>.
            </p>

            <details class="mt-6 border-t border-[var(--line)] pt-4">
              <summary class="cursor-pointer text-sm font-semibold text-[var(--ink)]">
                Full JSON report
              </summary>
              <pre
                id="report"
                class="mt-3 max-h-96 overflow-auto rounded-md bg-[var(--well)] p-4 font-mono text-xs text-[var(--ink2)]"
              >
                {JSON.stringify(report, null, 2)}
              </pre>
            </details>
          </div>
        )}

        {userAgent && (
          <p class="mt-6 border-t border-[var(--soft)] pt-4 font-mono text-xs text-[var(--ink3)]">
            {userAgent}
          </p>
        )}
      </section>

      <details open class="rounded-lg border border-[var(--line)] bg-white p-6">
        <summary class="cursor-pointer text-sm font-semibold text-[var(--ink)]">Run log</summary>
        <pre
          id="bench-log"
          class="mt-3 min-h-20 whitespace-pre-wrap font-mono text-xs leading-relaxed text-[var(--ink2)]"
        >
          {logs.length > 0 ? logs.join('\n') : 'No runs yet. Click “Run benchmark” above.'}
        </pre>
      </details>
    </div>
  );
}
