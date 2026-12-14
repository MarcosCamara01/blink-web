import { useState } from 'preact/hooks';
import { BENCHMARKS, EVAL_MODELS } from '../data/blink-data';

const COLS = [
  ['blind3', 'Blind-3', 1],
  ['all14', 'All-14', 1],
  ['ece15', 'ECE-15', -1],
  ['flipRate', 'Flip-rate', -1],
] as const;

const MODEL_ORDER = [
  'blink-v3',
  'blink-v2-pro',
  'blink-v2-nano',
  'qwen3-0.6b-base',
  'lfm2-350m-base',
  'gemma3-270m-base',
] as const;

const SHORT_NAMES: Record<string, string> = {
  'blink-v3': 'blink-v3',
  'blink-v2-pro': 'v2-pro',
  'blink-v2-nano': 'v2-nano',
  'qwen3-0.6b-base': 'qwen3 base',
  'lfm2-350m-base': 'lfm2 base',
  'gemma3-270m-base': 'gemma3 base',
};

const BEST_BY_COL = Object.fromEntries(
  COLS.map(([key, , dir]) => [
    key,
    EVAL_MODELS.reduce((best, model) =>
      dir > 0 ? (model[key] > best[key] ? model : best) : model[key] < best[key] ? model : best,
    ).id,
  ]),
);

type SplitFilter = 'all' | 'blind' | 'open';

export default function Benchmarks() {
  const [open, setOpen] = useState(false);
  const [split, setSplit] = useState<SplitFilter>('all');
  const [selectedModels, setSelectedModels] = useState<Set<string>>(
    () => new Set(['blink-v3', 'blink-v2-pro', 'qwen3-0.6b-base']),
  );

  function toggleModel(id: string) {
    setSelectedModels((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const visibleBenchmarks = BENCHMARKS.filter((b) => split === 'all' || b.split === split);

  return (
    <section class="section wrap" id="benchmarks" aria-labelledby="bench-h">
      <h2 class="big" id="bench-h">
        Model evaluations
      </h2>
      <p class="lede">
        Blind-3 (ANLI R3, SIB-200 ES, SIB-200 EN, n = 758) stayed sealed until final evaluation.
        All-14 covers n = 4685 items. Untrained base models are shown in gray for comparison.
      </p>

      <div class="strip" id="strip">
        <div class="st-head" aria-hidden="true">
          <span>Model</span>
          <span>
            Blind-3<small>accuracy, higher is better</small>
          </span>
          <span>
            All-14<small>accuracy, higher is better</small>
          </span>
          <span>
            ECE-15<small>calibration error, lower is better</small>
          </span>
          <span>
            Flip-rate<small>order sensitivity, lower is better</small>
          </span>
        </div>
        <div id="stripRows">
          {EVAL_MODELS.map((m, i) => (
            <div
              key={m.id}
              class={`st-row${m.base ? ' base' : ''}${m.id === 'blink-v3' ? ' v3' : ''}`}
              style={{ '--i': i } as Record<string, number>}
            >
              <div class="st-name">
                <b>{m.id}</b>
                <small>
                  {m.size} MB{m.base ? ' · untrained base model' : ''}
                </small>
              </div>
              {COLS.map(([k, lab]) => (
                <div key={k} class={`st-c${BEST_BY_COL[k] === m.id ? ' best' : ''}`}>
                  <span class="lab">{lab}</span> {m[k]}
                  <small>%</small>
                </div>
              ))}
            </div>
          ))}
        </div>
      </div>

      <div class="candid">
        <article class="cn" data-reveal>
          <h3>All-14 accuracy</h3>
          <div class="cn-big">
            <b>60.74%</b>
            <span>vs 58.78%</span>
          </div>
          <p>blink-v2-pro outperforms blink-v3 across the full set of 14 benchmarks.</p>
        </article>
        <article class="cn" data-reveal>
          <h3>Calibration error</h3>
          <div class="cn-big">
            <b>13.03%</b>
            <span>vs 17.57%</span>
          </div>
          <p>
            blink-v2-pro has the lower ECE-15 error. <span class="nw">blink-v3</span> trades some
            calibration for Blind-3 accuracy and the lowest flip-rate.
          </p>
        </article>
        <article class="cn" data-reveal>
          <h3>MMLU-Pro accuracy</h3>
          <div class="cn-big">
            <b>13.0%</b>
            <span>blink-v3, 10-way</span>
          </div>
          <p>
            Small models that make fast judgments are not knowledge engines. We show the miss
            instead of hiding it.
          </p>
        </article>
      </div>

      <div class="disc">
        <button
          class="pill pill-line"
          id="discBtn"
          type="button"
          aria-expanded={open}
          aria-controls="allb"
          onClick={() => setOpen((v) => !v)}
        >
          <span>{open ? 'Hide benchmark breakdown' : 'Show every benchmark'}</span>
          <svg class="chev" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <path
              d="M3 5l4 4 4-4"
              fill="none"
              stroke="currentColor"
              stroke-width="1.8"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
        </button>
      </div>

      {open && (
        <div class="card" id="allb">
          <div class="bl-ctl">
            <div class="grp" role="group" aria-label="Models to show">
              <span>Models</span>
              {MODEL_ORDER.map((m) => (
                <button
                  key={m}
                  type="button"
                  class="tchip"
                  data-m={m}
                  aria-pressed={selectedModels.has(m)}
                  onClick={() => toggleModel(m)}
                >
                  <i />
                  {m}
                </button>
              ))}
            </div>
            <div class="grp" role="group" aria-label="Benchmark split">
              <span>Split</span>
              {(
                [
                  ['all', 'All 14'],
                  ['blind', 'Blind-3'],
                  ['open', 'Open-11'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  class="tchip"
                  aria-pressed={split === key}
                  onClick={() => setSplit(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div class="bl-ax">
            <div />
            <div class="scale" data-axis aria-hidden="true">
              <span style={{ left: '0%' }}>0%</span>
              <span style={{ left: '25%' }}>25%</span>
              <span style={{ left: '50%' }}>50%</span>
              <span style={{ left: '75%' }}>75%</span>
              <span style={{ left: '100%' }}>100%</span>
            </div>
          </div>

          <div id="blList">
            {visibleBenchmarks.map((b) => (
              <div key={b.id} class="bl-row" data-split={b.split}>
                <div class="bl-meta">
                  <b>{b.name}</b>
                  <span>
                    <code>{b.prim}</code> · {b.lang} · n = {b.n}
                    {b.split === 'blind' ? ' · sealed' : ''}
                  </span>
                </div>
                <div class="bl-plot">
                  {MODEL_ORDER.filter((m) => selectedModels.has(m)).map((m) => {
                    const [acc, lo, hi] = b.r[m]!;
                    return (
                      <div
                        key={m}
                        class={`bl-sub${m.endsWith('-base') ? ' base' : ''}`}
                        data-m={m}
                      >
                        <div class="bl-line">
                          <span
                            class="wh"
                            style={{ left: `${lo}%`, width: `${(hi - lo).toFixed(2)}%` }}
                          />
                          <span class="pt" style={{ left: `${acc}%` }} />
                        </div>
                        <span class="bl-val">
                          <span class="mn">{SHORT_NAMES[m]}</span> {acc}%{' '}
                          <em>
                            [{lo}, {hi}]
                          </em>
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          <p class="lane-note">
            Accuracy with 95% Wilson confidence intervals. Base models are untrained and shown in
            gray.
          </p>
        </div>
      )}

      <div class="ethos">
        <div class="eth" data-reveal>
          <b>Frozen T*</b>
          <p>Temperature fixed before evaluation and never re-tuned on test. blink-v3: T* = 1.3148.</p>
        </div>
        <div class="eth" data-reveal>
          <b>Sealed blind set</b>
          <p>Blind-3 was opened only at final evaluation, n = 758.</p>
        </div>
        <div class="eth" data-reveal>
          <b>13-gram overlap = 0</b>
          <p>blink-v3 trained on 0% standard benchmarks.</p>
        </div>
        <div class="eth" data-reveal>
          <b>Scored as shipped</b>
          <p>
            Final quantized .onnx weights, 95% Wilson intervals, exact prompt and logSumExp parity
            with the engine.
          </p>
        </div>
      </div>
    </section>
  );
}
