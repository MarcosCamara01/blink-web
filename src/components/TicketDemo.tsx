import { useEffect, useRef, useState } from 'preact/hooks';
import { createDecisionEngine } from '../engine/client.ts';
import type { DecisionEngine } from '../engine/types.ts';
import '../styles/demo.css';

const SAMPLES = [
  ['Payment', 'I was charged twice for my subscription. Can you refund the duplicate payment?'],
  ['App crash', 'The app crashes every time I open a file after the latest update.'],
  ['Sign-in', 'I forgot my password and the reset email never arrived. I can’t log in.'],
] as const;

const QUESTIONS = {
  team: {
    type: 'choice',
    instructions: 'Which support team should handle this ticket?',
    criteria: {
      Billing: 'Payment, card, billing, refund, duplicate charge, invoice',
      'Technical support': 'Software, crash, app, error, bug',
      'Account access': 'Account, password, login, reset, sign in',
    },
  },
} as const;

type TeamKey = keyof typeof QUESTIONS.team.criteria;
type Phase = 'idle' | 'loading' | 'running' | 'done' | 'error';

interface ResultState {
  input: string;
  summary: string;
  winner: TeamKey;
  probabilities: Record<TeamKey, number>;
}

const TEAMS = Object.keys(QUESTIONS.team.criteria) as TeamKey[];

export default function TicketDemo() {
  const [text, setText] = useState<string>(SAMPLES[0][1]);
  const [phase, setPhase] = useState<Phase>('idle');
  const [statusMessage, setStatusMessage] = useState<string>(
    'Run Blink to see the probabilities on this device.',
  );
  const [loadProgress, setLoadProgress] = useState<number>(0);
  const [result, setResult] = useState<ResultState | null>(null);
  const [instantResult, setInstantResult] = useState<boolean>(false);

  const engineRef = useRef<DecisionEngine | undefined>(undefined);
  const markerRef = useRef<HTMLSpanElement>(null);
  const sampleRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const trimmed = text.trim();
  const busy = phase === 'loading' || phase === 'running';
  const stale = result !== null && result.input !== trimmed;
  const activeSampleIndex = SAMPLES.findIndex(([, sampleText]) => text === sampleText);

  useEffect(() => {
    const marker = markerRef.current;
    if (!marker) return;

    const updateMarker = () => {
      const selected = activeSampleIndex >= 0 ? sampleRefs.current[activeSampleIndex] : null;
      marker.classList.toggle('selected', Boolean(selected));
      if (!selected) return;
      const { offsetLeft: left, offsetTop: top, offsetWidth: width, offsetHeight: height } =
        selected;
      marker.style.clipPath = `inset(${top}px calc(100% - ${left + width}px) calc(100% - ${top + height}px) ${left}px round 4px)`;
    };

    updateMarker();
    const ro = new ResizeObserver(updateMarker);
    ro.observe(marker);
    for (const btn of sampleRefs.current) {
      if (btn) ro.observe(btn);
    }
    return () => ro.disconnect();
  }, [activeSampleIndex]);

  useEffect(() => {
    return () => {
      void engineRef.current?.dispose().catch(() => {});
      engineRef.current = undefined;
    };
  }, []);

  function handleTextChange(nextValue: string) {
    setText(nextValue);
    const nextTrimmed = nextValue.trim();
    if (result && result.input === nextTrimmed) {
      setPhase('done');
      setStatusMessage(result.summary);
    } else {
      setPhase('idle');
      setStatusMessage(
        nextTrimmed
          ? 'Run Blink to see the probabilities on this device.'
          : 'Enter a message or choose an example.',
      );
    }
  }

  async function classify(device: 'auto' | 'wasm') {
    if (!engineRef.current) {
      setPhase('loading');
      setLoadProgress(0);
      setStatusMessage(
        device === 'wasm' ? 'Loading the CPU model…' : 'Loading Blink Native…',
      );
      engineRef.current = await createDecisionEngine({
        profile: 'blink-native-10mb',
        device,
        onProgress(event) {
          if (event.status === 'warmup') {
            setStatusMessage('Preparing the model…');
          }
          if (
            event.file?.endsWith('.onnx') &&
            event.loaded !== undefined &&
            event.total &&
            event.total > 0
          ) {
            const fraction = Math.min(1, Math.max(0, event.loaded / event.total));
            setLoadProgress(fraction);
            setStatusMessage(`Loading weights · ${Math.round(fraction * 100)}%`);
          }
        },
      });
    }

    setPhase('running');
    setLoadProgress(0);
    setStatusMessage('Classifying on this device…');

    const {
      answers: { team },
      metrics,
    } = await engineRef.current.decide({
      state: trimmed,
      questions: QUESTIONS,
      options: { calibrate: true, priorAlpha: 1 },
    });

    if (TEAMS.some((key) => !Number.isFinite(team.probabilities[key]))) {
      throw new Error('Invalid model probability');
    }

    const backend = metrics.device === 'webgpu' ? 'WebGPU' : 'WASM';
    const setupMs = (engineRef.current.info.loadMs + engineRef.current.info.warmupMs).toFixed(0);
    const summary = `${team.choice} · ${metrics.totalMs.toFixed(1)} ms inference · ${backend} · ${setupMs} ms setup`;

    setResult({
      input: trimmed,
      summary,
      winner: team.choice as TeamKey,
      probabilities: {
        Billing: team.probabilities.Billing,
        'Technical support': team.probabilities['Technical support'],
        'Account access': team.probabilities['Account access'],
      },
    });
    setPhase('done');
    setStatusMessage(summary);
  }

  async function handleSubmit(event: Event) {
    event.preventDefault();
    if (busy || !trimmed) return;
    setInstantResult(document.documentElement.classList.contains('keyboard'));

    for (const device of ['auto', 'wasm'] as const) {
      try {
        await classify(device);
        return;
      } catch (error) {
        const failedDevice = engineRef.current?.info.device;
        await engineRef.current?.dispose().catch(() => {});
        engineRef.current = undefined;
        if (failedDevice === 'wasm' || device === 'wasm' || !('gpu' in navigator)) {
          console.error('Blink classification failed', error);
          setPhase('error');
          setLoadProgress(0);
          setStatusMessage(
            String(error).includes('GatherBlockQuantized')
              ? 'This browser cannot run the CPU model. Try a browser with WebGPU enabled.'
              : 'Blink could not run locally. Check your connection and try again with WebGPU enabled.',
          );
          return;
        }
      }
    }
  }

  const submitText = phase === 'error' ? 'Try again' : 'Classify ticket';

  return (
    <section class="wrap" id="play" aria-labelledby="play-heading">
      <div class="play-heading">
        <h2 class="big" id="play-heading">
          Try Blink Native
        </h2>
        <p>Edit a support request to see how the model routes it to a team.</p>
      </div>

      <form
        data-phase={phase}
        class={`${stale ? 'previous' : ''} ${instantResult ? 'instant-result' : ''}`.trim()}
        onSubmit={handleSubmit}
      >
        <div class="ticket-input">
          <label for="ticket">Customer message</label>
          <textarea
            id="ticket"
            required
            maxLength={600}
            rows={3}
            readOnly={busy}
            placeholder="Type a support request…"
            value={text}
            onInput={(e) => handleTextChange((e.currentTarget as HTMLTextAreaElement).value)}
          />

          <div class="ticket-examples" role="group" aria-label="Example messages">
            <span class="sample-marker" aria-hidden="true" ref={markerRef} />
            {SAMPLES.map(([label, sampleText], index) => (
              <button
                key={label}
                type="button"
                data-sample={index}
                disabled={busy}
                aria-pressed={index === activeSampleIndex}
                ref={(el) => {
                  sampleRefs.current[index] = el;
                }}
                onClick={() => handleTextChange(sampleText)}
              >
                {label}
              </button>
            ))}
          </div>

          <div class="ticket-action">
            <button
              type="submit"
              class="pill pill-dark"
              disabled={busy || !trimmed}
              aria-busy={busy}
              aria-label={busy ? 'Working…' : submitText}
            >
              <span class="submit-label">{submitText}</span>
              <span class="submit-busy" aria-hidden="true">
                Working…
              </span>
            </button>
            <small>
              Blink Native · 9–10 MiB model
              <span class="load-track" aria-hidden="true">
                <i style={{ transform: `scaleX(${phase === 'loading' ? loadProgress : 0})` }} />
              </span>
            </small>
          </div>
        </div>

        <div class="ticket-results">
          <div class="ticket-label">
            <strong id="team-label">{stale ? 'Previous result' : 'Team'}</strong>
            <span>Probability</span>
          </div>
          <output for="ticket" aria-live="off" aria-labelledby="team-label">
            {TEAMS.map((team) => {
              const prob = result ? result.probabilities[team] : null;
              const isWinner = result !== null && result.winner === team;
              return (
                <span
                  key={team}
                  class={`ticket-row${isWinner ? ' winner' : ''}`}
                  data-team={team}
                >
                  <span>{team}</span>
                  <b>{prob !== null ? `${(prob * 100).toFixed(1)}%` : '–'}</b>
                  <span class="ticket-track">
                    <i style={{ transform: `scaleX(${prob ?? 0})` }} />
                  </span>
                </span>
              );
            })}
          </output>
          <p role="status">{statusMessage}</p>
        </div>
      </form>
    </section>
  );
}
