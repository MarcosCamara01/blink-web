/* Interactive landing controllers: scroll chapters, frame replay, carousel, copy & scroll-spy */

interface FrameComponent {
  root?: Element | null;
  on?: boolean;
  measure?: () => void;
  rest?: () => void;
  frame: (dt: number, sy: number, scrollDirty: boolean, now: number) => boolean;
}

const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);

export function initHeaderMenu(): void {
  const menu = document.querySelector<HTMLButtonElement>('#menu');
  const links = document.querySelector<HTMLElement>('#links');
  const nav = document.querySelector<HTMLElement>('#nav');
  if (!menu || !links) return;

  const toggleMenu = (open: boolean) => {
    menu.setAttribute('aria-expanded', String(open));
    links.classList.toggle('open', open);
  };

  menu.addEventListener('click', () => toggleMenu(!links.classList.contains('open')));
  document.addEventListener('click', (e) => {
    if (!menu.contains(e.target as Node)) toggleMenu(false);
  });
  document.addEventListener('focusin', (e) => {
    if (nav && !(e.target as Element)?.closest('#nav')) toggleMenu(false);
  });
  matchMedia('(max-width: 899px)').addEventListener('change', () => toggleMenu(false));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && links.classList.contains('open')) {
      toggleMenu(false);
      menu.focus();
    }
  });
}

export function initLanding(): void {
  initHeaderMenu();

  const motionQuery = matchMedia('(prefers-reduced-motion: reduce)');
  let RM = motionQuery.matches;
  const root = document.documentElement;
  const instant = () => RM || root.classList.contains('keyboard');
  const easing = getComputedStyle(root).getPropertyValue('--ease').trim() || 'cubic-bezier(.23,1,.32,1)';

  const $ = <T extends Element = HTMLElement>(s: string, r: ParentNode = document) => r.querySelector<T>(s);
  const $$ = <T extends Element = HTMLElement>(s: string, r: ParentNode = document) =>
    Array.from(r.querySelectorAll<T>(s));
  const isPhone = () => innerWidth < 900;

  class Spring {
    x: number;
    t: number;
    v = 0;
    k: number;
    c: number;
    constructor(x: number, k = 170, c = 26) {
      this.x = x;
      this.t = x;
      this.k = k;
      this.c = c;
    }
    to(t: number) {
      this.t = t;
    }
    snap(x = this.t) {
      this.x = this.t = x;
      this.v = 0;
    }
    step(dt: number): boolean {
      if (instant()) {
        this.x = this.t;
        this.v = 0;
        return false;
      }
      let n = Math.max(1, Math.ceil(dt / 0.004));
      const h = dt / n;
      while (n--) {
        const a = -this.k * (this.x - this.t) - this.c * this.v;
        this.v += a * h;
        this.x += this.v * h;
      }
      if (Math.abs(this.v) < 0.003 && Math.abs(this.x - this.t) < 0.0006) {
        this.x = this.t;
        this.v = 0;
        return false;
      }
      return true;
    }
  }

  const comps: FrameComponent[] = [];
  const compMap = new WeakMap<Element, FrameComponent>();
  let raf = 0;
  let last = 0;
  let scrollDirty = true;

  const kick = () => {
    if (!raf) raf = requestAnimationFrame(frame);
  };

  function frame(now: number) {
    raf = 0;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
    last = now;
    const sy = window.scrollY;
    let busy = false;
    for (const c of comps) {
      if (c.on && c.frame(dt, sy, scrollDirty, now)) busy = true;
    }
    scrollDirty = false;
    if (busy) raf = requestAnimationFrame(frame);
    else last = 0;
  }

  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        const c = compMap.get(e.target);
        if (!c) continue;
        c.on = e.isIntersecting;
        if (!c.on && c.rest) c.rest();
      }
      scrollDirty = true;
      kick();
    },
    { rootMargin: '10% 0px' },
  );

  const reg = (c: FrameComponent) => {
    comps.push(c);
    if (c.root) {
      c.on = false;
      compMap.set(c.root, c);
      io.observe(c.root);
    } else {
      c.on = true;
    }
    return c;
  };

  addEventListener(
    'scroll',
    () => {
      scrollDirty = true;
      kick();
    },
    { passive: true },
  );
  document.addEventListener('visibilitychange', () => {
    last = 0;
    if (!document.hidden) kick();
  });

  motionQuery.addEventListener('change', (event) => {
    RM = event.matches;
    measureSoon();
  });

  function createChapter(rootEl: HTMLElement) {
    const beats = $$<HTMLElement>('.beat', rootEl);
    const stage = $<HTMLElement>('.ch-stage', rootEl)!;
    const progress = $<HTMLElement>('.cp.now b', stage);
    const ch = {
      beat: -1,
      t: 0,
      changed: false,
      centers: [] as number[],
      stageH: 0,
      measure() {
        ch.centers = beats.map((b) => {
          const r = b.getBoundingClientRect();
          return r.top + window.scrollY + r.height / 2;
        });
        ch.stageH = stage.offsetHeight;
      },
      read(sy: number) {
        const vh = innerHeight;
        const fy = sy + (isPhone() ? (Math.min(ch.stageH + 66, vh * 0.85) + vh) / 2 : vh * 0.42);
        let best = 0;
        let bd = Infinity;
        ch.centers.forEach((c, i) => {
          const d = Math.abs(c - fy);
          if (d < bd) {
            bd = d;
            best = i;
          }
        });
        const c0 = ch.centers[0] ?? 0;
        const c1 = ch.centers[ch.centers.length - 1] ?? 1;
        ch.t = clamp((fy - c0) / (c1 - c0 || 1), 0, 1);
        if (RM) {
          best = beats.length - 1;
          ch.t = 1;
        }
        ch.changed = best !== ch.beat;
        if (ch.changed) {
          ch.beat = best;
          beats.forEach((b, i) => b.classList.toggle('on', RM || i === best));
        }
        if (progress) progress.style.transform = `scaleX(${ch.t.toFixed(3)})`;
      },
    };
    return ch;
  }

  /* ---------- frame budget replay ---------- */
  (() => {
    const fb = $('#fb');
    const fill = $('#fbFill');
    const idle = $('#fbIdle');
    const idleT = $('#fbIdleT');
    const ph = $('#fbPh');
    const clock = $('#fbClock');
    if (!fb || !fill || !idle || !idleT || !ph || !clock) return;
    const track = $('.fb-track', fb)!;
    let w = 0;
    let t0 = 0;
    let lastTxt = '';
    let decided: boolean | null = null;
    const PRE = 350, SLOW = 100, FRAME = 16.7, HOLD = 3900, FADE = 320, PERIOD = 4500;
    const setDecided = (on: boolean) => {
      if (on !== decided) {
        decided = on;
        fb.classList.toggle('decided', on);
      }
    };
    if (RM) setDecided(true);
    reg({
      root: fb,
      measure() {
        w = track.clientWidth;
      },
      frame(_dt, _sy, _sd, now) {
        if (!t0) t0 = now;
        if (RM) {
          setDecided(true);
          fill.style.transform = idle.style.transform = 'none';
          fill.style.opacity = idle.style.opacity = idleT.style.opacity = '1';
          return false;
        }
        const e = (now - t0) % PERIOD;
        const sim = clamp((e - PRE) / SLOW, 0, FRAME);
        const fade = e > HOLD ? 1 - clamp((e - HOLD) / FADE, 0, 1) : 1;
        const f = Math.min(sim, 10.4) / 10.4;
        const g = clamp((sim - 10.4) / (FRAME - 10.4), 0, 1);
        fill.style.transform = `translate3d(${((f - 1) * 100).toFixed(2)}%,0,0)`;
        idle.style.transform = `translate3d(${((g - 1) * 100).toFixed(2)}%,0,0)`;
        fill.style.opacity = idle.style.opacity = String(fade);
        idleT.style.opacity = g > 0.6 ? String(fade) : '0';
        ph.style.transform = `translate3d(${((sim / FRAME) * w).toFixed(1)}px,0,0)`;
        ph.style.opacity = e < PRE ? '0' : String(fade);
        clock.style.transform = `translateX(${((-sim / FRAME) * 100).toFixed(1)}%)`;
        const txt = sim.toFixed(1) + ' ms';
        if (txt !== lastTxt) {
          clock.textContent = txt;
          lastTxt = txt;
        }
        setDecided(sim >= 10.4 && fade > 0.5);
        return true;
      },
    });
  })();

  /* ---------- chapter 1: noul toggle ---------- */
  (() => {
    const rootEl = $('#ch-noul');
    if (!rootEl) return;
    const ch = createChapter(rootEl);
    const WORDS = [
      { w: 'apple', p: 0.98 },
      { w: 'chair', p: 0.02 },
      { w: 'tomato', p: 0.71 },
      { w: 'banana', p: 0.99 },
      { w: 'avocado', p: 0.86 },
    ];
    const BEAT_WORD = [0, 1, 2];
    const wordEl = $('#noulWord')!;
    const tg = $('#tg')!;
    const knob = $<HTMLElement>('.tg-knob', tg)!;
    const fill = $<HTMLElement>('.tg-fill', tg)!;
    const dot = $('#pdot')!;
    const sr = $('#noulSr')!;
    const chipsEl = $('#noulChips')!;
    const strips = $$<HTMLElement>('#odo .odo-strip');

    const chips = WORDS.map((o, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'wchip';
      b.textContent = o.w;
      b.setAttribute('aria-pressed', 'false');
      b.addEventListener('click', () => set(i, true));
      chipsEl.appendChild(b);
      return b;
    });

    const sKnob = new Spring(1, 520, 30);
    const sFill = new Spring(1, 260, 30);
    const sDot = new Spring(0.98, 170, 22);
    const sDig = strips.map((_, i) => new Spring(0, 200 - i * 40, 24 - i * 3));
    let idx = -1;
    let travel = 0;
    let scaleW = 0;
    let started = false;

    function render() {
      const sq = Math.min(0.14, Math.abs(sKnob.v) * 0.02);
      knob.style.transform = `translate3d(${(sKnob.x * travel).toFixed(2)}px,0,0) scale(${(1 + sq).toFixed(3)},${(1 - sq * 0.55).toFixed(3)})`;
      fill.style.opacity = clamp(sFill.x, 0, 1).toFixed(3);
      dot.style.transform = `translate3d(${(sDot.x * scaleW).toFixed(2)}px,0,0)`;
      strips.forEach((st, i) => {
        st.style.transform = `translate3d(0,${(-sDig[i]!.x * 10).toFixed(3)}%,0)`;
      });
    }

    function set(i: number, user = false) {
      if (i === idx) return;
      idx = i;
      const { w, p } = WORDS[i]!;
      const on = p >= 0.5;
      sKnob.to(on ? 1 : 0);
      sFill.to(on ? 1 : 0);
      sDot.to(p);
      const s = p.toFixed(2);
      sDig[0]!.to(+s[2]!);
      sDig[1]!.to(+s[3]!);
      wordEl.textContent = `“${w}”`;
      wordEl.getAnimations().forEach((a) => a.cancel());
      if (started && !instant()) {
        wordEl.animate(
          [
            { transform: 'translate3d(0,30%,0)', opacity: 0, filter: 'blur(8px)' },
            { transform: 'none', opacity: 1, filter: 'blur(0)' },
          ],
          { duration: 200, easing },
        );
      }
      sr.textContent = `Is “${w}” a fruit? ${on ? 'Yes' : 'No'}, p = ${s} (illustrative).`;
      tg.setAttribute('aria-label', `“${w}”: ${on ? 'yes' : 'no'}, p = ${s}. Ask about the next word.`);
      chips.forEach((c, j) => c.setAttribute('aria-pressed', String(j === i)));
      if (!started) {
        [sKnob, sFill, sDot, ...sDig].forEach((s2) => s2.snap());
        render();
      }
      if (user) kick();
    }

    tg.addEventListener('click', () => set((idx + 1) % WORDS.length, true));
    set(0);
    started = true;

    reg({
      root: rootEl,
      measure() {
        ch.measure();
        travel = tg.clientWidth - tg.clientHeight;
        scaleW = $<HTMLElement>('.pscale', rootEl)!.clientWidth;
        render();
      },
      rest() {
        [sKnob, sFill, sDot, ...sDig].forEach((s) => s.snap());
        render();
      },
      frame(dt, sy, sd) {
        if (sd) {
          ch.read(sy);
          if (ch.changed) set(BEAT_WORD[ch.beat] ?? 0);
        }
        let a = false;
        for (const s of [sKnob, sFill, sDot, ...sDig]) a = s.step(dt) || a;
        render();
        return a;
      },
    });
  })();

  /* ---------- chapter 2: choice wheel ---------- */
  (() => {
    const rootEl = $('#ch-choice');
    if (!rootEl) return;
    const ch = createChapter(rootEl);
    const OPT = ['billing', 'technical_bug', 'general_inquiry', 'account_cancel'] as const;
    const P: Record<(typeof OPT)[number], number> = {
      billing: 0.84,
      technical_bug: 0.04,
      general_inquiry: 0.01,
      account_cancel: 0.11,
    };
    const K = OPT.length;
    const N = K * 2;
    const START = -10;
    const TH = 0.36;
    const H = -OPT.reduce((s, o) => s + P[o] * Math.log(P[o]), 0) / Math.log(K);
    const confEl = $('#conf');
    if (confEl) confEl.textContent = (1 - H).toFixed(2);

    const wheel = $('#wheel')!;
    const rowsEl = $('#wheelRows')!;
    const psEl = $('#wheelPs')!;
    const arrow = $<HTMLElement>('.wheel-arrow', wheel)!;
    const card = $('#choiceCard')!;
    const spin = $('#spin')!;

    const rows: Array<{
      r: HTMLDivElement;
      p: HTMLSpanElement;
      pp: number;
      pick: boolean;
      c: Record<string, string>;
    }> = [];

    for (let v = 0; v < N; v++) {
      const item = OPT[v % K]!;
      const r = document.createElement('div');
      r.className = 'wr';
      r.textContent = item;
      rowsEl.appendChild(r);
      const p = document.createElement('span');
      p.className = 'wp' + (item === 'billing' ? ' pick' : '');
      p.textContent = P[item].toFixed(2);
      psEl.appendChild(p);
      rows.push({ r, p, pp: P[item], pick: item === 'billing', c: {} });
    }

    const pos = new Spring(START, 150, 22);
    const set = new Spring(0, 170, 24);
    let mode: 'scroll' | 'drag' | 'fling' | 'held' = 'scroll';
    let lap = 0;
    let tHeld = 0;
    let rowPx = 84;
    let decidedCls: boolean | null = null;
    const mapped = (t: number) => Math.round(START * Math.pow(1 - clamp((t - 0.12) / 0.6, 0, 1), 1.7));
    const write = (
      o: (typeof rows)[number],
      key: string,
      el: HTMLElement,
      prop: 'opacity' | 'transform' | 'filter',
      val: string,
    ) => {
      if (o.c[key] !== val) {
        o.c[key] = val;
        el.style[prop] = val;
      }
    };

    function render() {
      const R = rowPx / Math.sin(TH);
      const s = set.x;
      for (let v = 0; v < N; v++) {
        const o = rows[v]!;
        let d = v - pos.x;
        d = ((d % N) + N) % N;
        if (d >= N / 2) d -= N;
        const ang = d * TH;
        const ad = Math.abs(d);
        if (Math.abs(ang) > 1.5) {
          write(o, 'o', o.r, 'opacity', '0');
          write(o, 'po', o.p, 'opacity', '0');
          continue;
        }
        const y = R * Math.sin(ang);
        const near = clamp(1 - ad, 0, 1);
        const sm = near * near * (3 - 2 * near);
        let sc = 0.6 + 0.4 * sm;
        if (o.pick) sc += 0.07 * s * sm;
        let op = Math.pow(Math.max(Math.cos(ang), 0), 2.2) * clamp((2 - ad) / 0.6, 0, 1);
        let bl = Math.min(ad, 3) * 1.5;
        if (!o.pick) {
          op *= 1 - s * 0.5 * (1 - o.pp);
          bl += s * 3.4 * (1 - o.pp);
        }
        write(
          o,
          't',
          o.r,
          'transform',
          `translate3d(0,${y.toFixed(1)}px,0) rotateX(${(-ang * 57.2958).toFixed(1)}deg) scale(${sc.toFixed(3)})`,
        );
        write(o, 'o', o.r, 'opacity', op.toFixed(3));
        write(o, 'f', o.r, 'filter', bl < 0.2 ? 'none' : `blur(${(Math.round(bl * 4) / 4).toFixed(2)}px)`);
        write(o, 'pt', o.p, 'transform', `translate3d(0,${y.toFixed(1)}px,0)`);
        write(o, 'po', o.p, 'opacity', (s * (o.pick ? 1 : clamp(op * 1.5, 0, 1))).toFixed(3));
      }
      arrow.style.opacity = s.toFixed(3);
      arrow.style.transform = `translate3d(${((s - 1) * 16).toFixed(1)}px,0,0)`;
      const dc = s > 0.5;
      if (dc !== decidedCls) {
        decidedCls = dc;
        card.classList.toggle('decided', dc);
      }
    }

    function fling(vel: number) {
      mode = 'fling';
      pos.k = 38;
      pos.c = 12.4;
      let tgt = Math.round((pos.x + vel * 0.42) / K) * K;
      if (Math.abs(vel) > 6 && Math.sign(tgt - pos.x) !== Math.sign(vel)) tgt += Math.sign(vel) * K;
      pos.v = vel;
      pos.to(tgt);
      kick();
    }

    spin.addEventListener('click', () => fling((Math.random() < 0.5 ? -1 : 1) * (24 + Math.random() * 10)));

    let drag: { id: number; y0: number; p0: number; ly: number; lt: number; vel: number } | null = null;
    wheel.addEventListener('pointerdown', (e) => {
      if (drag || e.pointerType === 'touch' || e.button !== 0) return;
      wheel.setPointerCapture(e.pointerId);
      drag = { id: e.pointerId, y0: e.clientY, p0: pos.x, ly: e.clientY, lt: e.timeStamp, vel: 0 };
      mode = 'drag';
      pos.v = 0;
      wheel.classList.add('dragging');
      kick();
    });
    wheel.addEventListener('pointermove', (e) => {
      if (drag?.id !== e.pointerId) return;
      const dtm = Math.max(1, e.timeStamp - drag.lt) / 1000;
      const inst = -(e.clientY - drag.ly) / rowPx / dtm;
      drag.vel = drag.vel * 0.3 + inst * 0.7;
      drag.ly = e.clientY;
      drag.lt = e.timeStamp;
      pos.x = pos.t = drag.p0 - (e.clientY - drag.y0) / rowPx;
      kick();
    });
    const release = (e: PointerEvent) => {
      if (drag?.id !== e.pointerId) return;
      const v = performance.now() - drag.lt > 90 ? 0 : clamp(drag.vel, -60, 60);
      drag = null;
      wheel.classList.remove('dragging');
      fling(v);
    };
    wheel.addEventListener('pointerup', release);
    wheel.addEventListener('pointercancel', release);
    wheel.addEventListener('lostpointercapture', release);

    reg({
      root: rootEl,
      measure() {
        ch.measure();
        rowPx = isPhone() ? 54 : 84;
        rows.forEach((o) => (o.c = {}));
        render();
      },
      rest() {
        if (mode !== 'drag') {
          pos.snap();
          set.snap();
          render();
        }
      },
      frame(dt, sy, sd) {
        if (sd) ch.read(sy);
        const t = ch.t;
        if (mode === 'held' && Math.abs(t - tHeld) > 0.12) {
          mode = 'scroll';
          lap = Math.round((pos.x - mapped(t)) / K) * K;
        }
        if (mode === 'scroll') {
          pos.k = 150;
          pos.c = 22;
          pos.to(mapped(t) + lap);
        }
        let a = mode === 'drag';
        if (mode !== 'drag') a = pos.step(dt) || a;
        if (mode === 'fling' && !a) {
          mode = 'held';
          tHeld = t;
          lap = pos.x - mapped(t);
        }
        const decided = mode === 'held' || (mode === 'scroll' && t >= 0.76 && Math.abs(pos.x - pos.t) < 0.2);
        set.to(decided ? 1 : 0);
        a = set.step(dt) || a;
        render();
        return a;
      },
    });
  })();

  /* ---------- chapter 3: score ruler ---------- */
  (() => {
    const rootEl = $('#ch-score');
    if (!rootEl) return;
    const ch = createChapter(rootEl);
    const L = ['Calm or neutral', 'Slightly annoyed', 'Frustrated', 'Very angry and threatening to cancel'];
    const P = [0.04, 0.1, 0.31, 0.55];
    const SCORE = P.reduce((s, p, i) => s + (p * i) / (L.length - 1), 0);

    const ruler = $('#ruler')!;
    const inner = $('#rulerIn')!;
    const needle = $('#needle')!;
    const guess = $('#guess')!;
    const vEl = $('#scoreV')!;
    const lEl = $('#scoreL')!;
    const card = $('#scoreCard')!;
    const ticks = $('#ticks')!;
    const ax = $('#rAx')!;
    const rub = $('#rub')!;
    const barsEl = $('#bars')!;

    for (let i = 0; i <= 50; i++) {
      const t = document.createElement('i');
      t.className = 'tk' + (i % 5 === 0 ? ' mj' : '');
      t.style.left = `${i * 2}%`;
      ticks.appendChild(t);
    }
    for (let i = 0; i <= 10; i++) {
      const s = document.createElement('span');
      s.style.left = `${i * 10}%`;
      s.textContent = i === 0 ? '0' : i === 10 ? '1' : '.' + i;
      ax.appendChild(s);
    }
    L.forEach((l, i) => {
      const s = document.createElement('span');
      s.style.left = `${(i / 3) * 100}%`;
      s.textContent = l;
      rub.appendChild(s);
    });
    const bars = P.map((p, i) => {
      const b = document.createElement('i');
      b.className = 'bar';
      b.style.left = `${(i / 3) * 100}%`;
      barsEl.appendChild(b);
      const t = document.createElement('span');
      t.className = 'bar-p';
      t.style.left = `${(i / 3) * 100}%`;
      t.textContent = p.toFixed(2);
      barsEl.appendChild(t);
      return { b, t, p };
    });

    const sc = new Spring(0, 64, 14.5);
    const lean = new Spring(0, 300, 24);
    const grow = new Spring(0, 120, 19);
    let guessValue = 0;
    let W = 1;
    let barH = 110;
    let mode: 'scroll' | 'drag' | 'held' = 'scroll';
    let heldBeat = -1;
    let drag: { id: number; lx: number; lt: number; vel: number } | null = null;
    let lastTxt = '';
    let settledCls: boolean | null = null;
    let keyTimer = 0;

    const label = (v: number) => {
      const x = clamp(v, 0, 1) * 3;
      const lo = Math.min(2, Math.floor(x));
      const f = x - lo;
      return f < 0.2 ? L[lo]! : f > 0.8 ? L[lo + 1]! : `${L[lo]} → ${L[lo + 1]}`;
    };

    function render() {
      needle.style.transform = `translate3d(${(clamp(sc.x, -0.03, 1.03) * W).toFixed(1)}px,0,0) rotate(${lean.x.toFixed(2)}deg)`;
      const g = clamp(grow.x, 0, 1.2);
      bars.forEach(({ b, t, p }) => {
        const k = (p / 0.6) * g;
        b.style.transform = `scaleY(${k.toFixed(4)})`;
        t.style.transform = `translate3d(0,${(-k * barH - 8).toFixed(1)}px,0)`;
        t.style.opacity = clamp(g * 1.4 - 0.3, 0, 1).toFixed(3);
      });
      const txt = clamp(sc.x, 0, 1).toFixed(2);
      if (txt !== lastTxt) {
        lastTxt = txt;
        vEl.textContent = txt;
        lEl.textContent = label(sc.x);
      }
      const st = Math.abs(sc.x - SCORE) < 0.004 && mode !== 'drag' && sc.t === SCORE;
      if (st !== settledCls) {
        settledCls = st;
        card.classList.toggle('settled', st);
      }
    }

    const toAnswer = (v = 0) => {
      mode = 'held';
      heldBeat = ch.beat;
      sc.to(SCORE);
      sc.v = v;
      kick();
    };
    const showGuess = (g: number) => {
      guessValue = g;
      guess.style.transform = `translateX(${g * W}px)`;
      guess.classList.add('on');
      const sp = $('span', guess);
      if (sp) sp.textContent = `your guess ${g.toFixed(2)}`;
      ruler.setAttribute('aria-valuenow', g.toFixed(2));
    };
    const xToScore = (cx: number) => {
      const r = inner.getBoundingClientRect();
      return (cx - r.left) / r.width;
    };

    ruler.addEventListener('pointerdown', (e) => {
      if (drag || e.button !== 0 || !e.isPrimary) return;
      clearTimeout(keyTimer);
      ruler.setPointerCapture(e.pointerId);
      mode = 'drag';
      drag = { id: e.pointerId, lx: e.clientX, lt: e.timeStamp, vel: 0 };
      sc.to(clamp(xToScore(e.clientX), 0, 1));
      kick();
    });
    ruler.addEventListener('pointermove', (e) => {
      if (drag?.id !== e.pointerId) return;
      const raw = xToScore(e.clientX);
      const over = raw < 0 ? raw * 0.25 : raw > 1 ? 1 + (raw - 1) * 0.25 : raw;
      const dtm = Math.max(1, e.timeStamp - drag.lt) / 1000;
      drag.vel = drag.vel * 0.3 + ((e.clientX - drag.lx) / W / dtm) * 0.7;
      drag.lx = e.clientX;
      drag.lt = e.timeStamp;
      sc.to(over);
      kick();
    });
    const release = (e: PointerEvent) => {
      if (drag?.id !== e.pointerId) return;
      const v = performance.now() - drag.lt > 90 ? 0 : clamp(drag.vel, -8, 8);
      drag = null;
      showGuess(clamp(sc.t, 0, 1));
      toAnswer(v);
    };
    ruler.addEventListener('pointerup', release);
    ruler.addEventListener('pointercancel', release);
    ruler.addEventListener('lostpointercapture', release);

    ruler.addEventListener('keydown', (e) => {
      const step =
        e.key === 'ArrowRight' || e.key === 'ArrowUp'
          ? 0.05
          : e.key === 'ArrowLeft' || e.key === 'ArrowDown'
            ? -0.05
            : 0;
      if (!step || drag) return;
      e.preventDefault();
      mode = 'held';
      heldBeat = ch.beat;
      const g = clamp(Math.round((guessValue + step) * 20) / 20, 0, 1);
      sc.snap(g);
      lean.snap(0);
      grow.snap(1);
      showGuess(g);
      render();
      clearTimeout(keyTimer);
      keyTimer = window.setTimeout(() => {
        if (mode !== 'held' || heldBeat !== ch.beat) return;
        sc.snap(SCORE);
        render();
      }, 900);
    });

    $('#replay')?.addEventListener('click', () => {
      clearTimeout(keyTimer);
      showGuess(0);
      guess.classList.remove('on');
      sc.snap(0);
      lean.snap(0);
      grow.snap(0);
      grow.to(1);
      toAnswer(0);
    });

    reg({
      root: rootEl,
      measure() {
        ch.measure();
        W = inner.clientWidth;
        barH = $<HTMLElement>('.bar', barsEl)?.offsetHeight ?? 110;
        guess.style.transform = `translateX(${guessValue * W}px)`;
        render();
      },
      rest() {
        if (mode !== 'drag') {
          sc.snap();
          lean.snap(0);
          grow.snap();
          render();
        }
      },
      frame(dt, sy, sd) {
        if (sd) ch.read(sy);
        if (mode === 'held' && ch.beat !== heldBeat && ch.changed) mode = 'scroll';
        if (mode === 'scroll') sc.to(ch.beat >= 2 ? SCORE : 0);
        grow.to(ch.beat >= 1 || mode !== 'scroll' ? 1 : 0);
        let a = sc.step(dt);
        a = grow.step(dt) || a;
        lean.to(clamp(sc.v * 11, -16, 16));
        a = lean.step(dt) || a;
        render();
        return a || mode === 'drag';
      },
    });
  })();

  /* ---------- models carousel controls ---------- */
  (() => {
    const track = $('#mcTrack');
    const prog = $('#mcProg');
    const prev = $<HTMLButtonElement>('#mcPrev');
    const next = $<HTMLButtonElement>('#mcNext');
    if (!track || !prog || !prev || !next) return;
    let pend = false;
    const upd = () => {
      pend = false;
      const max = track.scrollWidth - track.clientWidth;
      const f = max > 0 ? track.scrollLeft / max : 1;
      const vis = clamp(track.clientWidth / (track.scrollWidth || 1), 0.15, 1);
      prog.style.transform = `translate3d(${((f * (1 - vis) * 100) / vis).toFixed(2)}%,0,0) scaleX(${vis.toFixed(3)})`;
      prog.style.transformOrigin = '0 50%';
      prev.disabled = track.scrollLeft < 4;
      next.disabled = track.scrollLeft > max - 4;
    };
    prog.style.width = '100%';
    track.addEventListener(
      'scroll',
      () => {
        if (!pend) {
          pend = true;
          requestAnimationFrame(upd);
        }
      },
      { passive: true },
    );
    const by = (d: number, event: MouseEvent) => {
      const c = $<HTMLElement>('.mc', track);
      if (!c) return;
      track.scrollBy({
        left: d * (c.offsetWidth + 16),
        behavior: instant() || !event.detail ? 'instant' : 'smooth',
      });
    };
    prev.addEventListener('click', (event) => by(-1, event));
    next.addEventListener('click', (event) => by(1, event));
    addEventListener('resize', upd);
    upd();
  })();

  /* ---------- code: copy + type hover ---------- */
  (() => {
    const copy = $('#copy');
    const codeBlock = $('#codeBlock');
    if (copy && codeBlock) {
      const feedback = copy.querySelector<HTMLElement>('[role="status"]');
      let resetCopy = 0;
      let attempt = 0;
      copy.addEventListener('click', async () => {
        const current = ++attempt;
        clearTimeout(resetCopy);
        let label = 'Copied';
        try {
          await navigator.clipboard.writeText(codeBlock.innerText);
        } catch {
          label = 'Copy failed';
        }
        if (current !== attempt) return;
        if (feedback) feedback.textContent = label;
        copy.classList.add('confirmed');
        resetCopy = window.setTimeout(() => copy.classList.remove('confirmed'), 1600);
      });
    }
    $$<HTMLElement>('.type-row').forEach((r) => {
      const hl = $<HTMLElement>(`#codeBlock .hl[data-hl="${r.dataset.hl}"]`);
      if (!hl) return;
      r.addEventListener('mouseenter', () => {
        if (matchMedia('(hover:hover) and (pointer:fine)').matches) hl.classList.add('on');
      });
      r.addEventListener('mouseleave', () => hl.classList.remove('on'));
    });
  })();

  /* ---------- reveals ---------- */
  (() => {
    const els = [
      ...$$('[data-reveal]'),
      $('#lane'),
      $('#strip'),
      $('#mcTrack'),
      ...$$('.how-c'),
    ].filter((e): e is HTMLElement => Boolean(e));
    if (RM) {
      els.forEach((e) => e.classList.add('in'));
      return;
    }
    const rio = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add('in');
            rio.unobserve(e.target);
          }
        }),
      { rootMargin: '0px 0px -8% 0px' },
    );
    els.forEach((e) => rio.observe(e));
  })();

  /* ---------- active nav indicator ---------- */
  (() => {
    const nav = $('#nav');
    if (!nav) return;
    const indicator = document.createElement('span');
    indicator.className = 'nav-indicator';
    indicator.setAttribute('aria-hidden', 'true');
    nav.append(indicator);

    const sections = $$<HTMLAnchorElement>('#links a')
      .map((link) => {
        const section = link.hash ? $<HTMLElement>(link.hash) : null;
        return section ? { link, section, x: 0, width: 0, top: 0 } : null;
      })
      .filter((item): item is NonNullable<typeof item> => Boolean(item))
      .sort((a, b) => a.section.offsetTop - b.section.offsetTop);

    let currentSection: (typeof sections)[number] | undefined;

    reg({
      measure() {
        const origin = nav.getBoundingClientRect().left;
        for (const item of sections) {
          const rect = item.link.getBoundingClientRect();
          item.x = rect.left - origin;
          item.width = rect.width;
          item.top = item.section.getBoundingClientRect().top + scrollY;
        }
        currentSection = undefined;
      },
      frame(_dt, sy, dirty) {
        if (!dirty) return false;
        let active: (typeof sections)[number] | undefined;
        for (let i = sections.length - 1; i >= 0; i--) {
          if (sections[i]!.top <= sy + Math.max(100, innerHeight * 0.25)) {
            active = sections[i];
            break;
          }
        }
        if (active === currentSection) return false;
        currentSection = active;
        for (const item of sections) {
          if (item === active) item.link.setAttribute('aria-current', 'location');
          else item.link.removeAttribute('aria-current');
        }
        if (active) indicator.style.transform = `translateX(${active.x}px) scaleX(${active.width})`;
        indicator.classList.toggle('visible', Boolean(active));
        return false;
      },
    });
  })();

  /* ---------- measure ---------- */
  let mPend = false;
  function measureAll() {
    mPend = false;
    comps.forEach((c) => c.measure?.());
    scrollDirty = true;
    kick();
  }
  function measureSoon() {
    if (!mPend) {
      mPend = true;
      requestAnimationFrame(measureAll);
    }
  }
  const layoutObserver = new ResizeObserver(measureSoon);
  for (const element of $$('#play, #code, #benchmarks, #nav')) layoutObserver.observe(element);
  addEventListener('resize', measureSoon);
  addEventListener('load', measureSoon);
  document.fonts?.ready?.then(measureSoon);
  measureAll();
}
