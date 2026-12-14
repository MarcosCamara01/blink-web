
/* Halftone plates, ported from 10-halftone. Imagery only: no plate encodes a number. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const TAU = Math.PI * 2;
  const clamp = (x, a = 0, b = 1) => (x < a ? a : x > b ? b : x);
  const lerp = (a, b, t) => a + (b - a) * t;
  const sm = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0)); return t * t * (3 - 2 * t); };
  const gray = (L, a = 1) => { const v = Math.round(clamp(L) * 255); return `rgba(${v},${v},${v},${a})`; };
  function rng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const hover = matchMedia('(hover: hover) and (pointer: fine)');
  const dpr = () => Math.min(2, window.devicePixelRatio || 1);
  const SERIF = "'Instrument Serif', Georgia, serif";
  const EASE = (() => {
    const x1 = 0.23, y1 = 1, x2 = 0.32, y2 = 1;
    const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
    const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
    const X = (t) => ((ax * t + bx) * t + cx) * t, Y = (t) => ((ay * t + by) * t + cy) * t, dX = (t) => (3 * ax * t + 2 * bx) * t + cx;
    const n = 512, lut = new Float32Array(n + 1);
    for (let i = 0; i <= n; i++) {
      const x = i / n; let t = x;
      for (let k = 0; k < 8; k++) { const e = X(t) - x, d = dX(t); if (Math.abs(e) < 1e-5 || !d) break; t = clamp(t - e / d); }
      lut[i] = Y(t);
    }
    return (x) => (x <= 0 ? 0 : x >= 1 ? 1 : lut[Math.round(x * n)]);
  })();

  /* one rAF loop: jobs update state, dirty plates render once per frame */
  const jobs = new Set(), plates = [];
  let rafId = 0;
  function run(job) { jobs.add(job); if (!rafId && !document.hidden) rafId = requestAnimationFrame(frame); }
  function frame(now) {
    rafId = 0;
    for (const job of [...jobs]) if (!job(now)) jobs.delete(job);
    for (const p of plates) if (p.dirty && p.vis) p.render();
    if (jobs.size && !rafId) rafId = requestAnimationFrame(frame);
  }

  const NOISE = (() => {
    const c = document.createElement('canvas'); c.width = 48; c.height = 28;
    const g = c.getContext('2d'), im = g.createImageData(48, 28), r = rng(9);
    for (let i = 0; i < im.data.length; i += 4) { const v = 70 + r() * 185; im.data[i] = im.data[i + 1] = im.data[i + 2] = v; im.data[i + 3] = 255; }
    g.putImageData(im, 0, 0); return c;
  })();
  // Amplitude-modulated screen: dot area equals tone until neighbours touch, then ramps to close the gaps.
  function dotRadius(t) {
    if (t <= 0) return 0;
    if (t < Math.PI / 4) return Math.sqrt(t / Math.PI);
    return 0.5 + 0.22 * Math.min(1, (t - Math.PI / 4) / (1 - Math.PI / 4));
  }

  class Plate {
    constructor(canvas, opts) {
      this.c = canvas; this.g = canvas.getContext('2d');
      this.draw = opts.draw; this.cellFor = opts.cell; this.frame = opts.frame || null;
      this.angle = ((opts.angle ?? 45) * Math.PI) / 180;
      this.gain = opts.gain ?? 1;
      this.effect = effects[canvas.dataset.plate];
      this.state = opts.state ?? {};
      this.src = document.createElement('canvas');
      this.sg = this.src.getContext('2d', { willReadFrequently: true });
      this.w = this.h = this.n = 0; this.anim = null; this.dirty = false; this.vis = false; this.printed = false;
      this.ptr = { x: 0, y: 0, a: 0, t: 0 };
      this.swell = (now) => {
        if (!this.vis || motion.matches) return false;
        const P = this.ptr;
        P.a += (P.t - P.a) * 0.2;
        P.phase = clamp((now - P.start) / 560);
        this.dirty = true;
        if ((!P.t || P.phase === 1) && Math.abs(P.t - P.a) < 0.004) { P.a = P.t; return false; }
        return true;
      };
      plates.push(this);
    }
    layout(force) {
      const w = Math.round(this.c.clientWidth), h = Math.round(this.c.clientHeight), d = dpr();
      if (!w || !h) return false;
      if (!force && w === this.w && h === this.h && d === this.d) return false;
      this.w = w; this.h = h; this.d = d;
      this.c.width = Math.round(w * d); this.c.height = Math.round(h * d);
      const cell = (this.cell = this.cellFor(w, h));
      this.S = Math.min(1, 3 / cell);
      this.src.width = Math.max(1, Math.ceil(w * this.S)); this.src.height = Math.max(1, Math.ceil(h * this.S));
      const ca = Math.cos(this.angle), sa = Math.sin(this.angle), R = Math.ceil(Math.hypot(w, h) / 2 / cell) + 2;
      const xs = [], ys = [];
      for (let i = -R; i <= R; i++) for (let j = -R; j <= R; j++) {
        const x = w / 2 + (i * ca - j * sa) * cell, y = h / 2 + (i * sa + j * ca) * cell;
        if (x > -cell && x < w + cell && y > -cell && y < h + cell) { xs.push(x); ys.push(y); }
      }
      this.n = xs.length; this.x = new Float32Array(xs); this.y = new Float32Array(ys);
      this.tone = new Float32Array(this.n); this.cur = new Float32Array(this.n);
      this.tgt = new Float32Array(this.n); this.from = new Float32Array(this.n); this.jit = new Float32Array(this.n);
      const r = rng(this.n * 7 + 3);
      for (let k = 0; k < this.n; k++) this.jit[k] = 0.93 + r() * 0.14;
      this.swR = clamp(Math.min(w, h) * 0.28, 44, 132);
      return true;
    }
    sample(state = this.state) {
      if (!this.n) return;
      this.state = state;
      const g = this.sg, S = this.S, sw = this.src.width, sh = this.src.height;
      g.setTransform(1, 0, 0, 1, 0, 0); g.globalAlpha = 1; g.globalCompositeOperation = 'source-over'; g.filter = 'none';
      g.fillStyle = '#fff'; g.fillRect(0, 0, sw, sh);
      g.setTransform(S, 0, 0, S, 0, 0);
      g.save(); this.draw(g, this.w, this.h, state, this); g.restore();
      g.filter = 'none'; g.globalCompositeOperation = 'source-over'; g.setTransform(1, 0, 0, 1, 0, 0);
      const data = g.getImageData(0, 0, sw, sh).data, cell = this.cell, gain = this.gain;
      for (let k = 0; k < this.n; k++) {
        const sx = Math.round(this.x[k] * S), sy = Math.round(this.y[k] * S);
        let acc = 0, cnt = 0;
        for (let oy = -1; oy <= 1; oy++) {
          const py = sy + oy; if (py < 0 || py >= sh) continue;
          for (let ox = -1; ox <= 1; ox++) {
            const px = sx + ox; if (px < 0 || px >= sw) continue;
            acc += data[(py * sw + px) * 4]; cnt++;
          }
        }
        let t = clamp((1 - (cnt ? acc / cnt / 255 : 1) - 0.035) / 0.93);
        this.tone[k] = t;
        this.tgt[k] = cell * dotRadius(t * gain) * this.jit[k];
      }
    }
    snap() { this.gazeOnly = false; this.anim = null; if (this.n) { this.cur.set(this.tgt); this.render(); } }
    print({ dur = 520, sweep = 460, fromZero = false } = {}) {
      if (!this.n) return;
      if (motion.matches) { this.snap(); return; }
      if (fromZero) this.cur.fill(0);
      this.from.set(this.cur);
      this.anim = { t0: performance.now(), dur, sweep };
      run(this.stepJob || (this.stepJob = (now) => this.step(now)));
    }
    step(now) {
      const a = this.anim; if (!a || !this.vis) return false;
      const w = this.w; let live = false;
      for (let k = 0; k < this.n; k++) {
        const lt = (now - a.t0 - (this.x[k] / w) * a.sweep) / a.dur;
        if (lt < 1) live = true;
        this.cur[k] = this.from[k] + (this.tgt[k] - this.from[k]) * EASE(lt);
      }
      this.gazeOnly = false;
      this.dirty = true;
      if (!live) this.anim = null;
      return live;
    }
    render() {
      this.dirty = false;
      if (!this.n) return;
      const g = this.g, d = this.d, x = this.x, y = this.y, r = this.cur, tone = this.tone;
      const P = this.ptr, on = P.a > 0.003, R2 = this.swR * this.swR, lim = 9 * R2, cap = this.cell * 0.74, lift = this.cell * 0.09;
      g.setTransform(d, 0, 0, d, 0, 0);
      const patch = this.gazeOnly && this.eye.patch;
      if (patch) {
        g.save();
        g.beginPath();
        g.rect(patch.left, patch.top, patch.width, patch.height);
        g.clip();
        this.gazeOnly = false;
      }
      g.clearRect(0, 0, this.w, this.h);
      g.beginPath();
      for (let k = 0; k < this.n; k++) {
        if (patch && (x[k] < patch.left - cap || x[k] > patch.right + cap ||
                      y[k] < patch.top - cap || y[k] > patch.bottom + cap)) continue;
        let rk = r[k];
        if (on && this.effect) {
          rk = Math.min(cap, Math.max(0, rk * (1 + P.a * this.effect(this, x[k], y[k], tone[k]))));
        } else if (on && tone[k] > 0.004) {
          const dx = x[k] - P.x, dy = y[k] - P.y, d2 = dx * dx + dy * dy;
          if (d2 < lim) { const f = Math.exp(-d2 / R2) * P.a; rk = Math.min(cap, rk * (1 + 1.15 * f) + lift * f); }
        }
        if (rk < 0.42) continue;
        g.moveTo(x[k] + rk, y[k]); g.arc(x[k], y[k], rk, 0, TAU);
      }
      g.fillStyle = '#6E3BFF'; g.fill();
      if (patch) g.restore();
    }
  }

  const effects = {
    question({ptr, swR}, x, y) {
      const distance = Math.hypot(x - ptr.x, y - ptr.y) / swR;
      const front = (distance - ptr.phase * 2.5) * 3;
      return 0.55 * Math.exp(-distance * distance) + 1.4 * (1 - ptr.phase) * Math.exp(-front * front);
    },
    chip({w, h, ptr}, x, y) {
      const dx = Math.abs(x - w / 2), dy = Math.abs(y - h / 2);
      const s = Math.min(w, h) * 0.56;
      const out = Math.max(dx, dy) / s - 0.5;
      if (out < 0) return 0;
      const pitch = s / 8 * (1 + 0.5 * clamp((out - 0.16) / 0.18));
      const pin = Math.round(Math.min(dx, dy) / pitch);
      if (pin > 3 || Math.abs(Math.min(dx, dy) - pin * pitch) > 2.6) return 0;
      const front = (out - ptr.phase * Math.max(w, h) / (2 * s)) * 7;
      return 1.3 * Math.exp(-front * front) + 0.6;
    },
    tomato({w, h, ptr, swR}, x, y, tone) {
      const focus = Math.exp(-((x - ptr.x) ** 2 + (y - ptr.y) ** 2) / (swR * swR));
      const edge = Math.hypot((x - w / 2) / 1.14, y - h * 0.56) / (Math.min(w,h) * 0.34);
      return (0.25 + focus) * (edge <= 1 && tone > 0.3 ? 0.65 : -0.75);
    },
    icons({w, h, ptr}, x, y) {
      const cw = w / 6.6, ch = h / 3.5;
      const cx = (clamp(Math.round(ptr.x / cw - 0.8), 0, 5) + 0.8) * cw;
      const cy = (clamp(Math.round(ptr.y / ch - 0.75), 0, 2) + 0.75) * ch;
      return Math.abs(x - cx) < cw / 2 && Math.abs(y - cy) < ch / 2 ? 1.25 : -0.45;
    },
  };

  /* ---------- drawing helpers (all in the caller's transform) ---------- */
  function radial(g, x, y, r0, r1, stops, sx = 1, sy = 1) {
    g.save(); g.translate(x, y); g.scale(sx, sy);
    const gr = g.createRadialGradient(0, 0, r0, 0, 0, r1);
    for (const [o, c] of stops) gr.addColorStop(o, c);
    g.fillStyle = gr; g.fillRect(-r1, -r1, r1 * 2, r1 * 2); g.restore();
  }
  function curve(g, f, u0, u1, n, dy = 0) {
    g.beginPath();
    for (let i = 0; i <= n; i++) { const u = u0 + ((u1 - u0) * i) / n; if (i) g.lineTo(u, f(u) + dy); else g.moveTo(u, f(u) + dy); }
  }
  function taper(g, x, y, ang, len, curl, w) {
    const n = 7, L = [], R = [];
    let a = ang;
    for (let i = 0; i <= n; i++) {
      const ww = w * 0.5 * Math.pow(1 - i / n, 0.85) + 0.0008, nx = -Math.sin(a), ny = Math.cos(a);
      L.push(x + nx * ww, y + ny * ww); R.push(x - nx * ww, y - ny * ww);
      x += (Math.cos(a) * len) / n; y += (Math.sin(a) * len) / n; a += curl / n;
    }
    g.beginPath(); g.moveTo(L[0], L[1]);
    for (let i = 2; i < L.length; i += 2) g.lineTo(L[i], L[i + 1]);
    for (let i = R.length - 2; i >= 0; i -= 2) g.lineTo(R[i], R[i + 1]);
    g.closePath(); g.fill();
  }
  function roundRect(g, x, y, w, h, r) {
    g.beginPath(); g.moveTo(x + r, y);
    g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
  }
  function paperField(g, W, H, lo = 0.72, hi = 0.96) {
    const gr = g.createRadialGradient(W * 0.5, H * 0.42, 0, W * 0.5, H * 0.5, Math.hypot(W, H) * 0.62);
    gr.addColorStop(0, gray(hi)); gr.addColorStop(1, gray(lo));
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
  }

  /* ---------- the eye ---------- */
  // Eye units: half the eye's corner-to-corner width is 1. y grows downward.
  const EYE = {
    c: (u) => 0.05 - 0.045 * (u + 1),
    fU(u) { const s = u + 0.14 * (1 - u * u); return Math.pow(Math.max(0, 1 - s * s), 0.78); },
    fL(u) { const s = u - 0.16 * (1 - u * u); return Math.pow(Math.max(0, 1 - s * s), 0.95); },
    upOpen(u) { return EYE.c(u) - 0.47 * EYE.fU(u); },
    low(u) { return EYE.c(u) + 0.27 * EYE.fL(u); },
    up(u, o) { const closed = EYE.low(u) + 0.004; return closed + (EYE.upOpen(u) - closed) * o; },
  };
  function drawEye(g, W, H, st, p) {
    const F = p.frame(W, H), a = F.a, S = p.S, o = st.open, N = 72;
    const blur = (u) => { g.filter = u > 0 ? `blur(${(u * a * S).toFixed(2)}px)` : 'none'; };
    const up = (u) => EYE.up(u, o), low = (u) => EYE.low(u);
    g.translate(F.cx, F.cy); g.scale(a, a);
    const X0 = -F.cx / a - 0.2, X1 = (W - F.cx) / a + 0.2, Y0 = -F.cy / a - 0.2, Y1 = (H - F.cy) / a + 0.2;

    let gr = g.createLinearGradient(-1.4, -1.3, 1.6, 1.2);
    gr.addColorStop(0, gray(0.99)); gr.addColorStop(0.45, gray(0.92)); gr.addColorStop(1, gray(0.74));
    g.fillStyle = gr; g.fillRect(X0, Y0, X1 - X0, Y1 - Y0);
    g.globalAlpha = 0.05; g.imageSmoothingEnabled = true; g.drawImage(NOISE, X0, Y0, X1 - X0, Y1 - Y0); g.globalAlpha = 1;
    radial(g, -1.0, -0.5, 0, 0.9, [[0, gray(0, 0.32)], [1, gray(0, 0)]]);
    const side = g.createLinearGradient(-1.15, 0, -2.6, 0);
    side.addColorStop(0, gray(0, 0)); side.addColorStop(1, gray(0, 0.3));
    g.fillStyle = side; g.fillRect(X0, Y0, X1 - X0, Y1 - Y0);
    const temple = g.createLinearGradient(1.4, 0, 2.6, 0);
    temple.addColorStop(0, gray(0, 0)); temple.addColorStop(1, gray(0, 0.16));
    g.fillStyle = temple; g.fillRect(X0, Y0, X1 - X0, Y1 - Y0);
    radial(g, 0.1, -0.42, 0, 1.25, [[0, gray(0, 0.07)], [1, gray(0, 0)]], 1, 0.6);
    radial(g, 1.2, 0.04, 0, 0.62, [[0, gray(0, 0.18)], [1, gray(0, 0)]]);
    radial(g, 0.22, -1.0, 0, 0.85, [[0, gray(1, 0.5)], [1, gray(1, 0)]], 1, 0.5);
    radial(g, -0.15, 0.95, 0, 1.05, [[0, gray(1, 0.38)], [1, gray(1, 0)]], 1, 0.55);

    // brow
    const r = rng(5);
    const browY = (u) => -1.13 - 0.17 * (1 - Math.pow((u - 0.25) / 1.3, 2));
    blur(0.05); g.strokeStyle = gray(0, 0.22); g.lineWidth = 0.13; curve(g, browY, -1.0, 1.3, 40); g.stroke(); blur(0);
    g.fillStyle = gray(0.1, 0.55);
    for (let k = 0; k < 340; k++) {
      const u = -1.02 + 2.35 * Math.pow(r(), 1.1), t = (u + 1.02) / 2.35;
      const y = browY(u) + (r() - 0.5) * 0.15 * (1 - t * 0.7);
      const ang = t < 0.15 ? -1.3 + t * 3 + (r() - 0.5) * 0.3 : -0.12 + t * 0.45 + (r() - 0.5) * 0.3;
      taper(g, u, y, ang, 0.09 + r() * 0.09, 0.2 * (r() - 0.3), 0.009 + r() * 0.006);
    }

    // lid fold and crease
    const crease = (u) => EYE.upOpen(u) - 0.16 * Math.pow(EYE.fU(u), 0.9) - 0.035 + (1 - o) * 0.09 * EYE.fU(u);
    g.save(); g.beginPath();
    for (let i = 0; i <= N; i++) { const u = -1.05 + (2.1 * i) / N; if (i) g.lineTo(u, crease(u)); else g.moveTo(u, crease(u)); }
    for (let i = N; i >= 0; i--) { const u = -1.05 + (2.1 * i) / N; g.lineTo(u, up(u)); }
    g.closePath(); g.clip();
    g.fillStyle = gray(0.9); g.fillRect(-1.2, -1, 2.4, 1.6);
    radial(g, 0.02, (crease(0) + up(0)) / 2 - 0.03, 0, 0.62, [[0, gray(1, 0.7)], [1, gray(1, 0)]], 1, 0.42);
    radial(g, -0.95, -0.2, 0, 0.5, [[0, gray(0, 0.2)], [1, gray(0, 0)]]);
    g.restore();
    blur(0.035); g.strokeStyle = gray(0, 0.22 * (0.5 + 0.5 * o)); g.lineWidth = 0.07; curve(g, crease, -0.95, 1.05, N, 0.03); g.stroke();
    blur(0.01); g.strokeStyle = gray(0, 0.62 * (0.55 + 0.45 * o)); g.lineWidth = 0.026; curve(g, crease, -0.9, 1.0, N); g.stroke();
    blur(0.05); g.strokeStyle = gray(0, 0.11); g.lineWidth = 0.1; curve(g, (u) => low(u) + 0.17 * EYE.fL(u) + 0.06, -0.8, 1.0, N); g.stroke();
    blur(0);

    // eyeball, clipped to the opening between the lids
    g.save(); g.beginPath();
    for (let i = 0; i <= N; i++) { const u = -1 + (2 * i) / N; if (i) g.lineTo(u, up(u)); else g.moveTo(u, up(u)); }
    for (let i = N; i >= 0; i--) { const u = -1 + (2 * i) / N; g.lineTo(u, low(u)); }
    g.closePath(); g.clip();
    g.fillStyle = gray(1); g.fillRect(-1.2, -1, 2.4, 2);
    radial(g, 0.02, 0, 0.3, 1.05, [[0, gray(0, 0)], [0.6, gray(0, 0.06)], [1, gray(0, 0.42)]], 1, 0.62);
    blur(0.05); g.strokeStyle = gray(0, 0.4); g.lineWidth = 0.15; curve(g, (u) => up(u) + 0.04, -1.1, 1.1, N); g.stroke();
    blur(0.02); g.strokeStyle = gray(0, 0.35); g.lineWidth = 0.05; curve(g, (u) => up(u) + 0.015, -1.1, 1.1, N); g.stroke();
    blur(0.02); g.strokeStyle = gray(0, 0.18); g.lineWidth = 0.05; curve(g, (u) => low(u) - 0.01, -1.1, 1.1, N); g.stroke();
    blur(0);
    radial(g, -0.9, 0.04, 0, 0.12, [[0, gray(0.55)], [0.7, gray(0.62, 0.8)], [1, gray(0.7, 0)]], 1, 0.8);
    g.strokeStyle = gray(1, 0.55); g.lineWidth = 0.016; curve(g, (u) => low(u) - 0.012, -0.85, 0.98, N); g.stroke();
    g.restore();

    // lash line
    g.beginPath();
    for (let i = 0; i <= N; i++) { const u = -1 + (2 * i) / N; if (i) g.lineTo(u, up(u) + 0.008); else g.moveTo(u, up(u) + 0.008); }
    g.lineTo(1.07, EYE.c(1) - 0.035);
    for (let i = N; i >= 0; i--) { const u = -1 + (2 * i) / N; g.lineTo(u, up(u) - (0.016 + 0.034 * sm(-0.95, 0.55, u))); }
    g.closePath(); g.fillStyle = gray(0.03); g.fill();
    g.strokeStyle = gray(0.25, 0.7); g.lineWidth = 0.012; curve(g, (u) => low(u) + 0.008, -0.85, 1.0, N); g.stroke();

    // upper lashes follow the lid and swing down as it closes
    const lr = rng(11);
    g.fillStyle = gray(0.04);
    for (let k = 0, n = 66; k < n; k++) {
      const t = k / (n - 1);
      const u = Math.min(1.06, -0.86 + 1.95 * Math.pow(t, 0.9) + (lr() - 0.5) * 0.02);
      const out = sm(-0.5, 1.05, u);
      const yb = up(Math.min(u, 1)) - 0.012 - lr() * 0.012;
      const angOpen = -Math.PI / 2 - 0.12 + out * 1.05 + (lr() - 0.5) * 0.22;
      const angClosed = Math.PI / 2 - 0.35 + out * 0.55 + (lr() - 0.5) * 0.2;
      const curl = -(0.25 + out * 0.8) * (0.8 + lr() * 0.4);
      const len = (0.14 + 0.2 * Math.exp(-Math.pow((u - 0.45) / 0.55, 2))) * (0.8 + lr() * 0.4);
      taper(g, u, yb, lerp(angClosed, angOpen, o), len * (0.3 + 0.7 * Math.abs(2 * o - 1)), curl, 0.024 + lr() * 0.01);
    }
    g.fillStyle = gray(0.2, 0.85);
    for (let k = 0; k < 18; k++) {
      const u = -0.45 + (1.45 * k) / 17 + (lr() - 0.5) * 0.05, out = sm(-0.3, 1, u);
      taper(g, u, low(Math.min(u, 1)) + 0.014, Math.PI / 2 + 0.15 - out * 0.9 + (lr() - 0.5) * 0.2, (0.025 + 0.06 * out) * (0.6 + lr() * 0.8), 0.25, 0.012);
    }
  }
  function drawIris(g, ix, iy, R, pupil) {
    const gr = g.createRadialGradient(ix, iy, 0, ix, iy, R);
    gr.addColorStop(0, gray(0.4)); gr.addColorStop(0.4, gray(0.5)); gr.addColorStop(0.56, gray(0.8));
    gr.addColorStop(0.74, gray(0.62)); gr.addColorStop(0.88, gray(0.42)); gr.addColorStop(1, gray(0.12));
    g.fillStyle = gr; g.beginPath(); g.arc(ix, iy, R, 0, TAU); g.fill();
    const r = rng(7);
    for (let k = 0; k < 150; k++) {
      const th = (k / 150) * TAU + r() * 0.03, r0 = R * (0.4 + r() * 0.08), r1 = R * (0.86 + r() * 0.12);
      g.strokeStyle = r() < 0.5 ? gray(1, 0.18 + r() * 0.3) : gray(0, 0.2 + r() * 0.35);
      g.lineWidth = R * (0.018 + r() * 0.03);
      const wob = (r() - 0.5) * 0.12, rm = (r0 + r1) / 2;
      g.beginPath(); g.moveTo(ix + Math.cos(th) * r0, iy + Math.sin(th) * r0);
      g.quadraticCurveTo(ix + Math.cos(th + wob) * rm, iy + Math.sin(th + wob) * rm, ix + Math.cos(th) * r1, iy + Math.sin(th) * r1);
      g.stroke();
    }
    g.beginPath();
    for (let i = 0; i <= 120; i++) {
      const th = (i / 120) * TAU, rr = R * (0.56 + 0.035 * Math.sin(th * 11 + 1.3) + 0.02 * Math.sin(th * 23));
      if (i) g.lineTo(ix + Math.cos(th) * rr, iy + Math.sin(th) * rr); else g.moveTo(ix + Math.cos(th) * rr, iy + Math.sin(th) * rr);
    }
    g.strokeStyle = gray(1, 0.55); g.lineWidth = R * 0.05; g.stroke();
    for (let k = 0; k < 18; k++) {
      const th = r() * TAU, rr = R * (0.62 + r() * 0.22);
      g.fillStyle = gray(0, 0.25 + r() * 0.2);
      g.beginPath(); g.ellipse(ix + Math.cos(th) * rr, iy + Math.sin(th) * rr, R * (0.03 + r() * 0.04), R * (0.012 + r() * 0.02), th, 0, TAU); g.fill();
    }
    g.strokeStyle = gray(0, 0.75); g.lineWidth = R * 0.1; g.beginPath(); g.arc(ix, iy, R * 0.95, 0, TAU); g.stroke();
    g.fillStyle = gray(0, 0.35); g.beginPath(); g.arc(ix, iy, R * 0.47, 0, TAU); g.fill();
    radial(g, ix + R * 0.22, iy + R * 0.42, 0, R * 0.55, [[0, gray(1, 0.35)], [1, gray(1, 0)]]);
    g.fillStyle = gray(0.02); g.beginPath(); g.arc(ix, iy, R * pupil, 0, TAU); g.fill();
  }

  // Only the iris moves during gaze. Keep the lid tones and sample the iris texture at dot centres.
  function irisTexture() {
    const canvas = document.createElement('canvas');
    const size = canvas.width = canvas.height = 256;
    const g = canvas.getContext('2d');
    g.fillStyle = '#fff';
    g.fillRect(0, 0, size, size);
    g.translate(size / 2, size / 2);
    g.scale(size, size);
    drawIris(g, 0, 0, 0.4, 0.38);
    g.filter = 'blur(1.5px)';
    g.fillStyle = '#fff';
    roundRect(g, -0.24, -0.248, 0.168, 0.136, 0.036); g.fill();
    g.beginPath(); g.arc(0.136, 0.12, 0.022, 0, TAU); g.fill();
    const data = g.getImageData(0, 0, size, size).data;
    const ink = new Float32Array(size * size);
    for (let i = 0; i < ink.length; i++) ink[i] = 1 - data[i * 4] / 255;
    return (u, v) => {
      if (Math.abs(u) > 0.41 || Math.abs(v) > 0.41) return 0;
      const x = (u + 0.5) * size, y = (v + 0.5) * size;
      const i = Math.floor(y) * size + Math.floor(x);
      return lerp(lerp(ink[i], ink[i+1], x % 1), lerp(ink[i+size], ink[i+size+1], x % 1), y % 1);
    };
  }
  const iris = irisTexture();

  /* ---------- small prints: decorative, fixed states ---------- */
  function drawMoon(g, W, H) {
    let gr = g.createLinearGradient(0, 0, 0, H);
    gr.addColorStop(0, gray(0.8)); gr.addColorStop(1, gray(0.95));
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
    const r = rng(21), cx = W * 0.5, cy = H * 0.53, R = Math.min(W, H) * 0.36;
    radial(g, cx, cy, R * 0.95, R * 1.9, [[0, gray(1, 0.75)], [1, gray(1, 0)]]);
    g.save(); g.beginPath(); g.arc(cx, cy, R, 0, TAU); g.clip();
    gr = g.createRadialGradient(cx - R * 0.42, cy - R * 0.38, R * 0.05, cx - R * 0.1, cy, R * 1.25);
    gr.addColorStop(0, gray(1)); gr.addColorStop(0.5, gray(0.86)); gr.addColorStop(0.6, gray(0.34)); gr.addColorStop(0.7, gray(0.16)); gr.addColorStop(1, gray(0.08));
    g.fillStyle = gr; g.fillRect(cx - R, cy - R, R * 2, R * 2);
    for (let i = 0; i < 26; i++) {
      const a = r() * TAU, d = Math.sqrt(r()) * R * 0.9, cr = R * (0.04 + r() * 0.12);
      g.fillStyle = gray(0, 0.06 + r() * 0.12); g.beginPath(); g.ellipse(cx + Math.cos(a) * d, cy + Math.sin(a) * d, cr, cr * 0.85, a, 0, TAU); g.fill();
      g.fillStyle = gray(1, 0.18); g.beginPath(); g.ellipse(cx + Math.cos(a) * d - cr * 0.25, cy + Math.sin(a) * d - cr * 0.25, cr * 0.55, cr * 0.45, a, 0, TAU); g.fill();
    }
    g.restore();
  }
  function drawArches(g, W, H) {
    const opts = [0.1, 0.82, 0.06, 0.02], K = opts.length, m = W * 0.1, span = (W - m * 2) / K, aw = span * 0.62, top = H * 0.2, floor = H * 0.8;
    let gr = g.createLinearGradient(0, 0, W, 0);
    gr.addColorStop(0, gray(0.9)); gr.addColorStop(1, gray(0.8));
    g.fillStyle = gr; g.fillRect(0, 0, W, floor);
    for (let y = H * 0.06; y < floor; y += H * 0.08) { g.fillStyle = gray(0, 0.05); g.fillRect(0, y, W, Math.max(1, H * 0.006)); }
    gr = g.createLinearGradient(0, floor, 0, H);
    gr.addColorStop(0, gray(0.74)); gr.addColorStop(1, gray(0.6));
    g.fillStyle = gr; g.fillRect(0, floor, W, H - floor);
    opts.forEach((p, i) => {
      const x = m + span * (i + 0.5), hw = aw / 2, spring = top + hw;
      const L = 0.12 + 0.88 * Math.pow(p, 0.55);
      g.beginPath(); g.moveTo(x - hw, floor); g.lineTo(x - hw, spring); g.arc(x, spring, hw, Math.PI, 0); g.lineTo(x + hw, floor); g.closePath();
      gr = g.createLinearGradient(0, top, 0, floor);
      gr.addColorStop(0, gray(L * 0.8)); gr.addColorStop(1, gray(L));
      g.fillStyle = gr; g.fill();
      g.strokeStyle = gray(1); g.lineWidth = aw * 0.07; g.stroke();
      g.fillStyle = gray(1, 0.9 * p);
      g.beginPath(); g.moveTo(x - hw, floor); g.lineTo(x + hw, floor); g.lineTo(x + hw * 1.9, H); g.lineTo(x - hw * 1.9, H); g.closePath(); g.fill();
      g.fillStyle = gray(0.3, 0.5); g.fillRect(x + hw + aw * 0.035, top + hw * 0.3, aw * 0.05, floor - top - hw * 0.3);
    });
  }
  function drawSundial(g, W, H) {
    let gr = g.createLinearGradient(0, 0, 0, H);
    gr.addColorStop(0, gray(0.84)); gr.addColorStop(1, gray(0.94));
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
    const cx = W * 0.5, cy = H * 0.8, R = Math.min(W * 0.4, H * 0.64), N = 4, sc = 0.79;
    radial(g, cx + R * 0.08, cy + R * 0.04, R * 0.85, R * 1.15, [[0, gray(0, 0.3)], [1, gray(0, 0)]]);
    gr = g.createRadialGradient(cx - R * 0.3, cy - R * 0.6, R * 0.1, cx, cy, R);
    gr.addColorStop(0, gray(1)); gr.addColorStop(1, gray(0.8));
    g.fillStyle = gr; g.beginPath(); g.arc(cx, cy, R, Math.PI, 0); g.closePath(); g.fill();
    g.strokeStyle = gray(0.3); g.lineWidth = R * 0.02; g.beginPath(); g.arc(cx, cy, R * 0.92, Math.PI, 0); g.stroke();
    for (let i = 0; i < N; i++) {
      const a = Math.PI + Math.PI * (0.1 + 0.8 * (i / (N - 1)));
      g.strokeStyle = gray(0.15); g.lineWidth = R * 0.03;
      g.beginPath(); g.moveTo(cx + Math.cos(a) * R * 0.72, cy + Math.sin(a) * R * 0.72); g.lineTo(cx + Math.cos(a) * R * 0.92, cy + Math.sin(a) * R * 0.92); g.stroke();
    }
    const a = Math.PI + Math.PI * (0.1 + 0.8 * sc);
    g.fillStyle = gray(0, 0.22);
    g.beginPath(); g.moveTo(cx + R * 0.03, cy); g.lineTo(cx + Math.cos(a - 0.12) * R * 0.86, cy + Math.sin(a - 0.12) * R * 0.86 + R * 0.06); g.lineTo(cx + Math.cos(a + 0.02) * R * 0.86, cy + Math.sin(a + 0.02) * R * 0.86 + R * 0.06); g.closePath(); g.fill();
    g.fillStyle = gray(0.06);
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.cos(a - 0.05) * R * 0.88, cy + Math.sin(a - 0.05) * R * 0.88); g.lineTo(cx + Math.cos(a + 0.05) * R * 0.88, cy + Math.sin(a + 0.05) * R * 0.88); g.closePath(); g.fill();
    g.beginPath(); g.arc(cx, cy, R * 0.05, 0, TAU); g.fill();
    gr = g.createLinearGradient(0, cy, 0, H);
    gr.addColorStop(0, gray(0.5)); gr.addColorStop(1, gray(0.7));
    g.fillStyle = gr; g.fillRect(cx - R * 1.08, cy, R * 2.16, H - cy);
    g.fillStyle = gray(0.96); g.fillRect(cx - R * 1.08, cy, R * 2.16, H * 0.025);
  }
  function inkText(g, text, x, y, fs, S, top = 0.36) {
    g.filter = `blur(${(fs * 0.03 * S).toFixed(2)}px)`;
    g.fillStyle = gray(0, 0.32); g.fillText(text, x + fs * 0.04, y + fs * 0.05);
    g.filter = 'none';
    const gr = g.createLinearGradient(0, y - fs * 0.72, 0, y);
    gr.addColorStop(0, gray(top)); gr.addColorStop(1, gray(0.03));
    g.fillStyle = gr; g.strokeStyle = gr; g.lineWidth = Math.max(1.5, fs * 0.014);
    g.fillText(text, x, y); g.strokeText(text, x, y);
  }
  function drawQuestion(g, W, H, st, p) {
    paperField(g, W, H, 0.76, 0.97);
    const fs = H * 0.92;
    g.font = `italic 400 ${fs}px ${SERIF}`; g.textAlign = 'center'; g.textBaseline = 'alphabetic';
    radial(g, W * 0.52, H * 0.9, 0, W * 0.2, [[0, gray(0, 0.22)], [1, gray(0, 0)]], 1, 0.18);
    inkText(g, '?', W * 0.5, H * 0.82, fs, p.S, 0.4);
  }
  function drawChip(g, W, H) {
    let gr = g.createLinearGradient(0, 0, 0, H);
    gr.addColorStop(0, gray(0.95)); gr.addColorStop(1, gray(0.8));
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
    const s = Math.min(W, H) * 0.56, cx = W * 0.5, cy = H * 0.5, x0 = cx - s / 2, y0 = cy - s / 2, n = 7, pitch = s / (n + 1);
    g.strokeStyle = gray(0.58); g.lineWidth = Math.max(1, s * 0.012);
    for (let i = 1; i <= n; i++) {
      const t = x0 + pitch * i, u = y0 + pitch * i, bend = (i - (n + 1) / 2) * pitch * 0.5;
      g.beginPath(); g.moveTo(t, y0); g.lineTo(t, y0 - s * 0.16); g.lineTo(t + bend, y0 - s * 0.34); g.lineTo(t + bend, -10); g.stroke();
      g.beginPath(); g.moveTo(t, y0 + s); g.lineTo(t, y0 + s * 1.16); g.lineTo(t + bend, y0 + s * 1.34); g.lineTo(t + bend, H + 10); g.stroke();
      g.beginPath(); g.moveTo(x0, u); g.lineTo(x0 - s * 0.16, u); g.lineTo(x0 - s * 0.34, u + bend); g.lineTo(-10, u + bend); g.stroke();
      g.beginPath(); g.moveTo(x0 + s, u); g.lineTo(x0 + s * 1.16, u); g.lineTo(x0 + s * 1.34, u + bend); g.lineTo(W + 10, u + bend); g.stroke();
    }
    g.fillStyle = gray(0.36);
    for (let i = 1; i <= n; i++) {
      const t = x0 + pitch * i, u = y0 + pitch * i, pw = pitch * 0.42, pl = s * 0.09;
      g.fillRect(t - pw / 2, y0 - pl, pw, pl); g.fillRect(t - pw / 2, y0 + s, pw, pl);
      g.fillRect(x0 - pl, u - pw / 2, pl, pw); g.fillRect(x0 + s, u - pw / 2, pl, pw);
    }
    radial(g, cx + s * 0.08, cy + s * 0.1, s * 0.3, s * 0.8, [[0, gray(0, 0.3)], [1, gray(0, 0)]]);
    gr = g.createLinearGradient(x0, y0, x0 + s, y0 + s);
    gr.addColorStop(0, gray(0.34)); gr.addColorStop(1, gray(0.06));
    g.fillStyle = gr; roundRect(g, x0, y0, s, s, s * 0.06); g.fill();
    g.strokeStyle = gray(0.62, 0.7); g.lineWidth = s * 0.016; roundRect(g, x0 + s * 0.03, y0 + s * 0.03, s * 0.94, s * 0.94, s * 0.04); g.stroke();
    const ds = s * 0.48, dx = cx - ds / 2, dy = cy - ds / 2;
    gr = g.createLinearGradient(dx, dy, dx + ds, dy + ds);
    gr.addColorStop(0, gray(0.72)); gr.addColorStop(1, gray(0.42));
    g.fillStyle = gr; roundRect(g, dx, dy, ds, ds, ds * 0.05); g.fill();
    radial(g, dx + ds * 0.3, dy + ds * 0.28, 0, ds * 0.6, [[0, gray(1, 0.5)], [1, gray(1, 0)]], 1, 0.7);
    g.fillStyle = gray(0.25, 0.55);
    for (let i = 1; i < 6; i++) { g.fillRect(dx + (ds * i) / 6 - ds * 0.008, dy + ds * 0.08, ds * 0.016, ds * 0.84); g.fillRect(dx + ds * 0.08, dy + (ds * i) / 6 - ds * 0.008, ds * 0.84, ds * 0.016); }
    g.fillStyle = gray(0.85); g.beginPath(); g.arc(x0 + s * 0.12, y0 + s * 0.12, s * 0.035, 0, TAU); g.fill();
  }
  function drawTomato(g, W, H) {
    paperField(g, W, H, 0.78, 0.97);
    const R = Math.min(W, H) * 0.34, cx = W * 0.5, cy = H * 0.56;
    radial(g, cx + R * 0.1, cy + R * 0.98, 0, R * 1.25, [[0, gray(0, 0.42)], [1, gray(0, 0)]], 1, 0.2);
    g.save(); g.translate(cx, cy); g.scale(1.14, 1);
    const gr = g.createRadialGradient(-R * 0.36, -R * 0.42, R * 0.04, 0, 0, R);
    gr.addColorStop(0, gray(0.86)); gr.addColorStop(0.5, gray(0.46)); gr.addColorStop(1, gray(0.12));
    g.fillStyle = gr; g.beginPath(); g.arc(0, 0, R, 0, TAU); g.fill();
    g.strokeStyle = gray(0, 0.14); g.lineWidth = R * 0.05;
    for (const k of [-0.55, 0, 0.55]) { g.beginPath(); g.ellipse(k * R * 0.5, 0, R * (0.5 - Math.abs(k) * 0.3), R * 0.96, 0, -Math.PI * 0.4, Math.PI * 0.4); g.stroke(); }
    radial(g, -R * 0.38, -R * 0.44, 0, R * 0.26, [[0, gray(1, 0.95)], [1, gray(1, 0)]], 1.3, 0.8);
    g.restore();
    const r = rng(17), ty = cy - R * 0.9;
    g.fillStyle = gray(0.08);
    for (let i = 0; i < 6; i++) {
      const a = -Math.PI / 2 + ((i - 2.5) / 5) * Math.PI * 1.5 + (r() - 0.5) * 0.2;
      taper(g, cx, ty, a + Math.PI, R * (0.34 + r() * 0.16), (r() - 0.5) * 0.9, R * 0.12);
    }
    g.strokeStyle = gray(0.1); g.lineWidth = R * 0.07; g.lineCap = 'round';
    g.beginPath(); g.moveTo(cx, ty); g.quadraticCurveTo(cx + R * 0.04, ty - R * 0.2, cx + R * 0.16, ty - R * 0.3); g.stroke();
    g.lineCap = 'butt';
  }
  function drawIcons(g, W, H) {
    paperField(g, W, H, 0.82, 0.98);
    const cols = 6, rows = 3, cw = W / (cols + 0.6), ch = H / (rows + 0.5), s = Math.min(cw, ch) * 0.52;
    const ox = (W - cw * cols) / 2 + cw / 2, oy = (H - ch * rows) / 2 + ch / 2;
    const shapes = [
      (x, y) => { g.beginPath(); g.arc(x, y, s * 0.5, 0, TAU); g.fill(); },
      (x, y) => { roundRect(g, x - s * 0.45, y - s * 0.45, s * 0.9, s * 0.9, s * 0.14); g.fill(); },
      (x, y) => { g.beginPath(); g.moveTo(x, y - s * 0.52); g.lineTo(x + s * 0.52, y + s * 0.42); g.lineTo(x - s * 0.52, y + s * 0.42); g.closePath(); g.fill(); },
      (x, y) => { g.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? s * 0.23 : s * 0.55; g.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); } g.closePath(); g.fill(); },
      (x, y) => { g.beginPath(); g.moveTo(x, y + s * 0.45); g.bezierCurveTo(x - s * 0.75, y - s * 0.05, x - s * 0.3, y - s * 0.6, x, y - s * 0.2); g.bezierCurveTo(x + s * 0.3, y - s * 0.6, x + s * 0.75, y - s * 0.05, x, y + s * 0.45); g.fill(); },
      (x, y) => { g.beginPath(); g.moveTo(x + s * 0.1, y - s * 0.55); g.lineTo(x - s * 0.32, y + s * 0.06); g.lineTo(x - s * 0.02, y + s * 0.06); g.lineTo(x - s * 0.12, y + s * 0.55); g.lineTo(x + s * 0.32, y - s * 0.08); g.lineTo(x + s * 0.02, y - s * 0.08); g.closePath(); g.fill(); },
      (x, y) => { g.fillRect(x - s * 0.13, y - s * 0.5, s * 0.26, s); g.fillRect(x - s * 0.5, y - s * 0.13, s, s * 0.26); },
      (x, y) => { g.beginPath(); g.arc(x, y, s * 0.5, 0, TAU); g.arc(x, y, s * 0.27, 0, TAU, true); g.fill(); },
      (x, y) => { g.beginPath(); g.moveTo(x, y - s * 0.55); g.lineTo(x + s * 0.45, y); g.lineTo(x, y + s * 0.55); g.lineTo(x - s * 0.45, y); g.closePath(); g.fill(); },
      (x, y) => { g.beginPath(); for (let i = 0; i < 6; i++) { const a = Math.PI / 6 + (i * Math.PI) / 3; g.lineTo(x + Math.cos(a) * s * 0.52, y + Math.sin(a) * s * 0.52); } g.closePath(); g.fill(); },
      (x, y) => { g.beginPath(); g.arc(x, y, s * 0.5, 0, TAU); g.arc(x + s * 0.2, y - s * 0.12, s * 0.4, 0, TAU, true); g.fill('evenodd'); },
      (x, y) => { g.beginPath(); g.moveTo(x - s * 0.5, y - s * 0.12); g.lineTo(x + s * 0.05, y - s * 0.12); g.lineTo(x + s * 0.05, y - s * 0.42); g.lineTo(x + s * 0.55, y); g.lineTo(x + s * 0.05, y + s * 0.42); g.lineTo(x + s * 0.05, y + s * 0.12); g.lineTo(x - s * 0.5, y + s * 0.12); g.closePath(); g.fill(); },
    ];
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const x = ox + i * cw, y = oy + j * ch, hit = j === 1;
      g.fillStyle = hit ? gray(0.04) : gray(0.58);
      shapes[(j * cols + i) % shapes.length](x, y);
    }
  }
  const PRINTS = { moon: drawMoon, arches: drawArches, sundial: drawSundial, question: drawQuestion, chip: drawChip, tomato: drawTomato, icons: drawIcons };

  /* ---------- eye controllers: blink, gaze, idle saccades ---------- */
  const BLINK = { close: 75, hold: 18, open: 115 };
  const BLINK_T = BLINK.close + BLINK.hold + BLINK.open;
  function blinkOpen(t) {
    if (t < BLINK.close) return 1 - EASE(t / BLINK.close) ** 1.5;
    if (t < BLINK.close + BLINK.hold) return 0;
    return EASE((t - BLINK.close - BLINK.hold) / BLINK.open);
  }
  class Eye {
    constructor(plate) {
      plate.eye = this;
      this.p = plate;
      this.st = { open: 1, gx: 0, gy: 0, tgx: 0, tgy: 0, vx: 0, vy: 0, blinkAt: -1, lastMove: 0 };

      this.job = (now) => this.tick(now);
    }
    prepare() {
      const p = this.p;
      const {cx, cy, a} = p.frame(p.w, p.h);
      // Snap the clipping edge to physical pixels to keep overlap from darkening the border.
      const unit = n => Math.round(n * p.d) / p.d;
      const left = unit(cx - a * 0.69), right = unit(cx + a * 0.69);
      const top = unit(cy - a * 0.5), bottom = unit(cy + a * 0.32);
      this.patch = {left, top, right, bottom, width: right - left, height: bottom - top};
      this.dots = [];
      for (let k = 0; k < p.n; k++) {
        const x = (p.x[k] - cx) / a, y = (p.y[k] - cy) / a;
        if (Math.abs(x) > 0.65 || y < EYE.upOpen(x) || y > EYE.low(x)) continue;
        this.dots.push({k, x, y, top: EYE.upOpen(x), bottom: EYE.low(x)});
      }
      this.lids = new Map();
      this.compose();
    }
    compose() {
      const p = this.p, e = this.st;
      // Reuse a bounded set of eyelid poses across blinks. Resize invalidates all poses.
      const open = Math.round(e.open * 12) / 12;
      if (!this.lids.has(open)) {
        p.sample({open});
        this.lids.set(open, {tones: p.tone.slice(), radii: p.tgt.slice()});
      }
      const {tones, radii} = this.lids.get(open);
      p.tgt.set(radii);
      const ix = 0.03 + e.gx * 0.2, iy = -0.02 + e.gy * 0.07;
      for (const {k, x, y, top, bottom} of this.dots) {
        const lid = lerp(bottom + 0.004, top, open);
        const coverage = clamp(Math.min(y - lid, bottom - y) * 65);
        if (!coverage) continue;
        const t = tones[k] + (1 - tones[k]) * iris(x - ix, y - iy) * coverage;
        p.tgt[k] = p.cell * dotRadius(t) * p.jit[k];
      }
    }
    tick(now) {
      const e = this.st, p = this.p;
      if (!p.vis || !p.n || motion.matches || document.hidden) return false;
      p.gazeOnly = !p.anim && !p.dirty && e.blinkAt < 0;
      if (e.blinkAt >= 0) {
        const t = now - e.blinkAt;
        if (t >= BLINK_T) { e.blinkAt = -1; e.open = 1; } else e.open = blinkOpen(t);
      }
      let dt = Math.min(0.05, Math.max(0, (now - (this.last ?? now)) / 1000));
      this.last = now;
      while (dt > 0) {
        const h = Math.min(dt, 0.004);
        e.vx += ((e.tgx - e.gx) * 100 - 10 * e.vx) * h;
        e.vy += ((e.tgy - e.gy) * 100 - 10 * e.vy) * h;
        e.gx += e.vx * h;
        e.gy += e.vy * h;
        dt -= h;
      }
      const moving = Math.abs(e.tgx-e.gx) + Math.abs(e.tgy-e.gy) + Math.abs(e.vx) + Math.abs(e.vy) > 0.004;
      if (!moving) { e.gx = e.tgx; e.gy = e.tgy; e.vx = e.vy = 0; }
      this.compose();
      if (!p.anim) { p.cur.set(p.tgt); p.dirty = true; }
      return moving || e.blinkAt >= 0;
    }
    blink() {
      if (motion.matches || !this.p.vis || document.hidden || !this.p.n || this.st.blinkAt >= 0) return;
      this.st.blinkAt = performance.now();
      run(this.job);
    }
    look(cx, cy) {
      const p = this.p; if (!p.vis || !p.n) return;
      const rect = p.c.getBoundingClientRect(), F = p.frame(p.w, p.h);
      this.st.tgx = 0.65 * clamp((cx - rect.left - F.cx) / Math.max(rect.width * 0.5, 240), -1, 1);
      this.st.tgy = 0.65 * clamp((cy - rect.top - F.cy) / Math.max(rect.height * 0.5, 160), -1, 1);
      this.st.lastMove = performance.now();
      run(this.job);
    }
    pause() {
      clearTimeout(this.blinkTimer);
      clearTimeout(this.idleTimer);
      jobs.delete(this.job);
      this.last = null;
      this.st.blinkAt = -1;
      this.st.open = 1;
    }
    schedule() {
      const loop = () => {
        this.blink();
        this.blinkTimer = setTimeout(loop, 4200 + Math.random() * 4800);
      };
      const idle = () => {
        const e = this.st;
        if (performance.now() - e.lastMove > 2600) {
          e.tgx = (Math.random() - 0.5) * 0.7;
          e.tgy = (Math.random() - 0.5) * 0.55;
          run(this.job);
        }
        this.idleTimer = setTimeout(idle, 2200 + Math.random() * 2400);
      };
      this.blinkTimer = setTimeout(loop, 1500 + Math.random() * 1800);
      this.idleTimer = setTimeout(idle, 2200 + Math.random() * 2400);
    }
  }

  /* ---------- build ---------- */
  const FR = {
    wide: (W, H) => ({ a: Math.min(W * 0.455, H * 0.61), cx: W * 0.5, cy: H * 0.505 }),
    cta: (W, H) => ({ a: Math.min(W * 0.3, H * 0.8), cx: W * 0.5, cy: H * 0.6 }),
  };
  const heroB = new Plate($('#heroB'), { draw: drawEye, frame: FR.wide, cell: (w) => (w < 560 ? 3.2 : 4.1) });
  const cta = new Plate($('#ctaEye'), { draw: drawEye, frame: FR.cta, cell: (w) => (w < 560 ? 4.4 : 5.4) });
  const eyes = [heroB, cta].map((p) => new Eye(p));
  $$('canvas[data-plate]').forEach((c) => new Plate(c, { draw: PRINTS[c.dataset.plate], cell: (w) => (w < 360 ? 4 : 4.6) }));

  function sync(p) {
    p.eye?.pause();
    jobs.delete(p.swell);
    jobs.delete(p.stepJob);
    p.ptr.a = p.ptr.t = 0;
    if (!p.vis || document.hidden || !p.n) return;
    if (p.eye) {
      p.eye.compose();
      if (!motion.matches) p.eye.schedule();
    }
    if (p.printed || motion.matches) p.snap();
    else p.print({fromZero: true, dur: 560, sweep: 560});
    p.printed = true;
  }
  function relayout(force) {
    for (const p of plates) {
      if (!p.layout(force)) continue;
      p.eye?.pause();
      if (p.eye) p.eye.prepare();
      else p.sample();
      sync(p);
    }
  }
  const io = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const p = entry.target.__plate;
      p.vis = entry.isIntersecting;
      sync(p);
    }
  });
  const ro = new ResizeObserver(() => relayout(false));
  for (const p of plates) {
    p.c.__plate = p;
    io.observe(p.c);
    ro.observe(p.c);
    if (p.eye) continue;
    p.c.addEventListener('pointermove', e => {
      if (!hover.matches || motion.matches || e.pointerType !== 'mouse' || !p.vis) return;
      const r = p.c.getBoundingClientRect();
      if (!p.ptr.t) p.ptr.start = performance.now();
      p.ptr.x = e.clientX - r.left; p.ptr.y = e.clientY - r.top; p.ptr.t = 0.62;
      run(p.swell);
    });
    p.c.addEventListener('pointerleave', () => {
      if (p.ptr.t) { p.ptr.t = 0; run(p.swell); }
    });
  }
  addEventListener('pointermove', e => {
    if (hover.matches && !motion.matches && e.pointerType === 'mouse') {
      for (const eye of eyes) eye.look(e.clientX, e.clientY);
    }
  }, {passive: true});
  document.addEventListener('visibilitychange', () => plates.forEach(sync));
  motion.addEventListener('change', () => plates.forEach(sync));
  hover.addEventListener('change', () => plates.forEach(sync));
  heroB.c.addEventListener('pointerdown', e => {
    if (motion.matches || !e.isPrimary) return;
    heroB.eye.look(e.clientX, e.clientY);
    heroB.eye.blink();
  });
  relayout(true);
  document.fonts?.load(`italic 400 100px ${SERIF}`).then(() => {
    for (const p of plates) if (p.draw === drawQuestion && p.n) {
      p.sample();
      if (p.vis && !p.anim) p.snap();
    }
  }).catch(() => {});
})();
