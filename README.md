# Blink Web

The web app for **Blink** — small local AI decision models running directly in your browser via WebGPU (with WebAssembly fallback), built with **Astro + Preact + TypeScript + Tailwind CSS**.

## Stack

- **[Astro](https://astro.build/)** — Static-first editorial landing (`0 JS` for static sections) + `/bench` route
- **[Preact](https://preactjs.com/)** — Lightweight (~3 kB) interactive islands for the live ticket classifier (`TicketDemo`), the expandable 14-benchmark explorer (`Benchmarks`), and the local benchmark runner (`BenchApp`)
- **[Tailwind CSS v4](https://tailwindcss.com/)** — Utility styling paired with Blink's **Violet Plate** editorial tokens and self-hosted fonts (`Inter Tight`, `Instrument Serif`, `Fragment Mono`)
- **HTML5 Canvas 2D** — Halftone eye and interactive experiment plates (`src/lib/plates.js`)
- **[@huggingface/transformers](https://huggingface.co/docs/transformers.js)** — On-device ONNX Runtime WebGPU/WASM inference inside a Web Worker (`src/engine/`)

## Features

- **Landing (`/`)**: Editorial Violet Plate design, interactive halftone eye & experiment plates, sticky interactive primitive chapters (`noul`, `choice`, `score`), 60 fps frame-budget visualization, 4-model comparison, TypeScript developer guide, 14-benchmark Wilson CI explorer, and accessible FAQ.
- **Live Blink Native Demo (`/#play`)**: Classifies custom support tickets locally in your browser using the bundled `blink-native-10mb` weights (~9–10 MiB).
- **Device Benchmark (`/bench`)**: Measures real cold/warm inference latency, batch scaling (1/4/8 questions), edge cases, and stress tests directly on your hardware.

## Local Development

```bash
pnpm install
pnpm dev
```

Useful scripts:

```bash
pnpm check    # Astro + TypeScript diagnostics
pnpm build    # Production static build to dist/
pnpm preview  # Preview production build with COOP/COEP headers
```

## Deployment

Both `vercel.json` (Vercel) and `public/_headers` (Cloudflare Pages / Netlify) are preconfigured with:

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp`
- Immutable caching for `/models/*`

The lightweight `blink-native-10mb` weights are included in `public/models/blink-native-10mb/` so the live demo and default benchmark work out of the box. Larger optional profiles (`blink-native-v2`, `blink-v3`) can be placed under `public/models/<profile-id>/` when self-hosting.
