export interface EvalModel {
  readonly id: string;
  readonly size: number;
  readonly blind3: number;
  readonly all14: number;
  readonly ece15: number;
  readonly flipRate: number;
  readonly base?: boolean;
}

export interface BenchmarkRow {
  readonly id: string;
  readonly name: string;
  readonly split: 'blind' | 'open';
  readonly prim: 'noul' | 'choice' | 'score';
  readonly lang: string;
  readonly n: number;
  readonly r: Readonly<Record<string, readonly [number, number, number]>>;
}

export interface ModelCardData {
  readonly id: string;
  readonly tag: string;
  readonly ms: number | null;
  readonly fit: string;
  readonly lat: string;
  readonly rows: readonly (readonly [string, string])[];
}

export interface FaqItem {
  readonly question: string;
  readonly answer: string;
}

export interface ExperimentCard {
  readonly title: string;
  readonly description: string;
  readonly plate: 'question' | 'chip' | 'tomato' | 'icons';
  readonly href: string;
  readonly arrow: string;
}

export const GITHUB_REPO_URL = 'https://github.com/MarcosCamara01/blink-web';

export const EVAL_MODELS: readonly EvalModel[] = [
  { id: 'blink-v3', size: 161, blind3: 77.2, all14: 58.78, ece15: 17.57, flipRate: 19.24 },
  { id: 'blink-v2-pro', size: 257, blind3: 74.6, all14: 60.74, ece15: 13.03, flipRate: 25.85 },
  { id: 'blink-v2-nano', size: 71, blind3: 65.78, all14: 53.59, ece15: 13.88, flipRate: 43.22 },
  { id: 'qwen3-0.6b-base', size: 314, blind3: 58.78, all14: 43.25, ece15: 34.12, flipRate: 67.25, base: true },
  { id: 'lfm2-350m-base', size: 185, blind3: 25.64, all14: 34.9, ece15: 37.11, flipRate: 84.29, base: true },
  { id: 'gemma3-270m-base', size: 172, blind3: 29.49, all14: 30.82, ece15: 34.46, flipRate: 93.97, base: true },
];

export const BENCHMARKS: readonly BenchmarkRow[] = [
  {
    id: 'anli_r3_blind',
    name: 'ANLI R3',
    split: 'blind',
    prim: 'noul',
    lang: 'EN',
    n: 350,
    r: {
      'gemma3-270m-base': [55.14, 49.9, 60.27],
      'lfm2-350m-base': [54.86, 49.62, 59.99],
      'qwen3-0.6b-base': [44, 38.89, 49.24],
      'blink-v2-nano': [46.86, 41.69, 52.09],
      'blink-v2-pro': [60.57, 55.36, 65.55],
      'blink-v3': [65.43, 60.3, 70.22],
    },
  },
  {
    id: 'sib200_es_blind',
    name: 'SIB-200 ES',
    split: 'blind',
    prim: 'choice',
    lang: 'ES',
    n: 204,
    r: {
      'gemma3-270m-base': [18.63, 13.88, 24.53],
      'lfm2-350m-base': [12.25, 8.44, 17.46],
      'qwen3-0.6b-base': [62.25, 55.43, 68.62],
      'blink-v2-nano': [73.53, 67.08, 79.11],
      'blink-v2-pro': [79.41, 73.34, 84.39],
      'blink-v3': [80.88, 74.94, 85.69],
    },
  },
  {
    id: 'sib200_en_blind',
    name: 'SIB-200 EN',
    split: 'blind',
    prim: 'choice',
    lang: 'EN',
    n: 204,
    r: {
      'gemma3-270m-base': [14.71, 10.5, 20.22],
      'lfm2-350m-base': [9.8, 6.44, 14.66],
      'qwen3-0.6b-base': [70.1, 63.49, 75.96],
      'blink-v2-nano': [76.96, 70.72, 82.21],
      'blink-v2-pro': [83.82, 78.15, 88.24],
      'blink-v3': [85.29, 79.78, 89.5],
    },
  },
  {
    id: 'rte',
    name: 'RTE',
    split: 'open',
    prim: 'noul',
    lang: 'EN',
    n: 277,
    r: {
      'gemma3-270m-base': [47.65, 41.84, 53.53],
      'lfm2-350m-base': [73.29, 67.78, 78.15],
      'qwen3-0.6b-base': [60.65, 54.79, 66.22],
      'blink-v2-nano': [64.26, 58.46, 69.67],
      'blink-v2-pro': [79.06, 73.89, 83.44],
      'blink-v3': [56.68, 50.79, 62.38],
    },
  },
  {
    id: 'anli_r1',
    name: 'ANLI R1',
    split: 'open',
    prim: 'noul',
    lang: 'EN',
    n: 350,
    r: {
      'gemma3-270m-base': [55.43, 50.19, 60.55],
      'lfm2-350m-base': [47.14, 41.97, 52.38],
      'qwen3-0.6b-base': [43.14, 38.06, 48.38],
      'blink-v2-nano': [43.43, 38.33, 48.66],
      'blink-v2-pro': [57.71, 52.48, 62.78],
      'blink-v3': [60.29, 55.07, 65.27],
    },
  },
  {
    id: 'truthfulqa',
    name: 'TruthfulQA',
    split: 'open',
    prim: 'noul',
    lang: 'EN',
    n: 350,
    r: {
      'gemma3-270m-base': [49.71, 44.51, 54.93],
      'lfm2-350m-base': [44.57, 39.45, 49.81],
      'qwen3-0.6b-base': [49.14, 43.94, 54.36],
      'blink-v2-nano': [43.43, 38.33, 48.66],
      'blink-v2-pro': [41.43, 36.39, 46.66],
      'blink-v3': [37.14, 32.25, 42.32],
    },
  },
  {
    id: 'winogrande',
    name: 'WinoGrande',
    split: 'open',
    prim: 'choice',
    lang: 'EN',
    n: 350,
    r: {
      'gemma3-270m-base': [47.14, 41.97, 52.38],
      'lfm2-350m-base': [49.14, 43.94, 54.36],
      'qwen3-0.6b-base': [49.43, 44.23, 54.64],
      'blink-v2-nano': [52.57, 47.34, 57.75],
      'blink-v2-pro': [46.29, 41.13, 51.52],
      'blink-v3': [55.14, 49.9, 60.27],
    },
  },
  {
    id: 'hellaswag',
    name: 'HellaSwag',
    split: 'open',
    prim: 'choice',
    lang: 'EN',
    n: 350,
    r: {
      'gemma3-270m-base': [23.14, 19.03, 27.84],
      'lfm2-350m-base': [31.43, 26.79, 36.47],
      'qwen3-0.6b-base': [32.57, 27.87, 37.65],
      'blink-v2-nano': [30.86, 26.25, 35.88],
      'blink-v2-pro': [42.86, 37.78, 48.09],
      'blink-v3': [36.57, 31.7, 41.74],
    },
  },
  {
    id: 'trec',
    name: 'TREC-6',
    split: 'open',
    prim: 'choice',
    lang: 'EN',
    n: 500,
    r: {
      'gemma3-270m-base': [15.4, 12.5, 18.83],
      'lfm2-350m-base': [28.4, 24.62, 32.51],
      'qwen3-0.6b-base': [42.2, 37.95, 46.57],
      'blink-v2-nano': [57, 52.62, 61.27],
      'blink-v2-pro': [54.8, 50.42, 59.11],
      'blink-v3': [67.8, 63.58, 71.75],
    },
  },
  {
    id: 'mmlu_pro',
    name: 'MMLU-Pro (10-way)',
    split: 'open',
    prim: 'choice',
    lang: 'EN',
    n: 300,
    r: {
      'gemma3-270m-base': [9.67, 6.82, 13.54],
      'lfm2-350m-base': [9, 6.26, 12.78],
      'qwen3-0.6b-base': [11.33, 8.22, 15.42],
      'blink-v2-nano': [11, 7.94, 15.05],
      'blink-v2-pro': [20, 15.87, 24.89],
      'blink-v3': [13, 9.66, 17.28],
    },
  },
  {
    id: 'clinc150',
    name: 'CLINC150 + OOS (10-way)',
    split: 'open',
    prim: 'choice',
    lang: 'EN',
    n: 350,
    r: {
      'gemma3-270m-base': [8, 5.59, 11.32],
      'lfm2-350m-base': [11.71, 8.75, 15.51],
      'qwen3-0.6b-base': [30.29, 25.71, 35.29],
      'blink-v2-nano': [76.57, 71.86, 80.71],
      'blink-v2-pro': [84.29, 80.1, 87.72],
      'blink-v3': [82.57, 78.25, 86.19],
    },
  },
  {
    id: 'xstorycloze_es',
    name: 'XStoryCloze-ES',
    split: 'open',
    prim: 'choice',
    lang: 'ES',
    n: 350,
    r: {
      'gemma3-270m-base': [52, 46.77, 57.18],
      'lfm2-350m-base': [62.29, 57.1, 67.2],
      'qwen3-0.6b-base': [54, 48.76, 59.15],
      'blink-v2-nano': [67.43, 62.35, 72.13],
      'blink-v2-pro': [82.29, 77.94, 85.93],
      'blink-v3': [68.29, 63.23, 72.94],
    },
  },
  {
    id: 'fin_phrasebank',
    name: 'Financial PhraseBank',
    split: 'open',
    prim: 'score',
    lang: 'EN',
    n: 350,
    r: {
      'gemma3-270m-base': [12.86, 9.75, 16.77],
      'lfm2-350m-base': [31.71, 27.06, 36.77],
      'qwen3-0.6b-base': [29.43, 24.9, 34.41],
      'blink-v2-nano': [73.14, 68.27, 77.52],
      'blink-v2-pro': [74.57, 69.76, 78.85],
      'blink-v3': [72.29, 67.37, 76.71],
    },
  },
  {
    id: 'sst5',
    name: 'SST-5',
    split: 'open',
    prim: 'score',
    lang: 'EN',
    n: 400,
    r: {
      'gemma3-270m-base': [22, 18.22, 26.32],
      'lfm2-350m-base': [23, 19.14, 27.37],
      'qwen3-0.6b-base': [27, 22.88, 31.55],
      'blink-v2-nano': [33.25, 28.81, 38.01],
      'blink-v2-pro': [43.25, 38.48, 48.15],
      'blink-v3': [41.5, 36.77, 46.39],
    },
  },
];

export const MODEL_CARDS: readonly ModelCardData[] = [
  {
    id: 'blink-v3',
    tag: 'Lowest measured warm latency and highest Blind-3 accuracy.',
    ms: 10.4,
    fit: 'Fits in one frame',
    lat: '10.4 ms',
    rows: [
      ['Size', '161 MB'],
      ['Warm latency', '10.4 ms'],
      ['Base', 'LiquidAI LFM2-350M'],
      ['Architecture', '16 layers: 10 CausalConv + 6 GQA'],
      ['T*', '1.3148'],
      ['Blind-3', '77.2%'],
      ['Languages', 'EN / ES / JSON'],
    ],
  },
  {
    id: 'blink-v2-pro',
    tag: 'Highest All-14 accuracy and lowest calibration error in the comparison.',
    ms: 30,
    fit: 'Spans two frames',
    lat: '~30 ms',
    rows: [
      ['Size', '257 MB'],
      ['Warm latency', '~30 ms'],
      ['Base', 'Qwen3-0.6B (28 layers)'],
      ['Teacher', 'Qwen3-4B'],
      ['T*', '1.188'],
      ['Blind-3', '74.6%'],
      ['Languages', 'EN / ES / JSON'],
    ],
  },
  {
    id: 'blink-v2-nano',
    tag: 'The smallest download among these four profiles.',
    ms: 15,
    fit: 'Fits in one frame',
    lat: '~15 ms',
    rows: [
      ['Size', '71 MB'],
      ['Warm latency', '~15 ms'],
      ['Base', 'Gemma-3 270M, vocab pruned 262k → 32k'],
      ['Teacher', 'Qwen3-4B'],
      ['T*', '1.165'],
      ['Blind-3', '65.78%'],
      ['Languages', 'EN / ES / JSON'],
    ],
  },
  {
    id: 'blink-v4',
    tag: 'Multilingual classification with separate calibration for each question type.',
    ms: null,
    fit: 'No reference timing',
    lat: '',
    rows: [
      ['Size', '120 MB'],
      ['Warm latency', 'Unavailable'],
      ['Base', 'LFM2-350M pruned'],
      ['Teacher', 'Qwen3-14B'],
      ['Blind-3', '75.3%'],
      ['All-14', '55.2%'],
      ['Languages', 'Multilingual EU'],
    ],
  },
];

export const EXPERIMENTS: readonly ExperimentCard[] = [
  {
    title: 'Moderation',
    description: 'Check a message against a rule, choose a category or rate urgency directly in the browser.',
    plate: 'question',
    href: '#play',
    arrow: '↓',
  },
  {
    title: 'Game logic',
    description: 'Evaluate structured JSON game states and trigger branches inside a single 60 fps frame budget.',
    plate: 'chip',
    href: '#ch-choice',
    arrow: '→',
  },
  {
    title: 'Classification',
    description: 'Zero-shot entity checks (“Is this a fruit?”) returning calibrated probabilities instead of guesses.',
    plate: 'tomato',
    href: '#ch-noul',
    arrow: '→',
  },
  {
    title: 'Device benchmark',
    description: 'Measure real cold/warm latency, batch scaling and edge cases on your own GPU or CPU.',
    plate: 'icons',
    href: '/bench',
    arrow: '↗',
  },
];

export const FAQ_ITEMS: readonly FaqItem[] = [
  {
    question: 'Do I need a dedicated GPU?',
    answer:
      'No. Blink can use an integrated GPU through WebGPU. If the browser can’t find a compatible adapter, auto mode tries WebAssembly on the CPU. Some WebAssembly runtimes lack the operations these models need. For best compatibility, use a browser with WebGPU enabled.',
  },
  {
    question: 'Where does my text go?',
    answer:
      'The demo passes your text to the model in your browser. The browser requests the files it needs to run Blink, but it never sends your message to an inference service.',
  },
  {
    question: 'How much will I download?',
    answer:
      'The model and runtime determine the download size. The live ticket demo uses Blink Native (~9–10 MiB). Larger profiles like blink-v3 use about 160 MiB of weights on WebGPU or 171 MiB on WebAssembly, plus the tokenizer and runtime.',
  },
  {
    question: 'Can Blink write a reply?',
    answer:
      'Blink returns a probability, a choice from your list or a score on your scale. For a support ticket, it can pick the right team and estimate urgency. Your app decides what happens next.',
  },
  {
    question: 'When should a person review a decision?',
    answer:
      'Start with examples your team has already labeled. Check how often Blink gets each category wrong, then set a threshold for manual review. Keep a person involved when a mistake could have serious consequences.',
  },
];
