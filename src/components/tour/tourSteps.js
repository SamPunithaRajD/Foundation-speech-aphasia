/**
 * Data for Nico's Guided Research Tour.
 *
 * Each step names the application page it belongs to (the page keys used by App's `go()`), a stable
 * `[data-tour]` target (null = centred panel without a spotlight), Nico's expression and the narration.
 * `status` lets a step read the maturity label that the live page itself shows, so the tour never states a
 * different implementation status from the one on screen.
 */
import { STAGE_MATURITY } from '../../pages/stageMaturity.js';

export const TOUR_STAGES = [
  { page: 'Overview', label: 'Overview' },
  { page: 'Research framework', label: 'Research framework' },
  { page: 'Models', label: 'Speech models' },
  { page: 'New analysis', label: 'New analysis' },
];

const t = selector => `[data-tour="${selector}"]`;

const PIPELINE = [
  ['01', 'Speech input', 'listening', 'You provide a speech recording. It is validated, converted to mono 16 kHz and cleaned up before anything else runs.'],
  ['02', 'Foundation models', 'processing', 'Speech encoders such as wav2vec 2.0, HuBERT, WavLM and the Whisper encoder turn the audio into embeddings — numbers that summarise how it sounds.'],
  ['03', 'Language analysis', 'thinking', 'Whisper transcribes the speech, and language features such as vocabulary variety and speech rate are measured from the transcript.'],
  ['04', 'Multimodal fusion', 'processing', 'The idea is to combine the acoustic and language evidence into one representation.'],
  ['05', 'Severity estimate', 'curious', 'A model estimates severity — only when an eligible, evaluated model is installed. Otherwise the app says so instead of guessing.'],
  ['06', 'Explainability', 'happy', 'Explanations show which features pushed an estimate up or down. They describe the model, not medical causes.'],
];

const FRAMEWORK = [
  ['01', 'Speech signal', 'listening', 'Everything begins with a speech recording. This is the input the application processes.'],
  ['02', 'Foundation models', 'processing', 'Speech foundation models learn useful representations from speech. These representations are candidates for the research pipeline.'],
  ['03', 'Clinical language analysis', 'thinking', 'The transcript gives another perspective. Language features describe vocabulary and other linguistic characteristics.'],
  ['04', 'Multimodal fusion', 'processing', 'This stage explores combining complementary information from the speech and language representations.'],
  ['05', 'Transformer classifier', 'curious', 'This proposed stage explores how the combined information could be used for severity estimation.'],
  ['06', 'Explainable AI', 'happy', "Explainability aims to make a model's output inspectable by showing which features contributed to it."],
];

export const TOUR_STEPS = [
  // ── Stage 1: Overview ────────────────────────────────────────────────────────────────
  { id: 'welcome', page: 'Overview', target: null, expression: 'happy', title: 'Welcome aboard',
    text: "Hey! I'm Nico. I'll be your guide through FoundationSpeech-Aphasia. Let's discover how everything works!" },
  { id: 'home-identity', page: 'Overview', target: t('home-identity'), expression: 'curious', title: 'The research identity',
    text: "This is more than a speech-processing interface. It's a research workspace designed to make speech analysis and model behaviour easier to explore." },
  { id: 'home-framework', page: 'Overview', target: t('home-framework'), expression: 'thinking', title: 'The proposed framework',
    text: "Here's the big picture. We begin with speech and move through representations, language analysis, fusion, prediction and explainability." },
  ...PIPELINE.map(([n, title, expression, text], i) => ({
    id: `home-flow-${n}`, page: 'Overview', target: t(`home-flow-${n}`), expression, title: `${n} · ${title}`, text,
    status: STAGE_MATURITY[i], substep: [i + 1, PIPELINE.length],
  })),
  { id: 'home-workspace', page: 'Overview', target: t('home-workspace'), expression: 'curious', title: 'The analysis workspace',
    text: 'This is where you work with a speech sample, inspect the transcript, explore computed features and see what the backend actually supports. “Open analysis workspace” takes you straight to New analysis.' },
  { id: 'home-reporting', page: 'Overview', target: t('home-reporting'), expression: 'happy', title: 'Reporting',
    text: 'Each analysis can be presented as a structured report that brings together the available research output and its limitations.' },

  // ── Stage 2a: Research framework ─────────────────────────────────────────────────────
  { id: 'framework-heading', page: 'Research framework', target: t('framework-heading'), expression: 'curious', title: 'Research architecture',
    text: "Let's look more closely at the research architecture. Each row is one part of the proposed framework, with its current status on the right." },
  ...FRAMEWORK.map(([n, title, expression, text], i) => ({
    id: `framework-stage-${n}`, page: 'Research framework', target: t(`framework-stage-${n}`), expression,
    title, titleFrom: 'b', text, statusFrom: '.arch-state', status: STAGE_MATURITY[i], substep: [i + 1, FRAMEWORK.length],
  })),
  { id: 'framework-scope', page: 'Research framework', target: t('framework-scope'), expression: 'thinking', title: 'Scope and limitations',
    text: 'Research needs transparency. Proposed architecture, implemented components and validated results are not the same thing — this panel says exactly where those boundaries are.' },

  // ── Stage 2b: Models ─────────────────────────────────────────────────────────────────
  { id: 'models-heading', page: 'Models', target: t('models-heading'), expression: 'curious', title: 'Speech model framework',
    text: "Now let's meet the speech encoders. Each one gives a different representation of the audio." },
  { id: 'models-mode', page: 'Models', target: t('models-mode'), expression: 'thinking', title: 'Single model or multi-model',
    text: 'Choose whether to explore one speech encoder or a multi-model configuration. I won’t change your selection — the options that can actually run depend on the backend.' },
  { id: 'model-wav2vec', page: 'Models', target: t('model-wav2vec-2.0'), expression: 'listening', title: 'wav2vec 2.0', statusFrom: '.badge',
    text: 'A self-supervised model that learns contextual speech representations from raw audio, without needing transcripts.' },
  { id: 'model-hubert', page: 'Models', target: t('model-hubert'), expression: 'listening', title: 'HuBERT', statusFrom: '.badge',
    text: 'Learns by predicting hidden (masked) parts of speech from their context — another route to strong speech representations.' },
  { id: 'model-whisper', page: 'Models', target: t('model-whisper-encoder'), expression: 'processing', title: 'Whisper encoder', statusFrom: '.badge',
    text: 'Representations taken from inside a speech-recognition model. This is different from the transcript that Whisper writes out.' },
  { id: 'model-wavlm', page: 'Models', target: t('model-wavlm'), expression: 'listening', title: 'WavLM', statusFrom: '.badge',
    text: 'A speech representation model trained to cope with varied conditions such as noise and overlapping speakers.' },
  { id: 'models-selection', page: 'Models', target: t('models-selection'), expression: 'curious', title: 'Model selection',
    text: 'Selecting an encoder changes the research configuration. The backend decides which weights are installed and which models can actually be used — the badge on each card shows that.' },

  // ── Stage 3: New analysis ────────────────────────────────────────────────────────────
  { id: 'analysis-intro', page: 'New analysis', target: t('analysis-intro'), expression: 'happy', title: 'Time to put it into practice',
    text: "Now you've seen the research framework and its speech models. Let's put the workflow into practice!" },
  { id: 'analysis-input', page: 'New analysis', target: t('analysis-input'), expression: 'listening', title: 'Audio input',
    text: 'Start with a speech sample: drop a file here or record in the browser just below. Accepted: WAV, MP3, M4A, FLAC, OGG or WEBM, up to 100 MB, between 0.5 seconds and 10 minutes long. The backend validates it before processing.' },
  { id: 'analysis-config', page: 'New analysis', target: t('analysis-config'), expression: 'thinking', title: 'Model configuration',
    text: 'Choose a multi-model representation (all installed encoders) or a single model. Only models the backend reports as installed are used; unavailable ones are reported, never substituted.' },
  { id: 'analysis-start', page: 'New analysis', target: t('analysis-start'), expression: 'curious', title: 'Start the analysis',
    text: "Once your sample is ready, start the analysis. The backend processes the audio and produces the outputs it currently supports. I won't start anything for you." },
  { id: 'analysis-next', page: 'New analysis', target: t('analysis-next'), expression: 'processing', title: 'What happens next',
    list: [
      ['Audio preprocessing', 'available'],
      ['Whisper transcription', 'available'],
      ['Speech embeddings (installed encoders)', 'available'],
      ['Language and acoustic features', 'available'],
      ['Severity estimate — only when an eligible model is installed (currently a text-only pilot, not clinically validated)', 'conditional'],
      ['Explanations — only when a severity estimate was produced', 'conditional'],
      ['Research report (PDF)', 'available'],
    ],
    text: 'Here is what the pipeline does with your sample:' },
  { id: 'analysis-history', page: 'New analysis', target: t('nav-history'), expression: 'success', title: 'Results and history',
    text: 'Finished analyses open automatically. You can revisit any of them later from Analysis history, and download each report from there or from Reports.' },
];

export const TOTAL_STEPS = TOUR_STEPS.length;
export const stageIndexOf = page => TOUR_STAGES.findIndex(s => s.page === page);
