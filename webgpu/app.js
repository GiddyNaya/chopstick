// Chopstick v1, entirely in the browser.
//
//   microphone -> Moonshine Tiny (Transformers.js, on the processor) -> turn detection
//              -> LFM2.5 1.2B (WebLLM, WebGPU) -> Phonon 31m (phonon-tts) -> speakers
//
// Nothing is sent to a server: the three networks are downloaded once, cached by the browser,
// and run on this device. The turn detection, speech chunking and prompts are ports of
// chopstick/turn.py, chopstick/tts.py and chopstick/config.py.

const REPO = "https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/";
const LLM_MODEL = "LFM2.5-1.2B-Instruct-q4f16_1-MLC";
const LLM_MODEL_F32 = "LFM2.5-1.2B-Instruct-q4f32_1-MLC";
const ASR_MODEL = "onnx-community/moonshine-tiny-ONNX";
// Where WebGPU cannot run the language model, the published file itself runs on the processor.
const LLM_GGUF = REPO + "llm/LFM2.5-1.2B-Instruct-Q4_K_M.gguf";
const LIBS = {
  webllm: "https://esm.run/@mlc-ai/web-llm@0.2.89",
  wllama: "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.1.0/esm/",
  transformers: "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2",
  phonon: "https://cdn.jsdelivr.net/npm/phonon-tts@0.10.0/",
};
const DEFAULT_VOICE = "Brooklyn";
const PATIENCE = 1.0; // seconds added to the waits before replying, as in the web demo
const MIC_RATE = 16000;
const BLOCK = 640 / MIC_RATE; // seconds per microphone block

const $ = (id) => document.getElementById(id);
const el = Object.fromEntries(
  ["status", "mic", "hint", "loading", "caption", "said", "log", "compose", "text", "send", "bargein",
   "voice", "stop", "reset", "mode", "timer", "call", "mute", "hangup", "context", "where", "download", "cancel", "delete-model"].map((id) => [id, $(id)]),
);

// --------------------------------------------------------------- text rules

const DANGLING = new Set(
  `a an the and but or nor so because although though while if unless until
   when where which who whom whose that than then as since whether
   to of in on at by for with from into onto about over under between through
   during without within is are was were am be been being do does did have
   has had will would can could should shall may might must
   my your his her its our their this these those some any every each
   i we you he she they it not very really just also plus like
   um uh er ah hmm mm erm well`.split(/\s+/),
);
const CLOSED = new Set(
  `yes yeah yep yup no nope nah ok okay sure thanks please stop cancel hello hi
   hey bye goodbye right correct exactly maybe definitely absolutely continue`.split(/\s+/),
);
const words = (text) => text.toLowerCase().match(/[a-z0-9']+/g) || [];

/** "complete", "incomplete" or "neutral" for the turn so far. */
function classify(raw) {
  const text = raw.trim();
  const w = words(text);
  if (!w.length) return "incomplete";
  const last = w[w.length - 1];
  if (/(\.\.\.|…|,|-|—|:|;)$/.test(text)) return "incomplete";
  if (DANGLING.has(last) && !text.endsWith("?")) return "incomplete";
  if (/[?!]$/.test(text)) return "complete";
  if (w.length <= 2 && w.every((x) => CLOSED.has(x))) return "complete";
  if (text.endsWith(".") && w.length >= 3) return "complete";
  return "neutral";
}

/** Seconds of silence after which the turn so far counts as over. */
function holdFor(text, turn) {
  const kind = classify(text);
  const clearlyFinished = kind === "complete" && (/[?!]$/.test(text.trim()) || words(text).every((x) => CLOSED.has(x)));
  if (clearlyFinished) return turn.hold_question + PATIENCE * 0.7;
  if (kind === "complete") return turn.hold_complete + PATIENCE;
  if (kind === "neutral") return turn.hold_neutral + PATIENCE;
  return turn.hold_incomplete + PATIENCE * 0.7;
}

const ABOUT_QUESTION = new RegExp(
  "who (made|built|created|developed|trained|designed|owns) you" +
    "|who('s| is) (your|the) (creator|maker|developer|author)" +
    "|(what|who|which) are you\\b|your name|about (you\\b|yourself)" +
    "|(what|which) (model|ai|llm|kind of (ai|model|assistant))" +
    "|are you (chat ?gpt|gpt|gemini|siri|alexa|claude|llama|an? (ai|robot|human|person|bot|model|llm))" +
    "|how (do|does|did) (you|this|it) work|how (were|was) you (made|built|trained|created|developed)" +
    "|how (big|large|small) are you|(internet|wi-?fi|cloud|offline|on.?device|open.?source)" +
    "|chopstick|moonshine|phonon|gradium|giddy ?naya|hugging ?face|github|download you" +
    "|how many voices|what languages? (do|can) you|your (voices?|model|creator|developer|maker|size)" +
    "|where (do|are) you (run|running|from)",
  "i",
);

const ABBREVIATIONS = ["mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc.", "no."];
const cleanForSpeech = (text) =>
  text.replace(/[*_#`~|<>[\]{}\\]|[\u{1F000}-\u{1FAFF}☀-➿]/gu, "").replace(/\s+/g, " ").trim();

/** Cuts a token stream into speakable chunks: sentences, with an early first clause. */
class SpeechChunker {
  constructor(firstMin = 24, max = 220) {
    Object.assign(this, { buf: "", first: true, firstMin, max });
  }
  push(delta) {
    this.buf += delta;
    const out = [];
    for (let cut = this.findCut(); cut != null; cut = this.findCut()) {
      const chunk = cleanForSpeech(this.buf.slice(0, cut));
      this.buf = this.buf.slice(cut);
      if (chunk) {
        out.push(chunk);
        this.first = false;
      }
    }
    return out;
  }
  flush() {
    const chunk = cleanForSpeech(this.buf);
    this.buf = "";
    return chunk ? [chunk] : [];
  }
  findCut() {
    for (const m of this.buf.matchAll(/[.!?]+["')\]]*\s/g)) {
      const end = m.index + m[0].length;
      const head = this.buf.slice(0, end).trimEnd().toLowerCase();
      if (!ABBREVIATIONS.some((a) => head.endsWith(a))) return end;
    }
    if (this.first) {
      for (const m of this.buf.matchAll(/[,;:—–]\s/g)) {
        const end = m.index + m[0].length;
        if (end >= this.firstMin) return end;
      }
    }
    if (this.buf.length > this.max) {
      const space = this.buf.lastIndexOf(" ", this.max - 1);
      return space > 0 ? space + 1 : this.max;
    }
    return null;
  }
}

const GREETINGS = [
  "Hi, I'm {name}. What would you like to talk about?",
  "Hello, {name} here. What's on your mind?",
  "Hey there, this is {name}. How can I help you today?",
  "Hi, it's {name}. What can I do for you?",
  "Hello! I'm {name}. What are we talking about today?",
  "Hey, {name} speaking. What would you like to know?",
  "Hi there, I'm {name}. Ask me anything.",
  "Good to hear from you. I'm {name}. What's up?",
];

// ------------------------------------------------------------------ loading

let config = null; // the published config.json: prompts and turn settings
let asr = null; // (Float32Array at 16 kHz) -> text
let llm = null; // { stream(messages, signal) -> text deltas, stop(), reset() }
let plan = "webgpu"; // or "processor": where the language model will run in this browser
let tts = null; // PhononTTS
let voice = DEFAULT_VOICE;
const where = {}; // which device each network runs on, for the footer

function progress(part, text) {
  let row = el.loading.querySelector(`[data-part="${part}"]`);
  if (!row) {
    row = document.createElement("p");
    row.dataset.part = part;
    el.loading.append(row);
  }
  row.textContent = text;
}

const megabytes = (n) => `${(n / 1e6).toFixed(0)} MB`;

// One bar for the whole download: megabytes in so far of each part, against SIZE.
const got = { asr: 0, tts: 0, llm: 0 };

function overall(part, megabytesIn) {
  if (part) got[part] = Math.min(SIZE[part], megabytesIn);
  // The libraries' own code arrives alongside the parts, so it is counted in step with them.
  const parts = SIZE.asr + SIZE.tts + SIZE.llm;
  const total = SIZE.total;
  const done = (got.asr + got.tts + got.llm) * (total / parts);
  const percent = Math.round((done / total) * 100);
  const bar = $("overall");
  bar.hidden = false;
  bar.querySelector("span").style.width = `${percent}%`;
  bar.querySelector(".bar").setAttribute("aria-valuenow", String(percent));
  $("overall-text").textContent = `${Math.round(done)} MB of ${total} MB (${percent}%)`;
}

async function loadRecognizer() {
  progress("asr", "Speech recognition: loading…");
  const { pipeline } = await import(LIBS.transformers);
  const totals = new Map();
  const onProgress = (p) => {
    if (p.status !== "progress" || !p.total) return;
    totals.set(p.file, [p.loaded, p.total]);
    const [loaded, total] = [...totals.values()].reduce((a, b) => [a[0] + b[0], a[1] + b[1]], [0, 0]);
    progress("asr", `Speech recognition: ${megabytes(loaded)} of ${megabytes(total)}`);
    overall("asr", loaded / 1e6);
  };
  const start = async (device, decoder) => {
    const pipe = await pipeline("automatic-speech-recognition", ASR_MODEL, {
      device,
      dtype: { encoder_model: "fp32", decoder_model_merged: decoder },
      progress_callback: onProgress,
    });
    const run = async (pcm) => ((await pipe(pcm)).text || "").trim();
    // Run it once now. This compiles its graphics programs, so the first words are not slow,
    // and it is where a browser whose WebGPU cannot run the network says so.
    await run(new Float32Array(MIC_RATE));
    return run;
  };
  // On the processor by default. The network is small enough that it is faster there than on
  // WebGPU (130 ms against 360 ms for a 2.6-second question on an M1 Max), and it runs in
  // every browser, where the WebGPU build fails to compile in some. ?asr=webgpu in the address
  // tries the graphics chip.
  if (new URLSearchParams(location.search).get("asr") === "webgpu" && navigator.gpu) {
    try {
      asr = await start("webgpu", "q4");
      where.asr = "WebGPU";
    } catch (error) {
      console.warn("Speech recognition could not run on WebGPU here; using the processor.", error);
    }
  }
  if (!asr) {
    asr = await start("wasm", "q8");
    where.asr = "the processor";
  }
  overall("asr", SIZE.asr);
  progress("asr", `Speech recognition: ready (Moonshine Tiny, ${where.asr})`);
}

/**
 * Whether this browser's WebGPU can run the language model. The WebGPU build needs ten storage
 * buffers in a shader, which some browsers do not allow.
 */
async function pickPlan() {
  const asked = new URLSearchParams(location.search).get("llm");
  if (asked === "processor") return "processor";
  try {
    const adapter = navigator.gpu && (await navigator.gpu.requestAdapter());
    if (adapter && adapter.limits.maxStorageBuffersPerShaderStage >= 10) return "webgpu";
  } catch {}
  return "processor";
}

async function loadReasonerWebGPU() {
  const adapter = await navigator.gpu.requestAdapter();
  // The smaller build needs 16-bit floats in shaders; a browser without them gets the 32-bit one.
  const model = adapter.features.has("shader-f16") ? LLM_MODEL : LLM_MODEL_F32;
  const webllm = await import(LIBS.webllm);
  const engine = await webllm.CreateMLCEngine(model, {
    initProgressCallback: (p) => {
      progress("llm", `Language model: ${Math.round(p.progress * SIZE.llm)} MB of ${SIZE.llm} MB`);
      overall("llm", p.progress * SIZE.llm);
    },
  });
  where.llm = "WebGPU";
  llm = {
    async *stream(messages) {
      const parts = await engine.chat.completions.create({
        messages,
        stream: true,
        temperature: config.llm.temperature,
        top_p: config.llm.top_p,
        max_tokens: config.llm.max_tokens,
      });
      for await (const part of parts) {
        const delta = part.choices[0]?.delta?.content;
        if (delta) yield delta;
      }
    },
    stop: () => engine.interruptGenerate(),
    reset: () => engine.resetChat?.(),
  };
}

async function loadReasonerProcessor() {
  const { Wllama } = await import(LIBS.wllama + "index.js");
  const wllama = new Wllama({ default: LIBS.wllama + "wasm/wllama.wasm" });
  await wllama.loadModelFromUrl(LLM_GGUF, {
    n_ctx: config.llm.n_ctx,
    n_gpu_layers: 0, // this path is for browsers whose WebGPU could not be relied on
    progressCallback: ({ loaded, total }) => {
      progress("llm", `Language model: ${megabytes(loaded)} of ${megabytes(total)}`);
      overall("llm", loaded / 1e6);
    },
  });
  const threads = wllama.isMultithread() ? "several threads" : "one thread";
  where.llm = `the processor, ${threads}`;
  llm = {
    async *stream(messages, signal) {
      const parts = await wllama.createChatCompletion({
        messages,
        stream: true,
        abortSignal: signal,
        temperature: config.llm.temperature,
        top_p: config.llm.top_p,
        max_tokens: config.llm.max_tokens,
      });
      for await (const part of parts) {
        const delta = part.choices?.[0]?.delta?.content;
        if (delta) yield delta;
      }
    },
    stop: () => {},
    reset: () => {},
  };
}

async function loadReasoner() {
  progress("llm", "Language model: loading…");
  if (plan === "webgpu") {
    try {
      await loadReasonerWebGPU();
    } catch (error) {
      console.warn("The language model could not start on WebGPU here; using the processor.", error);
      progress("llm", "Language model: not on this graphics chip, switching to the processor…");
      SIZE.llm = SIZE.llmProcessor;
      got.llm = 0;
      plan = "processor";
    }
  }
  if (!llm) await loadReasonerProcessor();
  overall("llm", SIZE.llm);
  progress("llm", `Language model: ready (LFM2.5 1.2B, ${where.llm})`);
}

async function loadSpeaker(voices) {
  progress("tts", "Voice: loading…");
  const { PhononTTS } = await import(LIBS.phonon + "index.js");
  const base = REPO + "tts/";
  // A worker must come from this page's origin: this one-line module pulls in the package's.
  const worker = URL.createObjectURL(new Blob([`import "${LIBS.phonon}worker.js";`], { type: "text/javascript" }));
  const seen = new Map();
  tts = await PhononTTS.load({
    lang: "en",
    model: {
      weights: { q8: base + "model.q8.gguf" },
      tokenizer: base + "tokenizer.json",
      config: base + "config.json",
      voices: Object.fromEntries(voices.map((v) => [v.name, base + "voices/" + encodeURIComponent(v.name) + ".safetensors"])),
      defaultVoice: DEFAULT_VOICE,
    },
    device: "auto",
    voices: [voice],
    workerUrl: worker,
    onProgress: ({ file, loaded, total }) => {
      seen.set(file, [loaded, total || loaded]);
      const [a, b] = [...seen.values()].reduce((x, y) => [x[0] + y[0], x[1] + y[1]], [0, 0]);
      progress("tts", `Voice: ${megabytes(a)} of ${megabytes(b)}`);
      overall("tts", a / 1e6);
    },
  });
  where.tts = tts.device === "webgpu" ? "WebGPU" : `processor, ${tts.threads} thread${tts.threads === 1 ? "" : "s"}`;
  overall("tts", SIZE.tts);
  progress("tts", `Voice: ready (Phonon 31m, ${where.tts})`);
}

// Megabytes downloaded on a first visit, from the sizes of the files each library fetches:
// the language model's 35 files, the voice's weights with one voice, the recognizer's encoder
// and 8-bit decoder, and the three libraries' own code.
const SIZE = { llm: 663, llmProcessor: 731, tts: 65, asr: 55, runtime: 25 };
Object.defineProperty(SIZE, "total", { get: () => SIZE.llm + SIZE.tts + SIZE.asr + SIZE.runtime });

// Nothing is downloaded until the person asks for it, and they can stop it part-way. The name
// carries the language model, so a browser that holds an earlier one is asked again.
const DOWNLOADED = "chopstick-webgpu-downloaded-lfm2.5";
let loading = false;
const has = (key) => {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
};

function offer(note = "") {
  const kept = has(DOWNLOADED) === "1";
  el.status.textContent = "Not loaded";
  el.download.hidden = false;
  el.cancel.hidden = true;
  el.download.textContent = kept ? "Load the model" : `Download the model (${SIZE.total} MB)`;
  el.hint.textContent =
    note ||
    (kept
      ? "The model is already in this browser. Loading it takes a few seconds."
      : `Chopstick runs entirely in this browser. It needs to download its model first: ${SIZE.total} MB, kept for next time. ` +
        `That is the language model (${SIZE.llm} MB), the voice (${SIZE.tts} MB), speech recognition (${SIZE.asr} MB) ` +
        `and about ${SIZE.runtime} MB of code to run them.` +
        (plan === "processor" ? " This browser's WebGPU cannot run the language model, so it will run on the processor, which is slower." : ""));
}

async function load() {
  if (loading) return;
  loading = true;
  el.download.hidden = true;
  el.cancel.hidden = false;
  el.status.textContent = "Loading";
  el.hint.textContent =
    has(DOWNLOADED) === "1"
      ? "Loading the model from this browser's storage."
      : `Downloading the model into this browser: ${SIZE.total} MB the first time, then it is kept.`;
  overall();
  try {
    const [cfg, voices] = await Promise.all([
      fetch(REPO + "config.json").then((r) => r.json()),
      fetch(REPO + "tts/voices.json").then((r) => r.json()),
    ]);
    config = cfg;
    listVoices(voices);
    // One after another: three downloads at once are no faster, and the errors are clearer.
    await loadRecognizer();
    await loadSpeaker(voices);
    await loadReasoner();
    progress("warm", "Warming up…");
    // Run each network once: the first use compiles its graphics programs, and reads the prompt.
    for await (const delta of llm.stream(messages("Hello"))) {
      void delta;
      break; // one token is enough
    }
    llm.stop();
    await tts.synth("Hi.", { voice });
  } catch (error) {
    console.error(error);
    el.status.dataset.state = "error";
    el.status.textContent = "Could not load";
    // The first line is enough: a graphics error can run to pages of shader source.
    const reason = String(error.message || error).split("\n")[0].slice(0, 160);
    el.hint.textContent = `Could not load the model in this browser: ${reason} Chrome or Edge on a computer is the safest choice.`;
    el.download.hidden = false;
    el.download.textContent = "Try again";
    $("overall").hidden = true;
    el.cancel.hidden = true;
    loading = false;
    return;
  }
  try {
    localStorage.setItem(DOWNLOADED, "1");
  } catch {}
  el.cancel.hidden = true;
  $("overall").hidden = true;
  showStorage();
  document.body.dataset.ready = "1";
  el.loading.replaceChildren();
  el.where.textContent = `Running in this browser: recognition on ${where.asr}, language model on ${where.llm}, voice on ${where.tts}.`;
  for (const control of [el.mic, el.call, el.text, el.send, el.reset, el.voice]) control.disabled = false;
  el.hint.textContent = "Start a call and just talk.";
  render();
}

// ----------------------------------------------------------------- playback

let player = null;
let playhead = 0;
const scheduled = new Set();
let playStarted = 0; // when the reply in progress became audible, for the echo floor

function ensurePlayer() {
  if (!player) player = new AudioContext();
  if (player.state === "suspended") player.resume();
}

/** Schedule a piece of the reply; returns the time it will start playing. */
function playChunk(samples) {
  ensurePlayer();
  const buffer = player.createBuffer(1, samples.length, tts.sampleRate);
  buffer.copyToChannel(samples, 0);
  const source = player.createBufferSource();
  source.buffer = buffer;
  source.connect(player.destination);
  const at = Math.max(player.currentTime + 0.03, playhead);
  source.start(at);
  playhead = at + buffer.duration;
  scheduled.add(source);
  source.onended = () => {
    scheduled.delete(source);
    render();
  };
  if (!playStarted) playStarted = performance.now();
  render();
  return at;
}

function dropAudio() {
  for (const source of scheduled) {
    source.onended = null;
    try {
      source.stop();
    } catch {}
  }
  scheduled.clear();
  playhead = 0;
  render();
}

const isSpeaking = () => scheduled.size > 0;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ------------------------------------------------------------- conversation

let history = []; // {role, content}, without the system prompt
let carry = ""; // what the user said before a reply nobody heard
let replying = false;
let current = null; // the reply in progress: { cancelled, abort }
let reply = null; // its bubble
const TYPING_MS = 400;

function messages(userText) {
  let system = config.llm.system_prompt;
  if (config.llm.about && ABOUT_QUESTION.test(userText)) {
    system += " Facts about you, for this answer: " + config.llm.about;
  }
  const keep = config.llm.max_history_turns * 2;
  return [{ role: "system", content: system }, ...history.slice(-keep), { role: "user", content: userText }];
}

/** Stop the reply in progress. */
function interrupt() {
  if (!current) return;
  current.cancelled = true;
  current.abort.abort();
  try {
    llm.stop();
  } catch {}
  dropAudio();
}

/**
 * Answer `userText`, or with `say` speak a line as the model's own turn (a greeting).
 * Resolves when the reply has been heard or cut off.
 */
async function respond(userText, say = "") {
  interrupt();
  while (current) await sleep(10); // the reply being cut off finishes first
  if (!say) {
    if (carry) [userText, carry] = [`${carry} ${userText}`, ""];
    userText = userText.trim();
    if (!userText) return;
    addTurn("user", userText);
  }
  const me = (current = { cancelled: false, abort: new AbortController() });
  replying = true;
  playStarted = 0;
  reply = startReply();
  const started = performance.now();
  let firstAudio = null;
  const spoken = []; // [start time on the audio clock, text] of each chunk
  const queue = [];
  let queueDone = false;
  let written = "";

  const speaking = (async () => {
    for (;;) {
      if (queue.length) {
        const chunk = queue.shift();
        if (me.cancelled) continue;
        let first = true;
        try {
          for await (const pcm of tts.stream(chunk, { voice, signal: me.abort.signal })) {
            if (me.cancelled) break;
            const at = playChunk(pcm);
            if (first) {
              spoken.push([at, chunk]);
              first = false;
              if (firstAudio == null) {
                firstAudio = performance.now() - started;
                reveal(reply);
              }
            }
          }
        } catch (error) {
          if (!me.cancelled) console.error(error);
        }
      } else if (queueDone) {
        break;
      } else {
        await sleep(15);
      }
    }
  })();

  const chunker = new SpeechChunker(config.tts.first_chunk_min_chars, config.tts.chunk_max_chars);
  const take = (delta) => {
    written += delta;
    reply.text = written;
    paint(reply);
    for (const chunk of chunker.push(delta)) queue.push(chunk);
  };
  try {
    if (say) {
      take(say);
    } else {
      for await (const delta of llm.stream(messages(userText), me.abort.signal)) {
        if (me.cancelled) break;
        take(delta);
      }
    }
    if (!me.cancelled) for (const chunk of chunker.flush()) queue.push(chunk);
  } catch (error) {
    if (!me.cancelled) console.error(error);
  }
  queueDone = true;
  await speaking;
  while (!me.cancelled && isSpeaking()) await sleep(30); // the reply is over when it has been heard

  let heard = written.trim();
  if (me.cancelled) {
    // Remember only what the user actually heard.
    const now = player ? player.currentTime : 0;
    const begun = spoken.filter(([at]) => at < now - config.turn.min_heard).map(([, text]) => text);
    heard = begun.join(" ");
  }
  if (heard) {
    if (!say) history.push({ role: "user", content: userText });
    history.push({ role: "assistant", content: heard });
  } else if (!say) {
    carry = userText; // cut off before it was heard: it belongs to the next turn
  }
  showContext(estimateTokens(), CONTEXT_TOKENS);
  if (!heard) discard(reply);
  else {
    reply.text = heard;
    const notes = [];
    if (firstAudio != null && !say) notes.push(`first audio ${Math.round(firstAudio)} ms after the turn ended`);
    if (me.cancelled) notes.push("interrupted");
    reply.meta = notes.join(" · ");
    reveal(reply);
  }
  reply = null;
  replying = false;
  current = null;
  render();
}

// ---------------------------------------------------- microphone and turns

let capture = null;
let micOn = false;
let muted = false;
let hearing = false;

// The turn in progress.
let floor = 0.003; // running estimate of the background level
let preroll = []; // the last blocks before speech began
let utterance = null; // { blocks: Float32Array[], loudBlocks, lastLoud (s), text, textAt (blocks), busy }
let clock = 0; // seconds of microphone audio so far
let loudRun = 0;
let bargeLoud = 0;
let echoFloor = 0;

async function startMic() {
  const media = await navigator.mediaDevices.getUserMedia({
    // The browser's echo canceller removes the model's own voice from the microphone, which is
    // what makes interrupting it on speakers possible.
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const context = new AudioContext({ sampleRate: MIC_RATE });
  await context.audioWorklet.addModule("capture.js");
  const node = new AudioWorkletNode(context, "capture");
  node.port.onmessage = (message) => onMicBlock(message.data);
  context.createMediaStreamSource(media).connect(node);
  const silent = context.createGain(); // keeps the graph running without playing the mic back
  silent.gain.value = 0;
  node.connect(silent).connect(context.destination);
  capture = { context, media };
}

function stopMic() {
  if (!capture) return;
  capture.media.getTracks().forEach((track) => track.stop());
  capture.context.close();
  capture = null;
  utterance = null;
  hearing = false;
  document.documentElement.style.setProperty("--level", 0);
}

function join(blocks) {
  const out = new Float32Array(blocks.reduce((n, b) => n + b.length, 0));
  let at = 0;
  for (const b of blocks) {
    out.set(b, at);
    at += b.length;
  }
  return out;
}

/** Transcribe the turn so far, one request at a time; the newest audio wins. */
async function transcribe(u) {
  if (u.busy) return;
  u.busy = true;
  const upTo = u.blocks.length;
  try {
    const text = await asr(join(u.blocks.slice(0, upTo)));
    if (utterance === u) {
      u.text = text;
      u.textAt = upTo;
      el.caption.textContent = text;
    }
  } catch (error) {
    console.error(error);
  }
  u.busy = false;
}

function onMicBlock(block) {
  clock += BLOCK;
  let sum = 0;
  for (let i = 0; i < block.length; i++) sum += block[i] * block[i];
  const rms = Math.sqrt(sum / block.length);
  document.documentElement.style.setProperty("--level", Math.min(1, rms * 8).toFixed(2));
  if (muted || !asr) return;

  const loud = rms > Math.max(floor * 3, 0.008);
  // Drift up slowly, so steady noise stops counting as speech; drop quickly in silence.
  floor = loud ? floor + (rms - floor) * (BLOCK / 30) : Math.max(0.003, floor + (rms - floor) * (BLOCK / 0.5));

  // ---- while the model is talking: sound alone stops it
  if (replying || isSpeaking()) {
    if (!el.bargein.checked) return;
    const since = playStarted ? (performance.now() - playStarted) / 1000 : 0;
    if (since < 0.3) {
      echoFloor = playStarted ? Math.max(echoFloor, rms) : 0; // what the echo canceller lets through
      bargeLoud = 0;
    } else if (rms > Math.max(0.02, echoFloor * 4)) {
      bargeLoud += BLOCK;
    } else {
      bargeLoud = Math.max(0, bargeLoud - BLOCK * 0.5);
    }
    preroll.push(block);
    if (preroll.length > 12) preroll.shift();
    if (bargeLoud < 0.07) return;
    bargeLoud = 0;
    echoFloor = 0;
    interrupt();
    utterance = { blocks: preroll.slice(), lastLoud: clock, text: "", textAt: 0, busy: false, since: clock };
    preroll = [];
    hearing = true;
    render();
    return;
  }
  echoFloor = 0;
  bargeLoud = 0;

  // ---- nobody is talking yet
  if (!utterance) {
    preroll.push(block);
    if (preroll.length > 10) preroll.shift(); // 0.4 s
    loudRun = loud ? loudRun + 1 : 0;
    if (loudRun >= 2) {
      utterance = { blocks: preroll.slice(), lastLoud: clock, text: "", textAt: 0, busy: false, since: clock };
      preroll = [];
      loudRun = 0;
      hearing = true;
      el.said.textContent = "";
      render();
    }
    return;
  }

  // ---- the user is talking, or has paused
  const u = utterance;
  u.blocks.push(block);
  if (loud) u.lastLoud = clock;
  const quiet = clock - u.lastLoud;
  const heardSince = u.blocks.length - u.textAt; // blocks not yet in the transcript

  if (quiet < 0.3) {
    // still speaking: refresh the live transcript about twice a second
    if (!u.busy && heardSince * BLOCK >= 0.5) transcribe(u);
    return;
  }
  // paused: make sure the transcript covers everything that was said
  // ... including the soft end of the last word, which is quieter than "loud" (it carries the
  // question mark), so a quarter of a second past the last loud block.
  const spokenBlocks = u.blocks.length - Math.round(quiet / BLOCK) + 6;
  if (u.textAt < spokenBlocks) {
    transcribe(u);
    return;
  }
  if (u.busy) return;
  const text = u.text.trim();
  if (!words(text).length) {
    if (quiet > 1.5) {
      // a noise, not words
      utterance = null;
      hearing = false;
      el.caption.textContent = "";
      render();
    }
    return;
  }
  if (quiet >= holdFor(text, config.turn)) {
    utterance = null;
    hearing = false;
    el.caption.textContent = "";
    respond(text);
  }
}

// ------------------------------------------------------------------- UI

const LABELS = {
  ready: "Ready",
  listening: "Listening",
  hearing: "Hearing you",
  thinking: "Thinking",
  speaking: "Speaking",
};

let mode = "live";
try {
  mode = localStorage.getItem("chopstick-mode") || "live";
} catch {}

function setMode(next) {
  mode = next === "chat" ? "chat" : "live";
  document.body.classList.toggle("live", mode === "live");
  el.mode.textContent = mode === "live" ? "Chat" : "Live";
  try {
    localStorage.setItem("chopstick-mode", mode);
  } catch {}
  if (mode === "chat") scrollDown();
}

const CONTEXT_TOKENS = 4096; // the window this build of the language model was compiled with

/** Roughly how many tokens the conversation takes: about four characters each, plus the turn markers. */
function estimateTokens() {
  const chars = config.llm.system_prompt.length + history.reduce((n, m) => n + m.content.length, 0);
  return Math.round(chars / 4) + 8 * (history.length + 1);
}

function showContext(tokens, limit) {
  const percent = tokens ? Math.max(1, Math.min(100, Math.round((tokens / limit) * 100))) : 0;
  el.context.textContent = `Context ${percent}%`;
  el.context.title = "About how much of the language model's context window this conversation fills";
  el.context.dataset.full = String(percent >= 80);
}

function addTurn(who, text) {
  const turn = document.createElement("div");
  turn.className = `turn ${who}`;
  turn.append(document.createTextNode(text));
  if (who === "model") {
    const meta = document.createElement("span");
    meta.className = "meta";
    turn.append(meta);
  }
  el.log.append(turn);
  scrollDown();
  return turn;
}

// A model bubble that shows typing dots until the reply is audible.
function startReply() {
  const turn = addTurn("model", "");
  const dots = document.createElement("span");
  dots.className = "typing";
  dots.setAttribute("role", "img");
  dots.setAttribute("aria-label", "Typing");
  dots.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
  turn.prepend(dots);
  return { turn, dots, text: "", meta: "", revealed: false, since: performance.now() };
}

function reveal(bubble) {
  if (!bubble || bubble.revealed) return paint(bubble);
  bubble.revealed = true;
  bubble.dots.remove();
  paint(bubble);
}

function paint(bubble) {
  if (!bubble || !bubble.revealed) return;
  bubble.turn.firstChild.textContent = bubble.text;
  bubble.turn.lastChild.textContent = bubble.meta;
  if (bubble === reply) el.said.textContent = bubble.text.trim();
  if (mode === "chat") scrollDown();
}

function discard(bubble) {
  bubble.turn.remove();
}

function scrollDown() {
  window.scrollTo({ top: document.body.scrollHeight });
}

const GROUPS = { "en-us": "American", "en-gb": "British", characters: "Characters" };

function listVoices(voices) {
  const groups = new Map();
  for (const v of voices) {
    const label = GROUPS[v.locale] || v.locale;
    if (!groups.has(label)) {
      const group = document.createElement("optgroup");
      group.label = label;
      groups.set(label, group);
    }
    const option = document.createElement("option");
    option.value = v.name;
    option.textContent = v.gender ? `${v.name} (${v.gender})` : v.name;
    option.title = v.description || "";
    groups.get(label).append(option);
  }
  el.voice.replaceChildren(...groups.values());
  let saved = null;
  try {
    saved = localStorage.getItem("chopstick-voice");
  } catch {}
  voice = voices.some((v) => v.name === saved) ? saved : DEFAULT_VOICE;
  el.voice.value = voice;
}

el.voice.addEventListener("change", () => {
  voice = el.voice.value;
  try {
    localStorage.setItem("chopstick-voice", voice);
  } catch {}
});

function render() {
  if (!llm) return;
  let state = "ready";
  if (isSpeaking()) state = "speaking";
  else if (replying) state = "thinking";
  else if (hearing && micOn) state = "hearing";
  else if (micOn) state = "listening";
  el.status.dataset.state = state;
  el.status.textContent = LABELS[state];
  document.body.dataset.state = state;
  document.body.dataset.call = micOn ? "on" : "off";
  document.body.dataset.muted = String(muted);
  el.mute.textContent = muted ? "Unmute" : "Mute";
  el.mute.setAttribute("aria-pressed", String(muted));
  el.stop.disabled = !(replying || isSpeaking());
}

// ----------------------------------------------------------------- calls

let callStarted = 0;
let ticker = null;
const clockText = (ms) => {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

async function startCall() {
  ensurePlayer(); // browsers only allow audio to start from a click
  try {
    await startMic();
  } catch (error) {
    el.hint.textContent =
      error.name === "NotAllowedError"
        ? "Microphone access was blocked. Allow it for this page, or switch to Chat and type."
        : `Could not open the microphone (${error.message}). Switch to Chat to type.`;
    return;
  }
  micOn = true;
  muted = false;
  callStarted = Date.now();
  el.timer.textContent = "0:00";
  clearInterval(ticker);
  ticker = setInterval(() => (el.timer.textContent = clockText(Date.now() - callStarted)), 1000);
  el.hint.textContent = "You're in a call. Just talk; it answers when you pause, and you can talk over it.";
  el.mic.setAttribute("aria-pressed", "true");
  render();
  // A new conversation: the model speaks first.
  if (!history.length && !replying) respond("", GREETINGS[Math.floor(Math.random() * GREETINGS.length)].replace("{name}", voice));
}

function closeMic() {
  stopMic();
  micOn = false;
  muted = false;
  clearInterval(ticker);
  el.mic.setAttribute("aria-pressed", "false");
}

function forget() {
  interrupt();
  history = [];
  carry = "";
  el.log.replaceChildren();
  el.caption.textContent = "";
  el.said.textContent = "";
  showContext(0, 1);
  if (llm) llm.reset();
}

function endCall() {
  const lasted = callStarted ? clockText(Date.now() - callStarted) : "";
  closeMic();
  forget();
  el.timer.textContent = "";
  el.hint.textContent = lasted ? `Call ended after ${lasted}. Start another whenever you like.` : "Call ended.";
  render();
}

el.call.addEventListener("click", startCall);
el.hangup.addEventListener("click", endCall);
el.mute.addEventListener("click", () => {
  muted = !muted;
  if (muted) {
    utterance = null;
    hearing = false;
    el.caption.textContent = "";
  }
  el.hint.textContent = muted ? "You're muted. It can't hear you." : "You're in a call. Just talk.";
  render();
});
el.mic.addEventListener("click", () => {
  if (!micOn) return startCall();
  if (mode === "live") return el.mute.click();
  closeMic();
  el.timer.textContent = "";
  el.hint.textContent = "Microphone off. Click to talk again.";
  render();
});
el.compose.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el.text.value.trim();
  if (!text || !llm) return;
  ensurePlayer();
  el.text.value = "";
  respond(text);
});
el.stop.addEventListener("click", interrupt);
el.reset.addEventListener("click", () => {
  forget();
  render();
});
el.mode.addEventListener("click", () => setMode(mode === "live" ? "chat" : "live"));
setMode(mode);

// For testing without a microphone: run a recording through the recognizer, or feed it to
// the turn logic as if it had been spoken.
window.chopstick = {
  transcribe: (pcm) => asr(pcm),
  hear: async (pcm) => {
    // at the speed of speech, as a microphone would deliver it
    for (let i = 0; i + 640 <= pcm.length; i += 640) {
      onMicBlock(pcm.slice(i, i + 640));
      await sleep(40);
    }
  },
  ask: (text) => respond(text),
  state: () => ({ replying, speaking: isSpeaking(), history, where, voice }),
};

// ---------------------------------------------------------- stored model
//
// The downloaded networks live in this browser's storage for this page: the Cache API
// (Transformers.js, WebLLM, phonon-tts), the origin's private file system (wllama) and
// IndexedDB. Deleting them frees the space; the page then offers the download again.

/** Megabytes this page is keeping in the browser, or 0 if the browser will not say. */
async function storedMegabytes() {
  try {
    const { usage } = await navigator.storage.estimate();
    return Math.round((usage || 0) / 1e6);
  } catch {
    return 0;
  }
}

async function showStorage() {
  const used = await storedMegabytes();
  const button = el["delete-model"];
  button.hidden = used < 5 && has(DOWNLOADED) !== "1";
  button.textContent = used >= 5 ? `Delete the downloaded model (frees about ${used} MB)` : "Delete the downloaded model";
}

async function deleteStoredModel() {
  try {
    for (const name of await caches.keys()) await caches.delete(name);
  } catch (error) {
    console.warn(error);
  }
  try {
    const root = await navigator.storage.getDirectory();
    for await (const name of root.keys()) await root.removeEntry(name, { recursive: true });
  } catch (error) {
    console.warn(error);
  }
  try {
    for (const db of await indexedDB.databases()) if (db.name) indexedDB.deleteDatabase(db.name);
  } catch (error) {
    console.warn(error);
  }
  try {
    localStorage.removeItem(DOWNLOADED);
  } catch {}
}

// Asked in the page's own dialog, with the size in it.
const confirmDelete = $("confirm-delete");
el["delete-model"].addEventListener("click", async () => {
  const used = await storedMegabytes();
  $("confirm-delete-title").textContent =
    used >= 5 ? `Delete the downloaded model (${used} MB)?` : "Delete the downloaded model?";
  confirmDelete.showModal();
  $("confirm-delete-no").focus(); // the safe choice is the one under the Enter key
});
$("confirm-delete-no").addEventListener("click", () => confirmDelete.close());
// a click on the dimmed page around the dialog closes it too
confirmDelete.addEventListener("click", (event) => {
  if (event.target === confirmDelete) confirmDelete.close();
});
$("confirm-delete-yes").addEventListener("click", () => {
  // The networks hold their files open while loaded, so the page reloads first and deletes
  // them before anything is loaded again.
  try {
    sessionStorage.setItem("chopstick-delete", "1");
  } catch {}
  location.reload();
});

el.download.addEventListener("click", load);
// The libraries doing the downloading cannot be stopped one by one; reloading the page stops
// all of them at once. Files that had finished stay in the browser's cache, so a later
// download carries on from there.
el.cancel.addEventListener("click", () => {
  try {
    sessionStorage.setItem("chopstick-cancelled", "1");
  } catch {}
  location.reload();
});
let cancelled = false;
try {
  cancelled = sessionStorage.getItem("chopstick-cancelled") === "1";
  sessionStorage.removeItem("chopstick-cancelled");
} catch {}
let deleted = false;
try {
  if (sessionStorage.getItem("chopstick-delete") === "1") {
    sessionStorage.removeItem("chopstick-delete");
    const before = await storedMegabytes();
    await deleteStoredModel();
    deleted = true;
    const after = await storedMegabytes();
    console.info(`Deleted the stored model: ${before} MB before, ${after} MB after.`);
  }
} catch {}
plan = await pickPlan();
if (plan === "processor") SIZE.llm = SIZE.llmProcessor;
offer(
  deleted
    ? "The downloaded model has been deleted from this browser. Download it again whenever you want to use Chopstick here."
    : cancelled
      ? "Download cancelled. What had finished is kept, so downloading again carries on from there."
      : "",
);
showStorage();
// The model is already here: load it without being asked. Only when the browser confirms it is
// still holding most of it, so that this never turns into a download nobody asked for.
if (!deleted && !cancelled && has(DOWNLOADED) === "1" && (await storedMegabytes()) >= 600) load();
