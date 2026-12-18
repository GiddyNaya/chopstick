// Chopstick v1 web demo: microphone -> WebSocket -> model -> WebSocket -> speakers.

const $ = (id) => document.getElementById(id);
const el = {
  status: $("status"),
  mic: $("mic"),
  hint: $("hint"),
  caption: $("caption"),
  log: $("log"),
  compose: $("compose"),
  text: $("text"),
  send: $("send"),
  bargein: $("bargein"),
  voice: $("voice"),
  stop: $("stop"),
  reset: $("reset"),
};

const LABELS = {
  connecting: "Connecting",
  ready: "Ready",
  listening: "Listening",
  hearing: "Hearing you",
  thinking: "Thinking",
  speaking: "Speaking",
  error: "Disconnected",
};

let socket = null;
let outputRate = 24000;
let micOn = false;
let replying = false; // between the end of your turn and the end of the reply
let hearing = false;
let reply = null; // the model's bubble in progress
let endedBy = ""; // why the server closed the conversation, if it said

// The model's bubble shows typing dots for this long before its text appears.
const TYPING_MS = 1500;

// ------------------------------------------------------------- playback

let player = null; // AudioContext for the reply
let playhead = 0;
const scheduled = new Set();

function ensurePlayer() {
  if (!player) player = new AudioContext();
  if (player.state === "suspended") player.resume();
}

function playChunk(samples) {
  ensurePlayer();
  const buffer = player.createBuffer(1, samples.length, outputRate);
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
  render();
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

// ----------------------------------------------------------- microphone

let capture = null; // { context, media }

async function startMic() {
  const media = await navigator.mediaDevices.getUserMedia({
    // The browser's echo canceller removes the model's own voice from the
    // microphone, which is what makes interrupting it on speakers possible.
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const context = new AudioContext({ sampleRate: 16000 });
  await context.audioWorklet.addModule("/static/capture.js");
  const node = new AudioWorkletNode(context, "capture");
  node.port.onmessage = (message) => onMicBlock(message.data);
  context.createMediaStreamSource(media).connect(node);
  const mute = context.createGain(); // keeps the graph running without playing the mic back
  mute.gain.value = 0;
  node.connect(mute).connect(context.destination);
  capture = { context, media };
}

function stopMic() {
  if (!capture) return;
  capture.media.getTracks().forEach((track) => track.stop());
  capture.context.close();
  capture = null;
  document.documentElement.style.setProperty("--level", 0);
}

function onMicBlock(block) {
  let sum = 0;
  for (let i = 0; i < block.length; i++) sum += block[i] * block[i];
  const level = Math.min(1, Math.sqrt(sum / block.length) * 8);
  document.documentElement.style.setProperty("--level", level.toFixed(2));

  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  // With interrupting switched off, the model hears silence while it talks.
  const deaf = !el.bargein.checked && (replying || isSpeaking());
  socket.send(deaf ? new Float32Array(block.length) : block);
}

// --------------------------------------------------------------- socket

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/ws`);
  socket.binaryType = "arraybuffer";
  socket.onmessage = (message) => {
    if (message.data instanceof ArrayBuffer) playChunk(new Float32Array(message.data));
    else onEvent(JSON.parse(message.data));
  };
  socket.onclose = () => {
    setEnabled(false);
    stopMic();
    dropAudio();
    micOn = false;
    el.mic.setAttribute("aria-pressed", "false");
    el.status.dataset.state = "error";
    el.status.textContent = LABELS.error;
    el.hint.textContent = endedBy || "Connection lost. Reload the page to reconnect.";
  };
}

function onEvent(event) {
  switch (event.type) {
    case "ready":
      outputRate = event.output_sample_rate;
      listVoices(event.voices || []);
      $("voices-link").hidden = !event.voices_page; // sample clips exist only in a source checkout
      setEnabled(true);
      el.hint.textContent = "Click the microphone and start talking.";
      if (event.notice) el.hint.textContent += " " + event.notice;
      break;
    case "closed":
      // The server ended the conversation (demo slots full, or a time limit).
      endedBy = event.text;
      break;
    case "speech_start":
      hearing = true;
      break;
    case "partial":
      el.caption.textContent = event.text;
      break;
    case "user":
      hearing = false;
      replying = true;
      el.caption.textContent = "";
      addTurn("user", event.text);
      reply = startReply();
      break;
    case "text":
      if (!reply) reply = startReply();
      reply.text += event.text;
      paint(reply);
      break;
    case "interrupted":
      dropAudio();
      break;
    case "done": {
      replying = false;
      hearing = false;
      if (!event.text) {
        // Cut off before anything was heard: your words carry into your next turn.
        if (reply) discard(reply);
      } else if (reply) {
        reply.text = event.text; // what was actually heard
        const first = event.timings_ms?.first_audio;
        const parts = [];
        if (first != null) parts.push(`first audio ${first} ms after you stopped`);
        if (event.interrupted) parts.push("interrupted");
        reply.meta = parts.join(" · ");
        paint(reply);
      }
      reply = null;
      break;
    }
  }
  render();
}

// ------------------------------------------------------------------- UI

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

// A model bubble that shows typing dots first. Text that arrives in the
// meantime is held back and appears all at once when the dots go.
function startReply() {
  const turn = addTurn("model", "");
  const dots = document.createElement("span");
  dots.className = "typing";
  dots.setAttribute("role", "img");
  dots.setAttribute("aria-label", "Typing");
  dots.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
  turn.prepend(dots);
  const bubble = { turn, text: "", meta: "", revealed: false };
  bubble.timer = setTimeout(() => {
    dots.remove();
    bubble.revealed = true;
    paint(bubble);
  }, TYPING_MS);
  return bubble;
}

function paint(bubble) {
  if (!bubble.revealed) return;
  bubble.turn.firstChild.textContent = bubble.text;
  bubble.turn.lastChild.textContent = bubble.meta;
  scrollDown();
}

function discard(bubble) {
  clearTimeout(bubble.timer);
  bubble.turn.remove();
}

function scrollDown() {
  window.scrollTo({ top: document.body.scrollHeight });
}

function setEnabled(on) {
  for (const control of [el.mic, el.text, el.send, el.reset, el.voice]) control.disabled = !on;
}

const GROUPS = {
  "en-us": "American",
  "en-gb": "British",
  characters: "Characters",
};

function listVoices(voices) {
  const groups = new Map();
  for (const voice of voices) {
    const label = GROUPS[voice.locale] || voice.locale;
    if (!groups.has(label)) {
      const group = document.createElement("optgroup");
      group.label = label;
      groups.set(label, group);
    }
    const option = document.createElement("option");
    option.value = voice.name;
    option.textContent = voice.gender ? `${voice.name} (${voice.gender})` : voice.name;
    option.title = voice.description || "";
    groups.get(label).append(option);
  }
  el.voice.replaceChildren(el.voice.firstElementChild, ...groups.values());
}

el.voice.addEventListener("change", () => {
  socket.send(JSON.stringify({ type: "voice", name: el.voice.value }));
});

function render() {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  let state = "ready";
  if (isSpeaking()) state = "speaking";
  else if (replying) state = "thinking";
  else if (hearing && micOn) state = "hearing";
  else if (micOn) state = "listening";
  el.status.dataset.state = state;
  el.status.textContent = LABELS[state];
  el.stop.disabled = !(replying || isSpeaking());
}

el.mic.addEventListener("click", async () => {
  ensurePlayer(); // browsers only allow audio to start from a click
  if (micOn) {
    stopMic();
    micOn = false;
    el.hint.textContent = "Microphone off. Click to talk again.";
  } else {
    try {
      await startMic();
      micOn = true;
      el.hint.textContent = "Just talk. It answers when you pause.";
    } catch (error) {
      el.hint.textContent =
        error.name === "NotAllowedError"
          ? "Microphone access was blocked. Allow it for this page, or type below."
          : `Could not open the microphone (${error.message}). You can type below.`;
    }
  }
  el.mic.setAttribute("aria-pressed", String(micOn));
  render();
});

el.compose.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = el.text.value.trim();
  if (!text) return;
  ensurePlayer();
  dropAudio();
  socket.send(JSON.stringify({ type: "text", text }));
  el.text.value = "";
});

el.stop.addEventListener("click", () => {
  dropAudio();
  socket.send(JSON.stringify({ type: "interrupt" }));
});

el.reset.addEventListener("click", () => {
  dropAudio();
  socket.send(JSON.stringify({ type: "reset" }));
  if (reply) discard(reply);
  el.log.replaceChildren();
  el.caption.textContent = "";
  replying = false;
  hearing = false;
  reply = null;
  render();
});

connect();
