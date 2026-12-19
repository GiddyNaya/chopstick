---
title: Chopstick v1
emoji: 🥢
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Voice calls with an AI that runs in your browser
models:
  - giddynaya/Chopstick-v1
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Chopstick v1, in your browser

**This web demo is experimental.** It uses browser builds of the model's networks, has had far
less testing than the model itself, and may fail in some browsers.

A voice call with [Chopstick v1](https://huggingface.co/giddynaya/Chopstick-v1), an ultrafast
speech-to-speech model, running entirely in this browser tab. Nothing you say is sent to a
server: the model is downloaded once (850 MB, kept by the browser) and runs on your own device.

Press "Download the model", then "Start call". It greets you, answers when you pause, and you
can talk over it to interrupt. "Chat" shows the written conversation and a box for typing.

- Use Chrome or Edge on a computer. The language model and the voice run on WebGPU; speech
  recognition runs on the processor.
- In a browser whose WebGPU cannot run the language model, it runs on the processor instead
  and the download is 953 MB. The page says so before downloading.
- To free the space again, use "Delete the downloaded model" at the bottom of the page.
- Headphones give the best results. On speakers the browser's echo canceller sometimes hides
  your voice while the model is talking, so interrupting is less reliable.
- It is a small model: it converses and keeps context, but gets arithmetic and multi-step
  questions wrong often enough to notice. English only.

Code: [github.com/GiddyNaya/chopstick](https://github.com/GiddyNaya/chopstick), in `webgpu/`.
