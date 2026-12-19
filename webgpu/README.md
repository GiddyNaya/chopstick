# Chopstick v1 in the browser

**Experimental.** Hosted at [huggingface.co/spaces/giddynaya/Chopstick-v1](https://huggingface.co/spaces/giddynaya/Chopstick-v1); published with
`python scripts/publish_webgpu_space.py`.

The whole pipeline running in a browser tab: the language model and the voice on WebGPU, speech
recognition on the processor (it is small enough to be faster there). Nothing is sent to a server: the three
networks are downloaded once (850 MB: the language model 705, the voice 65, speech recognition 55, and about
25 of code to run them), kept in the browser's cache, and run on the device.

```bash
python3 webgpu/serve.py
```

Open http://localhost:8020 in Chrome or Edge on a computer, press "Download the model" (nothing is
downloaded before that, and it can be cancelled), then "Start call".

| Part | Library | Weights |
|---|---|---|
| Speech recognition | [Transformers.js](https://github.com/huggingface/transformers.js) | `onnx-community/moonshine-tiny-ONNX` |
| Language model | [WebLLM](https://github.com/mlc-ai/web-llm) | `Llama-3.2-1B-Instruct-q4f16_1-MLC` |
| Voice | [phonon-tts](https://www.npmjs.com/package/phonon-tts) | `tts/` of `giddynaya/Chopstick-v1`, with its 42 voices |

**Browsers whose WebGPU cannot run the language model** (it needs ten storage buffers in a
shader, which some do not allow) run the published file itself, `llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf`,
on the processor with [wllama](https://github.com/ngxson/wllama). The page checks this before
anything is downloaded and says so; the download is then 953 MB instead of 850. On an M1 Max the
first audio of a typed question's reply still came in 0.3 to 0.6 s. `?llm=processor` in the
address forces this path.

"Delete the downloaded model" at the bottom of the page removes everything the page has stored in
the browser (its caches, private files and databases) and returns to the download screen.

`serve.py` is a static server that also sends the two headers which let a browser run
WebAssembly on several threads; the processor path is much slower without them.

`app.js` holds the pipeline: turn detection, speech chunking, interruption and the prompts are
ports of the Python package, and the prompts and turn settings are read from the published
`config.json`.

It is not the same build as the model on Hugging Face. The voice uses the published files; the
language model and the recognizer are the same networks in the formats their browser runtimes
need. The recognizer here is the non-streaming Moonshine Tiny, so a turn is transcribed when the
speaker pauses (with a live transcript refreshed about twice a second), and the end of a turn is
found from the microphone's level instead of Moonshine's own voice activity detector.

Measured in a Chromium browser on an Apple M1 Max, after the first reply: a 2.6-second question is
transcribed in about 0.13 s, and the first audio of a typed question's reply comes about 0.4 s
after it is sent. Loading from the browser's cache takes under 20 seconds.
