# Chopstick v1

An ultrafast, real-time speech-to-speech model: spoken English in, spoken English out, with a
reasoning step in between. It is built to run on-device on consumer hardware such as mobile
phones, so every part is quantized and streams.


https://github.com/user-attachments/assets/544c48b4-0c17-49db-9002-a3dbcf57a60d


## The Chopstick models

| | Chopstick v1 | Chopstick v1 Large |
|---|---|---|
| How it listens | Moonshine Tiny turns speech into text | LFM3-Audio 2B hears the speech directly |
| What writes the reply | LFM2.5 1.2B | LFM3-Audio 2B |
| What speaks it | Phonon 31m, 42 English voices | Phonon 31m, 42 English voices |
| Size | 852 MB | 1.4 GB |
| Runs on | Python, iOS, Android, and in the browser | Python on a computer |
| Languages | English | English conversation; recognition, translation and its own voice in 19 languages |
| Also does | | Tool calling, questions about a recording, reasoning before an answer |
| First audio after a question, Apple M1 Max | 560–830 ms | about 840 ms |
| Code | [GiddyNaya/chopstick](https://github.com/GiddyNaya/chopstick) | [GiddyNaya/chopstick-large](https://github.com/GiddyNaya/chopstick-large) |
| Weights | [giddynaya/Chopstick-v1](https://huggingface.co/giddynaya/Chopstick-v1) | [giddynaya/Chopstick-v1-Large](https://huggingface.co/giddynaya/Chopstick-v1-Large) |

## Try it

**● BROWSER DEMO: In your browser, with nothing to install (experimental):**
[huggingface.co/spaces/giddynaya/Chopstick-v1](https://huggingface.co/spaces/giddynaya/Chopstick-v1). The whole model runs in the browser tab
on WebGPU; it downloads 808 MB the first time and sends nothing to a server. Use Chrome or Edge
on a computer. This web demo is experimental: it uses browser builds of the networks, so it
behaves a little differently from the model below, and it has had less testing.

**● MOBILE DEMO: On an Android phone:** install the demo app,
[chopstick-v1-demo.apk](https://github.com/GiddyNaya/chopstick/releases/download/android-demo-1/chopstick-v1-demo.apk)
(45 MB). It downloads the model (852 MB) on first launch and then works offline. It needs a
64-bit ARM phone from roughly 2019 or later and Android 8 or newer, and is a debug-signed test
build. Tested on one phone, a realme C75; see [`android/`](android/README.md).

**● LOCAL SERVER DEMO: On your own machine:**

```bash
pip install "chopstick[web] @ git+https://github.com/GiddyNaya/chopstick"
```

```bash
chopstick-web
```

Open http://127.0.0.1:8000 and press "Start call". It greets you, answers when you pause, and you
can talk over it to interrupt; "End call" ends the conversation. The "Chat" button shows the
written conversation and a text box. Everything runs on your own machine; the first start downloads the
weights (852 MB) from
[huggingface.co/giddynaya/Chopstick-v1](https://huggingface.co/giddynaya/Chopstick-v1), where you
can also hear all 42 voices.

Python 3.10 or later (developed and tested on 3.12).

## How it works

Chopstick is a cascade packaged as one model, not a single neural network. Three quantized
networks run as one streaming pipeline:

| Stage | Network | Size |
|---|---|---|
| Speech → text, voice activity | Moonshine Tiny (streaming), 8-bit | 45 MB |
| Turn detection | adaptive, rule-based, on Moonshine's output | no weights |
| Reasoning | Liquid AI LFM2.5 1.2B Instruct, Q4_K_M | 731 MB |
| Text → speech | Gradium Phonon 31m, q8, with 42 English voices | 75 MB |

## Use from Python

Without the browser demo, `pip install git+https://github.com/GiddyNaya/chopstick` is enough.

```python
from chopstick import Chopstick, read_wav, write_wav

model = Chopstick.from_pretrained()

# One utterance in, one spoken reply out.
audio, sample_rate = read_wav("question.wav")
out = model.generate(audio, sample_rate)
write_wav("answer.wav", out.audio, out.sample_rate)
print(out.user_text, "->", out.text)

# Continue the conversation, in another voice.
out = model.generate(next_audio, sample_rate, history=out.history, voice="Zoey")
```

Live and full duplex: push audio as it arrives. The model decides when the speaker's turn is over,
starts replying while it is still thinking, and stops if it is talked over.

```python
with model.stream() as stream:
    # capture thread:   stream.send(chunk, 16000)
    for event in stream:
        if event.kind == "audio":          # a piece of the spoken reply
            play(event.audio)              # float32 at model.output_sample_rate
        elif event.kind == "interrupted":  # the user talked over it
            drop_queued_audio()
        elif event.kind == "user":         # what it heard
            print(event.text)
```

Other events are `speech_start`, `partial` (live transcript), `text` (reply text as written) and
`done` (with timings and how full the language model's context window is). `stream.say("Hello!")`
makes the model speak a line of its own first, such as a greeting. Any number of streams can be open on one loaded model.

`model.voices` lists the 42 voices; pass one as `voice=` to `generate` or `stream`, or set
`stream.voice` mid-conversation. Anything in `config.json` can be overridden at load time:

```python
model = Chopstick.from_pretrained(
    llm__n_gpu_layers=0,                 # CPU only
    llm__system_prompt="You are a cooking assistant. Answer in one or two spoken sentences.",
    tts__voice="Zoey",
    turn__hold_complete=1.5,             # wait longer after a finished sentence
)
```

`from_pretrained` also takes a local folder or another Hugging Face repo id.


## Phones

The pipeline is ported to both platforms, on top of each network's native mobile runtime. Each
port has its own guide with setup, usage and exactly what was tested.

| | iOS / macOS — [`ios/`](ios/README.md) | Android — [`android/`](android/README.md) |
|---|---|---|
| Language | Swift package | Kotlin library (`.aar`) with a C++ bridge |
| Unit tests | 12 pass | 22 pass |
| Run with the real networks | on a Mac (Apple silicon) | on a phone: realme C75 (RMX3941), Android 14 |

## Speed

Measured with the Python build on an Apple M1 Max. "First audio" is counted from the moment the
user stops talking.

| | LLM on GPU (Metal) | LLM on CPU, 4 threads |
|---|---|---|
| Live stream, after a question | 560–830 ms | 670–890 ms, one at 1.7 s |
| Live stream, after a statement | 870–920 ms | 970–1390 ms |
| LLM | ~110 tokens/s | ~70 tokens/s |

Peak memory with everything loaded is about 1.2 GB (1.9 GB with the language model on the CPU).

On a phone it is slower. Measured with the Android demo app on a realme C75 (RMX3941: MediaTek
MT6769, 2 + 6 cores, 8 GB of memory, Android 14):

| | realme C75 |
|---|---|
| Language model | about 7 tokens/s |
| Voice | 2.0x real time alone, 1.2–1.3x while the reply is still being written |
| A reply starts being written | about 0.75 s after the question, also after an interruption |
| First audio after a typed question | 1.4–4.1 s, by the length of the reply's first sentence |
| A reply stops after you start talking over it | about 0.5 s |
| Loading the model at app start, already downloaded | about 12 s |

Speech is recognized in step with the speaker, including a 23-second passage. The larger
Moonshine Small can be used instead (`"arch": "small-streaming"`); it is more accurate but on this
phone it finished the same passage 8.5 s after the speaker did. See
[`android/README.md`](android/README.md) for the details.

## Limitations

- Reasoning is a 1B model's: it converses, keeps context and handles simple logic, but makes
  arithmetic and multi-step mistakes often enough to notice.
- A fragment transcribed with a question mark ("Can you tell me?") is answered immediately.
- English only.

## Repository layout

```
chopstick/           the Python package: loading, generate(), stream(), turn detection
chopstick/web/       the browser demo (`chopstick-web`)
webgpu/              the experimental in-browser demo (WebGPU), hosted as a static Space
space/               Dockerfile for hosting the server demo as a Hugging Face Space
config.json          pipeline and turn-detection settings (also published with the weights)
ios/                 Swift port
android/             Kotlin port
examples/            generate.py, live_mic.py
tests/               test_logic.py (no models), scenarios.py (end to end, real audio)
scripts/             fetch weights, make samples and the demo video, publish to Hugging Face
huggingface/         README.md: the model card shown on Hugging Face
handler.py           Hugging Face Inference Endpoints handler
```

The weights (`asr/`, `llm/`, `tts/`) and most of `samples/` are not in git. To work from a
checkout, fetch them with `python scripts/build_model.py`; the code then loads them from the
checkout instead of downloading.

## Publishing the weights

```bash
hf auth login
```

```bash
python scripts/publish_to_hf.py
```

That uploads `config.json`, the three weight folders, `samples/`, `NOTICE` and the model card to
the Hugging Face repository. A GitHub Action (`.github/workflows/sync-model-card.yml`) re-uploads
the model card, `config.json` and `NOTICE` whenever they change on `main`; it needs a repository
secret named `HF_TOKEN`.

## Licenses

The code in this repository is under the [MIT License](LICENSE).

The model weights are separate and each bundled network keeps its own license; see
[NOTICE](NOTICE). Moonshine: MIT. Phonon 31m and its voices: Apache 2.0. LFM2.5: LFM Open
License v1.0, which allows commercial use only to those with annual revenue under 10 million US
dollars; above that a commercial license from Liquid AI is needed.
