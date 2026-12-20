# Chopstick v1 for Android

A Kotlin port of the pipeline logic in [`../chopstick/`](../chopstick) (the Python reference),
with adapters to the three Android runtimes:

| | Runtime | Where |
|---|---|---|
| `asr/` Moonshine Tiny streaming | Maven `ai.moonshine:moonshine-voice:0.1.6` | `MoonshineRecognizer` |
| `llm/` LFM2.5 1.2B Q4_K_M | llama.cpp tag `b13465`, built by the NDK into `libchopstick_llama.so` | `LlamaReasoner` + `src/main/cpp/` |
| `tts/` Phonon 31m q8 | `libptts_ffi.so` (CPU), built from [xn-ptts](https://github.com/gradium-ai/xn-ptts) with Rust | `PhononSpeaker` |

The same weights and `config.json` as the Python package; nothing is converted.

## Layout

```
android/
  core/        pure Kotlin/JVM, no Android or native code: unit-tested on the JVM
    Config.kt           ChopstickConfig (config.json), same fields and defaults as config.py
    Turn.kt             AdaptiveTurnDetector, QuietTracker            (turn.py)
    Speech.kt           SpeechChunker, cleanForSpeech                 (tts.py)
    Components.kt       Recognizer, Reasoner (+ SerializedReasoner), Speaker, Clock
    ChopstickStream.kt  the live conversation: turn taking, barge-in, pacing, history  (stream.py)
    Chopstick.kt        the model: generate(), stream(), voices       (model.py)
  chopstick/   Android library (arm64-v8a, minSdk 26): the adapters
    MoonshineRecognizer.kt, LlamaReasoner.kt + LlamaJni.kt, PhononSpeaker.kt + PhononTTS.kt,
    ChopstickAndroid.kt (loader), src/main/cpp/ (JNI over llama.h + CMake)
  app/         the demo app (ai.chopstick.demo): downloads the weights on first launch, then talks
  sample/      AudioIo.kt: AudioRecord -> stream.send, audio events -> AudioTrack. Not part of the port.
  scripts/build_ptts.sh   builds libptts_ffi.so into chopstick/src/main/jniLibs/
```

## Build

Needs JDK 17+, the Android SDK (platform 36, NDK 29.0.14206865, CMake 3.22.1), and for Phonon
Rust via rustup.

```sh
export JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home"   # or any JDK 17+
export ANDROID_HOME=~/Library/Android/sdk

./gradlew :core:test                    # the logic tests, on the JVM
./scripts/build_ptts.sh                 # libptts_ffi.so -> chopstick/src/main/jniLibs/arm64-v8a/
./gradlew :chopstick:assembleRelease    # chopstick/build/outputs/aar/chopstick-release.aar
```

- `build_ptts.sh` clones xn-ptts at a pinned commit into `third_party/`, adds the
  `aarch64-linux-android` rustup target, installs `cargo-ndk` if it is missing (both user-local)
  and builds with the same flags as `xn-ptts/android/build.sh`. Run it **before** assembling:
  the AAR packages whatever is in `jniLibs/`, and without the library `PhononSpeaker` fails at
  load with `UnsatisfiedLinkError`. `ABIS="arm64-v8a x86_64"` also builds for an x86 emulator
  (then add `x86_64` to `abiFilters` in `chopstick/build.gradle.kts`).
- The first native build fetches llama.cpp `b13465` (CMake FetchContent, the release tarball,
  into `third_party/_deps/`). `-PllamaCppDir=/path/to/llama.cpp` builds an existing checkout instead,
  `-PllamaCppTag=` another tag. The JNI layer uses the `llama_batch_ext` / `llama_process` /
  `llama_memory_*` API, so older tags will not compile.
- Both native libraries are compiled for ARMv8.2 (`+dotprod,+fp16`: phones since about 2019)
  and crash with SIGILL on older CPUs. For those: `ARM64_FEATURES= ./scripts/build_ptts.sh` and
  `-PllamaArmArch=` (empty), slower.
- llama.cpp is built with the CPU backend only, so `llm.n_gpu_layers` has no effect.

To use it from an app in another Gradle build, include both modules (the AAR does not contain
the classes of `:core`):

```kotlin
// settings.gradle.kts
include(":core", ":chopstick")
project(":core").projectDir = file("../Speech2Speech/android/core")
project(":chopstick").projectDir = file("../Speech2Speech/android/chopstick")
// app/build.gradle.kts
dependencies { implementation(project(":chopstick")) }
android { defaultConfig { ndk { abiFilters += "arm64-v8a" } } }
```

## Model files

The model is about 850 MB, too large for an APK. Put the repo's `config.json`, `asr/`, `llm/`
and `tts/` in one directory of app storage and pass that directory:

```
<filesDir>/chopstick/
  config.json
  asr/    *.ort, streaming_config.json, tokenizer.bin
  llm/    LFM2.5-1.2B-Instruct-Q4_K_M.gguf
  tts/    config.json, tokenizer.json, model.q8.gguf, default-voice.safetensors, voices.json,
          voices/<name>.safetensors
```

In a shipped app, download them on first run (or use Play Asset Delivery) into
`context.filesDir`. During development, for a debuggable app:

```sh
adb shell mkdir -p /data/local/tmp/chopstick
adb push ../config.json ../asr ../llm ../tts /data/local/tmp/chopstick/
adb shell run-as com.example.app sh -c 'cp -r /data/local/tmp/chopstick files/'
adb shell rm -r /data/local/tmp/chopstick
```

(Apps cannot read `/data/local/tmp` themselves on current Android; `run-as` can.) All three
runtimes read real files by path, so the directory must be on the file system, not in assets.

## Use

```kotlin
import ai.chopstick.android.ChopstickAndroid

// Off the main thread: loading reads ~850 MB and warms the three networks up.
val model = ChopstickAndroid.load(File(context.filesDir, "chopstick"))

// One utterance in, one spoken reply out. pcm: mono floats in [-1, 1] at any rate.
val out = model.generate(pcm, sampleRate = 16000, voice = "Zoey")
out.audio; out.sampleRate /* 24000 */; out.text; out.userText; out.history; out.timingsMs

// Live, full duplex. Any number of streams can be open; they share the networks.
val stream = model.stream(onEvent = { event ->
    when (event.kind) {
        "audio" -> player.write(event.audio!!)        // mono float at model.outputSampleRate
        "interrupted" -> player.flush()               // the user talked over the reply
        "partial" -> showTyping(event.text)
        "user" -> showUser(event.text)
        "text" -> appendReply(event.text)
        "done" -> log(event.text, event.interrupted, event.timingsMs)
    }
})
stream.send(micBlock, 16000)   // from the capture thread, whenever audio arrives
stream.sendText("Hello")       // or skip speech recognition
stream.interrupt(); stream.reset(); stream.voice = "Harper"; stream.isResponding
stream.close()
model.close()
```

Events are delivered on the stream's own threads; hop to the main thread before touching views.
Without `onEvent`, pull them with `stream.receive(timeoutSeconds)` or `for (event in stream)`.
`realtime = true` (the default) assumes `audio` is played as it arrives: synthesis stays
`tts.lookahead` seconds ahead of playback, and `done` is sent when the reply has been heard.

### Microphone and speaker

`sample/src/main/kotlin/ai/chopstick/sample/AudioIo.kt` is a complete example, kept out of the
library: `AudioRecord` on `MediaRecorder.AudioSource.VOICE_COMMUNICATION` with
`AcousticEchoCanceler` feeding `stream.send`, an `AudioTrack` (float, 24 kHz,
`USAGE_VOICE_COMMUNICATION`) playing `audio` events and doing `pause(); flush(); play()` on
`interrupted`. The app must hold `RECORD_AUDIO`.

```kotlin
val io = AudioIo(model) { event -> /* UI */ }
io.start()   // after the permission is granted
io.close()
```

Echo cancellation matters: without it the model hears its own voice and interrupts itself.

## How it maps to the Python reference

- **Threads**, as in `stream.py`: a "brain" thread consumes one event queue with a deadline
  (ASR events, `sendText`, `interrupt`, `reset`); each reply has a reply thread (LLM) and a TTS
  worker beside it. Python's generators are callbacks here: `Reasoner.stream(..., onToken)`,
  `Speaker.stream(..., onAudio)`; the real-time pacing sleeps inside `onAudio`, which holds
  Phonon back exactly as a suspended generator does.
- **Time** comes from `Clock` (constructor parameter of `Chopstick`), monotonic seconds.
- **Cancellation** is a `java.util.concurrent.atomic.AtomicBoolean` (Python's `threading.Event`).
- `SerializedReasoner` holds what `llm.py` does besides calling llama.cpp: the prompt layout
  (`messages`) and the lock that makes concurrent conversations queue, polled every 50 ms so a
  cancelled caller stops waiting.
- Event kinds, the `done` payload (`interrupted`, `timings_ms` with `turn_end` / `first_token` /
  `first_audio`), config keys, word lists and thresholds are identical.

Known differences:

- **Chat template.** The prompt is formatted by llama.cpp's built-in
  `llama_chat_apply_template` with the template stored in the GGUF. llama-cpp-python runs the
  template through Jinja. For LFM2.5 both give the same ChatML layout.
- **Sampling** uses llama-cpp-python's defaults around the configured values (top-k 40,
  min-p 0.05, repeat penalty over the last 64 tokens), with a random seed.
- **Context overflow.** If the prompt no longer fits `n_ctx`, the oldest turn is dropped and the
  call retried (the Python build raises).
- **`tts.speed`** is ignored: `ptts.h` has no call for the `duration_delta` condition.
  `tts.device` / `tts.quant` are not passed either; the library is the CPU engine and loads
  `model.q8.gguf` when present.
- **Phonon threads** are the process-wide `RAYON_NUM_THREADS`, set from `tts.n_threads` when
  the first model loads unless the app set it before.
- **One Phonon handle** speaks one sentence at a time and its voice is a setting of the handle,
  so concurrent streams take turns per sentence.
- **Moonshine** is driven through the artifact's public `ai.moonshine.voice.JNI` class rather
  than its `Transcriber` wrapper, which has no forced per-stream update (the Python reference's
  `update_transcription(MOONSHINE_FLAG_FORCE_UPDATE)`). `return_audio_data=false` is passed in
  addition to the Python options, to avoid copying audio into Java on every pass.
- **Permissions.** Moonshine's AAR manifest brings `RECORD_AUDIO`, `INTERNET` and
  `ACCESS_NETWORK_STATE` (for its optional model downloader) into the app. Chopstick never uses
  the network; an app that wants to drop the two network permissions adds
  `<uses-permission android:name="android.permission.INTERNET" tools:node="remove" />` (and the
  same for `ACCESS_NETWORK_STATE`) to its own manifest.
- **`generate()`** takes mono PCM; there is no WAV reader and no stereo down-mix.
- `SpeechChunker` counts lengths in UTF-16 units where Python counts code points; this only
  matters for text with characters outside the BMP, which `cleanForSpeech` mostly removes.
- `Chopstick.from_pretrained` (Hugging Face download, `section__field` overrides) is not
  ported: pass a `ChopstickConfig` to `ChopstickAndroid.load` instead.

### Phonon on Snapdragon NPUs

`libptts_ffi.so` runs on any arm64 CPU. xn-ptts also has a QNN (Hexagon HTP) AAR for
Snapdragon, `xn-ptts/qnn/android` (proposed coordinates `ai.gradium:ptts`, not published yet;
needs the QAIRT SDK to build, Android 12+, compiled model files instead of the checkpoint
folder, no CPU fallback). It would be a second `Speaker` implementation; it is not part of this
port.

## Instrumented smoke test

`chopstick/src/androidTest/.../SmokeTest.kt` loads the real models from the test app's
`files/chopstick` (or `-e modelDir <path>`), has Phonon speak a question, answers it with
`generate()`, checks KV-cache reuse on a second turn and runs one `stream()` turn. It is
skipped when the models are not there.

```sh
./gradlew :chopstick:assembleDebugAndroidTest
adb install -r chopstick/build/outputs/apk/androidTest/debug/chopstick-debug-androidTest.apk
adb shell mkdir -p /data/local/tmp/chopstick
adb push ../config.json ../asr ../llm ../tts /data/local/tmp/chopstick/
adb shell run-as ai.chopstick.android.test sh -c 'mkdir -p files && cp -r /data/local/tmp/chopstick files/'
adb shell am instrument -w ai.chopstick.android.test/androidx.test.runner.AndroidJUnitRunner
adb logcat -d -s chopstick-smoke
```

(`./gradlew connectedDebugAndroidTest` reinstalls the test app and so removes the pushed files.)

## Demo app

`app/` is a small installable app around the library: plain Android Views, no dependencies of
its own, dark theme in the web demo's colours.

```sh
./scripts/build_ptts.sh            # once, see Build
./gradlew :app:assembleDebug
cp app/build/outputs/apk/debug/app-debug.apk dist/chopstick-v1-debug.apk   # dist/ is gitignored
```

The APK is about 40 MB: the code and the native runtimes for arm64-v8a (Moonshine + ONNX
Runtime 17.7 MB, Phonon 9.9 MB, llama.cpp 5.4 MB, JNA 0.2 MB) and no weights. It is signed with
the standard Android debug key, which is enough to sideload it; there is no release keystore
and it is not meant for a store.

Install it on an arm64 phone (Android 8.0 or newer, a CPU from about 2019 or later, see Build):

```sh
adb install -r dist/chopstick-v1-debug.apk
```

or copy the APK to the phone, open it from a file manager and allow "install unknown apps" for
that file manager when asked. A debug-signed build cannot replace a build signed with another
key: uninstall the other one first.

**A more accurate recognizer.** Moonshine Small is more accurate than the default Tiny but
three times the size and several times heavier. Measured on a mid-range phone (realme C75, 2 + 6
cores): a short question is recognized in step with the speaker, but a 23-second passage finished
8.5 s after the speaker did (Tiny: 0.01 s). To use it on a faster phone, put its files in `asr/`
(from `python -m moonshine_voice.download --language en --model-arch 4`) and set
`"arch": "small-streaming"` in `config.json`.

**First launch.** The app explains that the model (about 850 MB) has to be downloaded and
fetches `config.json`, `asr/`, `llm/` and `tts/` from the public Hugging Face repo
[`giddynaya/Chopstick-v1`](https://huggingface.co/giddynaya/Chopstick-v1) into its private
storage (`files/model`), with a progress bar (MB done / total, speed, current file). The file
list and sizes come from the repo's API at that moment, so the app needs no update when a file
changes. The download runs in a foreground service with a notification, so the app can be left
meanwhile; it can be paused, and a paused, failed or killed download continues where it stopped
(finished files are skipped by size, a partial file is continued with an HTTP Range request).
On a metered connection it asks before starting. When every file is there with the listed size
the conversation screen opens; afterwards the app works offline. If the phone has too little
free storage, or the network fails six times in a row on one file, it says why and offers Retry.

**Conversation.** A large microphone button starts and stops listening; the status line shows
Listening / Hearing you / Thinking / Speaking; the transcript shows "You" and "Chopstick"
bubbles, with the words being recognised right now in grey. Talking over a reply interrupts it,
and the bubble then keeps only what was heard. There is also a text field (the reply is spoken
either way), "Stop speaking", "New conversation" and a voice picker with the 43 voices. If the
microphone permission is refused, typing still works. The screen stays on while the microphone
is on or a reply is in progress, and the microphone is switched off when the app goes to the
background. Audio is the approach of `sample/AudioIo.kt` (in `app/.../Conversation.kt`):
`AudioRecord` on `VOICE_COMMUNICATION` with `AcousticEchoCanceler`, an `AudioTrack` that is
flushed on `interrupted`, voice-call audio routed to the loudspeaker.

**What was verified for the app** (arm64-v8a emulator, Android 16 / API 36, headless and
without audio hardware, on a busy Mac; not on a phone):

- The APK builds, is debug-signed, installs and starts.
- The whole 928,914,504-byte download (57 files) ran once for real against Hugging Face, in
  about four minutes, and was verified. During it the screen was rotated twice, the app was
  sent to the background and brought back, the download was paused, and the process was killed
  (`am force-stop`); after the relaunch it continued a partial file with a Range request. The
  foreground service and its notification were present (`dumpsys`).
- With the files already in place (pushed with adb on a second, fresh emulator) the download
  step only checked them and went on.
- The model loaded, a typed question was answered in the transcript and `AudioTrack` accepted
  the reply's 2.5 s of audio; a follow-up used the conversation's memory; "Stop speaking" cut a
  long reply and the bubble kept the heard sentence, marked "interrupted"; "New conversation"
  cleared the transcript; the voice picker listed the voices and a reply was spoken as "Pippa";
  the conversation survived rotation and background/resume; a cold start with the model present
  went straight to loading. No crash was logged.
- Microphone: refusing the permission left the app usable; granting it switched to "Listening"
  with the screen kept on, through a rotation, and leaving the app switched it off.

Not verified: anything audible. The emulator had no audio hardware, so nobody heard the reply
(only that the samples were written to the `AudioTrack`), the microphone delivered silence, and
barge-in by voice, echo cancellation (the emulator reported no echo canceller) and the
loudspeaker routing were not exercised in the app. The metered-connection dialog, the
low-storage and network-failure messages and the launcher icon's look were not exercised
either. Load times and latencies on the emulator (first audio 1.2 to 3.6 s after a typed
question, with the host at a load average near 40) say nothing about a phone.

## What was verified

Done on macOS arm64 (JBR 21, Gradle 8.13, AGP 8.13.0, Kotlin 2.2.20, NDK 29.0.14206865).

**Compiled and tested on the JVM** (`./gradlew :core:test`: 22 tests, 0 failures)

- `LogicTest` (7): every assertion of `tests/test_logic.py`, plus config parsing, the quiet
  tracker, Unicode white space and the prompt layout.
- `StreamTest` (15), with scripted `Recognizer` / `Reasoner` / `Speaker` fakes on real time: a
  question is answered; two segments within the hold become one user turn; speech during a
  reply interrupts it and `interrupted` is sent; a reply cut off before `min_heard` leaves the
  history empty and its user text is prepended to the next turn; history after an interruption
  holds only the chunks that were heard; real-time pacing with `lookahead`; the deadline
  extension while the input is loud; `sendText`, `interrupt`, `reset`, `voice`, `close`,
  `receive` / iteration; two concurrent streams sharing one reasoner; `generate()`.

**Compiled** (`./gradlew :chopstick:assembleRelease :chopstick:assembleDebug :sample:assembleRelease`)

- The three adapters against the real `ai.moonshine:moonshine-voice:0.1.6` and JNA 5.17.0
  artifacts; the JNI layer against llama.cpp `b13465` for arm64-v8a
  (`libchopstick_llama.so`, 5.4 MB, llama.cpp linked statically); `sample/AudioIo.kt`.
- `scripts/build_ptts.sh` produced `chopstick/src/main/jniLibs/arm64-v8a/libptts_ffi.so`
  (9.4 MB, xn-ptts commit 0fbffa0); the AAR contains both libraries.

**Run on a phone** (realme C75, model RMX3941: MediaTek MT6769 with 2 + 6 cores, 8 GB of
memory, Android 14; the demo app, with Moonshine Tiny unless noted):

- Language model (LFM2.5 1.2B): about 7 tokens/s. A reply starts being written about 0.75 s
  after the question, in a new conversation and after an interrupted reply as well: LFM2 cannot
  drop the end of its cache, so the native layer keeps snapshots of it (after the system prompt
  and before each of the last replies) and goes back to one instead of reading the prompt again,
  which took 5.9 s without them. In a six-turn conversation with one interruption the waits were
  0.74–1.42 s.
- First audio 1.4–4.1 s after a typed question, by the length of the reply's first sentence.
  The model loads in about 12 s (language model 9.8 s) with the files already downloaded.
- With the earlier language model, Llama 3.2 1B: about 6 tokens/s with 2, 4 or 6 threads (6.7
  at best), so it is limited by memory speed, not cores. The reply is therefore written on two
  threads, which leaves the voice at 1.2–1.3x real time while the reply is being written (0.8x
  with four). Alone, the voice runs at 2.0x real time.
- Microphone: with nothing playing, a 21-second passage played at the phone was transcribed
  almost word for word. In voice-call mode the phone's echo canceller removed the reply from the
  microphone but also flattened anyone talking over it; with the reply played as media the echo
  is still removed and the talker comes through, which is what the app does.
- Talking over a reply stops it about 0.5 s after the talker starts (`turn.barge_in_level`),
  both while the reply is being written and after its text is finished; a reply played in
  silence did not interrupt itself. Words spoken over the reply are still recognized poorly.
- Moonshine Small against Tiny on the same recordings: a 2.5-second question took 397 ms per
  recognition pass (Tiny 81 ms) and kept up; a 23-second passage took 1.6 s per pass (Tiny
  0.25 s) and finished 8.5 s after the audio ended (Tiny 0.01 s).
- The talk-over and microphone tests used speech played from a computer's speakers, not a person
  at the phone. Battery use and heat were not measured.

**Run on an emulator** (arm64-v8a Android 16 / API 36 system image on an Apple
silicon Mac, 4 GB RAM, 6 cores, headless, the real 930 MB (with Moonshine Tiny, the recognizer at the time) of model files in app storage):
`am instrument` ran `CoreOnDeviceTest` (2) and `SmokeTest` (1), all passed.

- Load: Moonshine 0.2 s, Llama 2.4 s (with warm-up), Phonon 0.6 s.
- `generate()` on a question spoken by Phonon: heard "What is the capital of France?", said
  "The capital of France is Paris.", 2.5 s of audio; first token 142 ms, first audio 303 ms.
  A second turn on the returned history grew the KV cache from 93 tokens instead of
  re-evaluating the prompt.
- `stream()` fed that audio in 32 ms blocks in real time: `speech_start`, growing `partial`s,
  `user`, a spoken reply, `done` (turn ended 225 ms after the speech, first audio at 468 ms).
- Barge-in with real audio: a long reply was talked over after two seconds; `interrupted` was
  sent and the history kept only the sentence part that had been heard.
- This run found one real bug that the JVM tests could not: Android's regex engine rejects the
  `(?U)` flag. `CoreOnDeviceTest` now checks the text logic on the device.

**Not verified**

- The emulator timings above are from a virtualized Apple silicon CPU and
  say nothing about a phone. Memory use, thermal behaviour and battery were not measured.
- `sample/AudioIo.kt` (AudioRecord, AcousticEchoCanceler, AudioTrack) compiles but was never
  run: the emulator had no audio. Echo cancellation quality depends on the device.
- All 42 named voices are listed by the library; only one named voice and the default were
  spoken on the emulator.
- Several concurrent streams were tested with fakes only, not with the real runtimes.
- Minified (R8) app builds: `consumer-rules.pro` is written from the upstream instructions,
  not exercised.
- x86_64 and ARMv8.0 builds (`ABIS=`, `ARM64_FEATURES=`, `-PllamaArmArch=`) were not built.
- The context-overflow retry in `LlamaReasoner` and `LlamaReasoner.cancel()` (abort in the
  middle of a decode) were not triggered by any test.
