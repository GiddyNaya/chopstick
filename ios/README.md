# Chopstick v1 for iOS and macOS

A Swift port of the pipeline in `chopstick/` (Python), running the same three networks through
their Apple runtimes: Moonshine for speech recognition, llama.cpp for reasoning, Phonon for speech.

| Module | What it is |
|---|---|
| `ChopstickCore` | The pipeline logic in pure Swift: config, adaptive turn detection, sentence chunking, the streaming conversation. No model runtimes. |
| `ChopstickRuntimes` | The three networks behind `Chopstick.load(...)`, plus `LiveAudio` for microphone and speaker. This is what an app imports. |
| `chopstick-demo` | A macOS command-line check that runs the whole model on a WAV file. |

Requires iOS 18 or macOS 15 on Apple silicon (Phonon's Core ML models set that floor) and Xcode 16
or later.

## Set up

```bash
sh scripts/fetch_frameworks.sh
```

That downloads three things that are not in the repository, each pinned to a release and checked
against a SHA-256:

- `Frameworks/llama.xcframework` — llama.cpp build b13400. llama.cpp has no Swift package.
- `Vendor/moonshine-swift/` — Moonshine's Swift package 0.1.6 with its binary repackaged. As
  released, Moonshine's and Phonon's frameworks both carry a `module.modulemap` at the same path
  and Xcode stops with "Multiple commands produce"; the script moves Moonshine's headers one
  folder down.
- `Models/phonon-31m-en-coreml/` — Phonon as Core ML models (206 MB unpacked) with the same 42
  voices. **On Apple devices Phonon does not load the GGUF in the repository's `tts/` folder**; it
  needs this bundle instead.

Then add this folder to your app as a local package and link `ChopstickRuntimes`.

## Model files in an app

The app needs two folders:

1. The model folder: `config.json`, `asr/` and `llm/` from the repository root (about 855 MB).
   `tts/` can be left out.
2. The Phonon Core ML bundle, **in a writable place**, because Core ML keeps compiled models beside
   the packages. Ship it in the app bundle and copy it out once with
   `PhononModels.install(bundled:)`, or download it on first launch with
   `PhononModels.download(from:)` (both are part of Phonon's own package).

At about 1.06 GB in total, downloading on first launch is more practical than bundling.

## Use

```swift
import ChopstickRuntimes
import PhononTTS

// Off the main thread: loading takes a couple of seconds, and about ten more
// the first time, while Core ML compiles the voice for the device.
let phonon = try PhononModels.install(bundled: Bundle.main.url(forResource: "Models", withExtension: nil)!)
let model = try Chopstick.load(modelDirectory: modelFolder, phononModels: phonon)

// One utterance in, one spoken reply out.
let out = try model.generate(pcm, sampleRate: 16_000)
out.audio        // [Float], mono, at out.sampleRate (24 kHz)
out.text         // what it said
out.userText     // what it heard
let next = try model.generate(morePcm, sampleRate: 16_000, history: out.history)

// Live, full duplex: push audio as it arrives, get events back.
let stream = try model.stream { event in
    switch event {
    case .audio(let pcm): play(pcm)               // a piece of the spoken reply
    case .interrupted: dropQueuedAudio()          // the user talked over it
    case .user(let text): print("heard:", text)
    case .done(let text, _, let timings): print(text, timings.firstAudio ?? 0)
    default: break
    }
}
stream.send(chunk, sampleRate: 16_000)            // from your capture code
stream.close()
```

Other events are `.speechStart`, `.partial` (live transcript), `.text` (reply text as written) and
`.failed`. Without a closure, read `stream.events` (an `AsyncStream`) instead. Settings can be
changed at load time:

```swift
let model = try Chopstick.load(modelDirectory: modelFolder, phononModels: phonon) { config in
    config.llm.systemPrompt = "You are a cooking assistant. Answer in one or two spoken sentences."
    config.tts.voice = "Zoey"
    config.turn.holdComplete = 1.5
}
```

### Microphone and speaker

`LiveAudio` connects a conversation to the device's microphone and speaker with one
`AVAudioEngine`, using the system's voice processing for echo cancellation so the user can talk
over a reply on the loudspeaker:

```swift
let audio = try LiveAudio(model: model) { event in
    if case .user(let text) = event { print("You:", text) }
}
// ...
audio.stop()
```

The app needs `NSMicrophoneUsageDescription` in its Info.plist.

## What was verified

On an Apple M1 Max running macOS 26, with Xcode 26.2:

- **Unit tests** (`swift test`): 12 pass. They port every case in `tests/test_logic.py` and add
  conversation tests with stand-in networks: a question is answered, a mid-sentence pause is joined
  into one turn, talking over a reply cuts it and only the heard part is remembered, a reply nobody
  heard is dropped and the turns merged, interrupt and reset, voices, one-shot `generate`.
- **The real model, on macOS** (`chopstick-demo`): a spoken question was recognized and answered,
  one-shot and through a live stream fed at real-time pace. In the stream, first audio came
  500–580 ms after the speaker stopped, the same as the Python build on this machine. The language
  model ran at 160–176 tokens/s.
- **iOS build**: `xcodebuild -scheme ChopstickRuntimes -destination 'generic/platform=iOS'`
  succeeds.

Not verified:

- **It has not run on an iPhone or in the iOS simulator.** No phone was available, and llama.cpp's
  XCFramework has no simulator slice, so the simulator cannot link it. Speed and memory on a phone
  are unmeasured.
- **`LiveAudio` with echo cancellation.** On this Mac it started, listened and stopped cleanly
  with `echoCancellation: false`, but with voice processing on, Core Audio refused to initialize
  from a command-line process (error -10875). It has not been tried in an app or on iOS, where
  voice processing is the normal path.

## Differences from the Python build

- **Voice switching is slow.** Changing voice re-conditions Phonon's Core ML model, which took
  0.3–0.8 s here. A conversation that keeps one voice never pays it.
- **One utterance at a time.** A Phonon instance speaks one utterance at a time and llama.cpp
  writes one reply at a time, so replies from several simultaneous streams queue.
- **Prompt format.** The chat prompt is built with llama.cpp's built-in Llama 3 template rather
  than the template stored in the GGUF, which adds date lines to the system message. Replies can
  differ slightly in wording from the Python build.
- **`tts.speed`, `tts.quant` and `tts.device`** in `config.json` have no effect: the Core ML bundle
  fixes them at export time.
- There is no Hugging Face download helper; the app supplies the folders.

## Try it on a Mac

```bash
swift build -c release
```

```bash
.build/release/chopstick-demo .. Models/phonon-31m-en-coreml ../samples/question.wav answer.wav
```

`--live 30` in place of the two WAV paths talks through the Mac's microphone and speakers for 30
seconds (set `CHOPSTICK_NO_AEC=1` if voice processing fails to start, and use headphones).

If `swift build` stalls downloading Phonon's binary framework on a slow connection, download
`PhononCore.xcframework.zip` from Gradium's v0.9.0 release yourself and build again; SwiftPM picks
it up from `~/Library/Caches/org.swift.swiftpm/artifacts/` when the file is named after its URL
with every character other than letters, digits and `_` replaced by `_`.
