import Foundation

/// Chopstick v1: speech in, speech out. A port of `chopstick/model.py`.
///
///     let model = try await Chopstick.load(modelDirectory: folder, phononModels: coreML)
///
///     // One utterance in, one spoken reply out.
///     let out = try model.generate(pcm, sampleRate: 16_000)
///
///     // Live, full duplex.
///     let stream = try model.stream { event in ... }
///     stream.send(chunk, sampleRate: 16_000)
///
/// Inside, three quantized networks run as one streaming pipeline:
/// Moonshine Small (speech to text, VAD) -> adaptive turn detection
/// -> Llama 3.2 1B (reasoning) -> Phonon 31m (text to speech).
public final class Chopstick: @unchecked Sendable {
    public let config: ChopstickConfig
    public let recognizer: Recognizer
    public let reasoner: Reasoner
    public let speaker: Speaker

    /// The result of `generate`.
    public struct Output: Sendable {
        /// Mono float PCM in [-1, 1] at `sampleRate`.
        public var audio: [Float]
        public var sampleRate: Int
        /// What the model said.
        public var text: String
        /// What it heard.
        public var userText: String
        /// Pass back in to continue the conversation.
        public var history: [ChatMessage]
        /// Milliseconds from the start of the call: "asr", "first_token", "first_audio", "total".
        public var timingsMs: [String: Int]
    }

    public init(config: ChopstickConfig, recognizer: Recognizer, reasoner: Reasoner, speaker: Speaker) {
        self.config = config
        self.recognizer = recognizer
        self.reasoner = reasoner
        self.speaker = speaker
    }

    public var outputSampleRate: Int { speaker.sampleRate }

    /// Names accepted as `voice`.
    public var voices: [String] { speaker.voices }

    func checkVoice(_ voice: String?) throws -> String? {
        if let voice, !voices.contains(voice) {
            throw ChopstickError("unknown voice \"\(voice)\"; choose one of model.voices")
        }
        return voice
    }

    /// The prompt for one turn: system prompt, recent history, the new user text.
    public func messages(history: [ChatMessage], userText: String) -> [ChatMessage] {
        let keep = config.llm.maxHistoryTurns * 2
        // Asked about itself, the model is handed the facts for this turn only. They go at
        // the end of the system prompt, so the cached prompt before them is still reused.
        var system = config.llm.systemPrompt
        let asked = !config.llm.about.isEmpty && userText.range(
            of: ChopstickConfig.aboutQuestion, options: [.regularExpression, .caseInsensitive]) != nil
        if asked { system += " Facts about you, for this answer: " + config.llm.about }
        return [ChatMessage(role: "system", content: system)]
            + history.suffix(keep)
            + [ChatMessage(role: "user", content: userText)]
    }

    // -------------------------------------------------------------- one-shot

    /// Answer one spoken utterance with one spoken reply. `onAudio`, if given,
    /// receives the reply's audio chunk by chunk while it is being synthesized.
    public func generate(
        _ pcm: [Float], sampleRate: Int, history: [ChatMessage] = [], voice: String? = nil,
        onAudio: (([Float]) -> Void)? = nil
    ) throws -> Output {
        let voice = try checkVoice(voice)
        let start = now()
        func ms() -> Int { Int(((now() - start) * 1000).rounded()) }
        var timings: [String: Int] = [:]
        var history = history

        let userText = try recognizer.transcribe(pcm, sampleRate: sampleRate)
        timings["asr"] = ms()

        let audio = AudioSink()
        var text = ""
        if !userText.isEmpty {
            var chunker = SpeechChunker(
                firstMinChars: config.tts.firstChunkMinChars, maxChars: config.tts.chunkMaxChars)
            var failure: Error?
            func speak(_ pieces: [String]) {
                for piece in pieces where failure == nil {
                    do {
                        try speaker.speak(piece, voice: voice, cancel: nil) { chunk in
                            audio.append(chunk)
                            onAudio?(chunk)
                        }
                    } catch {
                        failure = error
                    }
                    if timings["first_audio"] == nil, !audio.isEmpty { timings["first_audio"] = ms() }
                }
            }
            try reasoner.generate(
                messages: messages(history: history, userText: userText), cancel: nil, maxTokens: nil
            ) { delta in
                if timings["first_token"] == nil { timings["first_token"] = ms() }
                text += delta
                speak(chunker.push(delta))
            }
            speak(chunker.flush())
            if let failure { throw failure }
            text = text.trimmingCharacters(in: .whitespacesAndNewlines)
            history.append(ChatMessage(role: "user", content: userText))
            history.append(ChatMessage(role: "assistant", content: text))
        }
        timings["total"] = ms()
        return Output(
            audio: audio.samples, sampleRate: outputSampleRate, text: text, userText: userText,
            history: history, timingsMs: timings)
    }

    // ------------------------------------------------------------- streaming

    /// Open a live conversation. Any number can be open at once; they share the
    /// loaded networks. Without `onEvent`, read `stream.events` instead.
    ///
    /// `realtime: true` assumes audio is played as it arrives. `false` delivers the
    /// reply as fast as it is synthesized (for rendering to a file).
    public func stream(
        realtime: Bool = true, voice: String? = nil,
        onEvent: ((ChopstickEvent) -> Void)? = nil
    ) throws -> ChopstickStream {
        try ChopstickStream(model: self, realtime: realtime, voice: voice, onEvent: onEvent)
    }
}

/// Collects audio delivered from a synthesis thread.
private final class AudioSink: @unchecked Sendable {
    private let lock = NSLock()
    private var buffer: [Float] = []
    func append(_ chunk: [Float]) {
        lock.lock()
        buffer += chunk
        lock.unlock()
    }
    var isEmpty: Bool {
        lock.lock()
        defer { lock.unlock() }
        return buffer.isEmpty
    }
    var samples: [Float] {
        lock.lock()
        defer { lock.unlock() }
        return buffer
    }
}
