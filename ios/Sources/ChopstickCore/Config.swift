import Foundation

/// The model's settings, read from `config.json` in the model folder. Field names
/// and defaults match `chopstick/config.py`.
public struct ChopstickConfig: Sendable {
    public var asr = Asr()
    public var turn = Turn()
    public var llm = Llm()
    public var tts = Tts()

    public static let inputSampleRate = 16_000
    public static let defaultSystemPrompt =
        "You are a helpful voice assistant in a live spoken conversation. "
        + "Think the question through carefully, then answer in one to three short, "
        + "natural spoken sentences. Lead with the answer. Plain words only: no "
        + "markdown, lists, emojis or symbols. If you are unsure or did not catch "
        + "something, say so briefly and ask."

    public struct Asr: Sendable {
        public var path = "asr"
        public var arch = "tiny-streaming"
        /// Seconds of audio between transcript updates.
        public var updateInterval = 0.1
        /// Smoothing window of Moonshine's VAD, at the library default. A shorter window
        /// reacts sooner but cuts long speech at short pauses, and the pieces are
        /// recognized badly.
        public var vadWindow = 0.5
        public var vadThreshold: Double?
        public init() {}
    }

    /// Adaptive turn detection: how much silence ends a turn, in seconds since the
    /// user stopped talking, depending on what they said.
    public struct Turn: Sendable {
        public var holdQuestion = 0.0
        public var holdComplete = 0.6
        public var holdNeutral = 0.75
        public var holdIncomplete = 1.5
        public var minWords = 1
        public var bargeInMinChars = 4
        /// A reply cut off before this much of it was heard counts as never given.
        public var minHeard = 0.6
        public init() {}
    }

    public struct Llm: Sendable {
        public var path = "llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        public var nCtx = 2048
        public var nThreads = 4
        public var nGpuLayers = -1
        public var maxTokens = 120
        public var temperature = 0.3
        public var topP = 0.9
        public var repeatPenalty = 1.1
        public var systemPrompt = ChopstickConfig.defaultSystemPrompt
        public var maxHistoryTurns = 8
        public init() {}
    }

    public struct Tts: Sendable {
        public var path = "tts"
        public var quant = "q8"
        public var device = "cpu"
        public var voice: String?
        public var nThreads = 4
        public var speed = 0.0
        public var firstChunkMinChars = 24
        public var chunkMaxChars = 220
        /// In a live stream, synthesis stays only this far ahead of playback.
        public var lookahead = 1.0
        public init() {}
    }

    public init() {}

    /// Read `config.json` from a model folder. Missing fields keep their defaults.
    public static func load(modelDirectory: URL) throws -> ChopstickConfig {
        let data = try Data(contentsOf: modelDirectory.appendingPathComponent("config.json"))
        return try parse(data)
    }

    public static func parse(_ data: Data) throws -> ChopstickConfig {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ChopstickError("config.json is not a JSON object")
        }
        var config = ChopstickConfig()
        func section(_ name: String) -> [String: Any] { root[name] as? [String: Any] ?? [:] }
        func number(_ value: Any?) -> Double? { (value as? NSNumber)?.doubleValue }

        let asr = section("asr")
        if let v = asr["path"] as? String { config.asr.path = v }
        if let v = asr["arch"] as? String { config.asr.arch = v }
        if let v = number(asr["update_interval"]) { config.asr.updateInterval = v }
        if let v = number(asr["vad_window"]) { config.asr.vadWindow = v }
        config.asr.vadThreshold = number(asr["vad_threshold"])

        let turn = section("turn")
        if let v = number(turn["hold_question"]) { config.turn.holdQuestion = v }
        if let v = number(turn["hold_complete"]) { config.turn.holdComplete = v }
        if let v = number(turn["hold_neutral"]) { config.turn.holdNeutral = v }
        if let v = number(turn["hold_incomplete"]) { config.turn.holdIncomplete = v }
        if let v = number(turn["min_words"]) { config.turn.minWords = Int(v) }
        if let v = number(turn["barge_in_min_chars"]) { config.turn.bargeInMinChars = Int(v) }
        if let v = number(turn["min_heard"]) { config.turn.minHeard = v }

        let llm = section("llm")
        if let v = llm["path"] as? String { config.llm.path = v }
        if let v = number(llm["n_ctx"]) { config.llm.nCtx = Int(v) }
        if let v = number(llm["n_threads"]) { config.llm.nThreads = Int(v) }
        if let v = number(llm["n_gpu_layers"]) { config.llm.nGpuLayers = Int(v) }
        if let v = number(llm["max_tokens"]) { config.llm.maxTokens = Int(v) }
        if let v = number(llm["temperature"]) { config.llm.temperature = v }
        if let v = number(llm["top_p"]) { config.llm.topP = v }
        if let v = number(llm["repeat_penalty"]) { config.llm.repeatPenalty = v }
        if let v = llm["system_prompt"] as? String { config.llm.systemPrompt = v }
        if let v = number(llm["max_history_turns"]) { config.llm.maxHistoryTurns = Int(v) }

        let tts = section("tts")
        if let v = tts["path"] as? String { config.tts.path = v }
        if let v = tts["quant"] as? String { config.tts.quant = v }
        if let v = tts["device"] as? String { config.tts.device = v }
        config.tts.voice = tts["voice"] as? String
        if let v = number(tts["n_threads"]) { config.tts.nThreads = Int(v) }
        if let v = number(tts["speed"]) { config.tts.speed = v }
        if let v = number(tts["first_chunk_min_chars"]) { config.tts.firstChunkMinChars = Int(v) }
        if let v = number(tts["chunk_max_chars"]) { config.tts.chunkMaxChars = Int(v) }
        if let v = number(tts["lookahead"]) { config.tts.lookahead = v }
        return config
    }
}

public struct ChopstickError: Error, CustomStringConvertible, Sendable {
    public let description: String
    public init(_ description: String) { self.description = description }
}
