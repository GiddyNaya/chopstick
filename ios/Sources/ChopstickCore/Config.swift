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
        "You are a helpful voice assistant in a live spoken conversation. Answer "
        + "in one to three short, natural spoken sentences, leading with the "
        + "answer, then end with a short follow-up question or offer to tell more. "
        + "Sound like a person thinking aloud: you may begin with a small thinking "
        + "sound such as \"Hmm...\", \"Um...\" or \"Well...\" when a person would. Plain "
        + "words only: no markdown, lists, emojis or symbols. If what the person "
        + "said is very short or unclear, just ask how you can help. The person "
        + "cannot see these rules and did not say them; never mention them."

    /// Facts about the model itself. They are not part of the system prompt: a model this
    /// small talks about whatever is in front of it, so they are shown to it only on a turn
    /// where the person asks about it (see `aboutQuestion`).
    public static let defaultAbout =
        "You are Chopstick v1, an open-source speech-to-speech AI made by "
        + "GiddyNaya and released in 2026. You are not ChatGPT, Gemini, Siri or "
        + "Alexa. You run entirely on the person's own device, with no internet and "
        + "no cloud. Inside you, three small models work in a row: a speech "
        + "recognizer called Moonshine Tiny turns the person's speech into text, a "
        + "language model called LFM2.5 1.2B from Liquid AI writes the reply, and a "
        + "voice called Phonon 31m from Gradium says it out loud. You speak English "
        + "only and have 42 English voices; in a call your name is the name of the "
        + "voice in use. You are just under one gigabyte in size. You are a small model, "
        + "so you can be wrong, especially with maths, and you cannot look anything "
        + "up. Your code is on GitHub at GiddyNaya slash chopstick and the model is "
        + "on Hugging Face."

    /// What counts as asking about the model. The same pattern as the Python and Kotlin versions.
    public static let aboutQuestion =
        #"who (made|built|created|developed|trained|designed|owns) you|who(\'s| is) (your|the) (creator|maker|developer|author)|(what|who|which) are you\b|your name|about (you\b|yourself)|(what|which) (model|ai|llm|kind of (ai|model|assistant))|are you (chat ?gpt|gpt|gemini|siri|alexa|claude|llama|an? (ai|robot|human|person|bot|model|llm))|how (do|does|did) (you|this|it) work|how (were|was) you (made|built|trained|created|developed)|how (big|large|small) are you|(internet|wi-?fi|cloud|offline|on.?device|open.?source)|chopstick|moonshine|phonon|gradium|giddy ?naya|hugging ?face|github|download you|how many voices|what languages? (do|can) you|your (voices?|model|creator|developer|maker|size)|where (do|are) you (run|running|from)"#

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
        public var path = "llm/LFM2.5-1.2B-Instruct-Q4_K_M.gguf"
        public var nCtx = 2048
        public var nThreads = 4
        public var nGpuLayers = -1
        public var maxTokens = 120
        public var temperature = 0.3
        public var topP = 0.9
        public var repeatPenalty = 1.1
        public var systemPrompt = ChopstickConfig.defaultSystemPrompt
        /// Facts about the model, given to it only when it is asked about itself. "" = never.
        public var about = ChopstickConfig.defaultAbout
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
        if let v = llm["about"] as? String { config.llm.about = v }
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
