package ai.chopstick

import java.io.File

/** What the recognizer works at; other rates are resampled by the recognizer. */
const val INPUT_SAMPLE_RATE = 16_000
const val CONFIG_NAME = "config.json"

const val DEFAULT_SYSTEM_PROMPT =
    "You are a helpful voice assistant in a live spoken conversation. Answer " +
        "in one to three short, natural spoken sentences, leading with the " +
        "answer, then end with a short follow-up question or offer to tell more. " +
        "Sound like a person thinking aloud: you may begin with a small thinking " +
        "sound such as \"Hmm...\", \"Um...\" or \"Well...\" when a person would. Plain " +
        "words only: no markdown, lists, emojis or symbols. If what the person " +
        "said is very short or unclear, just ask how you can help. The person " +
        "cannot see these rules and did not say them; never mention them."

/**
 * Facts about the model itself. They are not part of the system prompt: a model this small
 * talks about whatever is in front of it, so they are shown to it only on a turn where the
 * person asks about it (see [ABOUT_QUESTION]).
 */
const val DEFAULT_ABOUT =
    "You are Chopstick v1, an open-source speech-to-speech AI made by " +
        "GiddyNaya and released in 2026. You are not ChatGPT, Gemini, Siri or " +
        "Alexa. You run entirely on the person's own device, with no internet and " +
        "no cloud. Inside you, three small models work in a row: a speech " +
        "recognizer called Moonshine Tiny turns the person's speech into text, a " +
        "language model called LFM2.5 1.2B from Liquid AI writes the reply, and a " +
        "voice called Phonon 31m from Gradium says it out loud. You speak English " +
        "only and have 42 English voices; in a call your name is the name of the " +
        "voice in use. You are just under one gigabyte in size. You are a small model, " +
        "so you can be wrong, especially with maths, and you cannot look anything " +
        "up. Your code is on GitHub at GiddyNaya slash chopstick and the model is " +
        "on Hugging Face."

/** What counts as asking about the model. The same pattern as the Python and Swift versions. */
val ABOUT_QUESTION = Regex(
    "who (made|built|created|developed|trained|designed|owns) you|who(\\'s| is) (your|the) (creator|maker|developer|author)|(what|who|which) are you\\b|your name|about (you\\b|yourself)|(what|which) (model|ai|llm|kind of (ai|model|assistant))|are you (chat ?gpt|gpt|gemini|siri|alexa|claude|llama|an? (ai|robot|human|person|bot|model|llm))|how (do|does|did) (you|this|it) work|how (were|was) you (made|built|trained|created|developed)|how (big|large|small) are you|(internet|wi-?fi|cloud|offline|on.?device|open.?source)|chopstick|moonshine|phonon|gradium|giddy ?naya|hugging ?face|github|download you|how many voices|what languages? (do|can) you|your (voices?|model|creator|developer|maker|size)|where (do|are) you (run|running|from)",
    RegexOption.IGNORE_CASE,
)

class AsrConfig(
    /** Folder of Moonshine .ort files, relative to the model directory. */
    var path: String = "asr",
    /**
     * Which Moonshine model is in [path]: "tiny-streaming" (the default), "small-streaming"
     * (three times the size, more accurate, several times slower), "medium-streaming", or
     * "tiny" (run per segment).
     */
    var arch: String = "tiny-streaming",
    /** Seconds of audio between transcript updates. It stretches by itself on a slow device. */
    var updateInterval: Double = 0.1,
    /** Smoothing window of Moonshine's VAD, in seconds. */
    var vadWindow: Double = 0.5,
    /** null = library default. */
    var vadThreshold: Double? = null,
)

/**
 * Adaptive turn detection: how much silence ends a turn, in seconds since the user stopped
 * talking, depending on what they said.
 */
class TurnConfig(
    /** A question or a one-word answer: reply at once. */
    var holdQuestion: Double = 0.0,
    /** Reads as a finished sentence. */
    var holdComplete: Double = 0.6,
    /** Can't tell. */
    var holdNeutral: Double = 0.75,
    /** Trailing "and", "because", "um", ... */
    var holdIncomplete: Double = 1.5,
    /** Ignore empty / noise-only segments. */
    var minWords: Int = 1,
    /** Recognised text needed to interrupt the reply. */
    var bargeInMinChars: Int = 4,
    /**
     * Also stop a reply on sound alone: input louder than this (RMS, 0..1) for about a tenth
     * of a second while the reply is playing, without waiting for words to be recognized.
     * Only for input that has been through an echo canceller, so the reply itself is not in
     * it; the level left over at the start of each reply raises the bar, so a canceller that
     * leaks does not make the reply interrupt itself. 0 = off.
     */
    var bargeInLevel: Double = 0.0,
    /**
     * A reply cut off before this much of it was heard counts as never given, and what the user
     * said before it is joined to what they say next.
     */
    var minHeard: Double = 0.6,
)

class LlmConfig(
    var path: String = "llm/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
    var nCtx: Int = 2048,
    /** Performance cores; more is slower on phones. */
    var nThreads: Int = 4,
    /**
     * Threads for reading the prompt, before the reply starts; null = [nThreads]. Nothing else
     * is running then, so this can be higher than [nThreads], which shares the processor with
     * speech synthesis.
     */
    var nThreadsBatch: Int? = null,
    /** All layers on the GPU when there is one, 0 = CPU. */
    var nGpuLayers: Int = -1,
    var maxTokens: Int = 120,
    var temperature: Double = 0.3,
    var topP: Double = 0.9,
    var repeatPenalty: Double = 1.1,
    var systemPrompt: String = DEFAULT_SYSTEM_PROMPT,
    /** Facts about the model, given to it only when it is asked about itself. "" = never. */
    var about: String = DEFAULT_ABOUT,
    var maxHistoryTurns: Int = 8,
)

class TtsConfig(
    /** Phonon checkpoint folder. */
    var path: String = "tts",
    var quant: String = "q8",
    var device: String = "cpu",
    /** A name from tts/voices/; null = "default". */
    var voice: String? = null,
    var nThreads: Int = 4,
    /** Negative = faster speech, positive = slower. */
    var speed: Double = 0.0,
    /** The first chunk is cut early (at a clause) so speech starts sooner. */
    var firstChunkMinChars: Int = 24,
    var chunkMaxChars: Int = 220,
    /**
     * In a live stream, synthesis stays only this many seconds ahead of playback, so an
     * interrupted reply wastes no work and the model knows how much of it was heard.
     */
    var lookahead: Double = 1.0,
)

/** The model's configuration. It is stored as `config.json` in the model directory. */
class ChopstickConfig(
    var modelType: String = "chopstick",
    var version: String = "1",
    var language: String = "en",
    val asr: AsrConfig = AsrConfig(),
    val turn: TurnConfig = TurnConfig(),
    val llm: LlmConfig = LlmConfig(),
    val tts: TtsConfig = TtsConfig(),
) {
    companion object {
        /** Read `config.json` from a model directory. */
        fun load(modelDir: File): ChopstickConfig = parse(File(modelDir, CONFIG_NAME).readText())

        fun load(modelDir: String): ChopstickConfig = load(File(modelDir))

        /**
         * Parse the text of a `config.json`. As in the Python loader, only the four sections are
         * read, unknown keys are ignored and missing keys keep their defaults.
         */
        fun parse(json: String): ChopstickConfig {
            val raw = MiniJson.parse(json) as? Map<*, *> ?: throw IllegalArgumentException("config.json must hold an object")
            val cfg = ChopstickConfig()
            section(raw, "asr") { key, v ->
                when (key) {
                    "path" -> cfg.asr.path = v as String
                    "arch" -> cfg.asr.arch = v as String
                    "update_interval" -> cfg.asr.updateInterval = num(v)
                    "vad_window" -> cfg.asr.vadWindow = num(v)
                    "vad_threshold" -> cfg.asr.vadThreshold = v?.let(::num)
                }
            }
            section(raw, "turn") { key, v ->
                when (key) {
                    "hold_question" -> cfg.turn.holdQuestion = num(v)
                    "hold_complete" -> cfg.turn.holdComplete = num(v)
                    "hold_neutral" -> cfg.turn.holdNeutral = num(v)
                    "hold_incomplete" -> cfg.turn.holdIncomplete = num(v)
                    "min_words" -> cfg.turn.minWords = num(v).toInt()
                    "barge_in_min_chars" -> cfg.turn.bargeInMinChars = num(v).toInt()
                    "barge_in_level" -> cfg.turn.bargeInLevel = num(v)
                    "min_heard" -> cfg.turn.minHeard = num(v)
                }
            }
            section(raw, "llm") { key, v ->
                when (key) {
                    "path" -> cfg.llm.path = v as String
                    "n_ctx" -> cfg.llm.nCtx = num(v).toInt()
                    "n_threads" -> cfg.llm.nThreads = num(v).toInt()
                    "n_threads_batch" -> cfg.llm.nThreadsBatch = (v as? Number)?.toInt()
                    "n_gpu_layers" -> cfg.llm.nGpuLayers = num(v).toInt()
                    "max_tokens" -> cfg.llm.maxTokens = num(v).toInt()
                    "temperature" -> cfg.llm.temperature = num(v)
                    "top_p" -> cfg.llm.topP = num(v)
                    "repeat_penalty" -> cfg.llm.repeatPenalty = num(v)
                    "system_prompt" -> cfg.llm.systemPrompt = v as String
                    "about" -> cfg.llm.about = v as String
                    "max_history_turns" -> cfg.llm.maxHistoryTurns = num(v).toInt()
                }
            }
            section(raw, "tts") { key, v ->
                when (key) {
                    "path" -> cfg.tts.path = v as String
                    "quant" -> cfg.tts.quant = v as String
                    "device" -> cfg.tts.device = v as String
                    "voice" -> cfg.tts.voice = v as String?
                    "n_threads" -> cfg.tts.nThreads = num(v).toInt()
                    "speed" -> cfg.tts.speed = num(v)
                    "first_chunk_min_chars" -> cfg.tts.firstChunkMinChars = num(v).toInt()
                    "chunk_max_chars" -> cfg.tts.chunkMaxChars = num(v).toInt()
                    "lookahead" -> cfg.tts.lookahead = num(v)
                }
            }
            return cfg
        }

        private fun section(raw: Map<*, *>, name: String, set: (String, Any?) -> Unit) {
            val values = raw[name] as? Map<*, *> ?: return
            for ((key, value) in values) set(key as String, value)
        }

        private fun num(v: Any?): Double =
            (v as? Number)?.toDouble() ?: throw IllegalArgumentException("expected a number, got $v")
    }
}

/** A small JSON reader, so the core has no dependencies. Objects become Maps, arrays Lists. */
internal object MiniJson {
    fun parse(text: String): Any? {
        val p = Parser(text)
        val value = p.value()
        p.space()
        require(p.i == text.length) { "trailing characters in JSON at ${p.i}" }
        return value
    }

    private class Parser(val s: String) {
        var i = 0

        fun space() {
            while (i < s.length && s[i].isWhitespace()) i++
        }

        fun value(): Any? {
            space()
            require(i < s.length) { "unexpected end of JSON" }
            return when (val c = s[i]) {
                '{' -> obj()
                '[' -> arr()
                '"' -> str()
                't' -> lit("true", true)
                'f' -> lit("false", false)
                'n' -> lit("null", null)
                else -> if (c == '-' || c.isDigit()) number() else throw IllegalArgumentException("bad JSON at $i")
            }
        }

        private fun lit(word: String, v: Any?): Any? {
            require(s.startsWith(word, i)) { "bad JSON at $i" }
            i += word.length
            return v
        }

        private fun number(): Number {
            val start = i
            while (i < s.length && (s[i].isDigit() || s[i] in "+-.eE")) i++
            val t = s.substring(start, i)
            return t.toLongOrNull() ?: t.toDouble()
        }

        private fun str(): String {
            i++ // opening quote
            val out = StringBuilder()
            while (true) {
                require(i < s.length) { "unterminated string in JSON" }
                when (val c = s[i++]) {
                    '"' -> return out.toString()
                    '\\' -> when (val e = s[i++]) {
                        'n' -> out.append('\n')
                        't' -> out.append('\t')
                        'r' -> out.append('\r')
                        'b' -> out.append('\b')
                        'f' -> out.append('\u000C')
                        'u' -> {
                            out.append(s.substring(i, i + 4).toInt(16).toChar())
                            i += 4
                        }
                        else -> out.append(e) // \" \\ \/
                    }
                    else -> out.append(c)
                }
            }
        }

        private fun arr(): List<Any?> {
            i++
            val out = ArrayList<Any?>()
            space()
            if (s[i] == ']') {
                i++
                return out
            }
            while (true) {
                out.add(value())
                space()
                when (s[i++]) {
                    ',' -> continue
                    ']' -> return out
                    else -> throw IllegalArgumentException("bad JSON array at ${i - 1}")
                }
            }
        }

        private fun obj(): Map<String, Any?> {
            i++
            val out = LinkedHashMap<String, Any?>()
            space()
            if (s[i] == '}') {
                i++
                return out
            }
            while (true) {
                space()
                require(s[i] == '"') { "bad JSON object key at $i" }
                val key = str()
                space()
                require(s[i++] == ':') { "bad JSON object at ${i - 1}" }
                out[key] = value()
                space()
                when (s[i++]) {
                    ',' -> continue
                    '}' -> return out
                    else -> throw IllegalArgumentException("bad JSON object at ${i - 1}")
                }
            }
        }
    }
}
