package ai.chopstick

import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock

/** One message of a conversation: `role` is "system", "user" or "assistant". */
data class ChatMessage(val role: String, val content: String)

/** Recognizer event kinds. */
object AsrEvent {
    const val STARTED = "started"
    const val PARTIAL = "partial"
    const val COMPLETED = "completed"
}

/** Called with (kind, text); kind is "started" | "partial" | "completed". */
typealias AsrCallback = (kind: String, text: String) -> Unit

/**
 * Speech to text. One `Recognizer` holds the network. Any number of [RecognizerStream]s can
 * listen through it at the same time, each from its own thread.
 */
interface Recognizer {
    /** Transcribe a whole recording (mono float PCM in [-1, 1]). */
    fun transcribe(pcm: FloatArray, sampleRate: Int): String

    /** Start listening to one live audio source. */
    fun open(onEvent: AsrCallback): RecognizerStream

    fun close() {}
}

interface RecognizerStream {
    /** Add mono float audio at any sample rate; callbacks fire from here. */
    fun feed(pcm: FloatArray, sampleRate: Int)

    fun close()
}

/** Text to text. */
interface Reasoner {
    /** Tokens in the context window after the last reply (prompt plus reply); 0 if unknown. */
    val contextTokens: Int get() = 0

    /** The prompt for one turn: system prompt, the last turns of `history`, the user's text. */
    fun messages(history: List<ChatMessage>, userText: String): List<ChatMessage>

    /**
     * Generate a reply, calling [onToken] with each text delta. Returns when the reply is
     * complete, [maxTokens] were written, or [cancel] was set. Concurrent callers are served one
     * at a time; a caller whose [cancel] is set while it waits returns without generating.
     */
    fun stream(
        messages: List<ChatMessage>,
        cancel: AtomicBoolean? = null,
        maxTokens: Int? = null,
        onToken: (String) -> Unit,
    )

    /** Evaluate the system prompt once so the first real turn reuses its cache. */
    fun warmUp() {
        stream(messages(emptyList(), "Hello"), null, 1) {}
    }

    fun close() {}
}

/**
 * The parts of a [Reasoner] that do not depend on the runtime: the prompt layout and the lock
 * that makes concurrent conversations queue (an LLM context runs one generation at a time).
 */
abstract class SerializedReasoner(val cfg: LlmConfig) : Reasoner {
    private val busy = ReentrantLock()

    override fun messages(history: List<ChatMessage>, userText: String): List<ChatMessage> {
        val keep = cfg.maxHistoryTurns * 2
        val out = ArrayList<ChatMessage>(keep + 2)
        // Asked about itself, the model is handed the facts for this turn only. They go at the
        // end of the system prompt, so the cached prompt before them is still reused.
        val asked = cfg.about.isNotEmpty() && ABOUT_QUESTION.containsMatchIn(userText)
        val system = if (asked) "${cfg.systemPrompt} Facts about you, for this answer: ${cfg.about}" else cfg.systemPrompt
        out.add(ChatMessage("system", system))
        // Python's history[-keep:]; with keep == 0 that slice is the whole list.
        out.addAll(if (keep == 0) history else history.takeLast(keep))
        out.add(ChatMessage("user", userText))
        return out
    }

    final override fun stream(
        messages: List<ChatMessage>,
        cancel: AtomicBoolean?,
        maxTokens: Int?,
        onToken: (String) -> Unit,
    ) {
        while (!busy.tryLock(50, TimeUnit.MILLISECONDS)) {
            if (cancel?.get() == true) return // gave up waiting for another conversation's reply
        }
        try {
            // `maxTokens or cfg.max_tokens` in Python: 0 also means the default.
            val limit = if (maxTokens == null || maxTokens == 0) cfg.maxTokens else maxTokens
            generate(messages, cancel, limit) { delta ->
                if (delta.isNotEmpty()) onToken(delta)
            }
        } finally {
            busy.unlock()
        }
    }

    /**
     * Write up to [maxTokens] tokens, calling [onToken] with each text delta, and stop early when
     * [cancel] is set. Called by one thread at a time.
     */
    protected abstract fun generate(
        messages: List<ChatMessage>,
        cancel: AtomicBoolean?,
        maxTokens: Int,
        onToken: (String) -> Unit,
    )
}

/** Text to speech. */
interface Speaker {
    /** Sample rate of the audio [stream] produces. */
    val sampleRate: Int

    /** The default voice plus every named voice in the checkpoint. */
    val voices: List<String>

    /** Returns [voice] if it can be used (null = the configured default), throws otherwise. */
    fun checkVoice(voice: String?): String? {
        require(voice == null || voice in voices) { "unknown voice '$voice'; choose one of voices" }
        return voice
    }

    /**
     * Synthesize one chunk of text, calling [onAudio] with mono float PCM as it is decoded.
     * [onAudio] may block (the stream paces playback there). Stops early when [cancel] is set.
     */
    fun stream(
        text: String,
        cancel: AtomicBoolean? = null,
        voice: String? = null,
        onAudio: (FloatArray) -> Unit,
    )

    fun warmUp() {
        stream("Hi.") {}
    }

    fun close() {}
}

/** Monotonic time in seconds, and sleeping. Replaceable in tests. */
interface Clock {
    fun now(): Double

    fun sleep(seconds: Double)

    object System : Clock {
        override fun now(): Double = java.lang.System.nanoTime() / 1e9

        override fun sleep(seconds: Double) {
            if (seconds > 0) Thread.sleep((seconds * 1000).toLong(), ((seconds * 1e9) % 1e6).toInt())
        }
    }
}
