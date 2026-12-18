package ai.chopstick

import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/** A recognizer whose events are scripted by the test. */
class FakeRecognizer(private val transcript: String = "") : Recognizer {
    val streams = CopyOnWriteArrayList<FakeRecognizerStream>()

    override fun transcribe(pcm: FloatArray, sampleRate: Int): String = transcript

    override fun open(onEvent: AsrCallback): RecognizerStream =
        FakeRecognizerStream(onEvent).also { streams.add(it) }

    /** Fire an event on the most recently opened stream. */
    fun emit(kind: String, text: String = "") = streams.last().onEvent(kind, text)
}

class FakeRecognizerStream(val onEvent: AsrCallback) : RecognizerStream {
    @Volatile
    var closed = false
    val fedSamples = AtomicInteger()

    override fun feed(pcm: FloatArray, sampleRate: Int) {
        fedSamples.addAndGet(pcm.size)
    }

    override fun close() {
        closed = true
    }
}

/** Writes `reply(userText)` word by word, [tokenDelayMs] apart. */
class FakeReasoner(
    cfg: LlmConfig = LlmConfig(),
    private val tokenDelayMs: Long = 0,
    private val reply: (String) -> String,
) : SerializedReasoner(cfg) {
    val prompts = CopyOnWriteArrayList<List<ChatMessage>>()
    val running = AtomicInteger()
    val maxRunning = AtomicInteger()

    override fun generate(
        messages: List<ChatMessage>,
        cancel: AtomicBoolean?,
        maxTokens: Int,
        onToken: (String) -> Unit,
    ) {
        prompts.add(messages)
        maxRunning.accumulateAndGet(running.incrementAndGet(), ::maxOf)
        try {
            val words = reply(messages.last().content).split(" ")
            for ((i, word) in words.withIndex()) {
                if (i >= maxTokens || cancel?.get() == true) break
                if (tokenDelayMs > 0) Thread.sleep(tokenDelayMs)
                onToken(if (i == 0) word else " $word")
            }
        } finally {
            running.decrementAndGet()
        }
    }
}

/**
 * Synthesizes instantly: [secondsPerChunk] of audio for every text chunk, in blocks of 0.1 s,
 * at 1000 Hz so sample counts are easy to read.
 */
class FakeSpeaker(private val secondsPerChunk: Double = 1.0) : Speaker {
    override val sampleRate = 1000
    override val voices = listOf("default", "Zoey")
    val spoken = CopyOnWriteArrayList<Pair<String, String?>>() // (text, voice)

    override fun stream(text: String, cancel: AtomicBoolean?, voice: String?, onAudio: (FloatArray) -> Unit) {
        spoken.add(text to voice)
        val blocks = Math.round(secondsPerChunk / 0.1).toInt()
        for (i in 0 until blocks) {
            if (cancel?.get() == true) break
            onAudio(FloatArray(sampleRate / 10))
        }
    }
}
