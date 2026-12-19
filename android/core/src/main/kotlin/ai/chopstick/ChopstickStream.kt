package ai.chopstick

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * What the model reports. [kind] is one of:
 *
 *     audio         [audio]: a chunk of the spoken reply
 *     speech_start  the user started talking
 *     partial       [text]: in-progress transcript, will change
 *     user          [text]: final text of the user's turn
 *     text          [text]: a piece of the reply's text, as it is written
 *     interrupted   the reply was cut off: stop playback, drop queued audio
 *     done          [text]: the reply as heard; [data]: "interrupted", "timings_ms"
 */
class ChopstickEvent(
    val kind: String,
    val audio: FloatArray? = null,
    val text: String = "",
    val data: Map<String, Any?> = emptyMap(),
) {
    /** For `done`: tokens in the language model's context window, 0 if the reply used none. */
    val contextTokens: Int get() = data["context_tokens"] as? Int ?: 0

    /** For `done`: the size of the context window in tokens. */
    val contextLimit: Int get() = data["context_limit"] as? Int ?: 0

    /** For `done`: whether the reply was cut off. */
    val interrupted: Boolean get() = data["interrupted"] == true

    /**
     * For `done`: "turn_end", "first_token", "first_audio" in milliseconds after the user stopped
     * talking. The last two are null when the reply was cut off before they happened.
     */
    @Suppress("UNCHECKED_CAST")
    val timingsMs: Map<String, Int?> get() = data["timings_ms"] as? Map<String, Int?> ?: emptyMap()

    override fun toString(): String = "ChopstickEvent($kind${if (text.isNotEmpty()) ", \"$text\"" else ""})"

    companion object {
        const val AUDIO = "audio"
        const val SPEECH_START = "speech_start"
        const val PARTIAL = "partial"
        const val USER = "user"
        const val TEXT = "text"
        const val INTERRUPTED = "interrupted"
        const val DONE = "done"
    }
}

/**
 * A live, full-duplex conversation with the model.
 *
 * Push audio in with [send] whenever it arrives; the model decides when the speaker's turn is
 * over, and the reply comes back as events while it is still being generated. Talking over a
 * reply cancels it. A model can hold any number of streams at once, each its own conversation.
 *
 *     model.stream().use { stream ->
 *         stream.send(pcm, 16000)            // from your capture thread
 *         for (event in stream) {            // from your playback thread
 *             when (event.kind) {
 *                 "audio" -> play(event.audio!!)   // mono float at model.outputSampleRate
 *                 "interrupted" -> dropQueuedAudio()
 *             }
 *         }
 *     }
 *
 * Nothing here touches an audio device.
 *
 * Threads, as in the Python reference: one "brain" thread consumes an event queue with a
 * deadline (the turn-taking loop); each reply runs on a reply thread (LLM) with a TTS worker
 * thread beside it.
 */
class ChopstickStream internal constructor(
    private val model: Chopstick,
    onEvent: ((ChopstickEvent) -> Unit)?,
    // realtime=true assumes audio is played as it arrives. False delivers the reply as fast as
    // it is synthesized (for rendering to a file).
    private val realtime: Boolean,
    voice: String?,
    private val clock: Clock,
) : AutoCloseable, Iterable<ChopstickEvent> {

    private val cfg = model.config

    // Without a callback, events queue up for receive() / iteration. END marks the close.
    private val out = LinkedBlockingQueue<Any>()
    private val emit: (ChopstickEvent) -> Unit = onEvent ?: { out.put(it) }

    @Volatile
    private var currentVoice: String? = model.tts.checkVoice(voice)

    private val historyLock = Any()
    private val turns = ArrayList<ChatMessage>()

    private val detector = AdaptiveTurnDetector(cfg.turn)
    private val quiet = QuietTracker()
    private val events = LinkedBlockingQueue<BrainEvent>()

    // What the user said before a reply nobody heard. Written by the reply thread, read by the
    // brain thread after it has joined the reply thread, or once the reply has ended.
    @Volatile
    private var carry = ""
    private var response: Thread? = null
    private var cancel = AtomicBoolean(false)
    private var announced = AtomicBoolean(false) // "interrupted" has been sent for this reply

    @Volatile
    private var responding = false
    private val closed = AtomicBoolean(false)

    private val asr: RecognizerStream = model.asr.open(::asrEvent)
    private val brain = Thread(::run, "chopstick-turns").apply {
        isDaemon = true
        start()
    }

    private class BrainEvent(
        val kind: String,
        val text: String = "",
        val at: Double = 0.0, // when the event fired
        val spoke: Double = 0.0, // when the user actually stopped talking
    )

    // ---------------------------------------------------------------------- input

    /** Push mono float audio from the user. Call from one thread. */
    fun send(pcm: FloatArray, sampleRate: Int = INPUT_SAMPLE_RATE) {
        quiet.push(pcm, sampleRate)
        if (cfg.turn.bargeInLevel > 0 && pcm.isNotEmpty()) listenForSound(pcm, sampleRate)
        asr.feed(pcm, sampleRate)
    }

    // Sound-triggered barge-in (turn.bargeInLevel). Capture thread only, except replyAudioAt.
    @Volatile
    private var replyAudioAt = Double.NaN // when the reply in progress became audible
    private var echoFloor = 0.0 // the loudest input in the reply's first moments
    private var loudFor = 0.0

    private fun listenForSound(pcm: FloatArray, sampleRate: Int) {
        val started = replyAudioAt
        if (started.isNaN()) {
            echoFloor = 0.0
            loudFor = 0.0
            return
        }
        var sum = 0.0
        for (x in pcm) sum += x.toDouble() * x
        val rms = sqrt(sum / pcm.size)
        if (clock.now() - started < SOUND_SETTLE) {
            // Nobody interrupts this soon: what is heard now is echo the canceller let through.
            echoFloor = max(echoFloor, rms)
            return
        }
        if (rms > max(cfg.turn.bargeInLevel, echoFloor * 4.0)) {
            loudFor += pcm.size.toDouble() / sampleRate
            if (loudFor >= SOUND_HOLD) {
                replyAudioAt = Double.NaN
                events.put(BrainEvent("interrupt"))
            }
        } else {
            loudFor = 0.0
        }
    }

    /**
     * Speak [text] as the model's own turn, without anything from the user first: a greeting
     * when a conversation starts, for example. It goes into the history as something the model
     * said and can be talked over. Ignored while a turn is in progress.
     */
    fun say(text: String) {
        events.put(BrainEvent("say", text.trim()))
    }

    /** Skip speech recognition and treat [text] as a finished user turn. */
    fun sendText(text: String) {
        events.put(BrainEvent("text", text))
    }

    /** Stop the current reply. */
    fun interrupt() {
        events.put(BrainEvent("interrupt"))
    }

    /** Stop talking and forget the conversation. */
    fun reset() {
        events.put(BrainEvent("reset"))
    }

    /** The voice replies are spoken in. Setting it takes effect from the next sentence. */
    var voice: String?
        get() = currentVoice
        set(name) {
            currentVoice = model.tts.checkVoice(name)
        }

    /** True from the end of the user's turn until the reply has been heard. */
    val isResponding: Boolean get() = responding

    /** The conversation so far, as the user heard it (a copy). */
    val history: List<ChatMessage> get() = synchronized(historyLock) { ArrayList(turns) }

    // --------------------------------------------------------------------- output

    /**
     * Next event, or null on timeout or once the stream is closed. A null [timeoutSeconds] waits
     * without limit. Only for streams opened without a callback.
     */
    fun receive(timeoutSeconds: Double? = null): ChopstickEvent? {
        val item = if (timeoutSeconds == null) {
            out.take()
        } else {
            out.poll((timeoutSeconds * 1e9).toLong(), TimeUnit.NANOSECONDS)
        }
        if (item === END) out.put(END) // stay closed for later callers
        return item as? ChopstickEvent
    }

    /** Events until the stream is closed. */
    override fun iterator(): Iterator<ChopstickEvent> = object : Iterator<ChopstickEvent> {
        private var next: ChopstickEvent? = null
        private var ended = false

        override fun hasNext(): Boolean {
            if (next == null && !ended) {
                next = receive()
                ended = next == null
            }
            return next != null
        }

        override fun next(): ChopstickEvent {
            if (!hasNext()) throw NoSuchElementException()
            return next!!.also { next = null }
        }
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        asr.close()
        events.put(BrainEvent("stop"))
        brain.join()
        out.put(END)
    }

    // ------------------------------------------------------------ turn-taking loop

    private fun asrEvent(kind: String, text: String) {
        val now = clock.now()
        events.put(BrainEvent(kind, text.trim(), now, now - quiet.quietFor))
    }

    private fun run() {
        val pending = ArrayList<String>() // finished segments of the turn in progress
        var spokeUntil = 0.0
        var deadline: Double? = null
        var extended = 0.0

        while (true) {
            val limit = deadline
            val event = if (limit == null) {
                events.take()
            } else {
                val timeout = max(0.0, limit - clock.now())
                events.poll((timeout * 1e9).toLong(), TimeUnit.NANOSECONDS)
            }
            if (event == null) {
                if (quiet.quietFor < 0.1 && extended < 0.6) {
                    // The input is loud again, before the VAD has caught up.
                    deadline = clock.now() + 0.15
                    extended += 0.15
                    continue
                }
                val text = pending.joinToString(" ")
                pending.clear()
                deadline = null
                beginResponse(text, spokeUntil)
                continue
            }

            when (event.kind) {
                "stop" -> {
                    stopResponse()
                    return
                }
                "interrupt" -> stopResponse()
                "reset" -> {
                    stopResponse()
                    synchronized(historyLock) { turns.clear() }
                    carry = ""
                    pending.clear()
                    deadline = null
                }
                "text" -> {
                    pending.clear()
                    deadline = null
                    beginResponse(event.text, clock.now())
                }
                "say" -> {
                    // Never over a turn in progress.
                    if (!responding && pending.isEmpty() && event.text.isNotEmpty()) {
                        beginResponse("", clock.now(), say = event.text)
                    }
                }
                AsrEvent.STARTED -> {
                    deadline = null // the user is talking again: keep the turn open
                    emit(ChopstickEvent(ChopstickEvent.SPEECH_START))
                }
                AsrEvent.PARTIAL -> {
                    val text = event.text
                    emit(ChopstickEvent(ChopstickEvent.PARTIAL, text = (pending + text).joinToString(" ")))
                    if (responding && text.length >= cfg.turn.bargeInMinChars) {
                        stopResponse() // barge-in
                    }
                }
                AsrEvent.COMPLETED -> {
                    val text = event.text
                    if (text.split(WHITESPACE).count { it.isNotEmpty() } >= cfg.turn.minWords) {
                        pending.add(text)
                        spokeUntil = event.spoke
                    }
                    if (pending.isNotEmpty()) {
                        val hold = detector.holdFor(pending.joinToString(" "))
                        deadline = max(event.at, spokeUntil + hold)
                        extended = 0.0
                    }
                }
            }
        }
    }

    // --------------------------------------------------------------------- replies

    private fun stopResponse() {
        val thread = response
        response = null
        if (thread != null && thread.isAlive) {
            cancel.set(true)
            // Tell the listener at once, so it stops the speaker now: the reply's threads can
            // take a second to wind down on a slow device.
            if (announced.compareAndSet(false, true)) emit(ChopstickEvent(ChopstickEvent.INTERRUPTED))
            thread.join()
        }
    }

    private fun beginResponse(turnText: String, spokeUntil: Double, say: String = "") {
        stopResponse()
        var text = ""
        if (say.isEmpty()) { // otherwise it is the model's own line: there is no user turn
            text = turnText
            if (carry.isNotEmpty()) {
                text = "$carry $text"
                carry = ""
            }
            text = text.trim()
            if (text.isEmpty()) return
            emit(ChopstickEvent(ChopstickEvent.USER, text = text))
        }
        val flag = AtomicBoolean(false)
        cancel = flag
        val told = AtomicBoolean(false)
        announced = told
        responding = true
        val committed = clock.now()
        response = Thread({ respond(text, spokeUntil, committed, flag, told, say) }, "chopstick-reply").apply {
            isDaemon = true
            start()
        }
    }

    private fun respond(
        userText: String,
        spokeUntil: Double,
        committed: Double,
        cancel: AtomicBoolean,
        announced: AtomicBoolean,
        say: String,
    ) {
        val llm = model.llm
        val tts = model.tts
        val ttsCfg = cfg.tts
        val rate = model.outputSampleRate
        val marks = ConcurrentHashMap<String, Double>()
        // (first sample, text) of each chunk. Written by the TTS worker, read after it is joined.
        val starts = ArrayList<Pair<Long, String>>()
        var samples = 0L
        val chunks = LinkedBlockingQueue<Any>()

        // When the speaker will have played everything delivered so far. Audio that arrives
        // after the speaker has run dry starts playing when it arrives, not where the previous
        // audio would have continued: on a slow device there are gaps between sentences, and
        // without this the reply would count as heard while it is still being played.
        var playEnd = 0.0

        /** Seconds of delivered audio that have not been played yet. */
        fun ahead(): Double = playEnd - clock.now()

        val voiceThread = Thread({
            while (true) {
                val chunk = chunks.take()
                if (chunk === END) break
                if (cancel.get()) continue // drain the queue
                chunk as String
                starts.add(samples to chunk)
                tts.stream(chunk, cancel, currentVoice) { pcm ->
                    val now = clock.now()
                    if (marks.putIfAbsent("first_audio", now) == null && realtime) replyAudioAt = now
                    samples += pcm.size
                    playEnd = max(now, playEnd) + pcm.size.toDouble() / rate
                    emit(ChopstickEvent(ChopstickEvent.AUDIO, audio = pcm))
                    while (realtime && !cancel.get() && ahead() > ttsCfg.lookahead) {
                        clock.sleep(0.02)
                    }
                }
            }
            while (realtime && samples > 0 && !cancel.get() && ahead() > 0) {
                clock.sleep(0.02) // the reply is over when it has been heard
            }
        }, "chopstick-tts").apply {
            isDaemon = true
            start()
        }

        val chunker = SpeechChunker(ttsCfg.firstChunkMinChars, ttsCfg.chunkMaxChars)
        val written = StringBuilder()
        try {
            val onDelta = { delta: String ->
                marks.putIfAbsent("first_token", clock.now())
                written.append(delta)
                emit(ChopstickEvent(ChopstickEvent.TEXT, text = delta))
                for (chunk in chunker.push(delta)) chunks.put(chunk)
            }
            // A line to say as given skips the language model.
            if (say.isNotEmpty()) onDelta(say) else llm.stream(llm.messages(history, userText), cancel, null, onDelta)
            if (!cancel.get()) {
                for (chunk in chunker.flush()) chunks.put(chunk)
            }
        } finally {
            chunks.put(END)
            voiceThread.join()
        }

        var reply = written.toString()
        val interrupted = cancel.get()
        if (interrupted) {
            if (announced.compareAndSet(false, true)) emit(ChopstickEvent(ChopstickEvent.INTERRUPTED))
            // Remember only what the user actually heard.
            // Seconds of the reply that have come out of the speaker.
            val heard = if (marks["first_audio"] == null) {
                Double.NEGATIVE_INFINITY
            } else {
                samples.toDouble() / rate - max(0.0, ahead())
            }
            reply = if (heard < cfg.turn.minHeard) {
                ""
            } else {
                starts.filter { (start, _) -> start < heard * rate }.joinToString(" ") { it.second }
            }
        }
        reply = reply.trim()
        if (reply.isNotEmpty()) {
            synchronized(historyLock) {
                if (userText.isNotEmpty()) turns.add(ChatMessage("user", userText))
                turns.add(ChatMessage("assistant", reply))
            }
        } else if (userText.isNotEmpty()) {
            // Cut off before it was heard: the user was still mid-thought, so what they said
            // belongs to their next turn.
            carry = userText
        }

        fun ms(key: String): Int? = marks[key]?.let { ((it - spokeUntil) * 1000).roundToInt() }

        replyAudioAt = Double.NaN
        responding = false
        emit(
            ChopstickEvent(
                ChopstickEvent.DONE,
                text = reply,
                data = mapOf(
                    "interrupted" to interrupted,
                    // How much of the language model's context window the conversation fills;
                    // 0 tokens for a line spoken as given, which uses none.
                    "context_tokens" to (if (say.isEmpty()) llm.contextTokens else 0),
                    "context_limit" to cfg.llm.nCtx,
                    // Milliseconds after the user stopped talking.
                    "timings_ms" to mapOf(
                        "turn_end" to ((committed - spokeUntil) * 1000).roundToInt(),
                        "first_token" to ms("first_token"),
                        "first_audio" to ms("first_audio"),
                    ),
                ),
            ),
        )
    }

    private companion object {
        val END = Any()
        const val SOUND_SETTLE = 0.3 // seconds of a reply used to measure leftover echo
        const val SOUND_HOLD = 0.1 // seconds of sound that stop a reply
        val WHITESPACE = Regex("$WS+")
    }
}
