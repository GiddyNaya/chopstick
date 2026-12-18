package ai.chopstick

import kotlin.math.roundToInt

/** The result of [Chopstick.generate]. */
class Output(
    /** Mono float PCM in [-1, 1]. */
    val audio: FloatArray,
    val sampleRate: Int,
    /** What the model said. */
    val text: String,
    /** What it heard. */
    val userText: String,
    /** Pass back in to continue the conversation. */
    val history: List<ChatMessage>,
    /** "asr", "first_token", "first_audio", "total": milliseconds since the call. */
    val timingsMs: Map<String, Int>,
)

/**
 * Chopstick v1: speech in, speech out.
 *
 * Three networks run as one streaming pipeline:
 *
 *     Recognizer (speech -> text, VAD) -> adaptive turn detection
 *       -> Reasoner (text -> text) -> Speaker (text -> speech)
 *
 * This class is runtime-agnostic: it is given the three components. On Android,
 * `ai.chopstick.android.ChopstickAndroid.load(modelDir)` builds it with Moonshine, llama.cpp and
 * Phonon.
 */
class Chopstick(
    val config: ChopstickConfig,
    val asr: Recognizer,
    val llm: Reasoner,
    val tts: Speaker,
    private val clock: Clock = Clock.System,
) {
    /** Preferred input rate; any rate is accepted and resampled by the recognizer. */
    val inputSampleRate: Int = INPUT_SAMPLE_RATE
    val outputSampleRate: Int = tts.sampleRate

    /** Names accepted as `voice`. */
    val voices: List<String> get() = tts.voices

    /** Seconds each component took to load, when the loader recorded them. */
    val loadTimes: MutableMap<String, Double> = LinkedHashMap()

    /** Answer one spoken utterance (mono float PCM) with one spoken reply. */
    fun generate(
        pcm: FloatArray,
        sampleRate: Int,
        history: List<ChatMessage>? = null,
        voice: String? = null,
    ): Output = generateStream(pcm, sampleRate, history, voice) {}

    /**
     * Like [generate], but also hands [onAudio] the reply audio chunk by chunk as it is
     * synthesized. The complete [Output] is returned at the end.
     */
    fun generateStream(
        pcm: FloatArray,
        sampleRate: Int,
        history: List<ChatMessage>? = null,
        voice: String? = null,
        onAudio: (FloatArray) -> Unit,
    ): Output {
        val checked = tts.checkVoice(voice)
        val newHistory = ArrayList(history ?: emptyList())
        val t0 = clock.now()
        fun ms(): Int = ((clock.now() - t0) * 1000).roundToInt()

        val userText = asr.transcribe(pcm, sampleRate)
        val timings = LinkedHashMap<String, Int>()
        timings["asr"] = ms()

        val parts = ArrayList<FloatArray>()
        val text = StringBuilder()
        if (userText.isNotEmpty()) {
            val chunker = SpeechChunker(config.tts.firstChunkMinChars, config.tts.chunkMaxChars)

            fun speak(pieces: List<String>) {
                for (piece in pieces) {
                    tts.stream(piece, null, checked) { chunk ->
                        timings.getOrPut("first_audio") { ms() }
                        parts.add(chunk)
                        onAudio(chunk)
                    }
                }
            }

            llm.stream(llm.messages(newHistory, userText), null, null) { delta ->
                timings.getOrPut("first_token") { ms() }
                text.append(delta)
                speak(chunker.push(delta))
            }
            speak(chunker.flush())
            newHistory.add(ChatMessage("user", userText))
            newHistory.add(ChatMessage("assistant", text.toString().trim()))
        }
        timings["total"] = ms()

        val audio = FloatArray(parts.sumOf { it.size })
        var at = 0
        for (p in parts) {
            p.copyInto(audio, at)
            at += p.size
        }
        return Output(audio, outputSampleRate, text.toString().trim(), userText, newHistory, timings)
    }

    /**
     * Open a live conversation. Any number can be open at once; they share the loaded networks.
     *
     * @param onEvent called with each event, from the stream's own threads. Without it, events
     *   queue up for [ChopstickStream.receive] / iteration.
     * @param realtime true assumes audio is played as it arrives; false delivers the reply as
     *   fast as it is synthesized (for rendering to a file).
     */
    fun stream(
        onEvent: ((ChopstickEvent) -> Unit)? = null,
        realtime: Boolean = true,
        voice: String? = null,
    ): ChopstickStream = ChopstickStream(this, onEvent, realtime, voice, clock)

    fun close() {
        asr.close()
        llm.close()
        tts.close()
    }
}
