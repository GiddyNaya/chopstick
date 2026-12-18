package ai.chopstick

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// Words that almost never end a turn.
private val DANGLING: Set<String> =
    """
    a an the and but or nor so because although though while if unless until
    when where which who whom whose that than then as since whether
    to of in on at by for with from into onto about over under between through
    during without within is are was were am be been being do does did have
    has had will would can could should shall may might must
    my your his her its our their this these those some any every each
    i we you he she they it not very really just also plus like
    um uh er ah hmm mm erm well
    """.trim().split(Regex("\\s+")).toSet()

// Short utterances that are complete on their own.
private val CLOSED: Set<String> =
    """
    yes yeah yep yup no nope nah ok okay sure thanks please stop cancel hello hi
    hey bye goodbye right correct exactly maybe definitely absolutely continue
    """.trim().split(Regex("\\s+")).toSet()

private val WORD = Regex("[a-z0-9']+")
private val INCOMPLETE_ENDINGS = listOf("...", "…", ",", "-", "—", ":", ";")

private fun words(text: String): List<String> =
    WORD.findAll(text.lowercase()).map { it.value }.toList()

/**
 * Adaptive turn detection (ATD).
 *
 * The recognizer's VAD closes a segment as soon as the speaker pauses. A pause is not always the
 * end of a turn ("I'd like to book a flight to ... um ..."), and waiting a fixed second after
 * every pause makes the assistant feel slow. The detector looks at what was said and adapts how
 * long to hold before the reply starts. If speech resumes during the hold, the segments are
 * joined into one turn.
 */
class AdaptiveTurnDetector(val cfg: TurnConfig = TurnConfig()) {

    /** Return "complete", "incomplete" or "neutral" for the turn so far. */
    fun classify(text: String): String {
        val t = text.trim()
        val words = words(t)
        if (words.isEmpty()) return "incomplete"
        val last = words.last()

        if (INCOMPLETE_ENDINGS.any { t.endsWith(it) }) return "incomplete"
        // "What is it?" ends on a dangling word but is a finished question.
        if (last in DANGLING && !t.endsWith("?")) return "incomplete"
        if (t.endsWith("?") || t.endsWith("!")) return "complete"
        if (words.size <= 2 && words.all { it in CLOSED }) return "complete"
        if (t.endsWith(".") && words.size >= 3) return "complete"
        return "neutral"
    }

    /** A question or a one-word answer: safe to reply to without waiting. */
    fun isClearlyFinished(text: String): Boolean {
        val t = text.trim()
        val words = words(t)
        if (classify(t) != "complete") return false
        return t.endsWith("?") || t.endsWith("!") || words.all { it in CLOSED }
    }

    /** Seconds of silence after which the turn so far counts as over. */
    fun holdFor(text: String): Double {
        if (isClearlyFinished(text)) return cfg.holdQuestion
        return when (classify(text)) {
            "complete" -> cfg.holdComplete
            "neutral" -> cfg.holdNeutral
            else -> cfg.holdIncomplete
        }
    }
}

/**
 * How long the microphone has been quiet, from signal energy alone.
 *
 * Much faster than a neural VAD (no smoothing window) and much less reliable, so it only measures
 * the silence, and the recognizer's VAD decides what is speech.
 */
class QuietTracker(floor: Double = 0.003) {
    private var floor = floor // running estimate of the background noise level
    private val minFloor = floor

    /** Seconds since the last loud block. Written by the capture thread, read by the turn loop. */
    @Volatile
    var quietFor: Double = 0.0
        private set

    fun push(pcm: FloatArray, sampleRate: Int) {
        if (pcm.isEmpty()) return
        var sum = 0.0
        for (x in pcm) sum += x.toDouble() * x
        val rms = sqrt(sum / pcm.size)
        val seconds = pcm.size.toDouble() / sampleRate
        if (rms > max(floor * 3.0, 0.008)) {
            quietFor = 0.0
            // Drift up slowly, so steady noise stops counting as speech.
            floor += (rms - floor) * min(1.0, seconds / 30.0)
        } else {
            quietFor += seconds
            floor = max(minFloor, floor + (rms - floor) * min(1.0, seconds / 0.5))
        }
    }
}
