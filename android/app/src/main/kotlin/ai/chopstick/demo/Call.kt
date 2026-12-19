package ai.chopstick.demo

import android.os.SystemClock

/**
 * The call of the live screen: whether one is in progress, since when, and whether the user has
 * muted it. Kept for the life of the process, like [Conversation], so that it survives rotation.
 * It only remembers; the activity opens and closes the microphone to match. Main thread only.
 */
object Call {
    var active = false
        private set

    /** The user muted the call: the microphone is closed, the call and conversation go on. */
    var muted = false

    private var startedAt = 0L

    /** How long the last call lasted, in milliseconds; -1 before the first one has ended. */
    var lastMs = -1L
        private set

    private var endedAt = 0L

    /**
     * True for a moment after a call has ended. Words that were still being recognised when the
     * microphone closed can arrive as a turn in that moment; the call is over, so it is dropped.
     */
    fun justEnded() = !active && endedAt != 0L && SystemClock.elapsedRealtime() - endedAt < 4000

    fun begin() {
        if (active) return
        active = true
        muted = false
        startedAt = SystemClock.elapsedRealtime()
    }

    fun end() {
        if (!active) return
        lastMs = elapsedMs()
        endedAt = SystemClock.elapsedRealtime()
        active = false
        muted = false
    }

    fun elapsedMs() = if (active) SystemClock.elapsedRealtime() - startedAt else 0L

    /** m:ss */
    fun clock(ms: Long): String {
        val s = ms / 1000
        return "%d:%02d".format(s / 60, s % 60)
    }
}
