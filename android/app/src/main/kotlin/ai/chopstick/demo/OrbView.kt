package ai.chopstick.demo

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.SystemClock
import android.view.View
import android.view.animation.LinearInterpolator
import kotlin.math.PI
import kotlin.math.min
import kotlin.math.sin

/**
 * The circle in the middle of the live screen. It shows who has the floor: dim when the
 * microphone is off, breathing slowly while listening, livelier while the user is heard, a fast
 * pulse with a turning arc while the reply is prepared, and rings rippling outwards while it is
 * spoken.
 *
 * It is a handful of circles drawn per frame, driven by one animator that only runs while the
 * view is visible and something is moving. There is no microphone level behind it: the motion
 * shows the state, not the sound.
 */
class OrbView(context: Context) : View(context) {
    enum class Mode { OFF, LISTENING, HEARING, THINKING, SPEAKING }

    var mode = Mode.OFF
        set(value) {
            if (field == value) return
            field = value
            update()
        }

    private val accent = context.getColor(R.color.accent)
    private val dim = context.getColor(R.color.panel_high)
    private val outline = context.getColor(R.color.muted)
    private val density = resources.displayMetrics.density

    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    // Eased towards their targets on every frame, so that a change of state is not a jump.
    private var glow = 0f // 0: off, 1: lit
    private var scale = 1f
    private var rings = 0f // how much of the speaking ripples is shown
    private var arc = 0f // how much of the thinking arc is shown

    private val started = SystemClock.uptimeMillis()
    private var lastFrame = 0L
    private var visible = false

    private val ticker = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 1000
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener { invalidate() }
    }

    override fun onVisibilityAggregated(isVisible: Boolean) {
        super.onVisibilityAggregated(isVisible)
        visible = isVisible
        update()
    }

    override fun onDetachedFromWindow() {
        ticker.cancel()
        super.onDetachedFromWindow()
    }

    private fun settled() = mode == Mode.OFF && glow < 0.01f && rings < 0.01f && arc < 0.01f

    /** Runs the animator only while it is seen and has something to move. */
    private fun update() {
        val run = visible && isAttachedToWindow && ValueAnimator.areAnimatorsEnabled() && !settled()
        if (run && !ticker.isStarted) {
            lastFrame = 0
            ticker.start()
        } else if (!run && ticker.isStarted) {
            ticker.cancel()
        }
        invalidate()
    }

    private fun wave(t: Float, period: Float) = sin(2.0 * PI * t / period).toFloat()

    private fun blend(from: Int, to: Int, f: Float): Int {
        val g = 1 - f
        return Color.rgb(
            (Color.red(from) * g + Color.red(to) * f).toInt(),
            (Color.green(from) * g + Color.green(to) * f).toInt(),
            (Color.blue(from) * g + Color.blue(to) * f).toInt(),
        )
    }

    private fun withAlpha(color: Int, alpha: Float) =
        Color.argb((alpha.coerceIn(0f, 1f) * 255).toInt(), Color.red(color), Color.green(color), Color.blue(color))

    override fun onDraw(canvas: Canvas) {
        val now = SystemClock.uptimeMillis()
        val moving = ticker.isStarted
        val t = if (moving) (now - started) / 1000f else 0f
        // With animations switched off in the system settings the orb is drawn settled, in one step.
        val step = if (!moving) 1f else if (lastFrame == 0L) 0f else min(0.1f, (now - lastFrame) / 1000f)
        lastFrame = now

        val wantScale = when (mode) {
            Mode.OFF -> 1f
            Mode.LISTENING -> 1f + 0.035f * wave(t, 3.6f)
            Mode.HEARING -> 1f + 0.07f * wave(t, 0.8f) + 0.03f * wave(t, 0.31f)
            Mode.THINKING -> 1f + 0.045f * wave(t, 0.55f)
            Mode.SPEAKING -> 1f + 0.03f * wave(t, 0.9f)
        }
        fun ease(from: Float, to: Float, rate: Float) = from + (to - from) * min(1f, step * rate)
        glow = ease(glow, if (mode == Mode.OFF) 0f else 1f, 6f)
        scale = ease(scale, wantScale, 14f)
        rings = ease(rings, if (mode == Mode.SPEAKING) 1f else 0f, 5f)
        arc = ease(arc, if (mode == Mode.THINKING) 1f else 0f, 6f)

        val cx = width / 2f
        val cy = height / 2f
        val outer = min(width, height) / 2f - density * 2
        val core = outer * 0.56f * scale

        // Ripples from the orb's edge to the view's edge, fading as they go.
        if (rings > 0.01f) {
            stroke.strokeWidth = density * 2
            for (i in 0 until 3) {
                val p = (t / 1.8f + i / 3f) % 1f
                stroke.color = withAlpha(accent, (1 - p) * 0.55f * rings)
                canvas.drawCircle(cx, cy, core + (outer - core) * p, stroke)
            }
        }

        // A soft halo: steady breathing while listening, wider and brighter while hearing.
        if (glow > 0.01f) {
            val (reach, strength) = when (mode) {
                Mode.HEARING -> 1.36f to 0.24f
                Mode.THINKING -> 1.2f to 0.1f + 0.08f * wave(t, 0.55f)
                Mode.SPEAKING -> 1.22f to 0.16f
                else -> 1.24f + 0.04f * wave(t, 3.6f) to 0.13f + 0.05f * wave(t, 3.6f)
            }
            fill.color = withAlpha(accent, strength * glow)
            canvas.drawCircle(cx, cy, core * reach, fill)
        }

        fill.color = blend(dim, accent, glow)
        canvas.drawCircle(cx, cy, core, fill)
        fill.color = withAlpha(Color.WHITE, 0.07f * glow)
        canvas.drawCircle(cx, cy - core * 0.12f, core * 0.78f, fill)

        // Off: a thin outline, so that the dim orb still reads as something to tap.
        if (glow < 0.99f) {
            stroke.strokeWidth = density * 1.5f
            stroke.color = withAlpha(outline, 0.5f * (1 - glow))
            canvas.drawCircle(cx, cy, core, stroke)
        }

        // Thinking: two short arcs turning around the orb.
        if (arc > 0.01f) {
            val r = core * 1.34f
            stroke.strokeWidth = density * 3
            stroke.color = withAlpha(accent, 0.9f * arc)
            val turn = (t / 1.1f * 360f) % 360f
            canvas.drawArc(cx - r, cy - r, cx + r, cy + r, turn, 70f, false, stroke)
            canvas.drawArc(cx - r, cy - r, cx + r, cy + r, turn + 180f, 70f, false, stroke)
        }

        if (moving && settled()) update() // nothing left to move: stop the animator
    }
}
