package ai.chopstick.android

import ai.chopstick.AdaptiveTurnDetector
import ai.chopstick.ChopstickConfig
import ai.chopstick.SpeechChunker
import ai.chopstick.cleanForSpeech
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The text logic of `:core` again, on the device: Android's regex engine (ICU) is not the JVM's,
 * so the patterns are checked where they run. Needs no model files.
 */
@RunWith(AndroidJUnit4::class)
class CoreOnDeviceTest {
    private fun run(text: String): List<String> {
        val c = SpeechChunker(firstMinChars = 24, maxChars = 220)
        val out = ArrayList<String>()
        var i = 0
        while (i < text.length) {
            out += c.push(text.substring(i, minOf(i + 3, text.length)))
            i += 3
        }
        return out + c.flush()
    }

    @Test
    fun chunkerAndCleaning() {
        assertEquals(listOf("Hello there.", "How are you?"), run("Hello there. How are you?"))
        assertEquals(
            listOf("Pi is 3.14 roughly.", "Dr. Smith agrees."),
            run("Pi is 3.14 roughly. Dr. Smith agrees."),
        )
        assertEquals(
            listOf("The sky looks blue during the day,", "because air scatters light, mostly blue.", "Yes."),
            run("The sky looks blue during the day, because air scatters light, mostly blue. Yes."),
        )
        val text = "One. Two! Three? Four, five and six"
        assertEquals(text, run(text).joinToString(" "))
        assertTrue(run("word ".repeat(100)).all { it.length <= 220 })
        assertEquals("Sure! Here's a list: One", cleanForSpeech("**Sure!** Here's a `list`:\n# One 😀"))
        assertEquals("a b c", cleanForSpeech("a ☀ b ➿ c 🀀🫿"))
        // A no-break space is white space, as in Python.
        assertEquals(listOf("One.", "Two."), run("One. Two."))
    }

    @Test
    fun turnDetectorAndConfig() {
        val atd = AdaptiveTurnDetector()
        assertEquals("complete", atd.classify("What's the weather like today?"))
        assertEquals("complete", atd.classify("Okay"))
        assertEquals("incomplete", atd.classify("I was thinking that, um"))
        assertEquals("incomplete", atd.classify("Let me think..."))
        assertEquals("neutral", atd.classify("the red one"))
        assertTrue(atd.isClearlyFinished("Yes."))
        val cfg = ChopstickConfig.parse("""{"turn": {"min_heard": 0.25}, "tts": {"voice": null, "lookahead": 2}}""")
        assertEquals(0.25, cfg.turn.minHeard, 0.0)
        assertEquals(2.0, cfg.tts.lookahead, 0.0)
    }
}
