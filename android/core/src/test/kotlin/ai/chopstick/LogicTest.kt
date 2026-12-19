package ai.chopstick

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Port of tests/test_logic.py, plus the config and quiet-tracker checks. */
class LogicTest {
    @Test
    fun turnDetector() {
        val atd = AdaptiveTurnDetector()
        val cases = linkedMapOf(
            "What's the weather like today?" to "complete",
            "What is it?" to "complete",
            "Tell me a joke." to "complete",
            "Yes." to "complete",
            "Okay" to "complete",
            "I want to book a flight to" to "incomplete",
            "I was thinking that, um" to "incomplete",
            "So I went to the store and" to "incomplete",
            "Well," to "incomplete",
            "Let me think..." to "incomplete",
            "" to "incomplete",
            "the red one" to "neutral",
            "Paris" to "neutral",
        )
        for ((text, want) in cases) {
            assertEquals("'$text'", want, atd.classify(text))
        }
        assertTrue(atd.holdFor("What time is it?") < atd.holdFor("Tell me a joke."))
        assertTrue(atd.holdFor("Tell me a joke.") < atd.holdFor("Paris"))
        assertTrue(atd.holdFor("Paris") < atd.holdFor("I want to"))
        // Only questions and one-word answers are answered without any extra wait.
        assertTrue(atd.isClearlyFinished("What time is it?"))
        assertTrue(atd.isClearlyFinished("Yes."))
        assertFalse(atd.isClearlyFinished("I've been feeling tired all week."))
        assertFalse(atd.isClearlyFinished("Is it because of the"))
    }

    private fun run(text: String): List<String> {
        val c = SpeechChunker(firstMinChars = 24, maxChars = 220)
        val out = ArrayList<String>()
        var i = 0
        while (i < text.length) { // token-ish deltas
            out += c.push(text.substring(i, minOf(i + 3, text.length)))
            i += 3
        }
        return out + c.flush()
    }

    @Test
    fun chunker() {
        assertEquals(listOf("Hello there.", "How are you?"), run("Hello there. How are you?"))
        // Decimals and abbreviations do not end a sentence.
        assertEquals(
            listOf("Pi is 3.14 roughly.", "Dr. Smith agrees."),
            run("Pi is 3.14 roughly. Dr. Smith agrees."),
        )
        // The first chunk is cut at a clause so audio can start early; later ones are not.
        assertEquals(
            listOf(
                "The sky looks blue during the day,",
                "because air scatters light, mostly blue.",
                "Yes.",
            ),
            run("The sky looks blue during the day, because air scatters light, mostly blue. Yes."),
        )
        // Nothing is lost or reordered.
        val text = "One. Two! Three? Four, five and six"
        assertEquals(text, run(text).joinToString(" "))
        val long = "word ".repeat(100)
        assertTrue(run(long).all { it.length <= 220 })
        assertEquals("Sure! Here's a list: One", cleanForSpeech("**Sure!** Here's a `list`:\n# One 😀"))
    }

    @Test
    fun chunkerUnbrokenTextIsCutAtMax() {
        val chunks = run("x".repeat(500))
        assertEquals(listOf(220, 220, 60), chunks.map { it.length })
    }

    @Test
    fun cleanForSpeechStripsSymbolRanges() {
        assertEquals("a b c", cleanForSpeech("a ☀ b ➿ c 🀀🫿"))
        assertEquals("x y", cleanForSpeech("<x> {y} [~] |\\"))
        // White space is Unicode white space, as in Python: a no-break space ends a sentence too.
        assertEquals(listOf("One.", "Two."), run("One.\u00A0Two."))
        assertEquals("a b", cleanForSpeech("a\u2003\u00A0b\u0085"))
    }

    @Test
    fun configParsesRepoFileAndKeepsDefaults() {
        val cfg = ChopstickConfig.parse(
            """
            {
              "model_type": "chopstick", "version": "1", "language": "en",
              "asr": {"path": "asr", "arch": "small-streaming", "update_interval": 0.1,
                      "vad_window": 0.5, "vad_threshold": null},
              "turn": {"hold_question": 0.0, "hold_complete": 0.6, "hold_neutral": 0.75,
                       "hold_incomplete": 1.5, "min_words": 1, "barge_in_min_chars": 4, "min_heard": 0.6},
              "llm": {"path": "llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf", "n_ctx": 2048, "n_threads": 4,
                      "n_gpu_layers": -1, "max_tokens": 120, "temperature": 0.3, "top_p": 0.9,
                      "repeat_penalty": 1.1, "system_prompt": "Say \"hi\".\nShort.", "max_history_turns": 8},
              "tts": {"path": "tts", "quant": "q8", "device": "cpu", "voice": null, "n_threads": 4,
                      "speed": 0.0, "first_chunk_min_chars": 24, "chunk_max_chars": 220, "lookahead": 1.0,
                      "unknown_key": [1, 2, {"a": true}]}
            }
            """,
        )
        assertEquals("small-streaming", cfg.asr.arch)
        assertEquals(0.1, cfg.asr.updateInterval, 0.0)
        assertNull(cfg.asr.vadThreshold)
        assertEquals(1.5, cfg.turn.holdIncomplete, 0.0)
        assertEquals(4, cfg.turn.bargeInMinChars)
        assertEquals(-1, cfg.llm.nGpuLayers)
        assertEquals(1.1, cfg.llm.repeatPenalty, 0.0)
        assertEquals("Say \"hi\".\nShort.", cfg.llm.systemPrompt)
        assertNull(cfg.tts.voice)
        assertEquals(220, cfg.tts.chunkMaxChars)

        val partial = ChopstickConfig.parse("""{"turn": {"min_heard": 0.25}, "tts": {"voice": "Zoey"}}""")
        assertEquals(0.25, partial.turn.minHeard, 0.0)
        assertEquals("Zoey", partial.tts.voice)
        assertEquals(0.6, partial.turn.holdComplete, 0.0)
        assertEquals(DEFAULT_SYSTEM_PROMPT, partial.llm.systemPrompt)
        assertEquals(2048, partial.llm.nCtx)
    }

    @Test
    fun quietTracker() {
        val q = QuietTracker()
        val silence = FloatArray(1600)
        val loud = FloatArray(1600) { if (it % 2 == 0) 0.2f else -0.2f }
        q.push(silence, 16000)
        q.push(silence, 16000)
        assertEquals(0.2, q.quietFor, 1e-9)
        q.push(loud, 16000)
        assertEquals(0.0, q.quietFor, 0.0)
        q.push(FloatArray(0), 16000)
        q.push(silence, 8000)
        assertEquals(0.2, q.quietFor, 1e-9)
    }

    @Test
    fun reasonerMessagesKeepTheLastTurns() {
        val r = FakeReasoner(LlmConfig(systemPrompt = "S", maxHistoryTurns = 1)) { "ok" }
        val history = listOf(
            ChatMessage("user", "a"), ChatMessage("assistant", "b"),
            ChatMessage("user", "c"), ChatMessage("assistant", "d"),
        )
        assertEquals(
            listOf(
                ChatMessage("system", "S"), ChatMessage("user", "c"),
                ChatMessage("assistant", "d"), ChatMessage("user", "e"),
            ),
            r.messages(history, "e"),
        )
    }
}
