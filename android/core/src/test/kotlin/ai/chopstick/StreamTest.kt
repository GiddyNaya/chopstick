package ai.chopstick

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

/**
 * The stream engine against scripted components. Time is real (the engine's clock is injectable,
 * but the turn loop waits on a queue), so holds and audio lengths are chosen with wide margins.
 */
class StreamTest {
    private val rec = FakeRecognizer(transcript = "What is the capital of France?")
    private val events = CopyOnWriteArrayList<ChopstickEvent>()
    private var stream: ChopstickStream? = null

    private val replies = mapOf(
        "What is the capital of France?" to "The capital of France is Paris.",
        "Tell me about the Roman Empire." to "One two three. Four five six. Seven eight nine.",
    )

    private fun model(
        cfg: ChopstickConfig = ChopstickConfig(),
        tokenDelayMs: Long = 0,
        secondsPerChunk: Double = 1.0,
    ) = Chopstick(
        cfg,
        rec,
        FakeReasoner(cfg.llm, tokenDelayMs) { replies[it] ?: "You said: $it" },
        FakeSpeaker(secondsPerChunk),
    )

    private fun open(model: Chopstick, realtime: Boolean = true): ChopstickStream =
        model.stream(onEvent = { events.add(it) }, realtime = realtime).also { stream = it }

    @After
    fun tearDown() {
        stream?.close()
    }

    private fun kinds() = events.map { it.kind }

    private fun of(kind: String) = events.filter { it.kind == kind }

    private fun await(what: String, timeoutMs: Long = 5000, condition: () -> Boolean) {
        val until = System.nanoTime() + timeoutMs * 1_000_000
        while (!condition()) {
            if (System.nanoTime() > until) fail("timed out waiting for $what; events: ${kinds()}")
            Thread.sleep(5)
        }
    }

    private fun awaitDone(n: Int = 1, timeoutMs: Long = 8000) = await("$n done event(s)", timeoutMs) { of("done").size >= n }

    /** `seconds` of digital silence, so the quiet tracker says the user stopped that long ago. */
    private fun silence(s: ChopstickStream, seconds: Double) = s.send(FloatArray((16000 * seconds).toInt()), 16000)

    private fun loud(s: ChopstickStream, seconds: Double) =
        s.send(FloatArray((16000 * seconds).toInt()) { if (it % 2 == 0) 0.3f else -0.3f }, 16000)

    @Test
    fun aQuestionIsAnswered() {
        val m = model(secondsPerChunk = 0.3)
        val s = open(m)
        loud(s, 0.5)
        silence(s, 0.3)
        assertEquals(12800, rec.streams.last().fedSamples.get())
        rec.emit("started")
        rec.emit("partial", "What is the")
        rec.emit("completed", " What is the capital of France? ")
        awaitDone()

        assertEquals(listOf("speech_start", "partial", "user"), kinds().take(3))
        assertEquals("What is the", of("partial").single().text)
        assertEquals("What is the capital of France?", of("user").single().text)
        assertEquals("The capital of France is Paris.", of("text").joinToString("") { it.text })
        // 0.3 s of audio at 1000 Hz, in 0.1 s blocks.
        assertEquals(300, of("audio").sumOf { it.audio!!.size })
        val done = of("done").single()
        assertEquals("done", kinds().last())
        assertEquals("The capital of France is Paris.", done.text)
        assertFalse(done.interrupted)
        assertEquals(setOf("turn_end", "first_token", "first_audio"), done.timingsMs.keys)
        // A question is answered as soon as the pause is reported: the user stopped 0.3 s ago.
        val turnEnd = done.timingsMs["turn_end"]!!
        assertTrue("turn_end $turnEnd", turnEnd in 300..600)
        assertTrue(done.timingsMs["first_token"]!! >= turnEnd)
        assertTrue(done.timingsMs["first_audio"]!! >= done.timingsMs["first_token"]!!)
        assertFalse(s.isResponding)
        assertEquals(
            listOf(
                ChatMessage("user", "What is the capital of France?"),
                ChatMessage("assistant", "The capital of France is Paris."),
            ),
            s.history,
        )
    }

    @Test
    fun realtimeReplyIsPacedAndNonRealtimeIsNot() {
        // Three sentences of 1 s each. Realtime: done only once all 3 s have been "heard".
        val s = open(model())
        val t0 = System.nanoTime()
        s.sendText("Tell me about the Roman Empire.")
        await("first audio") { of("audio").isNotEmpty() }
        Thread.sleep(300)
        // With a 1 s lookahead, at most ~1.4 s of the 3 s can have been synthesized by now.
        val early = of("audio").sumOf { it.audio!!.size }
        assertTrue("synthesized $early samples after 0.3 s", early in 1000..1500)
        assertTrue(s.isResponding)
        awaitDone()
        val realtimeSeconds = (System.nanoTime() - t0) / 1e9
        assertTrue("took $realtimeSeconds s", realtimeSeconds in 2.8..4.5)
        assertEquals(3000, of("audio").sumOf { it.audio!!.size })
        s.close()

        events.clear()
        val fast = open(model(), realtime = false)
        val t1 = System.nanoTime()
        fast.sendText("Tell me about the Roman Empire.")
        awaitDone()
        assertTrue((System.nanoTime() - t1) / 1e9 < 1.0)
        assertEquals(3000, of("audio").sumOf { it.audio!!.size })
        assertEquals("One two three. Four five six. Seven eight nine.", of("done").single().text)
    }

    @Test
    fun twoSegmentsWithinTheHoldAreJoinedIntoOneTurn() {
        val s = open(model(secondsPerChunk = 0.2))
        silence(s, 0.2)
        rec.emit("started")
        // Ends on "and": held for 1.5 s since the user stopped (0.2 s ago).
        rec.emit("completed", "I'd like to know the distance between the earth and")
        Thread.sleep(500)
        assertTrue("no reply during the hold: ${kinds()}", of("user").isEmpty())
        rec.emit("started") // the user resumes: the turn stays open
        Thread.sleep(1200) // well past the first segment's deadline
        assertTrue("no reply while the user is talking: ${kinds()}", of("user").isEmpty())
        rec.emit("partial", "the moon")
        await("the partial") { of("partial").isNotEmpty() }
        assertEquals(
            "I'd like to know the distance between the earth and the moon",
            of("partial").last().text,
        )
        silence(s, 0.2)
        rec.emit("completed", "the moon.")
        awaitDone()
        assertEquals(
            listOf("I'd like to know the distance between the earth and the moon."),
            of("user").map { it.text },
        )
        assertEquals(1, of("done").size)
        assertEquals(2, s.history.size)
    }

    @Test
    fun noiseOnlySegmentsAreIgnored() {
        val cfg = ChopstickConfig()
        cfg.turn.minWords = 2
        val s = open(model(cfg, secondsPerChunk = 0.1))
        silence(s, 1.0)
        rec.emit("started")
        rec.emit("completed", "Hmm")
        Thread.sleep(400)
        assertTrue(of("user").isEmpty())
        rec.emit("completed", "  ")
        Thread.sleep(200)
        assertTrue(of("user").isEmpty())
        assertFalse(s.isResponding)
    }

    @Test
    fun theDeadlineIsExtendedWhileTheInputIsLoudAgain() {
        val s = open(model(secondsPerChunk = 0.1))
        loud(s, 0.5) // quiet_for == 0: the user is audibly still talking
        val t0 = System.nanoTime()
        rec.emit("completed", "What time is it?") // hold 0: would be answered at once
        awaitDone()
        val userAt = of("done").single().timingsMs["turn_end"]!!
        // Four extensions of 0.15 s, then the reply starts anyway.
        assertTrue("turn ended after $userAt ms", userAt in 550..1200)
        assertTrue((System.nanoTime() - t0) / 1e9 >= 0.55)

        // After real silence there is no extension.
        events.clear()
        silence(s, 0.5)
        rec.emit("completed", "What time is it?")
        awaitDone()
        val quick = of("done").single().timingsMs["turn_end"]!!
        assertTrue("turn ended after $quick ms", quick in 500..650)
    }

    @Test
    fun speechDuringAReplyInterruptsIt() {
        val s = open(model())
        silence(s, 0.3)
        rec.emit("completed", "Tell me about the Roman Empire.")
        await("first audio") { of("audio").isNotEmpty() }
        Thread.sleep(1400) // sentence one (0..1 s) heard, sentence two (1..2 s) under way

        rec.emit("started")
        rec.emit("partial", "St") // too short to count as speech
        Thread.sleep(100)
        assertTrue(of("interrupted").isEmpty())
        assertTrue(s.isResponding)
        rec.emit("partial", "Stop")
        awaitDone()

        val tail = kinds().filter { it != "audio" && it != "text" }
        assertEquals(listOf("user", "speech_start", "partial", "partial", "interrupted", "done"), tail)
        val done = of("done").single()
        assertTrue(done.interrupted)
        // History after an interruption contains only the chunks that were heard.
        assertEquals("One two three. Four five six.", done.text)
        assertEquals(
            listOf(
                ChatMessage("user", "Tell me about the Roman Empire."),
                ChatMessage("assistant", "One two three. Four five six."),
            ),
            s.history,
        )
        // Synthesis stayed about one second (the lookahead) ahead of playback: 3 s were never made.
        val made = of("audio").sumOf { it.audio!!.size }
        assertTrue("made $made samples", made in 2000..2800)
        assertFalse(s.isResponding)

        // No audio arrives after `interrupted`.
        val cut = kinds().indexOf("interrupted")
        assertFalse(kinds().drop(cut).contains("audio"))

        // The next turn is its own turn.
        rec.emit("completed", "Stop. What is two plus two?")
        awaitDone(2)
        assertEquals("Stop. What is two plus two?", of("user").last().text)
    }

    @Test
    fun aReplyInterruptedBeforeMinHeardLeavesNoHistoryAndItsTextIsCarriedOver() {
        val s = open(model())
        silence(s, 0.3)
        rec.emit("completed", "Tell me about the Roman Empire.")
        await("first audio") { of("audio").isNotEmpty() }
        Thread.sleep(150) // less than min_heard (0.6 s)
        rec.emit("started")
        rec.emit("partial", "and also")
        awaitDone()

        val first = of("done").single()
        assertTrue(first.interrupted)
        assertEquals("", first.text)
        assertTrue(s.history.isEmpty())
        assertTrue(of("interrupted").size == 1)

        silence(s, 0.3)
        rec.emit("completed", "what is two plus two?")
        awaitDone(2)
        assertEquals(
            listOf("Tell me about the Roman Empire.", "Tell me about the Roman Empire. what is two plus two?"),
            of("user").map { it.text },
        )
        val second = of("done").last()
        assertFalse(second.interrupted)
        assertEquals(
            listOf(
                ChatMessage("user", "Tell me about the Roman Empire. what is two plus two?"),
                ChatMessage("assistant", "You said: Tell me about the Roman Empire. what is two plus two?"),
            ),
            s.history,
        )
    }

    @Test
    fun aReplyInterruptedBeforeAnyAudioIsCarriedOver() {
        // The LLM is slow: the user speaks again before the first sentence is finished.
        val s = open(model(tokenDelayMs = 200))
        s.sendText("Tell me about the Roman Empire.")
        await("first token") { of("text").isNotEmpty() }
        s.interrupt()
        awaitDone()
        val done = of("done").single()
        assertTrue(done.interrupted)
        assertEquals("", done.text)
        assertNull(done.timingsMs["first_audio"])
        assertNotNull(done.timingsMs["first_token"])
        assertTrue(of("audio").isEmpty())
        assertTrue(s.history.isEmpty())
        s.sendText("Go on.")
        await("second user") { of("user").size == 2 }
        assertEquals("Tell me about the Roman Empire. Go on.", of("user").last().text)
    }

    @Test
    fun historyIsSentToTheReasonerAndResetForgetsIt() {
        val cfg = ChopstickConfig()
        val llm = FakeReasoner(cfg.llm) { "Reply to $it." }
        val m = Chopstick(cfg, rec, llm, FakeSpeaker(0.1))
        val s = open(m)
        s.sendText("One")
        awaitDone(1)
        s.sendText("Two")
        awaitDone(2)
        assertEquals(
            listOf("system", "user", "assistant", "user"),
            llm.prompts.last().map { it.role },
        )
        assertEquals("Reply to One.", llm.prompts.last()[2].content)
        assertEquals(4, s.history.size)

        s.reset()
        s.sendText("Three")
        awaitDone(3)
        assertEquals(listOf("system", "user"), llm.prompts.last().map { it.role })
        assertEquals(2, s.history.size)
    }

    @Test
    fun voiceIsCheckedAndUsedFromTheNextSentence() {
        val cfg = ChopstickConfig()
        val tts = FakeSpeaker(0.1)
        val m = Chopstick(cfg, rec, FakeReasoner(cfg.llm) { "Fine." }, tts)
        assertEquals(listOf("default", "Zoey"), m.voices)
        try {
            m.stream(voice = "Nobody")
            fail("an unknown voice must be refused")
        } catch (e: IllegalArgumentException) {
            // expected
        }
        val s = open(m)
        assertNull(s.voice)
        s.sendText("Hello")
        awaitDone(1)
        s.voice = "Zoey"
        try {
            s.voice = "Nobody"
            fail("an unknown voice must be refused")
        } catch (e: IllegalArgumentException) {
            // expected
        }
        assertEquals("Zoey", s.voice)
        s.sendText("Hello again")
        awaitDone(2)
        assertEquals(listOf("Fine." to null, "Fine." to "Zoey"), tts.spoken.toList())
    }

    @Test
    fun withoutACallbackEventsAreReceivedAndIterationEndsOnClose() {
        val m = model(secondsPerChunk = 0.1)
        val s = m.stream(realtime = false)
        assertNull(s.receive(0.05))
        s.sendText("What is the capital of France?")
        val seen = ArrayList<String>()
        val reader = thread { for (e in s) seen.add(e.kind) }
        val until = System.nanoTime() + 5_000_000_000
        while (s.history.isEmpty() && System.nanoTime() < until) Thread.sleep(5)
        s.close()
        s.close() // idempotent
        reader.join(5000)
        assertFalse(reader.isAlive)
        assertEquals("user", seen.first())
        assertEquals("done", seen.last())
        assertTrue(rec.streams.last().closed)
        assertNull(s.receive(0.05))
    }

    @Test
    fun closingStopsAReplyInProgress() {
        val s = open(model())
        s.sendText("Tell me about the Roman Empire.")
        await("first audio") { of("audio").isNotEmpty() }
        val t0 = System.nanoTime()
        s.close()
        assertTrue((System.nanoTime() - t0) / 1e9 < 1.0)
        assertTrue(of("done").single().interrupted)
    }

    @Test
    fun streamsAreIndependentAndShareTheReasonerOneAtATime() {
        val cfg = ChopstickConfig()
        val llm = FakeReasoner(cfg.llm, tokenDelayMs = 30) { "Answer to $it." }
        val m = Chopstick(cfg, rec, llm, FakeSpeaker(0.1))
        val a = CopyOnWriteArrayList<ChopstickEvent>()
        val b = CopyOnWriteArrayList<ChopstickEvent>()
        val sa = m.stream(onEvent = { a.add(it) }, realtime = false)
        val sb = m.stream(onEvent = { b.add(it) }, realtime = false)
        try {
            sa.sendText("A")
            sb.sendText("B")
            await("both replies") { a.any { it.kind == "done" } && b.any { it.kind == "done" } }
            assertEquals("Answer to A.", a.last().text)
            assertEquals("Answer to B.", b.last().text)
            assertEquals(1, llm.maxRunning.get())
            assertEquals(listOf(ChatMessage("user", "A"), ChatMessage("assistant", "Answer to A.")), sa.history)
        } finally {
            sa.close()
            sb.close()
        }
    }

    @Test
    fun aCancelledCallerStopsWaitingForTheReasoner() {
        val llm = FakeReasoner(tokenDelayMs = 100) { "one two three four five six seven eight" }
        val first = thread { llm.stream(llm.messages(emptyList(), "x")) {} }
        Thread.sleep(100)
        val cancel = AtomicBoolean(false)
        val got = ArrayList<String>()
        val second = thread { llm.stream(llm.messages(emptyList(), "y"), cancel) { got.add(it) } }
        Thread.sleep(100)
        cancel.set(true)
        second.join(300)
        assertFalse("the waiting caller gave up", second.isAlive)
        assertTrue(got.isEmpty())
        first.join()
        assertEquals(1, llm.prompts.size)
    }

    @Test
    fun generateAnswersOneUtterance() {
        val m = model(secondsPerChunk = 0.2)
        val streamed = ArrayList<Int>()
        val out = m.generateStream(FloatArray(16000), 16000, voice = "Zoey") { streamed.add(it.size) }
        assertEquals("What is the capital of France?", out.userText)
        assertEquals("The capital of France is Paris.", out.text)
        assertEquals(1000, out.sampleRate)
        assertEquals(200, out.audio.size)
        assertEquals(listOf(100, 100), streamed)
        assertEquals(
            listOf(
                ChatMessage("user", "What is the capital of France?"),
                ChatMessage("assistant", "The capital of France is Paris."),
            ),
            out.history,
        )
        assertEquals(setOf("asr", "first_token", "first_audio", "total"), out.timingsMs.keys)

        // History is continued, not mutated.
        val before = out.history
        val next = m.generate(FloatArray(16000), 16000, history = before)
        assertEquals(4, next.history.size)
        assertEquals(2, before.size)

        // Nothing heard: nothing said.
        val silent = Chopstick(m.config, FakeRecognizer(""), m.llm, m.tts).generate(FloatArray(10), 16000)
        assertEquals("", silent.text)
        assertEquals(0, silent.audio.size)
        assertTrue(silent.history.isEmpty())
        assertEquals(setOf("asr", "total"), silent.timingsMs.keys)
    }
}
