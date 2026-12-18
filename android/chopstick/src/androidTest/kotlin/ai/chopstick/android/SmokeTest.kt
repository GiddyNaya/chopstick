package ai.chopstick.android

import ai.chopstick.ChopstickEvent
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList

/**
 * On-device smoke test with the real models. The model directory (config.json, asr/, llm/, tts/)
 * is `files/chopstick` of the test app, or the instrumentation argument `modelDir`; the test is
 * skipped when it is not there. See README.md, "Instrumented smoke test".
 */
@RunWith(AndroidJUnit4::class)
class SmokeTest {
    private fun modelDir(): File {
        val arg = InstrumentationRegistry.getArguments().getString("modelDir")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        return if (arg != null) File(arg) else File(context.filesDir, "chopstick")
    }

    @Test
    fun generateAnswersASpokenQuestion() {
        val dir = modelDir()
        assumeTrue("no models in $dir", File(dir, "config.json").isFile)

        val model = ChopstickAndroid.load(dir)
        try {
            Log.i(TAG, "load times: ${model.loadTimes}")
            assertTrue("default" in model.voices)
            assertEquals(24000, model.outputSampleRate)

            // There is no recording on the device, so Phonon plays the user. Moonshine resamples.
            val parts = ArrayList<FloatArray>()
            model.tts.stream("What is the capital of France?", voice = model.voices.first { it != "default" }) {
                parts.add(it)
            }
            val question = FloatArray(parts.sumOf { it.size })
            var at = 0
            for (p in parts) {
                p.copyInto(question, at)
                at += p.size
            }
            assertTrue(question.size > model.outputSampleRate / 2)

            val out = model.generate(question, model.outputSampleRate)
            Log.i(TAG, "heard: ${out.userText}")
            Log.i(TAG, "said: ${out.text}")
            Log.i(TAG, "timings: ${out.timingsMs}, audio ${out.audio.size / out.sampleRate.toDouble()} s")
            assertTrue("nothing was heard", out.userText.isNotBlank())
            assertTrue("nothing was said", out.text.isNotBlank())
            assertTrue("nothing was spoken", out.audio.size > out.sampleRate / 4)
            assertEquals(2, out.history.size)

            // A second turn on the same history reuses the KV cache for the shared prefix.
            val llm = model.llm as LlamaReasoner
            val cachedBefore = llm.cachedTokens
            val next = model.generate(question, model.outputSampleRate, history = out.history)
            Log.i(TAG, "second turn: ${next.text} (${next.timingsMs}); cache $cachedBefore -> ${llm.cachedTokens}")
            assertTrue(llm.cachedTokens > cachedBefore)

            // A live stream answers a typed turn, without real-time pacing.
            val events = CopyOnWriteArrayList<ChopstickEvent>()
            model.stream(onEvent = { events.add(it) }, realtime = false).use { stream ->
                stream.sendText("Say hello.")
                val until = System.currentTimeMillis() + 120_000
                while (events.none { it.kind == ChopstickEvent.DONE } && System.currentTimeMillis() < until) {
                    Thread.sleep(50)
                }
                val done = events.last { it.kind == ChopstickEvent.DONE }
                Log.i(TAG, "stream: ${done.text} ${done.timingsMs}")
                assertTrue(done.text.isNotBlank())
                assertTrue(events.any { it.kind == ChopstickEvent.AUDIO })
            }

            // Live audio: the question is fed as a microphone would deliver it, 32 ms at a time,
            // then silence. Moonshine's VAD and the turn detector decide when to answer.
            val live = CopyOnWriteArrayList<ChopstickEvent>()
            model.stream(onEvent = { if (it.kind != ChopstickEvent.AUDIO) live.add(it) }).use { stream ->
                val rate = model.outputSampleRate
                val block = rate * 32 / 1000
                fun feed(pcm: FloatArray) {
                    var i = 0
                    while (i < pcm.size) {
                        stream.send(pcm.copyOfRange(i, minOf(i + block, pcm.size)), rate)
                        Thread.sleep(32)
                        i += block
                    }
                }
                feed(FloatArray(rate / 2))
                feed(question)
                val until = System.currentTimeMillis() + 60_000
                while (live.none { it.kind == ChopstickEvent.DONE } && System.currentTimeMillis() < until) {
                    feed(FloatArray(rate / 10))
                }
                Log.i(TAG, "live: ${live.filter { it.kind != ChopstickEvent.TEXT }}")
                val kinds = live.map { it.kind }
                assertTrue("no speech_start in $kinds", ChopstickEvent.SPEECH_START in kinds)
                assertTrue("no partial in $kinds", ChopstickEvent.PARTIAL in kinds)
                val user = live.first { it.kind == ChopstickEvent.USER }
                assertTrue(user.text, user.text.contains("France", ignoreCase = true))
                val done = live.first { it.kind == ChopstickEvent.DONE }
                Log.i(TAG, "live reply: ${done.text} ${done.timingsMs}")
                assertTrue(done.text.isNotBlank())
                assertEquals(false, done.interrupted)

                // Barge-in: ask for something long, then talk over the reply.
                live.clear()
                stream.sendText("Tell me about the history of the Roman Empire.")
                val audioBy = System.currentTimeMillis() + 60_000
                while (!stream.isResponding && System.currentTimeMillis() < audioBy) Thread.sleep(10)
                feed(FloatArray(rate * 2)) // two seconds of the reply are heard
                feed(question)
                val cutBy = System.currentTimeMillis() + 30_000
                while (live.count { it.kind == ChopstickEvent.DONE } < 2 && System.currentTimeMillis() < cutBy) {
                    feed(FloatArray(rate / 10))
                }
                Log.i(TAG, "barge-in: ${live.filter { it.kind != ChopstickEvent.TEXT && it.kind != ChopstickEvent.PARTIAL }}")
                val dones = live.filter { it.kind == ChopstickEvent.DONE }
                assertTrue("the first reply was not interrupted: $live", dones.first().interrupted)
                assertTrue(live.any { it.kind == ChopstickEvent.INTERRUPTED })
                Log.i(TAG, "heard before the cut: ${dones.first().text}")
                Log.i(TAG, "history: ${stream.history}")
            }
        } finally {
            model.close()
        }
    }

    private companion object {
        const val TAG = "chopstick-smoke"
    }
}
