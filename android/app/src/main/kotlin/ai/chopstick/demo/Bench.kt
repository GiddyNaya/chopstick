package ai.chopstick.demo

import ai.chopstick.ChatMessage
import ai.chopstick.ChopstickConfig
import ai.chopstick.ChopstickEvent
import ai.chopstick.android.ChopstickAndroid
import ai.chopstick.android.LlamaReasoner
import ai.chopstick.android.PhononSpeaker
import android.content.Context
import android.util.Log
import kotlin.concurrent.thread

/**
 * Speed measurements on the device, for tuning (debug builds only):
 *
 *     adb shell am start -n ai.chopstick.demo/.MainActivity --ei bench_llm 2 --ei bench_batch 4 --ei bench_tts 4
 *     adb logcat -s chopstick-bench
 */
object Bench {
    private const val TAG = "chopstick-bench"
    private const val SENTENCE =
        "The Roman Empire was founded in 27 BC, and at its height it ruled most of Europe, North Africa and the Middle East."

    fun run(context: Context, llmThreads: Int, batchThreads: Int, ttsThreads: Int) {
        val dir = ModelDownloader.modelDir(context.applicationContext)
        thread(name = "chopstick-bench") {
            try {
                val cfg = ChopstickConfig.load(dir)
                cfg.llm.nThreads = llmThreads
                cfg.llm.nThreadsBatch = batchThreads
                cfg.tts.nThreads = ttsThreads
                Log.i(TAG, "start llm=$llmThreads batch=$batchThreads tts=$ttsThreads")
                val llm = LlamaReasoner(cfg.llm, dir).also { it.warmUp() }
                val tts = PhononSpeaker(cfg.tts, dir).also { it.warmUp() }
                val system = ChatMessage("system", cfg.llm.systemPrompt)

                fun llmRun(label: String, question: String, max: Int) {
                    val t0 = System.nanoTime()
                    var first = 0L
                    var n = 0
                    llm.stream(listOf(system, ChatMessage("user", question)), null, max) {
                        if (n == 0) first = System.nanoTime()
                        n++
                    }
                    val end = System.nanoTime()
                    Log.i(TAG, "$label: first token %d ms, %d tokens, %.1f tok/s".format(
                        (first - t0) / 1_000_000, n, (n - 1) * 1e9 / (end - first).coerceAtLeast(1)))
                }

                fun ttsRun(label: String) {
                    val t0 = System.nanoTime()
                    var first = 0L
                    var samples = 0L
                    tts.stream(SENTENCE, null, null) { pcm ->
                        if (samples == 0L) first = System.nanoTime()
                        samples += pcm.size
                    }
                    val took = (System.nanoTime() - t0) / 1e9
                    val audio = samples.toDouble() / tts.sampleRate
                    Log.i(TAG, "$label: first chunk %d ms, %.2f s audio in %.2f s, %.2fx real time".format(
                        (first - t0) / 1_000_000, audio, took, audio / took))
                }

                llmRun("llm alone", "Tell me about the history of the Roman Empire.", 60)
                llmRun("llm alone, new question", "What should I cook for dinner tonight with chicken and rice?", 60)
                ttsRun("tts alone")
                ttsRun("tts alone")
                val both = thread { llmRun("llm with tts", "Explain how airplanes stay in the air.", 100) }
                ttsRun("tts with llm")
                both.join()
                Log.i(TAG, "finished")
                tts.close()
                llm.close()
            } catch (e: Throwable) {
                Log.e(TAG, "failed", e)
            }
        }
    }

    /**
     * The whole pipeline as the app runs it, with typed questions: when the reply starts and
     * whether synthesis keeps up with playback. [llmThreads] 0 = the library's own choice;
     * [firstWaitMs] < 0 = the configured value.
     *
     *     adb shell am start -n ai.chopstick.demo/.MainActivity --ei bench_e2e 1
     */
    fun conversation(context: Context, llmThreads: Int, firstWaitMs: Int) {
        val dir = ModelDownloader.modelDir(context.applicationContext)
        thread(name = "chopstick-bench") {
            try {
                val cfg = ChopstickConfig.load(dir)
                if (llmThreads > 0) {
                    cfg.llm.nThreadsBatch = cfg.llm.nThreads
                    cfg.llm.nThreads = llmThreads
                }
                if (firstWaitMs >= 0) cfg.tts.firstChunkMaxWait = firstWaitMs / 1000.0
                val model = ChopstickAndroid.load(dir, cfg)
                Log.i(TAG, "start conversation llm=${cfg.llm.nThreads}/${cfg.llm.nThreadsBatch} first wait=${cfg.tts.firstChunkMaxWait}")
                val rate = model.outputSampleRate
                val done = java.util.concurrent.LinkedBlockingQueue<String>()
                var firstAt = 0L
                var samples = 0L
                var starved = 0.0 // the longest the speaker would have had nothing to play
                val stream = model.stream(onEvent = { event ->
                    when (event.kind) {
                        ChopstickEvent.AUDIO -> {
                            val now = System.nanoTime()
                            if (samples == 0L) firstAt = now
                            val gap = (now - firstAt) / 1e9 - samples.toDouble() / rate
                            if (gap > starved) starved = gap
                            samples += event.audio!!.size
                        }
                        ChopstickEvent.DONE -> {
                            done.put("%s | audio %.1f s, worst gap %.2f s | %s".format(
                                event.timingsMs, samples.toDouble() / rate, starved, event.text.replace('\n', ' ').take(110)))
                            samples = 0
                            starved = 0.0
                        }
                    }
                }, realtime = true)
                for (question in listOf(
                    "What is the capital of France?",
                    "Tell me about the history of the Roman Empire.",
                    "What should I cook for dinner tonight with chicken and rice?",
                    "Why is the sky blue?",
                )) {
                    stream.sendText(question)
                    Log.i(TAG, done.take())
                }
                Log.i(TAG, "finished")
                stream.close()
                model.close()
            } catch (e: Throwable) {
                Log.e(TAG, "failed", e)
            }
        }
    }
}
