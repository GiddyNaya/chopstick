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
 *         [--es bench_model llm/other.gguf]
 *     adb logcat -s chopstick-bench
 */
object Bench {
    private const val TAG = "chopstick-bench"
    private const val SENTENCE =
        "The Roman Empire was founded in 27 BC, and at its height it ruled most of Europe, North Africa and the Middle East."

    /**
     * The language model alone over one conversation: time to the first token of each turn, with
     * one reply cut short the way an interruption does. Add `--ez bench_turns true`.
     */
    fun turns(context: Context, llmThreads: Int, batchThreads: Int, model: String?) {
        val dir = ModelDownloader.modelDir(context.applicationContext)
        thread(name = "chopstick-bench") {
            try {
                val cfg = ChopstickConfig.load(dir)
                if (model != null) cfg.llm.path = model
                cfg.llm.nThreads = llmThreads
                cfg.llm.nThreadsBatch = batchThreads
                Log.i(TAG, "start turns llm=$llmThreads batch=$batchThreads model=${cfg.llm.path}")
                val t = System.nanoTime()
                val llm = LlamaReasoner(cfg.llm, dir).also { it.warmUp() }
                Log.i(TAG, "loaded and warmed up in %d ms".format((System.nanoTime() - t) / 1_000_000))
                val history = ArrayList<ChatMessage>()
                // (question, tokens after which the reply is cut off; 0 = not cut)
                val script = listOf(
                    "What's the capital of France?" to 0,
                    "How far is it from London?" to 0,
                    "Tell me about the Roman Empire in detail." to 12,
                    "Stop. What's seventeen times six?" to 0,
                    "And who wrote Romeo and Juliet?" to 0,
                    "What did I ask you first?" to 0,
                )
                for ((question, cut) in script) {
                    val cancel = java.util.concurrent.atomic.AtomicBoolean(false)
                    val reply = StringBuilder()
                    val t0 = System.nanoTime()
                    var first = 0L
                    var n = 0
                    llm.stream(llm.messages(history, question), cancel, cfg.llm.maxTokens) {
                        if (n == 0) first = System.nanoTime()
                        n++
                        reply.append(it)
                        if (cut > 0 && n >= cut) cancel.set(true)
                    }
                    val end = System.nanoTime()
                    val text = reply.toString().trim()
                    Log.i(TAG, "turn: first token %d ms, %d tokens, %.1f tok/s, context %d%s | %s -> %s".format(
                        (first - t0) / 1_000_000, n, (n - 1) * 1e9 / (end - first).coerceAtLeast(1),
                        llm.contextTokens, if (cut > 0) ", cut" else "", question, text))
                    history.add(ChatMessage("user", question))
                    history.add(ChatMessage("assistant", text))
                }
                Log.i(TAG, "finished")
                llm.close()
            } catch (e: Throwable) {
                Log.e(TAG, "failed", e)
            }
        }
    }

    fun run(context: Context, llmThreads: Int, batchThreads: Int, ttsThreads: Int, model: String? = null) {
        val dir = ModelDownloader.modelDir(context.applicationContext)
        thread(name = "chopstick-bench") {
            try {
                val cfg = ChopstickConfig.load(dir)
                if (model != null) cfg.llm.path = model // another GGUF already in the model folder
                cfg.llm.nThreads = llmThreads
                cfg.llm.nThreadsBatch = batchThreads
                cfg.tts.nThreads = ttsThreads
                Log.i(TAG, "start llm=$llmThreads batch=$batchThreads tts=$ttsThreads model=${cfg.llm.path}")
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
     * whether synthesis keeps up with playback. [llmThreads] 0 = the library's own choice.
     *
     *     adb shell am start -n ai.chopstick.demo/.MainActivity --ei bench_e2e 1
     */
    fun conversation(context: Context, llmThreads: Int) {
        val dir = ModelDownloader.modelDir(context.applicationContext)
        thread(name = "chopstick-bench") {
            try {
                val cfg = ChopstickConfig.load(dir)
                if (llmThreads > 0) {
                    cfg.llm.nThreadsBatch = cfg.llm.nThreads
                    cfg.llm.nThreads = llmThreads
                }
                val model = ChopstickAndroid.load(dir, cfg)
                Log.i(TAG, "start conversation llm=${cfg.llm.nThreads}/${cfg.llm.nThreadsBatch}")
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

    /**
     * Recognition speed and output for one model on a recording: files/asr_test.f32 (16 kHz
     * mono float), fed as a live stream would be. [path] is a folder under the model directory.
     *
     *     adb shell am start -n ai.chopstick.demo/.MainActivity --es bench_asr asr --es bench_arch tiny-streaming
     */
    fun recognition(context: Context, path: String, arch: String) {
        val dir = ModelDownloader.modelDir(context.applicationContext)
        val file = java.io.File(context.filesDir, "asr_test.f32")
        thread(name = "chopstick-bench") {
            try {
                val bytes = file.readBytes()
                val pcm = FloatArray(bytes.size / 4)
                java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(pcm)
                val cfg = ChopstickConfig.load(dir).asr
                cfg.path = path
                cfg.arch = arch
                val t0 = System.nanoTime()
                val asr = ai.chopstick.android.MoonshineRecognizer(cfg, dir)
                Log.i(TAG, "asr $arch loaded in ${(System.nanoTime() - t0) / 1_000_000} ms")
                val lines = ArrayList<String>()
                var partials = 0
                val t1 = System.nanoTime()
                val stream = asr.open { kind, text ->
                    if (kind == ai.chopstick.AsrEvent.COMPLETED) lines.add(text.trim())
                    if (kind == ai.chopstick.AsrEvent.PARTIAL) partials++
                }
                // In real time, as from a microphone, so the passes are the ones a conversation gets.
                var i = 0
                while (i < pcm.size) {
                    val n = minOf(512, pcm.size - i)
                    stream.feed(pcm.copyOfRange(i, i + n), 16000)
                    i += n
                    Thread.sleep(32)
                }
                val fed = System.nanoTime()
                stream.close()
                val end = System.nanoTime()
                Log.i(TAG, "asr $arch: %.1f s of audio, %d updates, caught up %.2f s after the audio ended".format(
                    pcm.size / 16000.0, partials, (end - fed) / 1e9))
                Log.i(TAG, "asr $arch heard: " + lines.joinToString(" | "))
                asr.close()
                Log.i(TAG, "finished")
            } catch (e: Throwable) {
                Log.e(TAG, "failed", e)
            }
        }
    }
}
