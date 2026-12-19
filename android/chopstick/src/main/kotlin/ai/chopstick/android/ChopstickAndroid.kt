package ai.chopstick.android

import android.os.Process
import ai.chopstick.Chopstick
import ai.chopstick.ChopstickConfig
import java.io.File

/**
 * Loads Chopstick v1 with the Android runtimes: Moonshine (speech to text + VAD), llama.cpp
 * (Llama 3.2 1B) and Phonon (text to speech).
 *
 *     val model = ChopstickAndroid.load(File(context.filesDir, "chopstick"))
 *     val out = model.generate(pcm, 16000)          // one utterance in, one reply out
 *     val stream = model.stream(onEvent = { ... })  // live, full duplex
 *
 * `modelDir` holds the repo's `config.json`, `asr/`, `llm/` and `tts/`. Loading reads about
 * 930 MB and takes seconds: call it off the main thread, once.
 */
object ChopstickAndroid {
    /**
     * @param config overrides `modelDir/config.json`, e.g. after changing `llm.systemPrompt`.
     * @param warmUp run each network once, so the first turn is as fast as the later ones.
     */
    @JvmStatic
    @JvmOverloads
    fun load(modelDir: File, config: ChopstickConfig? = null, warmUp: Boolean = true): Chopstick {
        val cfg = config ?: ChopstickConfig.load(modelDir)
        if (cfg.llm.nThreadsBatch == null) {
            // Measured on a mid-range phone (2 + 6 cores): writing the reply is limited by
            // memory speed, so it gains little from more than two threads (5.6 against 6.7
            // tokens/s with four), while speech synthesis, which runs at the same time, drops
            // from 1.3x to 0.8x real time when the reply takes four. Reading the prompt comes
            // before any speech and does scale, so it keeps the configured count.
            cfg.llm.nThreadsBatch = cfg.llm.nThreads
            cfg.llm.nThreads = minOf(cfg.llm.nThreads, 2)
        }
        val times = LinkedHashMap<String, Double>()

        var t = System.nanoTime()
        // Listening must stay quick while a reply is being written and spoken, or talking over
        // the reply is noticed seconds late. The recognizer's worker threads are created here
        // and inherit this thread's priority, so raise it for the load and put it back after.
        val tid = Process.myTid()
        val priority = Process.getThreadPriority(tid)
        val asr = try {
            Process.setThreadPriority(MoonshineRecognizer.PRIORITY)
            MoonshineRecognizer(cfg.asr, modelDir)
        } finally {
            Process.setThreadPriority(priority)
        }
        times["asr"] = (System.nanoTime() - t) / 1e9

        t = System.nanoTime()
        val llm = try {
            LlamaReasoner(cfg.llm, modelDir).also { if (warmUp) it.warmUp() }
        } catch (e: Throwable) {
            asr.close()
            throw e
        }
        times["llm"] = (System.nanoTime() - t) / 1e9

        t = System.nanoTime()
        val tts = try {
            PhononSpeaker(cfg.tts, modelDir).also { if (warmUp) it.warmUp() }
        } catch (e: Throwable) {
            asr.close()
            llm.close()
            throw e
        }
        times["tts"] = (System.nanoTime() - t) / 1e9

        return Chopstick(cfg, asr, llm, tts).also { it.loadTimes.putAll(times) }
    }
}
