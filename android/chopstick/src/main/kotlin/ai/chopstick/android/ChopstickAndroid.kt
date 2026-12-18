package ai.chopstick.android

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
        val times = LinkedHashMap<String, Double>()

        var t = System.nanoTime()
        val asr = MoonshineRecognizer(cfg.asr, modelDir)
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
