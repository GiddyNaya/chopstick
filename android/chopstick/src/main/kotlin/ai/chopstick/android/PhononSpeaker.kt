package ai.chopstick.android

import ai.chopstick.Speaker
import ai.chopstick.TtsConfig
import android.system.Os
import android.util.Log
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Streaming speech synthesis with Gradium Phonon 31m (q8 GGUF) on the CPU, through
 * `libptts_ffi.so` (built by `scripts/build_ptts.sh` from https://github.com/gradium-ai/xn-ptts).
 *
 * The folder is the repo's `tts/`: `config.json`, `tokenizer.json`, `model.q8.gguf`,
 * `default-voice.safetensors` and `voices/<name>.safetensors`. The library uses the GGUF weights
 * when they are there.
 *
 * Differences from the Python reference (`ptts.TTS`):
 *  - A handle speaks one utterance at a time and its voice is a setting of the handle, so
 *    concurrent conversations queue here, sentence by sentence.
 *  - `ptts.h` has no call for the `duration_delta` condition, so `tts.speed` is not applied.
 *  - `tts.device` and `tts.quant` are not passed: this library is the CPU engine and picks
 *    `model.q8.gguf` by itself. For Snapdragon NPUs see xn-ptts/qnn/android (QNN AAR).
 *  - The thread count is the process-wide `RAYON_NUM_THREADS`, read by the library when the
 *    first model loads. It is set here from `tts.n_threads` unless the app already set it.
 */
class PhononSpeaker(private val cfg: TtsConfig, modelDir: File) : Speaker {
    private val tts: PhononTTS
    private val busy = ReentrantLock()
    private var current: String? = null // the voice the handle is set to

    override val voices: List<String>
    override val sampleRate: Int = PhononTTS.SAMPLE_RATE

    init {
        val path = File(modelDir, cfg.path)
        if (!path.isDirectory) throw FileNotFoundException("$path is missing")
        if (Os.getenv("RAYON_NUM_THREADS") == null) {
            Os.setenv("RAYON_NUM_THREADS", cfg.nThreads.toString(), true)
        }
        if (cfg.speed != 0.0) {
            Log.w("chopstick", "tts.speed=${cfg.speed} is ignored: libptts_ffi has no duration control")
        }
        tts = PhononTTS(path.absolutePath, "en")
        voices = tts.voices
        checkVoice(cfg.voice)
        select(cfg.voice)
    }

    /** Yield float PCM chunks (24 kHz mono) as Phonon decodes them, through [onAudio]. */
    override fun stream(text: String, cancel: AtomicBoolean?, voice: String?, onAudio: (FloatArray) -> Unit) {
        busy.withLock {
            if (cancel?.get() == true) return
            select(voice ?: cfg.voice)
            tts.speak(text) { pcm ->
                if (cancel?.get() == true) {
                    false
                } else {
                    onAudio(pcm)
                    true
                }
            }
        }
    }

    override fun close() = busy.withLock { tts.close() }

    /** Point the handle at [voice]; null is the checkpoint's `default` voice. */
    private fun select(voice: String?) {
        val name = voice ?: DEFAULT_VOICE
        if (name == current) return
        // A checkpoint without default-voice.safetensors lists no "default": leave the handle as
        // it is (it then speaks in no particular voice until one is chosen).
        if (name == DEFAULT_VOICE && name !in voices) return
        tts.setVoice(name)
        current = name
    }

    private companion object {
        const val DEFAULT_VOICE = "default"
    }
}
