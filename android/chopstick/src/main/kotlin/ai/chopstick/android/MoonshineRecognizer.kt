package ai.chopstick.android

import android.os.Process
import ai.chopstick.AsrCallback
import ai.chopstick.AsrConfig
import ai.chopstick.AsrEvent
import ai.chopstick.Recognizer
import ai.chopstick.RecognizerStream
import ai.moonshine.voice.JNI
import ai.moonshine.voice.Transcript
import ai.moonshine.voice.TranscriberOption
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.max

/**
 * Speech recognition with Moonshine Small (streaming, quantized, ONNX Runtime), from the Maven artifact
 * `ai.moonshine:moonshine-voice` (written against 0.1.6).
 *
 * One recognizer holds the network. Any number of [RecognizerStream]s can listen through it at
 * the same time, each from its own thread (Moonshine's C API is thread-safe).
 *
 * This uses the artifact's `ai.moonshine.voice.JNI` class directly, not its `Transcriber`
 * wrapper. The Python reference switches the library's own update timer off and forces a
 * transcription pass itself (`update_transcription(MOONSHINE_FLAG_FORCE_UPDATE)`); the Java
 * `Transcriber` has no public call for a forced pass on a given stream and sends every stream's
 * events to the same listeners, while `JNI.moonshineTranscribeStream(handle, stream, flags)` is
 * exactly that call. The mapping from transcript lines to events below follows
 * `Transcriber.notifyFromTranscript`.
 */
class MoonshineRecognizer(cfg: AsrConfig, modelDir: File) : Recognizer {
    private val handle: Int
    private val interval = cfg.updateInterval
    private val oneShot = ReentrantLock()

    @Volatile
    private var closed = false

    init {
        val arch = when (cfg.arch) {
            "tiny-streaming" -> JNI.MOONSHINE_MODEL_ARCH_TINY_STREAMING
            "tiny" -> JNI.MOONSHINE_MODEL_ARCH_TINY
            "small-streaming" -> JNI.MOONSHINE_MODEL_ARCH_SMALL_STREAMING
            "medium-streaming" -> JNI.MOONSHINE_MODEL_ARCH_MEDIUM_STREAMING
            else -> throw IllegalArgumentException(
                "asr arch must be one of [tiny, tiny-streaming, small-streaming, medium-streaming], got '${cfg.arch}'",
            )
        }
        val path = File(modelDir, cfg.path)
        if (!path.isDirectory) throw FileNotFoundException("$path is missing")

        val options = ArrayList<TranscriberOption>()
        options += TranscriberOption("vad_window_duration", cfg.vadWindow.toString())
        cfg.vadThreshold?.let { options += TranscriberOption("vad_threshold", it.toString()) }
        // Not in the Python reference: do not copy every line's audio into Java on every pass.
        options += TranscriberOption("return_audio_data", "false")

        JNI.ensureLibraryLoaded()
        handle = JNI.moonshineLoadTranscriberFromFiles(path.absolutePath, arch, options.toTypedArray())
        if (handle < 0) {
            throw IllegalStateException("Moonshine could not load $path: ${JNI.moonshineErrorToString(handle)}")
        }
    }

    /** Transcribe a whole recording. */
    override fun transcribe(pcm: FloatArray, sampleRate: Int): String {
        val transcript = oneShot.withLock {
            JNI.moonshineTranscribeWithoutStreaming(handle, pcm, sampleRate, 0)
        } ?: throw IllegalStateException("Moonshine could not transcribe the recording")
        return transcript.lines.orEmpty()
            .map { it.text.orEmpty().trim() }
            .filter { it.isNotEmpty() }
            .joinToString(" ")
    }

    /** Start listening to one live audio source. */
    override fun open(onEvent: AsrCallback): RecognizerStream = Stream(onEvent)

    override fun close() {
        if (closed) return
        closed = true
        JNI.moonshineFreeTranscriber(handle)
    }

    companion object {
        /** Above the reply's threads (default priority), below audio capture and playback. */
        const val PRIORITY = Process.THREAD_PRIORITY_URGENT_DISPLAY // -8
    }

    private class Block(val pcm: FloatArray, val rate: Int)

    private val END = Block(FloatArray(0), 0)

    private inner class Stream(private val onEvent: AsrCallback) : RecognizerStream {
        private val stream: Int = JNI.moonshineCreateStream(handle, 0)
        private var sinceUpdate = 0.0
        private var lastPass = 0.0
        private val completed = HashSet<Long>()
        @Volatile
        private var open = true
        private val pending = LinkedBlockingQueue<Block>()
        private val worker: Thread

        init {
            if (stream < 0) {
                throw IllegalStateException("Moonshine could not create a stream: ${JNI.moonshineErrorToString(stream)}")
            }
            check(JNI.moonshineStartStream(handle, stream))
            worker = Thread(::listen, "chopstick-ears").apply {
                isDaemon = true
                start()
            }
        }

        /**
         * Add mono float audio at any sample rate. This only queues the audio and returns, so a
         * microphone thread is never held up by a transcription pass (a held-up capture thread
         * overflows the recorder's buffer and the dropped audio ruins the transcript). A worker
         * thread recognizes it; callbacks fire from that thread.
         */
        override fun feed(pcm: FloatArray, sampleRate: Int) {
            if (!open || pcm.isEmpty()) return
            pending.put(Block(pcm, sampleRate))
        }

        private fun listen() {
            try {
                Process.setThreadPriority(PRIORITY)
            } catch (e: Exception) {
                // keep the default priority
            }
            val batch = ArrayList<Block>()
            while (true) {
                batch.clear()
                batch += pending.take()
                pending.drainTo(batch)
                var last = false
                for (block in batch) {
                    if (block === END) {
                        last = true
                        break
                    }
                    check(JNI.moonshineAddAudioToStream(handle, stream, block.pcm, block.rate, 0))
                    sinceUpdate += block.pcm.size.toDouble() / block.rate
                }
                if (last) return
                // A pass must cover at least as much audio as the last one took to compute, so a
                // busy device batches instead of falling behind.
                if (sinceUpdate >= max(interval, lastPass)) {
                    val started = System.nanoTime()
                    val transcript = JNI.moonshineTranscribeStream(handle, stream, JNI.MOONSHINE_FLAG_FORCE_UPDATE)
                    lastPass = (System.nanoTime() - started) / 1e9
                    sinceUpdate = 0.0
                    notify(transcript)
                }
            }
        }

        @Synchronized
        override fun close() {
            if (!open) return
            open = false
            pending.put(END)
            if (Thread.currentThread() !== worker) worker.join()
            if (closed) return // the transcriber, and with it this stream, is already gone
            JNI.moonshineStopStream(handle, stream)
            // As the Python and Java wrappers do on stop: transcribe what is left and report it.
            notify(JNI.moonshineTranscribeStream(handle, stream, JNI.MOONSHINE_FLAG_FORCE_UPDATE))
            JNI.moonshineFreeStream(handle, stream)
        }

        private fun notify(transcript: Transcript?) {
            for (line in transcript?.lines ?: return) {
                val text = line.text.orEmpty()
                if (line.isNew) onEvent(AsrEvent.STARTED, text)
                if (line.hasTextChanged) onEvent(AsrEvent.PARTIAL, text)
                if (line.isComplete && line.isUpdated && completed.add(line.id)) {
                    onEvent(AsrEvent.COMPLETED, text)
                }
            }
        }

        private fun check(error: Int) {
            if (error != JNI.MOONSHINE_ERROR_NONE) {
                throw IllegalStateException("Moonshine: ${JNI.moonshineErrorToString(error)}")
            }
        }
    }
}
