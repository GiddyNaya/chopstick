package ai.chopstick.sample

import ai.chopstick.Chopstick
import ai.chopstick.ChopstickEvent
import ai.chopstick.ChopstickStream
import android.Manifest
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import androidx.annotation.RequiresPermission
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.math.min

/**
 * SAMPLE, not part of the Chopstick port: a hands-free conversation on the phone's microphone
 * and speaker.
 *
 *     val io = AudioIo(model) { event -> if (event.kind == "user") show(event.text) }
 *     io.start()      // after RECORD_AUDIO has been granted
 *     ...
 *     io.close()
 *
 * Capture: `AudioRecord` on `VOICE_COMMUNICATION` with the platform `AcousticEchoCanceler`, so
 * the model does not hear (and interrupt) itself, feeding `stream.send`.
 * Playback: `AudioTrack` plays `audio` events as they arrive and is flushed on `interrupted`.
 */
class AudioIo(
    private val model: Chopstick,
    voice: String? = null,
    private val onEvent: (ChopstickEvent) -> Unit = {},
) : AutoCloseable {
    private val playQueue = LinkedBlockingQueue<FloatArray>()

    @Volatile
    private var running = false

    // Bumped on every interruption: audio queued before it is dropped by the player.
    @Volatile
    private var generation = 0

    private var capture: Thread? = null
    private var player: Thread? = null

    val stream: ChopstickStream = model.stream(onEvent = ::handle, realtime = true, voice = voice)

    private fun handle(event: ChopstickEvent) {
        when (event.kind) {
            ChopstickEvent.AUDIO -> playQueue.put(event.audio!!)
            ChopstickEvent.INTERRUPTED -> {
                generation++
                playQueue.clear()
            }
        }
        onEvent(event)
    }

    @RequiresPermission(Manifest.permission.RECORD_AUDIO)
    fun start() {
        if (running) return
        running = true

        val inRate = model.inputSampleRate
        val record = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            inRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
            maxOf(
                AudioRecord.getMinBufferSize(inRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT),
                inRate * 4 * 2, // two seconds of floats, in bytes: room for a busy moment
            ),
        )
        check(record.state == AudioRecord.STATE_INITIALIZED) { "could not open the microphone" }
        // VOICE_COMMUNICATION usually brings echo cancellation with it; ask for it explicitly too.
        val aec = if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(record.audioSessionId) else null
        aec?.enabled = true
        val ns = if (NoiseSuppressor.isAvailable()) NoiseSuppressor.create(record.audioSessionId) else null
        ns?.enabled = true

        val outRate = model.outputSampleRate
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    // The echo canceller's reference is the voice-call output path.
                    .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(outRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(
                maxOf(
                    AudioTrack.getMinBufferSize(outRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT),
                    outRate / 5 * 4, // 200 ms: small, so an interruption is heard at once
                ),
            )
            .build()

        capture = thread(name = "chopstick-mic") {
            val block = FloatArray(inRate * 32 / 1000) // 32 ms, as the Python demo sends
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO)
            record.startRecording()
            try {
                while (running) {
                    val n = record.read(block, 0, block.size, AudioRecord.READ_BLOCKING)
                    if (n > 0) stream.send(block.copyOf(n), inRate)
                    if (n < 0) break
                }
            } finally {
                record.stop()
                aec?.release()
                ns?.release()
                record.release()
            }
        }

        player = thread(name = "chopstick-speaker") {
            val slice = outRate / 50 // 20 ms per write, so a flush is never far away
            track.play()
            try {
                while (running) {
                    val pcm = playQueue.poll(100, TimeUnit.MILLISECONDS) ?: continue
                    val mine = generation
                    var at = 0
                    while (running && at < pcm.size && mine == generation) {
                        val n = track.write(pcm, at, min(slice, pcm.size - at), AudioTrack.WRITE_BLOCKING)
                        if (n < 0) return@thread
                        at += n
                    }
                    if (mine != generation) {
                        // The reply was cut off: drop what the track still holds.
                        track.pause()
                        track.flush()
                        track.play()
                    }
                }
            } finally {
                track.release()
            }
        }
    }

    override fun close() {
        running = false
        capture?.join()
        player?.join()
        stream.close()
    }
}
