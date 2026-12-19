package ai.chopstick.demo

import java.io.File
import ai.chopstick.ChopstickConfig
import ai.chopstick.Chopstick
import ai.chopstick.ChopstickEvent
import ai.chopstick.ChopstickStream
import ai.chopstick.android.ChopstickAndroid
import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.os.Build
import android.os.Process
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt
import kotlin.concurrent.thread
import kotlin.math.min

/**
 * The loaded model and the one conversation of the app, kept for the life of the process so that
 * the screen can be rotated, left and come back to. The activity only draws what is here.
 *
 * Audio follows `sample/AudioIo.kt`: `AudioRecord` on `VOICE_COMMUNICATION` with the platform echo
 * canceller feeds `stream.send`; an `AudioTrack` plays `audio` events as they arrive and is
 * flushed on `interrupted`. Unlike the sample, playback runs without the microphone too, so a
 * typed question is answered aloud.
 *
 * Everything but the audio threads is touched on the main thread only.
 */
object Conversation {
    private const val TAG = ModelDownloader.TAG
    private const val DEFAULT_VOICE = "Brooklyn"
    // One is picked at random for each call; %s is the speaker's name.
    private val GREETINGS = listOf(
        "Hi, I'm %s. What would you like to talk about?",
        "Hello, %s here. What's on your mind?",
        "Hey there, this is %s. How can I help you today?",
        "Hi, it's %s. What can I do for you?",
        "Hello! I'm %s. What are we talking about today?",
        "Hey, %s speaking. What would you like to know?",
        "Hi there, I'm %s. Ask me anything.",
        "Good to hear from you. I'm %s. What's up?",
    )

    enum class Phase { NOT_LOADED, LOADING, READY, FAILED }

    enum class Status(val label: String) {
        IDLE("Tap the microphone or type a message"),
        LISTENING("Listening"),
        HEARING("Hearing you"),
        THINKING("Thinking"),
        SPEAKING("Speaking"),
    }

    class Bubble(val fromUser: Boolean, var text: String, var note: String = "")

    var phase = Phase.NOT_LOADED
        private set
    var error: String? = null
        private set
    var status = Status.IDLE
        private set
    var micOn = false
        private set

    /** The user's words so far in the turn that is still being spoken. */
    var partial = ""
        private set
    val bubbles = ArrayList<Bubble>()
    var voices: List<String> = emptyList()
        private set
    var voice: String = "default"
        private set

    private val main = Handler(Looper.getMainLooper())
    private val listeners = CopyOnWriteArraySet<() -> Unit>()
    private var model: Chopstick? = null
    private var stream: ChopstickStream? = null

    /** How full the language model's context window is, 0..100; 0 before the first reply. */
    var contextPercent = 0
        private set

    private var reply: Bubble? = null // the bubble the reply in progress is written into
    private val held = StringBuilder() // the reply's text so far; shown once it is audible
    private var audible = false
    private var hearing = false
    private var responding = false

    /** [listener] is called on the main thread after every change. */
    fun addListener(listener: () -> Unit) = listeners.add(listener)

    fun removeListener(listener: () -> Unit) = listeners.remove(listener)

    private fun changed() {
        for (l in listeners) l()
    }

    // ------------------------------------------------------------------ loading

    fun load(context: Context) {
        if (phase == Phase.LOADING || phase == Phase.READY) return
        val app = context.applicationContext
        phase = Phase.LOADING
        error = null
        changed()
        thread(name = "chopstick-load") {
            try {
                val t0 = System.nanoTime()
                val dir = ModelDownloader.modelDir(app)
                val config = ChopstickConfig.load(dir)
                // The app's own default voice, when the download has it.
                if (config.tts.voice == null && File(dir, "${config.tts.path}/voices/$DEFAULT_VOICE.safetensors").isFile) {
                    config.tts.voice = DEFAULT_VOICE
                }
                // The microphone is echo-cancelled, so any sound during a reply is the user.
                if (config.turn.bargeInLevel == 0.0) config.turn.bargeInLevel = 0.006
                val loaded = ChopstickAndroid.load(dir, config)
                Log.i(TAG, "model loaded in ${(System.nanoTime() - t0) / 1_000_000} ms: ${loaded.loadTimes}, ${loaded.voices.size} voices")
                val opened = loaded.stream(onEvent = ::onEvent, realtime = true)
                startPlayer(loaded.outputSampleRate)
                main.post {
                    model = loaded
                    stream = opened
                    voice = loaded.config.tts.voice ?: "default"
                    // The checkpoint's unnamed "default" voice is only offered when it is in use.
                    voices = loaded.voices.filter { it != "default" || voice == "default" }
                    phase = Phase.READY
                    changed()
                }
            } catch (e: Throwable) {
                Log.e(TAG, "could not load the model", e)
                main.post {
                    error = e.message ?: e.toString()
                    phase = Phase.FAILED
                    changed()
                }
            }
        }
    }

    /** After a failed load: forget the failure, so that [load] is tried again. */
    fun forgetFailure() {
        if (phase == Phase.FAILED) phase = Phase.NOT_LOADED
    }

    // ------------------------------------------------------------------ actions

    fun sendText(text: String) {
        val t = text.trim()
        if (t.isEmpty()) return
        Log.i(TAG, "typed: $t")
        stream?.sendText(t)
    }

    /** For demo recordings: speak a line as the model's own turn. */
    fun sayLine(text: String) {
        Log.i(TAG, "say: $text")
        stream?.say(text)
    }

    /** For demo recordings: said instead of a random greeting when a call starts. */
    var opener: String? = null

    /** The model opens the conversation. Does nothing once something has been said. */
    fun greet() {
        if (bubbles.isNotEmpty() || responding) return
        Log.i(TAG, "greeting")
        // Introduces itself by the speaker's name; the unnamed default voice is "Chopstick".
        stream?.say(opener ?: GREETINGS.random().format(if (voice == "default") "Chopstick" else voice))
    }

    /** Cut the reply in progress off. */
    fun stopSpeaking() {
        Log.i(TAG, "stop speaking")
        stream?.interrupt()
    }

    /** Stop talking and forget the conversation. */
    fun newConversation() {
        Log.i(TAG, "new conversation")
        stream?.reset()
        contextPercent = 0
        bubbles.clear()
        reply = null
        partial = ""
        hearing = false
        settle()
        changed()
    }

    fun chooseVoice(name: String) {
        if (name == voice || name !in voices) return
        voice = name
        stream?.voice = if (name == "default") null else name
        Log.i(TAG, "voice: $name")
        changed()
    }

    // ------------------------------------------------------------------- events

    private var audioSamples = 0L // of the reply in progress; audio thread

    private fun onEvent(event: ChopstickEvent) {
        if (event.kind == ChopstickEvent.AUDIO) {
            val pcm = event.audio ?: return
            val first = audioSamples == 0L
            audioSamples += pcm.size
            playQueue.put(pcm)
            if (first) main.post {
                if (responding) {
                    status = Status.SPEAKING
                    // The reply is shown from the moment it is heard.
                    audible = true
                    reply?.text = held.toString()
                    changed()
                }
            }
            return
        }
        if (event.kind == ChopstickEvent.INTERRUPTED) {
            generation++
            playQueue.clear()
        }
        val samples = audioSamples
        if (event.kind == ChopstickEvent.DONE) audioSamples = 0
        main.post { onMain(event, samples) }
    }

    private fun onMain(event: ChopstickEvent, samples: Long) {
        when (event.kind) {
            ChopstickEvent.SPEECH_START -> {
                Log.d(TAG, "speech start")
                hearing = true
                if (!responding) status = Status.HEARING
            }
            ChopstickEvent.PARTIAL -> {
                Log.d(TAG, "partial: ${event.text}")
                hearing = true
                partial = event.text
                if (!responding) status = Status.HEARING
            }
            ChopstickEvent.USER -> {
                Log.i(TAG, "user: ${event.text}")
                hearing = false
                partial = ""
                bubbles.add(Bubble(true, event.text))
                // An empty bubble is drawn as "typing" until the first audio arrives.
                reply = Bubble(false, "").also { bubbles.add(it) }
                held.setLength(0)
                audible = false
                responding = true
                status = Status.THINKING
            }
            ChopstickEvent.TEXT -> {
                val bubble = reply ?: Bubble(false, "").also {
                    // A reply with no user turn before it: the model speaking first.
                    reply = it
                    bubbles.add(it)
                    held.setLength(0)
                    audible = false
                    responding = true
                    status = Status.THINKING
                }
                held.append(event.text)
                if (audible) bubble.text = held.toString()
            }
            ChopstickEvent.INTERRUPTED -> Log.i(TAG, "interrupted")
            ChopstickEvent.DONE -> {
                if (event.contextTokens > 0 && event.contextLimit > 0) {
                    contextPercent = (event.contextTokens * 100.0 / event.contextLimit).roundToInt().coerceIn(1, 100)
                }
                val rate = model?.outputSampleRate ?: 24000
                Log.i(
                    TAG,
                    "done: \"${event.text}\" interrupted=${event.interrupted} " +
                        "audio=${"%.2f".format(samples.toDouble() / rate)}s played=${"%.2f".format(playedSamples.toDouble() / rate)}s " +
                        "timings=${event.timingsMs}",
                )
                reply?.let { bubble ->
                    if (event.interrupted) {
                        // Keep what was actually heard, which is also what the model remembers.
                        if (event.text.isBlank()) bubbles.remove(bubble) else {
                            bubble.text = event.text
                            bubble.note = "interrupted"
                        }
                    } else {
                        bubble.text = held.toString().trim()
                        if (bubble.text.isEmpty()) bubbles.remove(bubble)
                    }
                }
                reply = null
                responding = false
                settle()
            }
        }
        changed()
    }

    /** The status when nothing is being said by either side. */
    private fun settle() {
        if (responding) return
        status = when {
            hearing -> Status.HEARING
            micOn -> Status.LISTENING
            else -> Status.IDLE
        }
    }

    // -------------------------------------------------------------------- audio

    private val playQueue = LinkedBlockingQueue<FloatArray>()

    // Bumped on every interruption: audio queued before it is dropped by the player.
    @Volatile
    private var generation = 0

    @Volatile
    private var playedSamples = 0L

    @Volatile
    private var capturing = false
    private var capture: Thread? = null

    /**
     * For making demo recordings: everything the speaker plays from now on is also written to
     * [file], as records of (time in ms, sample count, float samples), big-endian.
     */
    fun record(file: java.io.File) {
        tape = java.io.DataOutputStream(java.io.BufferedOutputStream(file.outputStream()))
        Log.i(TAG, "recording the speaker to ${file.name}")
    }

    fun stopRecording() {
        val out = tape ?: return
        tape = null
        out.close()
    }

    @Volatile
    private var tape: java.io.DataOutputStream? = null

    private fun startPlayer(rate: Int) {
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    // Played as media, not as a voice call. Measured on a mid-range phone: in
                    // call mode the echo canceller also flattens anyone talking over the
                    // reply, so it cannot be interrupted; with media playback the echo is
                    // still removed and the talker comes through.
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(rate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(
                maxOf(
                    AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT),
                    rate / 5 * 4, // 200 ms: small, so an interruption is heard at once
                ),
            )
            .build()
        thread(name = "chopstick-speaker", isDaemon = true) {
            val slice = rate / 50 // 20 ms per write, so a flush is never far away
            track.play()
            while (true) {
                val pcm = playQueue.poll(1, TimeUnit.SECONDS) ?: continue
                val mine = generation
                var at = 0
                while (at < pcm.size && mine == generation) {
                    val n = track.write(pcm, at, min(slice, pcm.size - at), AudioTrack.WRITE_BLOCKING)
                    if (n < 0) {
                        Log.w(TAG, "AudioTrack.write failed: $n")
                        break
                    }
                    tape?.let { out ->
                        // When these samples were handed to the speaker, and the samples.
                        out.writeLong(System.currentTimeMillis())
                        out.writeInt(n)
                        for (i in at until at + n) out.writeFloat(pcm[i])
                    }
                    at += n
                    playedSamples += n
                }
                if (mine != generation) {
                    // The reply was cut off: drop what the track still holds.
                    track.pause()
                    track.flush()
                    track.play()
                }
            }
        }
    }

    /** Needs RECORD_AUDIO to have been granted. Returns false if the microphone cannot be opened. */
    @SuppressLint("MissingPermission")
    fun startMic(): Boolean {
        val s = stream ?: return false
        val m = model ?: return false
        if (micOn) return true
        val rate = m.inputSampleRate
        val record = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                rate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_FLOAT,
                maxOf(
                    AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT),
                    rate * 4 * 2, // two seconds of floats, in bytes: room for a busy moment
                ),
            )
        } catch (e: Exception) {
            Log.w(TAG, "could not open the microphone", e)
            return false
        }
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            return false
        }
        // VOICE_COMMUNICATION usually brings echo cancellation with it; ask for it explicitly too.
        val aec = if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(record.audioSessionId) else null
        aec?.enabled = true
        Log.i(TAG, "microphone on (echo canceller: ${aec != null})")

        capturing = true
        capture = thread(name = "chopstick-mic") {
            val block = FloatArray(rate * 32 / 1000) // 32 ms
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            try {
                record.startRecording()
                while (capturing) {
                    val n = record.read(block, 0, block.size, AudioRecord.READ_BLOCKING)
                    if (n > 0) s.send(block.copyOf(n), rate)
                    if (n < 0) break
                }
            } catch (e: Exception) {
                Log.w(TAG, "microphone stopped", e)
            } finally {
                try {
                    record.stop()
                } catch (e: Exception) {
                    // already stopped
                }
                aec?.release()
                record.release()
            }
        }
        micOn = true
        settle()
        changed()
        return true
    }

    fun stopMic() {
        if (!micOn) return
        capturing = false
        capture?.join(1000)
        capture = null
        micOn = false
        hearing = false
        partial = ""
        Log.i(TAG, "microphone off")
        settle()
        changed()
    }
}
