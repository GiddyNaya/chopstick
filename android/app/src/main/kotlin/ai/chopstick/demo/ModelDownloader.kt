package ai.chopstick.demo

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONArray
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.concurrent.CopyOnWriteArraySet

/**
 * Downloads the model files (config.json, asr/, llm/, tts/: about 930 MB) from the public
 * Hugging Face repo into `filesDir/model`.
 *
 * One download per process, on its own thread; the screen and the foreground service only watch
 * [state]. Interrupted downloads resume: a finished file is skipped when its size is right, a
 * partial one (`<name>.part`) is continued with an HTTP Range request. When every file is present
 * with the listed size, the marker `model/.complete` is written; [isReady] looks for it.
 */
object ModelDownloader {
    const val TAG = "chopstick-demo"
    const val REPO = "giddynaya/Chopstick-v1"
    private const val LIST_URL = "https://huggingface.co/api/models/$REPO/tree/main?recursive=true"
    private const val FILE_URL = "https://huggingface.co/$REPO/resolve/main/"
    private const val MARKER = ".complete"
    private const val LIST = ".files"
    private const val ATTEMPTS = 6

    /** The size shown before the file list has been fetched. */
    const val APPROX_BYTES = 929_000_000L

    class Entry(val path: String, val size: Long)

    enum class Phase { IDLE, LISTING, DOWNLOADING, VERIFYING, DONE, FAILED }

    class State(
        val phase: Phase,
        val done: Long = 0,
        val total: Long = 0,
        val file: String = "",
        val bytesPerSecond: Long = 0,
        val error: String? = null,
    ) {
        val running: Boolean get() = phase == Phase.LISTING || phase == Phase.DOWNLOADING || phase == Phase.VERIFYING
    }

    @Volatile
    var state = State(Phase.IDLE)
        private set

    private val listeners = CopyOnWriteArraySet<() -> Unit>()
    private val main = Handler(Looper.getMainLooper())
    private var worker: Thread? = null

    @Volatile
    private var stop = false

    fun modelDir(context: Context): File = File(context.filesDir, "model")

    fun isReady(context: Context): Boolean = File(modelDir(context), MARKER).isFile

    /**
     * After a restart of the app: show how far an earlier download got, from the file list it
     * saved. Nothing is trusted from this; [start] fetches the list again.
     */
    fun restore(context: Context) {
        if (state.phase != Phase.IDLE || state.total > 0) return
        val dir = modelDir(context)
        val saved = File(dir, LIST)
        if (!saved.isFile || isReady(context)) return
        try {
            val entries = saved.readLines().filter { '\t' in it }.map {
                Entry(it.substringAfter('\t'), it.substringBefore('\t').toLong())
            }
            val done = onDisk(dir, entries)
            if (done > 0) state = State(Phase.IDLE, done, entries.sumOf { it.size })
        } catch (e: Exception) {
            saved.delete()
        }
    }

    /** Forget that the files were verified, so the download screen checks them again. */
    fun invalidate(context: Context) {
        File(modelDir(context), MARKER).delete()
        if (!state.running) publish(State(Phase.IDLE))
    }

    /** [listener] is called on the main thread whenever [state] changes. */
    fun addListener(listener: () -> Unit) = listeners.add(listener)

    fun removeListener(listener: () -> Unit) = listeners.remove(listener)

    @Synchronized
    fun start(context: Context) {
        if (worker?.isAlive == true) return
        val dir = modelDir(context.applicationContext)
        stop = false
        publish(State(Phase.LISTING, state.done, state.total))
        worker = Thread({ run(dir) }, "chopstick-download").apply { start() }
    }

    /** Stop after the current block. What was downloaded stays, and [start] continues from it. */
    fun pause() {
        stop = true
        worker?.interrupt()
    }

    private class Stopped : IOException("paused")

    private fun run(dir: File) {
        try {
            dir.mkdirs()
            val entries = fetchList()
            val total = entries.sumOf { it.size }
            Log.i(TAG, "download: ${entries.size} files, $total bytes")
            File(dir, LIST).writeText(entries.joinToString("\n") { "${it.size}\t${it.path}" })
            val free = dir.usableSpace
            val missing = total - onDisk(dir, entries)
            if (free < missing + 64L * 1024 * 1024) {
                throw IOException("Not enough free storage: ${missing / 1_000_000} MB needed, ${free / 1_000_000} MB free.")
            }
            for (entry in entries) download(dir, entry, entries, total)

            publish(State(Phase.VERIFYING, total, total))
            for (entry in entries) {
                val f = File(dir, entry.path)
                if (!f.isFile || f.length() != entry.size) {
                    throw IOException("${entry.path} is missing or has the wrong size")
                }
            }
            File(dir, MARKER).writeText(entries.joinToString("\n") { "${it.size}\t${it.path}" })
            Log.i(TAG, "download: verified ${entries.size} files")
            publish(State(Phase.DONE, total, total))
        } catch (e: Stopped) {
            Log.i(TAG, "download: paused")
            publish(State(Phase.IDLE, state.done, state.total))
        } catch (e: Exception) {
            if (stop) {
                publish(State(Phase.IDLE, state.done, state.total))
            } else {
                Log.w(TAG, "download failed", e)
                publish(State(Phase.FAILED, state.done, state.total, error = e.message ?: e.toString()))
            }
        }
    }

    private fun wanted(path: String): Boolean =
        path == "config.json" || path.startsWith("asr/") || path.startsWith("llm/") || path.startsWith("tts/")

    /** The repo's file list with sizes, following the API's pagination. */
    private fun fetchList(): List<Entry> {
        val out = ArrayList<Entry>()
        var url: String? = LIST_URL
        while (url != null) {
            checkStop()
            val c = open(url)
            try {
                if (c.responseCode != 200) throw IOException("Could not list the model files (HTTP ${c.responseCode})")
                val items = JSONArray(c.inputStream.bufferedReader().use { it.readText() })
                for (i in 0 until items.length()) {
                    val o = items.getJSONObject(i)
                    val path = o.getString("path")
                    if (o.optString("type") != "file" || !wanted(path)) continue
                    val lfs = o.optJSONObject("lfs")
                    out.add(Entry(path, if (lfs != null && lfs.has("size")) lfs.getLong("size") else o.getLong("size")))
                }
                url = Regex("<([^>]+)>;\\s*rel=\"next\"").find(c.getHeaderField("Link") ?: "")?.groupValues?.get(1)
            } finally {
                c.disconnect()
            }
        }
        if (out.none { it.path == "config.json" } || out.none { it.path.startsWith("llm/") }) {
            throw IOException("The model repository did not list the expected files")
        }
        return out
    }

    /** Bytes of [entries] already in [dir], counting partial files. */
    private fun onDisk(dir: File, entries: List<Entry>): Long = entries.sumOf { e ->
        val f = File(dir, e.path)
        when {
            f.isFile && f.length() == e.size -> e.size
            else -> File(f.path + ".part").length().coerceAtMost(e.size)
        }
    }

    private fun download(dir: File, entry: Entry, entries: List<Entry>, total: Long) {
        val target = File(dir, entry.path)
        if (target.isFile && target.length() == entry.size) return
        target.parentFile?.mkdirs()
        val part = File(target.path + ".part")
        var attempt = 0
        while (true) {
            checkStop()
            try {
                if (part.length() > entry.size) part.delete()
                var offset = part.length() // 0 when there is no partial file
                var done = onDisk(dir, entries)
                progress(done, total, entry.path, force = true)
                if (offset < entry.size) {
                    val c = open(FILE_URL + entry.path.split('/').joinToString("/") { URLEncoder.encode(it, "UTF-8").replace("+", "%20") })
                    // The sizes in the list are of the files as stored, not of a compressed transfer.
                    c.setRequestProperty("Accept-Encoding", "identity")
                    if (offset > 0) c.setRequestProperty("Range", "bytes=$offset-")
                    try {
                        val code = c.responseCode
                        if (code == 416) {
                            part.delete()
                            throw IOException("${entry.path}: the server refused to resume")
                        }
                        if (code != 200 && code != 206) throw IOException("HTTP $code for ${entry.path}")
                        if (code == 200 && offset > 0) { // the server ignored the range: start again
                            done -= offset
                            offset = 0
                        }
                        RandomAccessFile(part, "rw").use { out ->
                            out.setLength(offset)
                            out.seek(offset)
                            c.inputStream.use { input ->
                                val buf = ByteArray(128 * 1024)
                                while (true) {
                                    val n = input.read(buf)
                                    if (n < 0) break
                                    out.write(buf, 0, n)
                                    done += n
                                    progress(done, total, entry.path)
                                    checkStop()
                                }
                            }
                        }
                    } finally {
                        c.disconnect()
                    }
                }
                if (part.length() != entry.size) {
                    throw IOException("${entry.path}: got ${part.length()} of ${entry.size} bytes")
                }
                if (!part.renameTo(target)) throw IOException("could not save ${entry.path}")
                return
            } catch (e: IOException) {
                if (stop) throw Stopped()
                if (++attempt >= ATTEMPTS) throw e
                Log.w(TAG, "download: ${entry.path} attempt $attempt failed: $e")
                try {
                    Thread.sleep(2000L * attempt)
                } catch (i: InterruptedException) {
                    throw Stopped()
                }
            }
        }
    }

    private fun open(url: String): HttpURLConnection =
        (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 30_000
            readTimeout = 60_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "chopstick-android-demo")
        }

    private fun checkStop() {
        if (stop) throw Stopped()
    }

    // Progress is published at most five times a second, with the speed of the last few seconds.
    private var lastPublish = 0L
    private var speedAt = 0L
    private var speedBytes = 0L
    private var speed = 0L

    private fun progress(done: Long, total: Long, file: String, force: Boolean = false) {
        val now = System.nanoTime()
        if (speedAt == 0L || done < speedBytes) {
            speedAt = now
            speedBytes = done
        } else if (now - speedAt > 2_000_000_000L) {
            speed = (done - speedBytes) * 1_000_000_000L / (now - speedAt)
            speedAt = now
            speedBytes = done
        }
        if (!force && now - lastPublish < 200_000_000L) return
        lastPublish = now
        publish(State(Phase.DOWNLOADING, done, total, file, speed))
    }

    private fun publish(next: State) {
        state = next
        main.post { for (l in listeners) l() }
    }
}
