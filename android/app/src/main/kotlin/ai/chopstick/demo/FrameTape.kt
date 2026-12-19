package ai.chopstick.demo

import android.graphics.Bitmap
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.PixelCopy
import android.view.Window
import java.io.File

/**
 * For making demo recordings on phones whose `screenrecord` does not work: copies the app's
 * window about twelve times a second into files/frames/<time in ms>.jpg, at half size. Debug
 * builds only (started by the "record" launch extra).
 */
class FrameTape(window: Window, dir: File) {
    /** The window to copy. The activity sets it again whenever it is rebuilt (a rotation, say). */
    @Volatile
    var window: Window = window

    private val folder = File(dir, "frames").apply {
        deleteRecursively()
        mkdirs()
    }
    private val thread = HandlerThread("chopstick-frames").apply { start() }
    private val handler = Handler(thread.looper)

    @Volatile
    private var running = false
    private var bitmap: Bitmap? = null

    private val shoot = object : Runnable {
        override fun run() {
            if (!running) return
            val window = this@FrameTape.window
            val view = window.decorView
            val w = view.width / 2
            val h = view.height / 2
            if (w > 0 && h > 0) {
                val target = bitmap?.takeIf { it.width == w && it.height == h }
                    ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { bitmap = it }
                val at = System.currentTimeMillis()
                try {
                    PixelCopy.request(window, target, { result ->
                        if (result == PixelCopy.SUCCESS && running) {
                            File(folder, "$at.jpg").outputStream().use {
                                target.compress(Bitmap.CompressFormat.JPEG, 82, it)
                            }
                        }
                        if (running) handler.postDelayed(this, 60)
                    }, handler)
                    return
                } catch (e: Exception) {
                    Log.w(ModelDownloader.TAG, "frame copy failed", e)
                }
            }
            handler.postDelayed(this, 200)
        }
    }

    fun start() {
        if (running) return
        running = true
        handler.post(shoot)
    }

    fun stop() {
        running = false
    }
}
