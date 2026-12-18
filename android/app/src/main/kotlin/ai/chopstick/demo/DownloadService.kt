package ai.chopstick.demo

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log

/**
 * Keeps the process alive, and the CPU awake, while [ModelDownloader] works, so the download goes
 * on when the app is in the background or the screen is off. The download itself belongs to
 * [ModelDownloader]; this only shows its progress in a notification.
 */
class DownloadService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null
    private val onChange: () -> Unit = { update() }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, "Model download", NotificationManager.IMPORTANCE_LOW),
        )
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "chopstick:download")
            .apply { acquire(3 * 60 * 60 * 1000L) }
        ModelDownloader.addListener(onChange)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                startForeground(ID, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
            } else {
                startForeground(ID, notification())
            }
        } catch (e: Exception) {
            // Not allowed to go foreground right now: the download still runs while the app does.
            Log.w(ModelDownloader.TAG, "could not start the download service in the foreground", e)
        }
        ModelDownloader.start(this)
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        ModelDownloader.removeListener(onChange)
        wakeLock?.let { if (it.isHeld) it.release() }
        super.onDestroy()
    }

    private fun update() {
        if (!ModelDownloader.state.running) {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return
        }
        getSystemService(NotificationManager::class.java).notify(ID, notification())
    }

    private fun notification(): Notification {
        val s = ModelDownloader.state
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
        )
        val percent = if (s.total > 0) (s.done * 100 / s.total).toInt() else 0
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_download)
            .setContentTitle("Downloading the Chopstick model")
            .setContentText(if (s.total > 0) "${s.done / 1_000_000} of ${s.total / 1_000_000} MB" else "Starting…")
            .setProgress(100, percent, s.total == 0L)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(open)
            .build()
    }

    companion object {
        private const val CHANNEL = "download"
        private const val ID = 1

        fun start(context: Context) {
            val intent = Intent(context, DownloadService::class.java)
            try {
                context.startForegroundService(intent)
            } catch (e: Exception) {
                Log.w(ModelDownloader.TAG, "could not start the download service", e)
                ModelDownloader.start(context)
            }
        }
    }
}
