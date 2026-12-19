package ai.chopstick.demo

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.ConnectivityManager
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast

/**
 * One activity, two screens: the first-launch download of the model, then the conversation.
 * All state lives in [ModelDownloader] and [Conversation], so this can be recreated at any time
 * (rotation, coming back from the background) and simply draws what is there.
 */
class MainActivity : Activity() {
    private lateinit var root: FrameLayout
    private var screen = "" // "download" | "loading" | "talk" | "failed"

    // Download screen
    private var progressBar: ProgressBar? = null
    private var progressText: TextView? = null
    private var downloadNote: TextView? = null
    private var downloadButton: Button? = null

    // Conversation screen
    private var transcript: LinearLayout? = null
    private var scroll: ScrollView? = null
    private var statusText: TextView? = null
    private var micButton: ImageButton? = null
    private var stopButton: Button? = null
    private var input: EditText? = null
    private var voicePicker: Spinner? = null

    private val onChange: () -> Unit = { render() }
    private var benchmarking = false // a speed test is using the phone: do not load the model too

    private fun color(id: Int) = getColor(id)

    private fun dp(v: Int) = (v * resources.displayMetrics.density + 0.5f).toInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        root = FrameLayout(this).apply {
            setBackgroundColor(color(R.color.bg))
            fitsSystemWindows = true
        }
        setContentView(root)
        volumeControlStream = android.media.AudioManager.STREAM_MUSIC // the volume keys set the reply's volume
        ModelDownloader.restore(this)
        val debuggable = applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0
        if (debuggable && savedInstanceState == null && intent.hasExtra("bench_asr") && ModelDownloader.isReady(this)) {
            benchmarking = true
            Bench.recognition(this, intent.getStringExtra("bench_asr") ?: "asr", intent.getStringExtra("bench_arch") ?: "tiny-streaming")
        } else if (debuggable && savedInstanceState == null && intent.hasExtra("bench_e2e") && ModelDownloader.isReady(this)) {
            benchmarking = true
            Bench.conversation(this, intent.getIntExtra("bench_llm", 0))
        } else if (debuggable && savedInstanceState == null && intent.hasExtra("bench_llm") && ModelDownloader.isReady(this)) {
            benchmarking = true
            Bench.run(
                this,
                intent.getIntExtra("bench_llm", 4),
                intent.getIntExtra("bench_batch", 4),
                intent.getIntExtra("bench_tts", 4),
            )
        }
    }

    override fun onStart() {
        super.onStart()
        ModelDownloader.addListener(onChange)
        Conversation.addListener(onChange)
        render()
    }

    override fun onStop() {
        ModelDownloader.removeListener(onChange)
        Conversation.removeListener(onChange)
        if (!isChangingConfigurations) {
            // Do not listen from the background. A reply in progress is left to finish.
            Conversation.stopMic()
        }
        super.onStop()
    }

    // ------------------------------------------------------------------- which screen

    private fun render() {
        val want = when {
            !ModelDownloader.isReady(this) -> "download"
            Conversation.phase == Conversation.Phase.READY -> "talk"
            Conversation.phase == Conversation.Phase.FAILED -> "failed"
            else -> "loading"
        }
        if (want != screen) {
            screen = want
            root.removeAllViews()
            progressBar = null
            transcript = null
            when (want) {
                "download" -> buildDownload()
                "loading" -> buildMessage("Loading the model…", "Three networks, about 930 MB. This takes a few seconds.", null) {}
                "failed" -> buildMessage(
                    "The model could not be loaded",
                    Conversation.error ?: "",
                    "Check the files again",
                ) {
                    Conversation.forgetFailure()
                    ModelDownloader.invalidate(this)
                    render()
                }
                "talk" -> {
                    buildTalk()
                }
            }
        }
        when (want) {
            "download" -> renderDownload()
            "loading" -> if (!benchmarking) Conversation.load(this) // no-op while it is loading
            "talk" -> renderTalk()
        }
        val active = want == "talk" && (Conversation.micOn || Conversation.status != Conversation.Status.IDLE)
        if (active || ModelDownloader.state.running) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    // ----------------------------------------------------------------- small builders

    private fun label(text: String, sp: Float, colorId: Int = R.color.text, bold: Boolean = false) =
        TextView(this).apply {
            this.text = text
            textSize = sp
            setTextColor(color(colorId))
            if (bold) typeface = Typeface.DEFAULT_BOLD
        }

    private fun pill(colorId: Int, radiusDp: Int) = GradientDrawable().apply {
        setColor(color(colorId))
        cornerRadius = dp(radiusDp).toFloat()
    }

    private fun button(text: String, primary: Boolean) = Button(this).apply {
        this.text = text
        isAllCaps = false
        textSize = 15f
        setTextColor(color(if (primary) R.color.bg else R.color.text))
        background = pill(if (primary) R.color.accent else R.color.panel_high, 22)
        stateListAnimator = null
        minHeight = dp(44)
        minimumHeight = dp(44)
        setPadding(dp(18), 0, dp(18), 0)
    }

    private fun column(gravity: Int = Gravity.NO_GRAVITY) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        this.gravity = gravity
    }

    private fun lp(w: Int, h: Int, weight: Float = 0f, top: Int = 0, left: Int = 0) =
        LinearLayout.LayoutParams(w, h, weight).apply {
            topMargin = dp(top)
            leftMargin = dp(left)
        }

    private fun buildMessage(title: String, body: String, action: String?, onAction: () -> Unit) {
        val box = column(Gravity.CENTER_HORIZONTAL).apply { setPadding(dp(28), dp(28), dp(28), dp(28)) }
        if (action == null) {
            box.addView(ProgressBar(this).apply { indeterminateTintList = ColorStateList.valueOf(color(R.color.accent)) })
        }
        box.addView(label(title, 20f, bold = true).apply { gravity = Gravity.CENTER }, lp(WRAP_CONTENT, WRAP_CONTENT, top = 18))
        box.addView(label(body, 14f, R.color.muted).apply { gravity = Gravity.CENTER }, lp(WRAP_CONTENT, WRAP_CONTENT, top = 8))
        if (action != null) {
            box.addView(button(action, true).apply { setOnClickListener { onAction() } }, lp(WRAP_CONTENT, WRAP_CONTENT, top = 22))
        }
        root.addView(box, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.CENTER))
    }

    // ---------------------------------------------------------------- download screen

    private fun buildDownload() {
        val box = column().apply { setPadding(dp(28), dp(28), dp(28), dp(28)) }
        box.addView(label("Chopstick", 30f, bold = true))
        box.addView(label("Speech in, speech out, on this phone.", 16f, R.color.muted), lp(WRAP_CONTENT, WRAP_CONTENT, top = 4))
        box.addView(
            label(
                "Before the first conversation the model has to be downloaded: three small networks " +
                    "(speech recognition, a 1B language model, speech synthesis with 42 voices), about " +
                    "930 MB in total. It is stored in the app's private storage and nothing is sent " +
                    "anywhere afterwards: everything runs offline.",
                15f,
            ).apply { setLineSpacing(0f, 1.25f) },
            lp(MATCH_PARENT, WRAP_CONTENT, top = 22),
        )
        downloadNote = label("", 14f, R.color.accent).also { box.addView(it, lp(MATCH_PARENT, WRAP_CONTENT, top = 14)) }
        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000
            progressTintList = ColorStateList.valueOf(color(R.color.accent))
            progressBackgroundTintList = ColorStateList.valueOf(color(R.color.panel_high))
            indeterminateTintList = ColorStateList.valueOf(color(R.color.accent))
        }.also { box.addView(it, lp(MATCH_PARENT, dp(10), top = 26)) }
        progressText = label("", 14f, R.color.muted).also { box.addView(it, lp(MATCH_PARENT, WRAP_CONTENT, top = 10)) }
        downloadButton = button("Download", true).also {
            it.setOnClickListener { onDownloadButton() }
            box.addView(it, lp(MATCH_PARENT, WRAP_CONTENT, top = 26))
        }
        val scroller = ScrollView(this).apply { addView(box) }
        root.addView(scroller, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.CENTER_VERTICAL))
    }

    private fun mb(bytes: Long) = "%.0f MB".format(bytes / 1e6)

    private fun renderDownload() {
        val s = ModelDownloader.state
        val bar = progressBar ?: return
        val total = if (s.total > 0) s.total else ModelDownloader.APPROX_BYTES
        bar.isIndeterminate = s.phase == ModelDownloader.Phase.LISTING || s.phase == ModelDownloader.Phase.VERIFYING
        bar.progress = (s.done * 1000 / total).toInt()
        downloadNote?.apply {
            setTextColor(color(if (s.phase == ModelDownloader.Phase.FAILED) R.color.danger else R.color.accent))
            text = when {
                s.phase == ModelDownloader.Phase.FAILED -> "The download stopped: ${s.error}\nWhat was downloaded is kept; Retry continues from there."
                isMetered() -> "You are on a metered connection (mobile data). Wi-Fi is recommended for a 930 MB download."
                else -> "Wi-Fi recommended. You can leave the app while it downloads."
            }
        }
        progressText?.text = when (s.phase) {
            ModelDownloader.Phase.IDLE -> if (s.done > 0) "Paused at ${mb(s.done)} of ${mb(total)}" else "About ${mb(total)} to download"
            ModelDownloader.Phase.LISTING -> "Getting the file list…"
            ModelDownloader.Phase.DOWNLOADING -> {
                val speed = if (s.bytesPerSecond > 0) "  ·  %.1f MB/s".format(s.bytesPerSecond / 1e6) else ""
                "${mb(s.done)} of ${mb(total)}  ·  ${s.done * 100 / total}%$speed\n${s.file}"
            }
            ModelDownloader.Phase.VERIFYING -> "Checking the files…"
            ModelDownloader.Phase.DONE -> "Done"
            ModelDownloader.Phase.FAILED -> "${mb(s.done)} of ${mb(total)} downloaded"
        }
        downloadButton?.text = when {
            s.running -> "Pause"
            s.phase == ModelDownloader.Phase.FAILED -> "Retry"
            s.done > 0 -> "Resume"
            else -> "Download"
        }
    }

    private fun isMetered(): Boolean =
        (getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager).isActiveNetworkMetered

    private fun onDownloadButton() {
        if (ModelDownloader.state.running) {
            ModelDownloader.pause()
            return
        }
        if (isMetered()) {
            AlertDialog.Builder(this)
                .setTitle("Download on mobile data?")
                .setMessage("The model is about 930 MB and this connection is metered.")
                .setPositiveButton("Download") { _, _ -> startDownload() }
                .setNegativeButton("Not now", null)
                .show()
        } else {
            startDownload()
        }
    }

    private fun startDownload() {
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            // Only for the progress notification; the download does not depend on the answer.
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQUEST_NOTIFICATIONS)
        }
        DownloadService.start(this)
    }

    // ------------------------------------------------------------ conversation screen

    private fun buildTalk() {
        val page = column()

        val top = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(10), dp(10), dp(10))
        }
        top.addView(label("Chopstick", 20f, bold = true), lp(0, WRAP_CONTENT, 1f))
        voicePicker = Spinner(this).apply {
            contentDescription = "Voice"
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_item, Conversation.voices).apply {
                setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
            }
            setSelection(Conversation.voices.indexOf(Conversation.voice).coerceAtLeast(0))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    Conversation.chooseVoice(Conversation.voices[position])
                }

                override fun onNothingSelected(parent: AdapterView<*>?) {}
            }
        }
        top.addView(voicePicker, lp(dp(150), WRAP_CONTENT))
        top.addView(
            button("+", false).apply {
                textSize = 24f
                contentDescription = "New conversation"
                includeFontPadding = false
                minWidth = 0
                minimumWidth = 0
                setPadding(0, 0, 0, dp(2))
                setOnClickListener { Conversation.newConversation() }
            },
            lp(dp(44), dp(44), left = 6),
        )
        page.addView(top, lp(MATCH_PARENT, WRAP_CONTENT))

        transcript = column().apply { setPadding(dp(14), dp(6), dp(14), dp(12)) }
        scroll = ScrollView(this).apply {
            isFillViewport = true
            addView(transcript)
        }
        page.addView(scroll, lp(MATCH_PARENT, 0, 1f))

        statusText = label("", 15f, R.color.accent).apply {
            gravity = Gravity.CENTER
            contentDescription = "Status"
        }
        page.addView(statusText, lp(MATCH_PARENT, WRAP_CONTENT, top = 4))

        val controls = LinearLayout(this).apply {
            gravity = Gravity.CENTER
            setPadding(dp(16), dp(8), dp(16), dp(4))
        }
        stopButton = button("Stop speaking", false).apply { setOnClickListener { Conversation.stopSpeaking() } }
        controls.addView(stopButton, lp(WRAP_CONTENT, WRAP_CONTENT))
        micButton = ImageButton(this).apply {
            contentDescription = "Microphone"
            setImageResource(R.drawable.ic_mic)
            stateListAnimator = null
            setOnClickListener { onMicButton() }
        }
        controls.addView(micButton, lp(dp(76), dp(76), left = 20))
        page.addView(controls, lp(MATCH_PARENT, WRAP_CONTENT))

        val typing = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(8), dp(12), dp(12))
        }
        input = EditText(this).apply {
            hint = "Type a message"
            setHintTextColor(color(R.color.muted))
            setTextColor(color(R.color.text))
            textSize = 16f
            background = pill(R.color.panel, 22)
            setPadding(dp(16), dp(10), dp(16), dp(10))
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            imeOptions = EditorInfo.IME_ACTION_SEND
            maxLines = 3
            setOnEditorActionListener { _, action, _ ->
                if (action == EditorInfo.IME_ACTION_SEND) {
                    sendTyped()
                    true
                } else {
                    false
                }
            }
        }
        typing.addView(input, lp(0, WRAP_CONTENT, 1f))
        typing.addView(button("Send", true).apply { setOnClickListener { sendTyped() } }, lp(WRAP_CONTENT, WRAP_CONTENT, left = 8))
        page.addView(typing, lp(MATCH_PARENT, WRAP_CONTENT))

        root.addView(page, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
    }

    private fun sendTyped() {
        val field = input ?: return
        val text = field.text.toString()
        if (text.isBlank()) return
        Conversation.sendText(text)
        field.setText("")
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager).hideSoftInputFromWindow(field.windowToken, 0)
    }

    private fun onMicButton() {
        if (Conversation.micOn) {
            Conversation.stopMic()
        } else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            startMic()
        } else {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_MICROPHONE)
        }
    }

    private fun startMic() {
        if (!Conversation.startMic()) {
            Toast.makeText(this, "The microphone could not be opened. You can still type.", Toast.LENGTH_LONG).show()
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_MICROPHONE) return
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startMic()
        } else {
            Toast.makeText(this, "No microphone permission. You can still type your messages.", Toast.LENGTH_LONG).show()
        }
    }

    private fun renderTalk() {
        val list = transcript ?: return
        statusText?.text = Conversation.status.label
        micButton?.background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(color(if (Conversation.micOn) R.color.danger else R.color.accent))
        }
        micButton?.contentDescription = if (Conversation.micOn) "Stop listening" else "Microphone"
        val speaking = Conversation.status == Conversation.Status.THINKING || Conversation.status == Conversation.Status.SPEAKING
        stopButton?.isEnabled = speaking
        stopButton?.alpha = if (speaking) 1f else 0.4f

        // One row per bubble, plus one for the words being spoken right now. Rows are reused.
        val rows = ArrayList<Triple<Boolean, String, String>>()
        for (b in Conversation.bubbles) {
            // A reply with no text yet is waiting for its first audio: show it as typing.
            val typing = !b.fromUser && b.text.isEmpty()
            rows.add(Triple(b.fromUser, if (typing) "•  •  •" else b.text, if (typing) "typing" else b.note))
        }
        if (Conversation.partial.isNotBlank()) rows.add(Triple(true, Conversation.partial, "…"))
        if (rows.isEmpty()) rows.add(Triple(false, "Hello. Ask me something: tap the microphone and talk, or type below. You can talk over me to interrupt.", "hint"))

        while (list.childCount > rows.size) list.removeViewAt(list.childCount - 1)
        var grew = false
        for ((i, row) in rows.withIndex()) {
            val (fromUser, text, note) = row
            val view = list.getChildAt(i) as LinearLayout? ?: bubbleRow().also {
                list.addView(it)
                grew = true
            }
            val name = view.getChildAt(0) as TextView
            val body = view.getChildAt(1) as TextView
            val who = if (note == "hint") "" else if (fromUser) "You" else "Chopstick"
            val heading = if (note.isNotEmpty() && note != "hint" && note != "typing") "$who  ·  $note" else who
            if (name.text.toString() != heading) name.text = heading
            name.visibility = if (heading.isEmpty()) View.GONE else View.VISIBLE
            if (body.text.toString() != text) {
                body.text = text
                grew = true
            }
            view.gravity = if (fromUser) Gravity.END else Gravity.START
            body.background = pill(if (fromUser) R.color.panel_high else R.color.panel, 16)
            body.setTextColor(color(if (note == "hint" || note == "…" || note == "typing") R.color.muted else R.color.text))
        }
        if (grew) scroll?.post { scroll?.fullScroll(View.FOCUS_DOWN) }
    }

    private fun bubbleRow(): LinearLayout = column().apply {
        layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(10) }
        addView(label("", 12f, R.color.muted).apply { setPadding(dp(6), 0, dp(6), dp(3)) }, lp(WRAP_CONTENT, WRAP_CONTENT))
        addView(
            label("", 16f).apply {
                setPadding(dp(14), dp(10), dp(14), dp(10))
                setLineSpacing(0f, 1.2f)
                maxWidth = (resources.displayMetrics.widthPixels * 0.82f).toInt()
                setTextIsSelectable(false)
            },
            lp(WRAP_CONTENT, WRAP_CONTENT),
        )
    }

    private companion object {
        const val REQUEST_MICROPHONE = 1
        const val REQUEST_NOTIFICATIONS = 2
    }
}
