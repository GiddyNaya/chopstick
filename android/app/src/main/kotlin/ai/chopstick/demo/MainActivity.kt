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
 * One activity: the first-launch download of the model, then the conversation, which has two
 * faces over the same state: "live", a hands-free call around a large orb (the default), and
 * "chat", the transcript with a text field. Switching between them changes nothing but the view.
 * All state lives in [ModelDownloader] and [Conversation], so this can be recreated at any time
 * (rotation, coming back from the background) and simply draws what is there.
 */
class MainActivity : Activity() {
    private lateinit var root: FrameLayout
    private var screen = "" // "download" | "loading" | "live" | "chat" | "failed"
    private var mode = LIVE // which face of the conversation: LIVE or CHAT; remembered
    private var started = false // between onStart and onStop
    private var voiceRestored = false // the remembered voice has been applied to the loaded model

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

    // Live screen
    private var orb: OrbView? = null
    private var liveTimer: TextView? = null
    private var liveStatus: TextView? = null
    private var liveCaption: TextView? = null
    private var callButton: Button? = null
    private var muteButton: Button? = null
    private var hangUpButton: Button? = null
    private var micDenied = false // the microphone permission was just refused: say so
    /** How full the language model's context window is, to add after a status: "  ·  context 12%". */
    private fun contextNote(): String =
        if (Conversation.contextPercent > 0) "  ·  context ${Conversation.contextPercent}%" else ""

    private val tick = object : Runnable {
        override fun run() {
            val timer = liveTimer ?: return
            if (!started || !Call.active) return
            timer.text = Call.clock(Call.elapsedMs()) + contextNote()
            timer.postDelayed(this, 500)
        }
    }

    private val onChange: () -> Unit = { render() }

    // For demo recordings (debug builds): starting the activity again with a "say" extra
    // (am start --activity-single-top --es say "...") makes the app speak that line as its own turn.
    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        val debuggable = applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0
        val line = intent.getStringExtra("say")
        if (debuggable && line != null) Conversation.sayLine(line)
    }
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
        mode = if (prefs().getString(PREF_SCREEN, LIVE) == CHAT) CHAT else LIVE
        ModelDownloader.restore(this)
        val debuggable = applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0
        frameTape?.window = window
        if (debuggable && savedInstanceState == null && intent.hasExtra("record")) {
            // For demo recordings: keep what the speaker plays and what the screen shows,
            // and take the opening line from the launch command.
            Conversation.record(java.io.File(filesDir, "speaker.rec"))
            Conversation.opener = intent.getStringExtra("opener")
            frameTape = FrameTape(window, filesDir).also { it.start() }
            window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        if (debuggable && savedInstanceState == null && intent.hasExtra("bench_asr") && ModelDownloader.isReady(this)) {
            benchmarking = true
            Bench.recognition(this, intent.getStringExtra("bench_asr") ?: "asr", intent.getStringExtra("bench_arch") ?: "tiny-streaming")
        } else if (debuggable && savedInstanceState == null && intent.hasExtra("bench_e2e") && ModelDownloader.isReady(this)) {
            benchmarking = true
            Bench.conversation(this, intent.getIntExtra("bench_llm", 0))
        } else if (debuggable && savedInstanceState == null && intent.hasExtra("bench_llm") && ModelDownloader.isReady(this)) {
            benchmarking = true
            if (intent.getBooleanExtra("bench_turns", false)) {
                Bench.turns(this, intent.getIntExtra("bench_llm", 4), intent.getIntExtra("bench_batch", 4), intent.getStringExtra("bench_model"))
            } else Bench.run(
                this,
                intent.getIntExtra("bench_llm", 4),
                intent.getIntExtra("bench_batch", 4),
                intent.getIntExtra("bench_tts", 4),
                intent.getStringExtra("bench_model"),
            )
        }
    }

    override fun onStart() {
        super.onStart()
        ModelDownloader.addListener(onChange)
        Conversation.addListener(onChange)
        started = true
        // Back in a call that was not muted: the microphone was closed in onStop, open it again.
        if (Call.active && !Call.muted && !Conversation.micOn && Conversation.phase == Conversation.Phase.READY &&
            checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        ) {
            if (!Conversation.startMic()) Call.muted = true
        }
        render()
    }

    override fun onStop() {
        started = false
        liveTimer?.removeCallbacks(tick)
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
        if (!voiceRestored && Conversation.phase == Conversation.Phase.READY) {
            // The voice chosen last time, if the model still has it; otherwise the default stays.
            voiceRestored = true
            prefs().getString(PREF_VOICE, null)?.let { Conversation.chooseVoice(it) } // tells the listeners: draws
        }
        if (Call.justEnded() && Conversation.bubbles.isNotEmpty()) {
            // The last words of the call came through after it ended: no reply to them.
            Conversation.stopSpeaking()
            Conversation.newConversation() // tells the listeners: draws
        }
        val want = when {
            !ModelDownloader.isReady(this) -> "download"
            Conversation.phase == Conversation.Phase.READY -> mode
            Conversation.phase == Conversation.Phase.FAILED -> "failed"
            else -> "loading"
        }
        if (want != screen) {
            screen = want
            root.removeAllViews()
            progressBar = null
            transcript = null
            liveTimer?.removeCallbacks(tick)
            liveTimer = null
            orb = null
            when (want) {
                "download" -> buildDownload()
                "loading" -> buildMessage("Loading the model…", "Three networks, about 850 MB. This takes a few seconds.", null) {}
                "failed" -> buildMessage(
                    "The model could not be loaded",
                    Conversation.error ?: "",
                    "Check the files again",
                ) {
                    Conversation.forgetFailure()
                    ModelDownloader.invalidate(this)
                    render()
                }
                CHAT -> buildTalk()
                LIVE -> buildLive()
            }
        }
        when (want) {
            "download" -> renderDownload()
            "loading" -> if (!benchmarking) Conversation.load(this) // no-op while it is loading
            CHAT -> renderTalk()
            LIVE -> renderLive()
        }
        val active = (want == CHAT || want == LIVE) &&
            (Call.active || Conversation.micOn || Conversation.status != Conversation.Status.IDLE)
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
                    "850 MB in total. It is stored in the app's private storage and nothing is sent " +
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
                isMetered() -> "You are on a metered connection (mobile data). Wi-Fi is recommended for an 850 MB download."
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
                .setMessage("The model is about 850 MB and this connection is metered.")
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
        top.addView(title(), lp(0, WRAP_CONTENT, 1f))
        voicePicker = voiceSpinner()
        top.addView(voicePicker, lp(dp(116), WRAP_CONTENT))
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
        top.addView(
            switchButton("Live", "Switch to the live screen") { show(LIVE) },
            lp(WRAP_CONTENT, dp(44), left = 6),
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
            if (Call.active) Call.muted = true // in a call, closing the microphone is muting it
            Conversation.stopMic()
        } else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            startMic()
        } else {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_MICROPHONE)
        }
    }

    private fun startMic() {
        if (Conversation.startMic()) {
            micDenied = false
            if (Call.active) Call.muted = false
        } else {
            Toast.makeText(this, "The microphone could not be opened. You can still type.", Toast.LENGTH_LONG).show()
        }
        render()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_MICROPHONE) return
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startMic()
        } else {
            Toast.makeText(this, "No microphone permission. You can still type your messages.", Toast.LENGTH_LONG).show()
            micDenied = true
            render()
        }
    }

    private fun renderTalk() {
        val list = transcript ?: return
        statusText?.text = Conversation.status.label + contextNote()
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

    // -------------------------------------------------------------------- live screen

    private fun prefs() = getSharedPreferences("ui", Context.MODE_PRIVATE)

    /** Switch between the live and the chat screen. The conversation is not touched. */
    private fun show(which: String) {
        if (mode == which) return
        input?.let { (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager).hideSoftInputFromWindow(it.windowToken, 0) }
        mode = which
        prefs().edit().putString(PREF_SCREEN, which).apply()
        render()
    }

    /** The name, with a link under it back to the project. */
    private fun title() = column().apply {
        addView(
            label("Chopstick", 20f, bold = true).apply {
                maxLines = 1
                ellipsize = android.text.TextUtils.TruncateAt.END
                includeFontPadding = false
            },
        )
        addView(
            label("GitHub \u2197", 12f, R.color.accent).apply {
                contentDescription = "Open the Chopstick project on GitHub"
                includeFontPadding = false
                gravity = Gravity.CENTER_VERTICAL
                getDrawable(R.drawable.ic_github)?.mutate()?.let { mark ->
                    mark.setTint(color(R.color.accent))
                    mark.setBounds(0, 0, dp(13), dp(13))
                    setCompoundDrawables(mark, null, null, null)
                    compoundDrawablePadding = dp(5)
                }
                setPadding(0, dp(3), dp(12), dp(3))
                setOnClickListener { openProject() }
            },
            lp(WRAP_CONTENT, WRAP_CONTENT),
        )
    }

    private fun openProject() {
        val page = android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse(PROJECT_URL))
        try {
            startActivity(page)
        } catch (e: android.content.ActivityNotFoundException) {
            android.widget.Toast.makeText(this, PROJECT_URL, android.widget.Toast.LENGTH_LONG).show()
        }
    }

    private fun switchButton(text: String, description: String, onClick: () -> Unit) = button(text, false).apply {
        contentDescription = description
        minWidth = 0
        minimumWidth = 0
        setPadding(dp(13), 0, dp(13), 0)
        setOnClickListener { onClick() }
    }

    /**
     * The speaker picker. Open, it lists the voices under their groups' headings, with their
     * gender; closed, it shows the chosen voice's name alone.
     */
    private fun voiceSpinner() = Spinner(this).apply {
        contentDescription = "Speaker"
        val rows = VoiceList.rows(this@MainActivity, Conversation.voices)
        adapter = object : android.widget.BaseAdapter() {
            override fun getCount() = rows.size

            override fun getItem(position: Int) = rows[position]

            override fun getItemId(position: Int) = position.toLong()

            override fun areAllItemsEnabled() = false

            override fun isEnabled(position: Int) = rows[position].name != null // headings cannot be chosen

            override fun getView(position: Int, convertView: View?, parent: ViewGroup?): View =
                label(rows[position].name ?: "", 16f).apply {
                    maxLines = 1
                    ellipsize = android.text.TextUtils.TruncateAt.END
                    setPadding(dp(8), dp(8), dp(4), dp(8))
                }

            // A Spinner allows one view type only, so headings and voices are built apart, not recycled.
            override fun getDropDownView(position: Int, convertView: View?, parent: ViewGroup?): View {
                val row = rows[position]
                return if (row.name == null) {
                    label(row.label, 12f, R.color.muted, bold = true).apply {
                        setPadding(dp(16), dp(14), dp(16), dp(4))
                        isAllCaps = true
                        letterSpacing = 0.08f
                    }
                } else {
                    label(row.label, 16f, if (row.name == Conversation.voice) R.color.accent else R.color.text).apply {
                        setPadding(dp(24), dp(11), dp(20), dp(11))
                        minWidth = dp(190)
                    }
                }
            }
        }
        setPopupBackgroundDrawable(pill(R.color.panel_high, 12))
        setSelection(rows.indexOfFirst { it.name == Conversation.voice }.coerceAtLeast(rows.indexOfFirst { it.name != null }.coerceAtLeast(0)))
        onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val name = rows[position].name ?: return
                if (name == Conversation.voice) return // also the call made when the picker is built
                Conversation.chooseVoice(name)
                prefs().edit().putString(PREF_VOICE, name).apply() // remembered for the next launch
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    private fun callButton(text: String, colorId: Int, textColorId: Int) = button(text, false).apply {
        textSize = 17f
        typeface = Typeface.DEFAULT_BOLD
        setTextColor(color(textColorId))
        background = pill(colorId, 29)
        minHeight = dp(58)
        minimumHeight = dp(58)
    }

    /**
     * The live screen: a call. An orb that shows who has the floor, the call's clock, one line of
     * status, a few lines of caption, and either "Start call" or "Mute" and "End call".
     */
    private fun buildLive() {
        val metrics = resources.displayMetrics
        val landscape = metrics.widthPixels > metrics.heightPixels
        val page = column()

        val top = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(10), dp(10), dp(10))
        }
        top.addView(title(), lp(0, WRAP_CONTENT, 1f))
        top.addView(voiceSpinner(), lp(dp(150), WRAP_CONTENT))
        top.addView(switchButton("Chat", "Switch to the chat screen") { show(CHAT) }, lp(WRAP_CONTENT, dp(44), left = 6))
        page.addView(top, lp(MATCH_PARENT, WRAP_CONTENT))

        val orbSize = if (landscape) {
            minOf(dp(210), (metrics.heightPixels * 0.5f).toInt())
        } else {
            minOf(dp(280), (metrics.widthPixels * 0.72f).toInt())
        }
        val orbView = OrbView(this).apply {
            isClickable = true
            isFocusable = true
            setOnClickListener { if (Call.active) toggleMute() else startCall() }
        }
        orb = orbView

        liveTimer = label("", 15f, R.color.muted).apply {
            gravity = Gravity.CENTER
            typeface = Typeface.MONOSPACE
            contentDescription = "Call time and context use"
        }
        liveStatus = label("", 20f, R.color.accent, bold = true).apply {
            gravity = Gravity.CENTER
            contentDescription = "Status"
        }
        liveCaption = label("", 17f, R.color.muted).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            setLineSpacing(0f, 1.2f)
            val lines = if (landscape) 3 else CAPTION_LINES
            minLines = lines
            maxLines = lines
            ellipsize = android.text.TextUtils.TruncateAt.END
            // The caption is cut to its last lines by its width, which is only known once laid out.
            addOnLayoutChangeListener { v, left, _, right, _, oldLeft, _, oldRight, _ ->
                if (right - left != oldRight - oldLeft) v.post { renderLive() }
            }
        }

        val controls = LinearLayout(this).apply { gravity = Gravity.CENTER }
        callButton = callButton("Start call", R.color.accent, R.color.bg).apply { setOnClickListener { startCall() } }
        muteButton = callButton("Mute", R.color.panel_high, R.color.text).apply { setOnClickListener { toggleMute() } }
        hangUpButton = callButton("End call", R.color.danger, R.color.bg).apply { setOnClickListener { endCall() } }
        controls.addView(callButton, lp(0, WRAP_CONTENT, 1f))
        controls.addView(muteButton, lp(0, WRAP_CONTENT, 1f))
        controls.addView(hangUpButton, lp(0, WRAP_CONTENT, 1f, left = 12))

        if (landscape) {
            // The orb on the left; the words and the buttons on the right.
            val row = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
            row.addView(
                FrameLayout(this).apply { addView(orbView, FrameLayout.LayoutParams(orbSize, orbSize, Gravity.CENTER)) },
                lp(0, WRAP_CONTENT, 1f),
            )
            val side = column(Gravity.CENTER_HORIZONTAL).apply { setPadding(dp(8), 0, dp(20), dp(8)) }
            side.addView(liveTimer, lp(MATCH_PARENT, WRAP_CONTENT))
            side.addView(liveStatus, lp(MATCH_PARENT, WRAP_CONTENT, top = 2))
            side.addView(liveCaption, lp(MATCH_PARENT, WRAP_CONTENT, top = 8))
            side.addView(controls, lp(MATCH_PARENT, WRAP_CONTENT, top = 12))
            row.addView(side, lp(0, WRAP_CONTENT, 1.2f))
            page.addView(row, lp(MATCH_PARENT, 0, 1f))
        } else {
            val middle = column(Gravity.CENTER).apply { setPadding(dp(24), 0, dp(24), 0) }
            middle.addView(orbView, lp(orbSize, orbSize))
            middle.addView(liveTimer, lp(MATCH_PARENT, WRAP_CONTENT, top = 6))
            middle.addView(liveStatus, lp(MATCH_PARENT, WRAP_CONTENT, top = 4))
            middle.addView(liveCaption, lp(MATCH_PARENT, WRAP_CONTENT, top = 12))
            page.addView(middle, lp(MATCH_PARENT, 0, 1f))
            controls.setPadding(dp(24), dp(12), dp(24), dp(28))
            page.addView(controls, lp(MATCH_PARENT, WRAP_CONTENT))
        }

        // On a short screen (landscape, split screen) the page scrolls instead of being cut off.
        val scroller = ScrollView(this).apply {
            isFillViewport = true
            addView(page, ViewGroup.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        }
        root.addView(scroller, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
    }

    /** Starts a call: opens the microphone, asking for the permission first if it is needed. */
    private fun startCall() {
        if (Call.active) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            startMic() // the call begins in renderLive, once the microphone is open
        } else {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_MICROPHONE)
        }
    }

    /** While muted the microphone is closed, so nothing is heard; the call and conversation go on. */
    private fun toggleMute() {
        if (!Call.active) return
        if (Conversation.micOn) {
            Call.muted = true
            Conversation.stopMic()
        } else {
            startMic()
        }
        render()
    }

    /** Ends the call: no more listening, no more reply, and the conversation is forgotten. */
    private fun endCall() {
        Call.end()
        Conversation.stopMic()
        if (Conversation.status == Conversation.Status.THINKING || Conversation.status == Conversation.Status.SPEAKING) {
            Conversation.stopSpeaking()
        }
        Conversation.newConversation()
        render()
    }

    private fun renderLive() {
        val orbView = orb ?: return
        // An open microphone is a call, however it was opened (here, or on the chat screen).
        if (Conversation.micOn && !Call.active) {
            Call.begin()
            Conversation.greet() // in a new conversation the model speaks first
        }
        val inCall = Call.active
        val status = Conversation.status
        val muted = inCall && !Conversation.micOn
        val replying = status == Conversation.Status.THINKING || status == Conversation.Status.SPEAKING

        orbView.mode = when (status) {
            Conversation.Status.THINKING -> OrbView.Mode.THINKING
            Conversation.Status.SPEAKING -> OrbView.Mode.SPEAKING
            Conversation.Status.HEARING -> OrbView.Mode.HEARING
            Conversation.Status.LISTENING -> OrbView.Mode.LISTENING
            Conversation.Status.IDLE -> OrbView.Mode.OFF
        }
        orbView.contentDescription = when {
            !inCall -> "Start call"
            muted -> "Unmute microphone"
            else -> "Mute microphone"
        }

        liveTimer?.apply {
            removeCallbacks(tick)
            visibility = if (inCall) View.VISIBLE else View.INVISIBLE
            if (inCall) tick.run()
        }
        liveStatus?.text = when {
            replying -> status.label
            muted -> "Muted"
            inCall -> status.label
            else -> ""
        }

        // The caption: the user's words while they speak; otherwise the end of the latest reply.
        val last = Conversation.bubbles.lastOrNull()
        val lastUser = Conversation.bubbles.lastOrNull { it.fromUser }
        var quiet = true // in the muted colour
        val words = when {
            Conversation.partial.isNotBlank() -> Conversation.partial
            !inCall && !replying && micDenied -> "The microphone permission is needed for a call. You can still type on the chat screen."
            !inCall && !replying && Call.lastMs >= 0 && last == null ->
                "Call ended after ${Call.clock(Call.lastMs)}. Start another whenever you like."
            !inCall && !replying && last == null -> "Start a call and just talk."
            last == null -> if (muted) "You're muted. It can't hear you." else "You're in a call. Just talk; it answers when you pause, and you can talk over it."
            // A reply with no text yet is still being prepared: keep showing what was asked.
            !last.fromUser && last.text.isEmpty() -> lastUser?.text ?: "•  •  •"
            else -> {
                quiet = last.fromUser
                last.text
            }
        }
        liveCaption?.let { caption ->
            val shown = tail(caption, words)
            if (caption.text.toString() != shown) caption.text = shown
            caption.setTextColor(color(if (quiet) R.color.muted else R.color.text))
        }

        callButton?.visibility = if (inCall) View.GONE else View.VISIBLE
        muteButton?.visibility = if (inCall) View.VISIBLE else View.GONE
        hangUpButton?.visibility = if (inCall) View.VISIBLE else View.GONE
        muteButton?.apply {
            text = if (muted) "Unmute" else "Mute"
            setTextColor(color(if (muted) R.color.bg else R.color.text))
            background = pill(if (muted) R.color.text else R.color.panel_high, 29)
        }
    }

    /** The last lines of [text] that fit the caption, so that a long reply shows its newest words. */
    private fun tail(caption: TextView, text: String): String {
        val width = caption.width - caption.paddingLeft - caption.paddingRight
        if (width <= 0 || text.length < 40) return text
        val layout = android.text.StaticLayout.Builder.obtain(text, 0, text.length, caption.paint, width)
            .setLineSpacing(0f, 1.2f)
            .build()
        val keep = caption.maxLines
        if (layout.lineCount <= keep) return text
        // The first kept line gives up its first word to the "…" that says there was more.
        val from = layout.getLineStart(layout.lineCount - keep)
        val space = text.indexOf(' ', from)
        return "… " + text.substring(if (space in from until layout.getLineEnd(layout.lineCount - keep)) space + 1 else from)
    }

    private companion object {
        // For demo recordings. Outlives the activity, so a rebuilt screen carries on recording.
        var frameTape: FrameTape? = null
        const val PROJECT_URL = "https://github.com/GiddyNaya/chopstick"
        const val LIVE = "live"
        const val CHAT = "chat"
        const val PREF_SCREEN = "screen"
        const val PREF_VOICE = "voice"
        const val CAPTION_LINES = 4
        const val REQUEST_MICROPHONE = 1
        const val REQUEST_NOTIFICATIONS = 2
    }
}
