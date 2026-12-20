package ai.chopstick.android

import ai.chopstick.ChatMessage
import ai.chopstick.LlmConfig
import ai.chopstick.SerializedReasoner
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Reasoning with LFM2.5 1.2B Instruct (Q4_K_M GGUF) on llama.cpp, through the JNI layer in
 * `chopstick_llama.cpp`.
 *
 * llama.cpp runs one generation at a time per context; [SerializedReasoner] makes concurrent
 * conversations queue. The KV cache is reused for the prefix a prompt shares with the previous
 * one, so in a single conversation each turn only evaluates the new message. LFM2 cannot drop
 * the end of what is in its cache, so for a prompt that does not simply continue the last one
 * (a new conversation, a reply that was cut short) the native layer goes back to a snapshot of
 * the cache instead of reading the prompt again from the top.
 *
 * Differences from the Python reference (llama-cpp-python):
 *  - The chat template is applied by llama.cpp's built-in `llama_chat_apply_template`, not by a
 *    Jinja interpreter. For LFM2.5 that gives the same ChatML layout as its Jinja template.
 *  - Only the CPU backend is compiled in, so `n_gpu_layers` has no effect.
 */
class LlamaReasoner(cfg: LlmConfig, modelDir: File) : SerializedReasoner(cfg) {
    @Volatile
    private var handle: Long

    init {
        val path = File(modelDir, cfg.path)
        if (!path.isFile) throw FileNotFoundException("$path is missing")
        handle = LlamaJni.nativeLoad(
            path.absolutePath.toByteArray(Charsets.UTF_8),
            cfg.nCtx,
            cfg.nThreads,
            cfg.nThreadsBatch ?: cfg.nThreads,
            cfg.nGpuLayers,
        )
        check(handle != 0L) { "llama.cpp could not load $path" }
    }

    /** llama.cpp's description of the CPU features in use. */
    val systemInfo: String get() = String(LlamaJni.nativeSystemInfo(), Charsets.UTF_8)

    /** Tokens in the KV cache after the last reply (for tests and diagnostics). */
    val cachedTokens: Int get() = LlamaJni.nativeCachedTokens(open())

    override val contextTokens: Int get() = if (handle == 0L) 0 else cachedTokens

    /** The prompt llama.cpp is given for [messages], ending at the start of the reply. */
    fun prompt(messages: List<ChatMessage>): String = template(messages, true) ?: chatMlPrompt(messages)

    private fun template(messages: List<ChatMessage>, addAssistant: Boolean): String? {
        val roles = Array(messages.size) { messages[it].role.toByteArray(Charsets.UTF_8) }
        val contents = Array(messages.size) { messages[it].content.toByteArray(Charsets.UTF_8) }
        return LlamaJni.nativeApplyTemplate(open(), roles, contents, addAssistant)?.let { String(it, Charsets.UTF_8) }
    }

    /**
     * Read the system prompt before the first turn. It is read on its own first, with no reply
     * asked for: every conversation starts with exactly that, so for a model whose cache cannot
     * be cut back the native layer's snapshot of it is where each new conversation starts from.
     * The usual one-token reply to "Hello" then only adds the few tokens of the message.
     */
    override fun warmUp() {
        val system = template(messages(emptyList(), "Hello").take(1), false)
        if (system != null) {
            val nothing = object : LlamaJni.Callback {
                override fun onToken(utf8: ByteArray): Boolean = false

                override fun isCancelled(): Boolean = false
            }
            LlamaJni.nativeGenerate(
                open(), system.toByteArray(Charsets.UTF_8), 0,
                cfg.temperature.toFloat(), cfg.topP.toFloat(), cfg.repeatPenalty.toFloat(), nothing,
            )
        }
        stream(messages(emptyList(), "Hello"), null, 1) {}
    }

    override fun generate(
        messages: List<ChatMessage>,
        cancel: AtomicBoolean?,
        maxTokens: Int,
        onToken: (String) -> Unit,
    ) {
        val emit = onToken
        val callback = object : LlamaJni.Callback {
            override fun onToken(utf8: ByteArray): Boolean {
                emit(String(utf8, Charsets.UTF_8))
                return cancel?.get() != true
            }

            override fun isCancelled(): Boolean = cancel?.get() == true
        }
        // If the conversation has outgrown the context, drop its oldest turns and try again.
        var window = messages
        while (true) {
            val code = LlamaJni.nativeGenerate(
                open(),
                prompt(window).toByteArray(Charsets.UTF_8),
                maxTokens,
                cfg.temperature.toFloat(),
                cfg.topP.toFloat(),
                cfg.repeatPenalty.toFloat(),
                callback,
            )
            when (code) {
                LlamaJni.OK, LlamaJni.CANCELLED -> return
                LlamaJni.ERR_CONTEXT_FULL -> {
                    val system = window.takeWhile { it.role == "system" }
                    val rest = window.drop(system.size)
                    check(rest.size > 2) { "the prompt does not fit in n_ctx=${cfg.nCtx}" }
                    window = system + rest.drop(2)
                }
                else -> throw IllegalStateException("llama.cpp generation failed (code $code)")
            }
        }
    }

    /** Stop the generation in progress, from any thread (also in the middle of a decode). */
    fun cancel() {
        val h = handle
        if (h != 0L) LlamaJni.nativeCancel(h)
    }

    override fun close() {
        val h = handle
        handle = 0
        if (h != 0L) LlamaJni.nativeFree(h)
    }

    private fun open(): Long = handle.also { check(it != 0L) { "LlamaReasoner is closed" } }

    private companion object {
        /** ChatML, the layout of LFM2, for a GGUF without a template llama.cpp recognises. */
        fun chatMlPrompt(messages: List<ChatMessage>): String = buildString {
            for (m in messages) {
                append("<|im_start|>").append(m.role).append('\n')
                append(m.content.trim()).append("<|im_end|>\n")
            }
            append("<|im_start|>assistant\n")
        }
    }
}
