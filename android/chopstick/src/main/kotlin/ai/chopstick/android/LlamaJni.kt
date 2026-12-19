package ai.chopstick.android

/**
 * The native side of [LlamaReasoner]: `libchopstick_llama.so`, built from
 * `src/main/cpp/chopstick_llama.cpp` with llama.cpp linked in statically.
 *
 * Text crosses JNI as UTF-8 bytes. Calls on one handle must not overlap, except [nativeCancel].
 */
internal object LlamaJni {
    const val OK = 0
    const val CANCELLED = 1
    const val ERR_CONTEXT_FULL = -1
    const val ERR_TOKENIZE = -2
    const val ERR_DECODE = -3
    const val ERR_ARGUMENT = -4

    /** Called from the thread that called [nativeGenerate]. */
    interface Callback {
        /** A piece of the reply as UTF-8 (whole characters). Return false to stop. */
        fun onToken(utf8: ByteArray): Boolean

        /** Polled between slices of the prompt and between tokens. */
        fun isCancelled(): Boolean
    }

    init {
        System.loadLibrary("chopstick_llama")
    }

    /** Load a GGUF file and create a context. Returns 0 on failure. */
    @JvmStatic
    external fun nativeLoad(pathUtf8: ByteArray, nCtx: Int, nThreads: Int, nThreadsBatch: Int, nGpuLayers: Int): Long

    @JvmStatic
    external fun nativeFree(handle: Long)

    /** Apply the model's own chat template. Null if it has none llama.cpp can apply. */
    @JvmStatic
    external fun nativeApplyTemplate(
        handle: Long,
        rolesUtf8: Array<ByteArray>,
        contentsUtf8: Array<ByteArray>,
        addAssistant: Boolean,
    ): ByteArray?

    /**
     * Continue the templated prompt, reusing the KV cache for the prefix it shares with the
     * previous call. Returns [OK], [CANCELLED] or an `ERR_` code.
     */
    @JvmStatic
    external fun nativeGenerate(
        handle: Long,
        promptUtf8: ByteArray,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        repeatPenalty: Float,
        callback: Callback,
    ): Int

    /** Stop the generation in progress, from any thread. */
    @JvmStatic
    external fun nativeCancel(handle: Long)

    /** Tokens held in the KV cache after the last call. */
    @JvmStatic
    external fun nativeCachedTokens(handle: Long): Int

    @JvmStatic
    external fun nativeContextSize(handle: Long): Int

    @JvmStatic
    external fun nativeSystemInfo(): ByteArray
}
