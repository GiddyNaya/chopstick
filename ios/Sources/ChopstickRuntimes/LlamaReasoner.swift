import ChopstickCore
import Foundation
import llama

/// Reasoning with Llama 3.2 1B Instruct (Q4_K_M GGUF) on llama.cpp. A port of
/// `chopstick/llm.py`, written against the llama.cpp C API (build b13400).
///
/// llama.cpp runs one generation at a time per context. Replies take a fraction
/// of a second to write, so concurrent conversations queue here.
public final class LlamaReasoner: Reasoner {
    private let config: ChopstickConfig.Llm
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let vocab: OpaquePointer
    private let template: String?
    private let busy = NSLock()
    /// The tokens currently in the context's memory, so the next prompt only
    /// evaluates what differs.
    private var cached: [llama_token] = []

    public init(config: ChopstickConfig.Llm, modelDirectory: URL) throws {
        let path = modelDirectory.appendingPathComponent(config.path).path
        guard FileManager.default.fileExists(atPath: path) else {
            throw ChopstickError("\(path) is missing")
        }
        self.config = config
        llama_log_set({ _, _, _ in }, nil)  // llama.cpp is chatty on stderr
        llama_backend_init()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = Int32(config.nGpuLayers)  // negative = all layers
        guard let model = llama_model_load_from_file(path, modelParams) else {
            throw ChopstickError("llama.cpp could not load \(path)")
        }
        var contextParams = llama_context_default_params()
        contextParams.n_ctx = UInt32(config.nCtx)
        contextParams.n_batch = 512
        contextParams.n_threads = Int32(config.nThreads)
        contextParams.n_threads_batch = Int32(config.nThreads)
        guard let context = llama_init_from_model(model, contextParams) else {
            llama_model_free(model)
            throw ChopstickError("llama.cpp could not create a context")
        }
        self.model = model
        self.context = context
        self.vocab = llama_model_get_vocab(model)
        self.template = llama_model_chat_template(model, nil).map { String(cString: $0) }
    }

    deinit {
        llama_free(context)
        llama_model_free(model)
    }

    /// Evaluate the system prompt once so the first real turn reuses its memory.
    public func warmUp() throws {
        try generate(
            messages: [
                ChatMessage(role: "system", content: config.systemPrompt),
                ChatMessage(role: "user", content: "Hello"),
            ], cancel: nil, maxTokens: 1, onToken: { _ in })
    }

    public func generate(
        messages: [ChatMessage], cancel: CancelFlag?, maxTokens: Int?, onToken: (String) -> Void
    ) throws {
        while !busy.try() {
            if cancel?.isSet == true { return }  // gave up waiting for another conversation's reply
            Thread.sleep(forTimeInterval: 0.02)
        }
        defer { busy.unlock() }

        let limit = maxTokens ?? config.maxTokens
        let prompt = try tokenize(try applyTemplate(messages))
        let room = Int(llama_n_ctx(context)) - limit
        guard prompt.count < room else {
            throw ChopstickError("the conversation (\(prompt.count) tokens) no longer fits the context")
        }

        // Keep what the memory already holds of this prompt, drop the rest.
        var keep = 0
        while keep < cached.count && keep < prompt.count && cached[keep] == prompt[keep] { keep += 1 }
        if keep == prompt.count { keep -= 1 }  // at least one token must be evaluated
        _ = llama_memory_seq_rm(llama_get_memory(context), 0, Int32(keep), -1)
        cached.removeSubrange(keep...)

        guard let batch = llama_batch_ext_init(context) else {
            throw ChopstickError("llama.cpp could not allocate a batch")
        }
        defer { llama_batch_ext_free(batch) }

        let batchSize = Int(llama_n_batch(context))
        var position = keep
        while position < prompt.count {
            if cancel?.isSet == true { return }
            let end = min(position + batchSize, prompt.count)
            try process(batch, Array(prompt[position..<end]), at: position, logitsOnLast: end == prompt.count)
            cached += prompt[position..<end]
            position = end
        }

        let sampler = makeSampler()
        defer { llama_sampler_free(sampler) }
        var pending = [UInt8]()  // bytes of a character split across tokens
        for _ in 0..<limit {
            if cancel?.isSet == true { break }
            let token = llama_sampler_sample(sampler, context, -1)
            if llama_vocab_is_eog(vocab, token) { break }
            pending += piece(of: token)
            if let text = String(validating: pending, as: UTF8.self), !text.isEmpty {
                onToken(text)
                pending.removeAll()
            }
            try process(batch, [token], at: cached.count, logitsOnLast: true)
            cached.append(token)
        }
    }

    // ------------------------------------------------------------- llama.cpp

    private func process(
        _ batch: OpaquePointer, _ tokens: [llama_token], at start: Int, logitsOnLast: Bool
    ) throws {
        llama_batch_ext_clear(batch)
        for (offset, token) in tokens.enumerated() {
            let index = llama_batch_ext_add_token(batch, 0, token)
            guard index >= 0 else { throw ChopstickError("llama.cpp batch is full (\(index))") }
            var position = llama_pos(start + offset)
            _ = llama_batch_ext_set_pos(batch, index, &position)
            if logitsOnLast && offset == tokens.count - 1 {
                _ = llama_batch_ext_set_output_logits(batch, index, true)
            }
        }
        let status = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
        guard status == 0 else { throw ChopstickError("llama.cpp failed to evaluate (\(status))") }
    }

    private func makeSampler() -> UnsafeMutablePointer<llama_sampler> {
        let chain = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        llama_sampler_chain_add(
            chain,
            llama_sampler_init_penalties(
                llama_vocab_n_tokens(vocab), 64, Float(config.repeatPenalty), 0, 0))
        // Narrow to the 40 likeliest tokens first (llama.cpp's usual default), so the
        // later steps do not sort the whole 128k-token vocabulary for every token.
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(40))
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(Float(config.topP), 1))
        llama_sampler_chain_add(chain, llama_sampler_init_temp(Float(config.temperature)))
        llama_sampler_chain_add(chain, llama_sampler_init_dist(UInt32.random(in: 0..<UInt32.max)))
        return chain
    }

    /// Format the conversation with the model's own chat template.
    private func applyTemplate(_ messages: [ChatMessage]) throws -> String {
        let roles = messages.map { strdup($0.role) }
        let contents = messages.map { strdup($0.content) }
        defer { (roles + contents).forEach { free($0) } }
        let chat = zip(roles, contents).map { llama_chat_message(role: $0, content: $1) }

        var buffer = [CChar](repeating: 0, count: messages.reduce(1024) { $0 + 2 * $1.content.utf8.count })
        var length = llama_chat_apply_template(template, chat, chat.count, true, &buffer, Int32(buffer.count))
        if length > Int32(buffer.count) {
            buffer = [CChar](repeating: 0, count: Int(length) + 1)
            length = llama_chat_apply_template(template, chat, chat.count, true, &buffer, Int32(buffer.count))
        }
        guard length >= 0 else { throw ChopstickError("llama.cpp does not know this model's chat template") }
        return String(decoding: buffer.prefix(Int(length)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    private func tokenize(_ text: String) throws -> [llama_token] {
        let utf8Count = Int32(text.utf8.count)
        var tokens = [llama_token](repeating: 0, count: Int(utf8Count) + 16)
        // add_special: the template has no BOS; parse_special: it does have header tokens.
        var count = llama_tokenize(vocab, text, utf8Count, &tokens, Int32(tokens.count), true, true)
        if count < 0 {
            tokens = [llama_token](repeating: 0, count: Int(-count))
            count = llama_tokenize(vocab, text, utf8Count, &tokens, Int32(tokens.count), true, true)
        }
        guard count >= 0 else { throw ChopstickError("llama.cpp could not tokenize the prompt") }
        return Array(tokens.prefix(Int(count)))
    }

    private func piece(of token: llama_token) -> [UInt8] {
        var buffer = [CChar](repeating: 0, count: 64)
        var length = llama_token_to_piece(vocab, token, &buffer, Int32(buffer.count), 0, false)
        if length < 0 {
            buffer = [CChar](repeating: 0, count: Int(-length))
            length = llama_token_to_piece(vocab, token, &buffer, Int32(buffer.count), 0, false)
        }
        return buffer.prefix(Int(max(0, length))).map { UInt8(bitPattern: $0) }
    }
}
