import ChopstickCore
import Foundation
import llama

/// Reasoning with LFM2.5 1.2B Instruct (Q4_K_M GGUF) on llama.cpp. A port of
/// `chopstick/llm.py`, written against the llama.cpp C API (build b13400).
///
/// llama.cpp runs one generation at a time per context. Replies take a fraction
/// of a second to write, so concurrent conversations queue here.
///
/// LFM2 and other hybrid models cannot drop the end of what is in their memory,
/// only all of it. For a prompt that does not simply continue the last one (a new
/// conversation, a reply that was cut short) the memory is put back from a
/// snapshot instead of reading the prompt again from the top.
public final class LlamaReasoner: Reasoner {
    /// The memory as it was after `tokens`, to go back to later.
    private struct Snapshot {
        let tokens: [llama_token]
        let state: [UInt8]
    }

    /// Snapshots kept: the first one (the prompt every conversation starts with)
    /// and the latest few.
    private static let maxSnapshots = 4

    private let config: ChopstickConfig.Llm
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let vocab: OpaquePointer
    private let template: String?
    private let busy = NSLock()
    /// The tokens currently in the context's memory, so the next prompt only
    /// evaluates what differs.
    private var cached: [llama_token] = []
    /// Whether the memory cannot drop the end of a sequence; found out with the
    /// first prompt (`probed`).
    private var noPartialRemoval = false
    private var probed = false
    private var snapshots: [Snapshot] = []  // shortest first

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

    /// Read the system prompt before the first turn. It is read on its own first,
    /// with no reply asked for: every conversation starts with exactly that, so for
    /// a model whose memory cannot be cut back the snapshot of it is where each new
    /// conversation starts from. The one-token reply to "Hello" then only adds the
    /// few tokens of the message.
    public func warmUp() throws {
        let system = ChatMessage(role: "system", content: config.systemPrompt)
        try write(after: try applyTemplate([system], addAssistant: false), limit: 0, cancel: nil, onToken: { _ in })
        try generate(
            messages: [system, ChatMessage(role: "user", content: "Hello")],
            cancel: nil, maxTokens: 1, onToken: { _ in })
    }

    public func generate(
        messages: [ChatMessage], cancel: CancelFlag?, maxTokens: Int?, onToken: (String) -> Void
    ) throws {
        try write(
            after: try applyTemplate(messages, addAssistant: true), limit: maxTokens ?? config.maxTokens,
            cancel: cancel, onToken: onToken)
    }

    /// Continue the templated prompt `text` by up to `limit` tokens.
    private func write(
        after text: String, limit: Int, cancel: CancelFlag?, onToken: (String) -> Void
    ) throws {
        while !busy.try() {
            if cancel?.isSet == true { return }  // gave up waiting for another conversation's reply
            Thread.sleep(forTimeInterval: 0.02)
        }
        defer { busy.unlock() }

        let prompt = try tokenize(text)
        let room = Int(llama_n_ctx(context)) - limit
        guard prompt.count < room else {
            throw ChopstickError("the conversation (\(prompt.count) tokens) no longer fits the context")
        }

        guard let batch = llama_batch_ext_init(context) else {
            throw ChopstickError("llama.cpp could not allocate a batch")
        }
        defer { llama_batch_ext_free(batch) }

        // Once, before anything is in the memory: find out with two tokens whether it
        // can drop the end of a sequence, so that the first prompt already leaves
        // snapshots where they are needed.
        if !probed && cached.isEmpty && prompt.count > 2 {
            probed = true
            try process(batch, Array(prompt[0..<2]), at: 0, logitsOnLast: false)
            if llama_memory_seq_rm(llama_get_memory(context), 0, 1, -1) {
                cached = [prompt[0]]
            } else {
                noPartialRemoval = true
                llama_memory_clear(llama_get_memory(context), true)
            }
        }

        // Keep what the memory already holds of this prompt, drop the rest.
        var keep = 0
        while keep < cached.count && keep < prompt.count && cached[keep] == prompt[keep] { keep += 1 }
        if keep == prompt.count { keep -= 1 }  // at least one token must be evaluated
        // Where this prompt leaves the cached one: worth a snapshot when evaluation
        // passes it, since a later prompt is likely to branch off there too.
        var branch = 0
        if keep < cached.count {
            if !noPartialRemoval && llama_memory_seq_rm(llama_get_memory(context), 0, Int32(keep), -1) {
                cached.removeSubrange(keep...)
            } else {
                noPartialRemoval = true
                branch = keep
                keep = restoreSnapshot(for: prompt)
                if branch <= keep { branch = 0 }
            }
        }

        let batchSize = Int(llama_n_batch(context))
        var position = keep
        while position < prompt.count {
            if cancel?.isSet == true { return }
            if position == branch && branch > 0 { takeSnapshot() }
            var end = min(position + batchSize, prompt.count)
            if position < branch && branch < end { end = branch }
            try process(batch, Array(prompt[position..<end]), at: position, logitsOnLast: end == prompt.count)
            cached += prompt[position..<end]
            position = end
        }
        // Before the reply is written: where the next prompt branches off if this
        // reply is cut short, and where it continues from if it is not.
        if noPartialRemoval { takeSnapshot() }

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

    // ------------------------------------------------------------- snapshots

    /// Remember the memory as it is now, i.e. after `cached`.
    private func takeSnapshot() {
        guard !cached.isEmpty, !snapshots.contains(where: { $0.tokens == cached }) else { return }
        var state = [UInt8](repeating: 0, count: llama_state_seq_get_size(context, 0))
        let written = llama_state_seq_get_data(context, &state, state.count, 0)
        guard written > 0 else { return }
        state.removeSubrange(written...)
        let at = snapshots.firstIndex { $0.tokens.count > cached.count } ?? snapshots.count
        snapshots.insert(Snapshot(tokens: cached, state: state), at: at)
        // When there are too many, the second shortest goes: the shortest is where
        // every conversation starts, the longest ones belong to the current one.
        if snapshots.count > Self.maxSnapshots { snapshots.remove(at: 1) }
    }

    /// Put the memory back to the longest snapshot `prompt` starts with, leaving at
    /// least one token of the prompt to evaluate. Returns how many tokens are then
    /// in the memory; 0 when none fits and the memory is empty.
    private func restoreSnapshot(for prompt: [llama_token]) -> Int {
        llama_memory_clear(llama_get_memory(context), true)
        cached.removeAll()
        for snapshot in snapshots.reversed() {
            let count = snapshot.tokens.count
            guard count < prompt.count, prompt.starts(with: snapshot.tokens) else { continue }
            if llama_state_seq_set_data(context, snapshot.state, snapshot.state.count, 0) == 0 {
                llama_memory_clear(llama_get_memory(context), true)
                continue
            }
            cached = snapshot.tokens
            return count
        }
        return 0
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
    private func applyTemplate(_ messages: [ChatMessage], addAssistant: Bool) throws -> String {
        let roles = messages.map { strdup($0.role) }
        let contents = messages.map { strdup($0.content) }
        defer { (roles + contents).forEach { free($0) } }
        let chat = zip(roles, contents).map { llama_chat_message(role: $0, content: $1) }

        var buffer = [CChar](repeating: 0, count: messages.reduce(1024) { $0 + 2 * $1.content.utf8.count })
        var length = llama_chat_apply_template(template, chat, chat.count, addAssistant, &buffer, Int32(buffer.count))
        if length > Int32(buffer.count) {
            buffer = [CChar](repeating: 0, count: Int(length) + 1)
            length = llama_chat_apply_template(template, chat, chat.count, addAssistant, &buffer, Int32(buffer.count))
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
