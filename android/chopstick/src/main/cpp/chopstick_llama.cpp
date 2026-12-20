// JNI layer between ai.chopstick.android.LlamaJni and llama.cpp's C API (include/llama.h).
//
// Written against llama.cpp tag b13465: llama_batch_ext + llama_process (llama_batch /
// llama_decode are deprecated there), llama_memory_* for the KV cache, llama_sampler_chain_*.
//
// One Engine = one model + one context + the tokens currently in the context's memory. Calls on
// one Engine must not overlap (the Kotlin side serializes them); cancel() may come from any
// thread.
//
// All text crosses JNI as UTF-8 byte arrays: JNI's own strings are "modified UTF-8", which
// breaks on characters outside the BMP.

#include <jni.h>

#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "llama.h"

#define TAG "chopstick-llama"
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

// Return codes of nativeGenerate; keep in step with LlamaJni.kt.
constexpr jint OK = 0;
constexpr jint CANCELLED = 1;
constexpr jint ERR_CONTEXT_FULL = -1; // the prompt leaves no room in n_ctx
constexpr jint ERR_TOKENIZE = -2;
constexpr jint ERR_DECODE = -3;
constexpr jint ERR_ARGUMENT = -4;

// How many prompt tokens are decoded between two checks of the cancel flag.
constexpr int32_t PROMPT_SLICE = 64;
// llama-cpp-python's defaults, which the Python reference runs with.
constexpr int32_t TOP_K = 40;
constexpr float MIN_P = 0.05f;
constexpr int32_t PENALTY_LAST_N = 64;
// Snapshots kept for a model whose memory cannot drop part of a sequence: the first one (the
// prompt every conversation starts with) and the latest few.
constexpr size_t MAX_SNAPSHOTS = 4;

// The state of the context's memory after `tokens`, to go back to later.
struct Snapshot {
    std::vector<llama_token> tokens;
    std::vector<uint8_t> state;
};

struct Engine {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    llama_batch_ext *batch = nullptr;
    // The tokens in the context's memory (sequence 0), in order: what the next call can reuse.
    std::vector<llama_token> cached;
    // Some models (LFM2 and other hybrid or recurrent ones) cannot drop the end of what is in
    // the memory, only all of it. For those, the memory is put back from a snapshot instead.
    bool no_partial_removal = false;
    bool probed = false; // whether that has been found out
    std::vector<Snapshot> snapshots; // shortest first
    std::atomic<bool> abort{false};
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
};

void log_callback(enum ggml_log_level level, const char *text, void *) {
    // Like verbose=False in llama-cpp-python: warnings and errors only.
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_write(ANDROID_LOG_ERROR, TAG, text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_write(ANDROID_LOG_WARN, TAG, text);
    }
}

bool abort_callback(void *data) {
    return static_cast<Engine *>(data)->abort.load(std::memory_order_relaxed);
}

std::string to_string(JNIEnv *env, jbyteArray bytes) {
    if (bytes == nullptr) return {};
    const jsize n = env->GetArrayLength(bytes);
    std::string out(static_cast<size_t>(n), '\0');
    if (n > 0) env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte *>(out.data()));
    return out;
}

jbyteArray to_bytes(JNIEnv *env, const std::string &s) {
    jbyteArray out = env->NewByteArray(static_cast<jsize>(s.size()));
    if (out != nullptr && !s.empty()) {
        env->SetByteArrayRegion(out, 0, static_cast<jsize>(s.size()),
                                reinterpret_cast<const jbyte *>(s.data()));
    }
    return out;
}

// The length of the longest prefix of `s` that does not end inside a UTF-8 sequence.
size_t complete_utf8_prefix(const std::string &s) {
    const size_t n = s.size();
    // Look back over at most 3 continuation bytes for the lead byte of the last sequence.
    for (size_t back = 1; back <= 4 && back <= n; back++) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return need > back ? n - back : n;
    }
    return n;
}

std::vector<llama_token> tokenize(const Engine *e, const std::string &text, bool &ok) {
    // The template writes the special tokens as text, so they are parsed; BOS is added by the
    // tokenizer when the model asks for one.
    std::vector<llama_token> tokens(text.size() + 16);
    int32_t n = llama_tokenize(e->vocab, text.data(), static_cast<int32_t>(text.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (n < 0 && n != INT32_MIN) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(e->vocab, text.data(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    }
    ok = n >= 0;
    tokens.resize(ok ? static_cast<size_t>(n) : 0);
    return tokens;
}

std::string piece(const Engine *e, llama_token token) {
    char buf[256];
    int32_t n = llama_token_to_piece(e->vocab, token, buf, sizeof(buf), 0, false);
    if (n >= 0) return std::string(buf, static_cast<size_t>(n));
    std::string big(static_cast<size_t>(-n), '\0');
    n = llama_token_to_piece(e->vocab, token, big.data(), static_cast<int32_t>(big.size()), 0, false);
    big.resize(n > 0 ? static_cast<size_t>(n) : 0);
    return big;
}

// Forget everything: after a failed or aborted decode the memory may hold part of a batch.
void forget(Engine *e) {
    llama_memory_clear(llama_get_memory(e->ctx), true);
    e->cached.clear();
}

// Remember the memory as it is now, i.e. after e->cached.
void take_snapshot(Engine *e) {
    if (e->cached.empty()) return;
    for (const Snapshot &s : e->snapshots) {
        if (s.tokens == e->cached) return;
    }
    Snapshot snap;
    snap.state.resize(llama_state_seq_get_size(e->ctx, 0));
    const size_t written = llama_state_seq_get_data(e->ctx, snap.state.data(), snap.state.size(), 0);
    if (written == 0) return;
    snap.state.resize(written);
    snap.tokens = e->cached;
    // Shortest first. When there are too many, the second shortest that is not the newest goes:
    // the shortest is where every conversation starts, the longest ones are the current one.
    const auto at = std::find_if(e->snapshots.begin(), e->snapshots.end(), [&](const Snapshot &s) {
        return s.tokens.size() > snap.tokens.size();
    });
    e->snapshots.insert(at, std::move(snap));
    if (e->snapshots.size() > MAX_SNAPSHOTS) e->snapshots.erase(e->snapshots.begin() + 1);
}

// Put the memory back to the longest snapshot that `prompt` starts with, leaving at least one
// token of the prompt to decode. Returns how many tokens are then in the memory (0 = none fit,
// and the memory is empty).
size_t restore_snapshot(Engine *e, const std::vector<llama_token> &prompt) {
    forget(e);
    // A snapshot that no longer matches a longer one of the same conversation is of no use
    // again, but one of an earlier point always is; nothing is dropped here.
    for (auto it = e->snapshots.rbegin(); it != e->snapshots.rend(); ++it) {
        const size_t n = it->tokens.size();
        if (n >= prompt.size() || !std::equal(it->tokens.begin(), it->tokens.end(), prompt.begin())) {
            continue;
        }
        if (llama_state_seq_set_data(e->ctx, it->state.data(), it->state.size(), 0) == 0) {
            LOGW("a snapshot of %zu tokens could not be restored", n);
            forget(e);
            continue;
        }
        e->cached = it->tokens;
        return n;
    }
    return 0;
}

// Decode tokens[from, to) at positions from.., asking for logits after the last one when
// `logits_last`. Appends to e->cached. Returns llama_process's code.
int32_t decode(Engine *e, const std::vector<llama_token> &tokens, size_t from, size_t to,
               bool logits_last) {
    size_t i = from;
    while (i < to) {
        const size_t end = std::min(to, i + static_cast<size_t>(e->n_batch));
        llama_batch_ext_clear(e->batch);
        for (size_t j = i; j < end; j++) {
            const int32_t idx = llama_batch_ext_add_token(e->batch, 0, tokens[j]);
            if (idx < 0) return -1;
            const llama_pos pos = static_cast<llama_pos>(j);
            llama_batch_ext_set_pos(e->batch, idx, &pos);
            if (logits_last && j + 1 == to) llama_batch_ext_set_output_logits(e->batch, idx, true);
        }
        const int32_t rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
        if (rc != 0) return rc;
        e->cached.insert(e->cached.end(), tokens.begin() + static_cast<std::ptrdiff_t>(i),
                         tokens.begin() + static_cast<std::ptrdiff_t>(end));
        i = end;
    }
    return 0;
}

llama_sampler *make_sampler(const Engine *e, float temperature, float top_p, float repeat_penalty) {
    llama_sampler *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_penalties(
        llama_vocab_n_tokens(e->vocab), PENALTY_LAST_N, repeat_penalty, 0.0f, 0.0f));
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(TOP_K));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(MIN_P, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    return chain;
}

void free_engine(Engine *e) {
    if (e == nullptr) return;
    if (e->batch != nullptr) llama_batch_ext_free(e->batch);
    if (e->ctx != nullptr) llama_free(e->ctx);
    if (e->model != nullptr) llama_model_free(e->model);
    delete e;
}

} // namespace

extern "C" {

// Load a GGUF model and create one context. Returns a handle, or 0 on failure.
JNIEXPORT jlong JNICALL
Java_ai_chopstick_android_LlamaJni_nativeLoad(JNIEnv *env, jclass, jbyteArray jpath, jint n_ctx,
                                              jint n_threads, jint n_threads_batch,
                                              jint n_gpu_layers) {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(log_callback, nullptr);
        llama_backend_init();
    });

    const std::string path = to_string(env, jpath);
    auto *e = new Engine();

    llama_model_params mparams = llama_model_default_params();
    // Only the CPU backend is compiled in, so this has no effect unless the build adds one.
    mparams.n_gpu_layers = n_gpu_layers;
    e->model = llama_model_load_from_file(path.c_str(), mparams);
    if (e->model == nullptr) {
        LOGE("could not load %s", path.c_str());
        free_engine(e);
        return 0;
    }
    e->vocab = llama_model_get_vocab(e->model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(std::min<jint>(n_ctx, 512));
    cparams.n_ubatch = cparams.n_batch;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads_batch > 0 ? n_threads_batch : n_threads;
    cparams.no_perf = true;
    cparams.abort_callback = abort_callback;
    cparams.abort_callback_data = e;
    e->ctx = llama_init_from_model(e->model, cparams);
    if (e->ctx == nullptr) {
        LOGE("could not create a context for %s", path.c_str());
        free_engine(e);
        return 0;
    }
    e->n_ctx = static_cast<int32_t>(llama_n_ctx(e->ctx));
    e->n_batch = static_cast<int32_t>(llama_n_batch(e->ctx));
    e->batch = llama_batch_ext_init(e->ctx);
    return reinterpret_cast<jlong>(e);
}

JNIEXPORT void JNICALL
Java_ai_chopstick_android_LlamaJni_nativeFree(JNIEnv *, jclass, jlong handle) {
    free_engine(reinterpret_cast<Engine *>(handle));
}

// Format role/content messages with the chat template stored in the model (GGUF metadata
// tokenizer.chat_template), ending with the start of an assistant message when `add_assistant`.
// Returns the prompt as UTF-8, or null when the model has no template or llama.cpp's
// llama_chat_apply_template() does not know it.
JNIEXPORT jbyteArray JNICALL
Java_ai_chopstick_android_LlamaJni_nativeApplyTemplate(JNIEnv *env, jclass, jlong handle,
                                                       jobjectArray jroles, jobjectArray jcontents,
                                                       jboolean add_assistant) {
    auto *e = reinterpret_cast<Engine *>(handle);
    if (e == nullptr || jroles == nullptr || jcontents == nullptr) return nullptr;
    const char *tmpl = llama_model_chat_template(e->model, nullptr);
    if (tmpl == nullptr) return nullptr;

    const jsize n = env->GetArrayLength(jroles);
    if (env->GetArrayLength(jcontents) != n) return nullptr;
    std::vector<std::string> roles, contents;
    roles.reserve(static_cast<size_t>(n));
    contents.reserve(static_cast<size_t>(n));
    size_t total = 0;
    for (jsize i = 0; i < n; i++) {
        auto role = static_cast<jbyteArray>(env->GetObjectArrayElement(jroles, i));
        auto content = static_cast<jbyteArray>(env->GetObjectArrayElement(jcontents, i));
        roles.push_back(to_string(env, role));
        contents.push_back(to_string(env, content));
        total += roles.back().size() + contents.back().size();
        env->DeleteLocalRef(role);
        env->DeleteLocalRef(content);
    }
    std::vector<llama_chat_message> chat(static_cast<size_t>(n));
    for (size_t i = 0; i < chat.size(); i++) {
        chat[i].role = roles[i].c_str();
        chat[i].content = contents[i].c_str();
    }

    std::string out(2 * total + 256, '\0');
    int32_t len = llama_chat_apply_template(tmpl, chat.data(), chat.size(), add_assistant == JNI_TRUE,
                                            out.data(), static_cast<int32_t>(out.size()));
    if (len > static_cast<int32_t>(out.size())) {
        out.resize(static_cast<size_t>(len));
        len = llama_chat_apply_template(tmpl, chat.data(), chat.size(), add_assistant == JNI_TRUE,
                                        out.data(), static_cast<int32_t>(out.size()));
    }
    if (len < 0) return nullptr;
    out.resize(static_cast<size_t>(len));
    return to_bytes(env, out);
}

// Continue `prompt` (UTF-8, already templated) by up to max_tokens tokens.
//
// KV-cache prefix reuse: the prompt is tokenized and compared with the tokens already in the
// context's memory; the common prefix is kept, the rest is removed from the memory, and only the
// new suffix is decoded. In one conversation each turn therefore only evaluates the new message.
//
// `callback` is an ai.chopstick.android.LlamaJni.Callback:
//   boolean onToken(byte[] utf8)  - a piece of text (whole UTF-8 characters); false stops
//   boolean isCancelled()         - polled between prompt slices and between tokens
//
// Returns OK, CANCELLED or an ERR_ code.
JNIEXPORT jint JNICALL
Java_ai_chopstick_android_LlamaJni_nativeGenerate(JNIEnv *env, jclass, jlong handle,
                                                  jbyteArray jprompt, jint max_tokens,
                                                  jfloat temperature, jfloat top_p,
                                                  jfloat repeat_penalty, jobject callback) {
    auto *e = reinterpret_cast<Engine *>(handle);
    if (e == nullptr || callback == nullptr) return ERR_ARGUMENT;
    jclass cls = env->GetObjectClass(callback);
    const jmethodID on_token = env->GetMethodID(cls, "onToken", "([B)Z");
    const jmethodID is_cancelled = env->GetMethodID(cls, "isCancelled", "()Z");
    if (on_token == nullptr || is_cancelled == nullptr) return ERR_ARGUMENT;
    e->abort.store(false);

    const auto cancelled = [&] {
        if (e->abort.load()) return true;
        const jboolean c = env->CallBooleanMethod(callback, is_cancelled);
        return env->ExceptionCheck() == JNI_TRUE || c == JNI_TRUE;
    };

    bool ok = false;
    const std::vector<llama_token> prompt = tokenize(e, to_string(env, jprompt), ok);
    if (!ok || prompt.empty()) return ERR_TOKENIZE;
    const int32_t n_prompt = static_cast<int32_t>(prompt.size());
    if (n_prompt >= e->n_ctx) return ERR_CONTEXT_FULL;
    max_tokens = std::min<jint>(max_tokens, e->n_ctx - n_prompt);

    // Once, before anything is in the memory: find out with two tokens whether it can drop the
    // end of a sequence, so that the first prompt already leaves snapshots where they are needed.
    if (!e->probed && e->cached.empty() && prompt.size() > 2) {
        e->probed = true;
        if (decode(e, prompt, 0, 2, false) != 0) {
            forget(e);
        } else if (llama_memory_seq_rm(llama_get_memory(e->ctx), 0, 1, -1)) {
            e->cached.resize(1);
        } else {
            e->no_partial_removal = true;
            forget(e);
        }
    }

    // The common prefix of what is cached and what is asked for. At least one token is decoded
    // again, so that there are logits to sample from.
    size_t keep = 0;
    const size_t limit = std::min(e->cached.size(), prompt.size() - 1);
    while (keep < limit && e->cached[keep] == prompt[keep]) keep++;
    // Where this prompt leaves the cached one: worth a snapshot when decoding passes it, since a
    // later prompt is likely to branch off there too (the start of every conversation).
    size_t branch = 0;
    if (keep < e->cached.size()) {
        if (!e->no_partial_removal &&
            llama_memory_seq_rm(llama_get_memory(e->ctx), 0, static_cast<llama_pos>(keep), -1)) {
            e->cached.resize(keep);
        } else {
            // This memory cannot drop the end of a sequence: go back to a snapshot instead.
            e->no_partial_removal = true;
            branch = keep;
            keep = restore_snapshot(e, prompt);
            if (branch <= keep) branch = 0;
        }
    }

    // The new part of the prompt, in slices so that a cancel is noticed.
    for (size_t at = keep; at < prompt.size();) {
        if (cancelled()) return CANCELLED;
        size_t end = std::min(prompt.size(), at + static_cast<size_t>(PROMPT_SLICE));
        if (at < branch && branch < end) end = branch;
        if (at == branch && branch > 0) take_snapshot(e);
        const int32_t rc = decode(e, prompt, at, end, end == prompt.size());
        if (rc != 0) {
            forget(e);
            if (rc == 2) return CANCELLED; // aborted from cancel()
            LOGE("llama_process failed on the prompt: %d", rc);
            return rc == 1 ? ERR_CONTEXT_FULL : ERR_DECODE;
        }
        at = end;
    }

    // Before the reply is written: where the next prompt branches off if this reply is cut
    // short, and where it continues from if it is not.
    if (e->no_partial_removal) take_snapshot(e);

    llama_sampler *sampler = make_sampler(e, temperature, top_p, repeat_penalty);
    // The repeat penalty looks at the last tokens of the prompt too, as llama-cpp-python's does.
    for (size_t i = prompt.size() > PENALTY_LAST_N ? prompt.size() - PENALTY_LAST_N : 0;
         i < prompt.size(); i++) {
        llama_sampler_accept(sampler, prompt[i]);
    }

    jint result = OK;
    std::string pending; // bytes of a character that is not complete yet
    for (jint n = 0; n < max_tokens; n++) {
        if (cancelled()) {
            result = CANCELLED;
            break;
        }
        const llama_token token = llama_sampler_sample(sampler, e->ctx, -1);
        if (llama_vocab_is_eog(e->vocab, token)) break;

        pending += piece(e, token);
        const size_t whole = complete_utf8_prefix(pending);
        if (whole > 0) {
            jbyteArray bytes = to_bytes(env, pending.substr(0, whole));
            pending.erase(0, whole);
            const jboolean more = env->CallBooleanMethod(callback, on_token, bytes);
            env->DeleteLocalRef(bytes);
            if (env->ExceptionCheck() == JNI_TRUE) {
                result = CANCELLED; // the exception is rethrown when this call returns to Java
                break;
            }
            if (more != JNI_TRUE) {
                result = CANCELLED;
                break;
            }
        }
        if (n + 1 == max_tokens) break; // nothing will be sampled after this token

        // Feed the token back. Its position is the number of tokens in the memory.
        std::vector<llama_token> &all = e->cached;
        llama_batch_ext_clear(e->batch);
        const int32_t idx = llama_batch_ext_add_token(e->batch, 0, token);
        const llama_pos pos = static_cast<llama_pos>(all.size());
        int32_t rc = idx < 0 ? -1 : 0;
        if (rc == 0) {
            llama_batch_ext_set_pos(e->batch, idx, &pos);
            llama_batch_ext_set_output_logits(e->batch, idx, true);
            rc = llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
        }
        if (rc != 0) {
            forget(e);
            if (rc == 2) {
                result = CANCELLED;
            } else {
                LOGE("llama_process failed on a generated token: %d", rc);
                result = rc == 1 ? ERR_CONTEXT_FULL : ERR_DECODE;
            }
            break;
        }
        all.push_back(token);
    }
    llama_sampler_free(sampler);
    return result;
}

// Make the generation in progress on this handle stop as soon as it can, also in the middle of
// a decode (CPU backend). Safe from any thread. The next nativeGenerate clears it.
JNIEXPORT void JNICALL
Java_ai_chopstick_android_LlamaJni_nativeCancel(JNIEnv *, jclass, jlong handle) {
    auto *e = reinterpret_cast<Engine *>(handle);
    if (e != nullptr) e->abort.store(true);
}

// How many tokens are in the context's memory, i.e. can be reused as a prefix.
JNIEXPORT jint JNICALL
Java_ai_chopstick_android_LlamaJni_nativeCachedTokens(JNIEnv *, jclass, jlong handle) {
    auto *e = reinterpret_cast<Engine *>(handle);
    return e == nullptr ? 0 : static_cast<jint>(e->cached.size());
}

JNIEXPORT jint JNICALL
Java_ai_chopstick_android_LlamaJni_nativeContextSize(JNIEnv *, jclass, jlong handle) {
    auto *e = reinterpret_cast<Engine *>(handle);
    return e == nullptr ? 0 : e->n_ctx;
}

JNIEXPORT jbyteArray JNICALL
Java_ai_chopstick_android_LlamaJni_nativeSystemInfo(JNIEnv *env, jclass) {
    return to_bytes(env, llama_print_system_info());
}

} // extern "C"
