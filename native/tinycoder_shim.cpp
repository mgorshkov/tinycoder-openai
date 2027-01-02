/*
 ⚡ TinyCoder AI

 Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
*/

/*
 * tinycoder_shim.cpp — implementation of the C ABI over tinycoder-inference.
 *
 * Compiled as C++20 and linked against the tinycoder_core static library.
 * All exceptions are caught at the boundary and converted to error codes so an
 * engine failure can never unwind into the Go runtime.
 */

#include "tinycoder_shim.h"

#include "Model.hpp"
#include "ModelConfig.hpp"
#include "ThreadPool.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <new>
#include <string>
#include <vector>

#ifdef USE_CUDA
// The engine keeps its CUDA stream / cuBLAS handle in thread-local storage
// (tinycoder-inference: `inline thread_local cudaStream_t g_stream`), so a
// forward only runs on a thread that initialised them first -- otherwise
// GPUModel::forward refuses with "GPU forward on a thread with no CUDA stream"
// and the request silently falls back to the CPU path (host K/V cache). The
// engine exposes the per-thread initialiser as tinycoder::gpu::ensureThreadCuda()
// (defined with external linkage in tinycoder_core, which this bridge links).
//
// Declared here instead of via the engine's public GPU header on purpose:
// tinycoder_core exposes the CUDA include directories as PRIVATE, so the CUDA
// headers are not on this target's include path. ensureThreadCuda() takes and
// returns no CUDA types, so a plain declaration is enough.
namespace tinycoder::gpu {
    bool ensureThreadCuda();
}
#endif

namespace {

// Per-thread last-error storage; the Go side reads it immediately after a
// failed call on the same OS thread.
thread_local std::string g_lastError;

void setError(const std::string &msg) {
    g_lastError = msg;
}

void clearError() {
    g_lastError.clear();
}

// Per-thread cooperative-abort state for the current tc_engine_generate call
// on this OS thread. The abort predicate is invoked between per-layer /
// per-block units of work from the generate thread (the token callback runs on
// the same thread), so thread_local is sufficient and lock-free.
thread_local tc_abort_cb g_abortCb = nullptr;
thread_local uintptr_t g_abortUser = 0;
thread_local bool g_aborted = false;

inline bool abortRequested() {
    if (g_aborted) {
        return true;
    }
    if (g_abortCb != nullptr && g_abortCb(g_abortUser) != 0) {
        g_aborted = true;
        return true;
    }
    return false;
}

#ifdef USE_CUDA
// Initialise THIS thread's CUDA stream + cuBLAS handle. The engine keeps them in
// thread-local state and its forward refuses to run on a thread that never
// initialised them, so this is exactly the call its own error message asks for
// ("call cudaSetDevice() then ensureThreadCuda()"). It is idempotent per thread
// (a thread_local std::once_flag inside the engine), so calling it before every
// load/generate is cheap. Not fatal: if it fails the engine falls back to the
// CPU path on its own, and the message explains why offload is inactive.
void ensureThreadCudaForCall() {
    if (tinycoder::gpu::ensureThreadCuda()) {
        return;
    }
    std::cerr << "[TinyCoder] CUDA init on this thread failed; requests served "
                 "on it will use the CPU path" << std::endl;
}
#endif

// Copies src into dst (capacity cap), truncating and always NUL-terminating.
void copyOut(const std::string &src, char *dst, int cap) {
    if (dst == nullptr || cap <= 0) {
        return;
    }
    const size_t n = src.size() < static_cast<size_t>(cap - 1)
                             ? src.size()
                             : static_cast<size_t>(cap - 1);
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

struct CallbackCtx {
    tc_token_cb cb = nullptr;
    uintptr_t user = 0;
    int count = 0;
    bool stopped = false;
};

}  // namespace

extern "C" {

tc_engine_t tc_engine_new(void) {
    clearError();
    try {
        return static_cast<tc_engine_t>(new tinycoder::Model());
    } catch (const std::exception &e) {
        setError(e.what());
        return nullptr;
    } catch (...) {
        setError("unknown exception during construction");
        return nullptr;
    }
}

int tc_abi_version(void) {
    return TC_ABI_VERSION;
}

const char *tc_last_error(void) {
    return g_lastError.c_str();
}

int tc_engine_load(tc_engine_t engine, const char *model_path, int n_threads,
                   int max_seq_len) {
    clearError();
    if (engine == nullptr) {
        setError("null engine handle");
        return 1;
    }
    if (model_path == nullptr || model_path[0] == '\0') {
        setError("empty model path");
        return 1;
    }
    #ifdef USE_CUDA
       // The (possibly eager) GPU upload below runs on this thread; initialise its
       // CUDA state first so a later forward on the same thread finds it ready.
       ensureThreadCudaForCall();
   #endif
    auto *model = static_cast<tinycoder::Model *>(engine);
    try {
        auto &cfg = const_cast<tinycoder::ModelConfig &>(model->config());
        if (n_threads > 0) {
            cfg.nThreads = static_cast<uint32_t>(n_threads);
        }
        if (max_seq_len > 0) {
            cfg.maxSeqLen = static_cast<uint32_t>(max_seq_len);
        }
        std::string err;
        if (!model->load(std::string(model_path), &err, nullptr)) {
            setError(err.empty() ? "model load failed" : err);
            return 1;
        }

#ifdef USE_CUDA
        // Eager GPU offload: upload the (possibly partial) dense-offload weights
        // now so the first request does not pay a multi-second/multi-GB upload
        // stall, and an offload that does not fit is reported at load time
        // (falling back to CPU) instead of surfacing as a slow or failed first
        // token. Dedicated resident engines (Inkling, Muse-Glimmer) have no
        // dense upload; they report ready here and build on the first forward.
        // TINYCODER_GPU_EAGER=0 disables the eager upload.
        const char *eager = std::getenv("TINYCODER_GPU_EAGER");
        if (eager == nullptr || eager[0] != '0') {
            std::string gerr;
            if (model->gpuUploadIfEnabled(&gerr)) {
                const uint32_t gpuLayers = model->gpuNGpuLayers();
                if (gpuLayers > 0) {
                    std::cout << "[TinyCoder] GPU offload active: " << gpuLayers
                              << " layer(s) resident on device" << std::endl;
                } else {
                    std::cout << "[TinyCoder] GPU offload path ready (dedicated "
                                 "resident engine; built on first forward)"
                              << std::endl;
                }
            } else if (!gerr.empty()) {
                std::cout << "[TinyCoder] GPU offload inactive (CPU path): "
                          << gerr << std::endl;
            }
        }
#endif
        return 0;
    } catch (const std::exception &e) {
        setError(e.what());
        return 1;
    } catch (...) {
        setError("unknown exception during load");
        return 1;
    }
}

int tc_engine_unload(tc_engine_t engine) {
    clearError();
    if (engine == nullptr) {
        return 0;
    }
    try {
        delete static_cast<tinycoder::Model *>(engine);
        return 0;
    } catch (const std::exception &e) {
        setError(e.what());
        return 1;
    } catch (...) {
        setError("unknown exception during unload");
        return 1;
    }
}

void tc_engine_info(tc_engine_t engine, char *name, int name_cap,
                    char *architecture, int arch_cap, int *vocab_size,
                    int *num_layers, int *hidden_size, int *num_heads,
                    int *num_kv_heads, int *max_seq_len) {
    clearError();
    if (engine == nullptr) {
        return;
    }
    auto *model = static_cast<tinycoder::Model *>(engine);
    const tinycoder::ModelConfig &cfg = model->config();
    copyOut(cfg.modelName, name, name_cap);
    copyOut(cfg.architecture, architecture, arch_cap);
    if (vocab_size) *vocab_size = static_cast<int>(cfg.vocabSize);
    if (num_layers) *num_layers = static_cast<int>(cfg.numLayers);
    if (hidden_size) *hidden_size = static_cast<int>(cfg.hiddenSize);
    if (num_heads) *num_heads = static_cast<int>(cfg.numAttentionHeads);
    if (num_kv_heads) *num_kv_heads = static_cast<int>(cfg.numKVHeads);
    if (max_seq_len) *max_seq_len = static_cast<int>(cfg.maxSeqLen);
}

int tc_engine_format_chat(tc_engine_t engine, const char *const *roles,
                          const char *const *contents, int count,
                          int add_generation_prompt, char *out, int cap) {
    clearError();
    if (engine == nullptr) {
        setError("null engine handle");
        return -1;
    }
    try {
        auto *model = static_cast<tinycoder::Model *>(engine);
        std::vector<std::pair<std::string, std::string>> messages;
        messages.reserve(static_cast<size_t>(count > 0 ? count : 0));
        for (int i = 0; i < count; ++i) {
            const char *r = (roles && roles[i]) ? roles[i] : "user";
            const char *c = (contents && contents[i]) ? contents[i] : "";
            messages.emplace_back(std::string(r), std::string(c));
        }
        const std::string rendered =
                model->formatChat(messages, add_generation_prompt != 0);
        copyOut(rendered, out, cap);
        return static_cast<int>(rendered.size());
    } catch (const std::exception &e) {
        setError(e.what());
        return -1;
    } catch (...) {
        setError("unknown exception during format_chat");
        return -1;
    }
}

int tc_engine_tokenize(tc_engine_t engine, const char *text, int32_t *out,
                       int cap) {
    clearError();
    if (engine == nullptr) {
        setError("null engine handle");
        return -1;
    }
    try {
        auto *model = static_cast<tinycoder::Model *>(engine);
        const std::vector<int32_t> tokens =
                model->tokenize(text == nullptr ? "" : text);
        const int n = static_cast<int>(tokens.size());
        const int m = n < cap ? n : cap;
        for (int i = 0; i < m; ++i) {
            out[i] = tokens[static_cast<size_t>(i)];
        }
        return n;
    } catch (const std::exception &e) {
        setError(e.what());
        return -1;
    } catch (...) {
        setError("unknown exception during tokenize");
        return -1;
    }
}

int tc_engine_set_threads(tc_engine_t engine, int n_threads) {
    clearError();
    (void) engine;
    try {
        // Kept for ABI compatibility. Models now own their thread pools (created
        // in Model::load from the n_threads passed to tc_engine_load), so this
        // only sizes the process-wide fallback instance used when no pool is
        // bound to the calling thread (bench, unit tests). The Go server does not
        // call it any more.
        auto &pool = tinycoder::ThreadPool::instance();
        if (!pool.isInitialized()) {
            if (n_threads > 0) {
                pool.setAffinityEnabled(false);
                pool.initialize(static_cast<size_t>(n_threads));
            } else {
                pool.initialize(tinycoder::ThreadPool::recommendedThreadCount());
            }
        }
        return 0;
    } catch (const std::exception &e) {
        setError(e.what());
        return 1;
    } catch (...) {
        setError("unknown exception during set_threads");
        return 1;
    }
}

int tc_engine_clear_kv(tc_engine_t engine) {
    clearError();
    if (engine == nullptr) {
        return 0;
    }
    try {
        static_cast<tinycoder::Model *>(engine)->clearKVCache();
        return 0;
    } catch (const std::exception &e) {
        setError(e.what());
        return 1;
    } catch (...) {
        setError("unknown exception during clear_kv");
        return 1;
    }
}

void tc_engine_last_generate_status(tc_engine_t engine, int *reason,
                                    char *message, int message_cap) {
    // Do not clear the shim error here: tc_engine_generate's catch stores the
    // C++ exception text in it and Go reads it as the fallback message when the
    // model did not record an error of its own.
    if (engine == nullptr) {
        if (reason) *reason = TC_STOP_ERROR;
        if (message && message_cap > 0) message[0] = '\0';
        return;
    }
    auto *model = static_cast<tinycoder::Model *>(engine);
    if (reason) *reason = static_cast<int>(model->lastGenerateStatus());
    if (message) copyOut(model->lastGenerateError(), message, message_cap);
}

int tc_engine_generate(tc_engine_t engine, const char *prompt, int max_tokens,
                       float temperature, float top_p, float top_k,
                       float repeat_penalty, int repeat_last_n, uint32_t seed,
                       tc_token_cb cb, tc_abort_cb abort_cb, uintptr_t user) {
    clearError();
    if (engine == nullptr) {
        setError("null engine handle");
        return -1;
    }
   #ifdef USE_CUDA
      // The forward runs on THIS thread, and the engine's CUDA stream + cuBLAS
      // handle are thread-local. Initialise them here so a forward served by a
      // thread other than the one that loaded the model does not fail with
      // "GPU forward on a thread with no CUDA stream" and silently fall back to
      // the CPU path (host K/V cache).
      ensureThreadCudaForCall();
  #endif
    auto *model = static_cast<tinycoder::Model *>(engine);
    try {
        tinycoder::InferenceParams params;
        if (max_tokens > 0) params.maxTokens = max_tokens;
        params.temperature = temperature;
        params.topP = top_p;
        params.topK = top_k;
        params.repeatPenalty = repeat_penalty;
        params.repeatLastN = repeat_last_n;
        params.seed = seed;

        CallbackCtx ctx;
        ctx.cb = cb;
        ctx.user = user;

        // Arm the per-thread abort predicate the engine polls inside its
        // per-layer / per-block loop, and always clear it on the way out.
        g_abortCb = abort_cb;
        g_abortUser = user;
        g_aborted = false;
        struct AbortReset {
            ~AbortReset() {
                g_abortCb = nullptr;
                g_abortUser = 0;
                g_aborted = false;
            }
        } abortReset;
        (void) abortReset;

        // Note: stop is cooperative. Model::generate clears the KV cache at
        // entry, so serializing requests per model (the load manager does this)
        // is sufficient for correctness.
        auto callback = [&ctx](int32_t tokenId, const std::string &text) -> bool {
            ctx.count++;
            if (g_abortCb != nullptr && abortRequested()) {
                ctx.stopped = true;
                return false;
            }
            if (ctx.cb != nullptr) {
                if (ctx.cb(ctx.user, tokenId, text.c_str()) != 0) {
                    ctx.stopped = true;
                    return false;
                }
            }
            return true;
        };

        // Temporarily bind the abort predicate into the per-block check value
        // consumed by the engine core (see Model::generate / forward).
        model->armAbortPredicate(&abortRequested);
        struct AbortUnbind {
            tinycoder::Model *m;
            ~AbortUnbind() { m->armAbortPredicate(nullptr); }
        } abortUnbind{model};
        (void) abortUnbind;

        const std::vector<int32_t> generated = model->generate(
                prompt == nullptr ? "" : std::string(prompt), params, callback);
        if (abortRequested()) {
            // Signal a cooperative abort (the Go side distinguishes this from a
            // hard error by consulting its own predicate).
            return -1;
        }
        return static_cast<int>(generated.size());
    } catch (const std::exception &e) {
        setError(e.what());
        return -1;
    } catch (...) {
        setError("unknown exception during generate");
        return -1;
    }
}

}  // extern "C"
