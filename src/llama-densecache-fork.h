// fork (--moe dense-cache): the tensors a load converts (dense-q8, hc-q8: BF16 matrices to a quantized type) are written to a side GGUF while they are
// converted, so the next start reads them as a side file (--moe tensor-file path) instead of reading the BF16 bytes and converting them again
// (ERNIE 5.5: 16.5 GiB of BF16 read and quantized on every start). Tested by tests/test-densecache-fork.cpp.
#pragma once

#include "ggml.h"
#include "gguf.h"

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

// the cache file of a model and its conversion settings: <dir>/<model file name>.<model bytes>.<types>.gguf (a changed model or setting is another file)
static inline std::string llama_dense_cache_name_fork(const std::string & dir, const std::string & model_path, size_t model_bytes, const std::string & types) {
    std::string base = model_path;
    const size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) { base = base.substr(sl + 1); }
    return dir + "/" + base + "." + std::to_string(model_bytes) + "." + types + ".gguf";
}

// the tensor as the cache file stores it: the model tensor's name, type and bytes in the model FILE's shape (file_t; nullptr or another element count:
// the model's own), strides recomputed for that shape. A tensor the model reshapes on load (ERNIE 5.5 attn_output_a: file [4096, 8192], model [4096, 1024, 8])
// was written in the model's shape and the next start refused the cache (the side-file check compares with the file's shape), 2026-11-30.
static inline ggml_tensor llama_dense_cache_file_shape_fork(const ggml_tensor & model_t, const ggml_tensor * file_t) {
    ggml_tensor t = model_t;
    if (file_t && ggml_nelements(file_t) == ggml_nelements(&model_t)) {
        for (int d = 0; d < GGML_MAX_DIMS; ++d) { t.ne[d] = file_t->ne[d]; }
        t.nb[0] = ggml_type_size(t.type);
        t.nb[1] = t.nb[0] * (t.ne[0] / ggml_blck_size(t.type));
        for (int d = 2; d < GGML_MAX_DIMS; ++d) { t.nb[d] = t.nb[d - 1] * t.ne[d - 1]; }
    }
    return t;
}

// Streams the converted tensors into <path>.part in the order they were announced (begin), each padded to the GGUF alignment; finish() renames it to
// path once every tensor came. Any failure leaves no file behind and never fails the load.
struct llama_dense_cache_writer_fork {
    std::string path, tmp;
    FILE *      f     = nullptr;
    size_t      align = GGUF_DEFAULT_ALIGNMENT, n_want = 0, n_done = 0, bytes = 0;
    bool        ok    = false;

    bool begin(const std::string & p, const std::vector<const ggml_tensor *> & ts, const std::string & source) {
        path = p; tmp = p + ".part" + std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count());   // two starts at once write two files
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.dense_cache.source", source.c_str());
        for (const ggml_tensor * t : ts) { gguf_add_tensor(g, t); }
        align = gguf_get_alignment(g);
        std::vector<uint8_t> meta(gguf_get_meta_size(g));
        gguf_get_meta_data(g, meta.data());
        gguf_free(g);
        f = fopen(tmp.c_str(), "wb");
        ok = f && fwrite(meta.data(), 1, meta.size(), f) == meta.size();
        n_want = ts.size();
        if (!ok) { abort_write(); }
        return ok;
    }
    // the next announced tensor's bytes
    bool put(const void * data, size_t n) {
        if (!ok) { return false; }
        static const uint8_t zeros[64] = {};
        size_t pad = GGML_PAD(n, align) - n;
        ok = fwrite(data, 1, n, f) == n;
        while (ok && pad > 0) { const size_t k = pad < sizeof(zeros) ? pad : sizeof(zeros); ok = fwrite(zeros, 1, k, f) == k; pad -= k; }
        if (!ok) { abort_write(); return false; }
        n_done++; bytes += n;
        return true;
    }
    bool finish() {
        if (!ok || n_done != n_want) { abort_write(); return false; }
        ok = fclose(f) == 0; f = nullptr;
        if (ok) { ok = std::rename(tmp.c_str(), path.c_str()) == 0; }
        if (!ok) { std::remove(tmp.c_str()); }
        return ok;
    }
    void abort_write() {
        if (f) { fclose(f); f = nullptr; }
        if (!tmp.empty()) { std::remove(tmp.c_str()); }
        ok = false;
    }
    ~llama_dense_cache_writer_fork() { if (f) { abort_write(); } }
};
