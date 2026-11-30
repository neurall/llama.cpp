// tests/test-densecache-fork.cpp: the dense cache writer (src/llama-densecache-fork.h) gives a GGUF that reads back with the same tensors, types and bytes
#include "../src/llama-densecache-fork.h"

#include <cstdio>
#include <cstring>

static int g_fail = 0;
static void check(const char * what, bool ok) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); g_fail += !ok; }

int main() {
    check("name", llama_dense_cache_name_fork("/c", "/m/x/ERNIE.gguf", 123, "q6_k.hc1") == "/c/ERNIE.gguf.123.q6_k.hc1.gguf");
    check("name, windows path", llama_dense_cache_name_fork("C:/c", "N:\\m\\a.gguf", 5, "t") == "C:/c/a.gguf.5.t.gguf");

    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 64, 3);   // 3 rows of 68 bytes: 204, padded to 224
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5);
    ggml_set_name(a, "blk.0.a.weight"); ggml_set_name(b, "blk.0.b.weight");
    std::vector<uint8_t> da(ggml_nbytes(a)), db(ggml_nbytes(b));
    for (size_t i = 0; i < da.size(); ++i) { da[i] = (uint8_t) (i * 7 + 1); }
    for (size_t i = 0; i < db.size(); ++i) { db[i] = (uint8_t) (i * 3 + 2); }

    const std::string path = "/tmp/test-densecache-fork.gguf";
    std::remove(path.c_str());
    {
        llama_dense_cache_writer_fork w;
        check("begin", w.begin(path, { a, b }, "src"));
        check("put a", w.put(da.data(), da.size()));
        check("put b", w.put(db.data(), db.size()));
        check("finish", w.finish());
    }
    {
        ggml_context * rc = nullptr;
        gguf_init_params gp = { false, &rc };
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        check("reads back", g != nullptr);
        if (g) {
            ggml_tensor * ra = ggml_get_tensor(rc, "blk.0.a.weight"), * rb = ggml_get_tensor(rc, "blk.0.b.weight");
            check("tensors", ra && rb && ra->type == GGML_TYPE_Q8_0 && ra->ne[0] == 64 && ra->ne[1] == 3 && rb->type == GGML_TYPE_F32);
            check("bytes of a", ra && memcmp(ra->data, da.data(), da.size()) == 0);
            check("bytes of b", rb && memcmp(rb->data, db.data(), db.size()) == 0);
            check("source key", gguf_find_key(g, "general.dense_cache.source") >= 0);
            gguf_free(g); ggml_free(rc);
        }
    }
    {   // a tensor missing at the end: no file
        const std::string p2 = "/tmp/test-densecache-fork-2.gguf";
        std::remove(p2.c_str());
        llama_dense_cache_writer_fork w;
        w.begin(p2, { a, b }, "src");
        w.put(da.data(), da.size());
        check("incomplete: refused", !w.finish());
        FILE * f = fopen(p2.c_str(), "rb"), * f2 = fopen(w.tmp.c_str(), "rb");
        check("incomplete: no file, no part", !f && !f2);
        if (f) { fclose(f); } if (f2) { fclose(f2); }
    }
    {   // a tensor the model reshaped on load is stored in the file's shape, same bytes
        ggml_tensor * m3 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 64, 2, 4);   // the model's [64, 2, 4]
        ggml_tensor * f2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 64, 8);      // the file's [64, 8]
        const ggml_tensor s = llama_dense_cache_file_shape_fork(*m3, f2);
        check("file shape: ne", s.ne[0] == 64 && s.ne[1] == 8 && s.ne[2] == 1 && s.ne[3] == 1);
        check("file shape: same bytes", ggml_nbytes(&s) == ggml_nbytes(m3));
        check("file shape: contiguous strides", s.nb[1] == 68 && s.nb[2] == 68 * 8);
        const ggml_tensor k = llama_dense_cache_file_shape_fork(*m3, nullptr);
        check("no file tensor: model shape kept", k.ne[1] == 2 && k.ne[2] == 4);
        check("other element count: model shape kept", llama_dense_cache_file_shape_fork(*m3, a).ne[2] == 4);
    }
    std::remove(path.c_str());
    ggml_free(ctx);
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
