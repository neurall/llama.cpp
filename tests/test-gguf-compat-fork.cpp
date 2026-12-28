// a draft file without a tokenizer takes its target's tokenizer keys and keeps its own (src/llama-gguf-compat-fork.h)
#include "gguf.h"
#include "../src/llama-gguf-compat-fork.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>

// weights of Qwen3-VL alone: sizes from the tensors, the tokenizer as in a complete file
static void test_bare(const char * vocab) {
    ggml_context * ctx = ggml_init({ 1 << 20, nullptr, true });
    gguf_context * g = gguf_init_empty();
    auto add = [&](const char * name, int64_t a, int64_t b) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, a, b);
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    add("model.embed_tokens.weight", 5120, 151936);
    add("model.layers.0.input_layernorm.weight", 5120, 1);
    add("model.layers.0.mlp.gate_proj.weight", 5120, 25600);
    add("model.layers.0.self_attn.q_proj.weight", 5120, 8192);
    add("model.layers.0.self_attn.k_proj.weight", 5120, 1024);
    add("model.layers.0.self_attn.q_norm.weight", 128, 1);
    add("model.layers.1.input_layernorm.weight", 5120, 1);
    assert(gguf_compat_bare_fork(g).empty()); // not known without its picture part
    add("visual.pos_embed.weight", 1152, 2304);
    const std::string arch = gguf_compat_bare_fork(g);
    assert(!arch.empty());
    gguf_compat_bare_kv_fork(g, [&](const std::string & name, int dim) { return ggml_get_tensor(ctx, name.c_str())->ne[dim]; });
    assert(gguf_compat_bare_fork(g).empty()); // it has settings now
    const std::pair<const char *, int64_t> want[] = { { "block_count", 2 }, { "embedding_length", 5120 }, { "feed_forward_length", 25600 }, { "attention.head_count", 64 }, { "attention.head_count_kv", 8 } };
    for (const auto & w : want) { assert(gguf_compat_int(g, std::string("qwen3vl.") + w.first, 0) == w.second); }
    assert(gguf_get_val_bool(g, gguf_find_key(g, "qwen3vl.cut"))); // no output norm in the file
    assert(gguf_compat_tensor_fork(arch, "model.layers.12.self_attn.o_proj.weight") == "blk.12.attn_output.weight");
    assert(gguf_compat_tensor_fork(arch, "model.embed_tokens.weight") == "token_embd.weight");
    assert(gguf_compat_skip_tensor_fork(arch, "visual.pos_embed.weight") && !gguf_compat_skip_tensor_fork(arch, "model.embed_tokens.weight"));

    gguf_context * f = gguf_init_from_file(vocab, { true, nullptr });
    assert(f);
    for (const char * key : { "tokenizer.ggml.tokens", "tokenizer.ggml.merges" }) {
        const int64_t a = gguf_find_key(g, key), b = gguf_find_key(f, key);
        assert(gguf_get_arr_n(g, a) == gguf_get_arr_n(f, b));
        for (size_t i = 0; i < gguf_get_arr_n(g, a); i++) {
            const std::string x = gguf_get_arr_str(g, a, i), y = gguf_get_arr_str(f, b, i);
            assert(x == y || y.compare(0, 4, "[PAD") == 0); // Qwen2 left the places of later special tokens empty
        }
    }
    gguf_free(f);
    gguf_free(g);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    test_bare(argc > 1 ? argv[1] : VOCAB_QWEN2);
    const std::string target = "test-gguf-compat-target.gguf";
    gguf_context * t = gguf_init_empty();
    gguf_set_val_str(t, "general.architecture", "ergo");
    gguf_set_val_str(t, "tokenizer.ggml.model", "llama");
    const char * toks[] = { "a", "b" };
    gguf_set_arr_str(t, "tokenizer.ggml.tokens", toks, 2);
    gguf_set_val_u32(t, "tokenizer.ggml.mask_token_id", 9);
    assert(gguf_write_to_file(t, target.c_str(), true));
    gguf_free(t);

    gguf_context * d = gguf_init_empty();
    gguf_set_val_str(d, "general.architecture", "dflash");
    gguf_set_val_u32(d, "tokenizer.ggml.mask_token_id", 4);
    assert(!gguf_compat_target_vocab_fork(d, ""));
    assert( gguf_compat_target_vocab_fork(d, target));
    assert(gguf_get_arr_n(d, gguf_find_key(d, "tokenizer.ggml.tokens")) == 2);
    assert(gguf_get_val_u32(d, gguf_find_key(d, "tokenizer.ggml.mask_token_id")) == 4);
    assert(std::string(gguf_get_val_str(d, gguf_find_key(d, "general.architecture"))) == "dflash");
    assert(!gguf_compat_target_vocab_fork(d, target));   // it has one now
    gguf_free(d);
    std::remove(target.c_str());
    return 0;
}
