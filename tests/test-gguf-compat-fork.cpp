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
    gguf_compat_bare_kv_fork(g, [&](const std::string & name, int dim) { return ggml_get_tensor(ctx, name.c_str())->ne[dim]; }, [](const std::string &) { return std::string(); });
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

// the words of Voxtral TTS in a tensor: tokens as GPT-2 writes them, merges from their order, no more than the model has
static void test_tekken() {
    gguf_context * g = gguf_init_empty();
    const char * special[] = { "<unk>", "<s>" };
    gguf_set_arr_str(g, "tokenizer.tekken.specials", special, 2);
    std::string data;
    for (const std::string word : { "a", "b", "c", " ", "bc", "ab", "abc", " abc", "never" }) {
        for (int b : { (int) word.size(), 0 }) { const float v = (float) b; data.append((const char *) &v, sizeof(v)); }
        for (char c : word) { const float v = (float) (uint8_t) c; data.append((const char *) &v, sizeof(v)); }
    }
    gguf_compat_tekken(g, data, 10);
    const int64_t t = gguf_find_key(g, "tokenizer.ggml.tokens"), m = gguf_find_key(g, "tokenizer.ggml.merges");
    assert(gguf_get_arr_n(g, t) == 10 && gguf_get_arr_n(g, m) == 4);
    assert(gguf_get_arr_str(g, t, 1) == std::string("<s>") && gguf_get_arr_str(g, t, 9) == std::string("\xC4\xA0" "abc"));
    const char * want[] = { "b c", "a b", "a bc", "\xC4\xA0 abc" };
    for (int i = 0; i < 4; i++) { assert(gguf_get_arr_str(g, m, i) == std::string(want[i])); }
    bool refused = false;
    try { gguf_compat_tekken(g, data, 12); } catch (const std::runtime_error &) { refused = true; }
    assert(refused);
    gguf_free(g);
}

// a safetensors file: tensors whose data lie at any place, no settings. false: it is refused
static bool read_safetensors(const std::string & header, size_t n_data, size_t claimed = 0, gguf_context ** out = nullptr, ggml_context ** ctx = nullptr) {
    const char * path = "test-gguf-compat.safetensors";
    FILE * f = fopen(path, "wb");
    const uint64_t n = claimed ? claimed : header.size();
    for (int i = 0; i < 8; i++) { fputc((int) (n >> 8 * i & 255), f); }
    fwrite(header.data(), 1, header.size(), f);
    for (size_t i = 0; i < n_data; i++) { fputc((int) i, f); }
    fclose(f);
    ggml_context * own = nullptr;
    gguf_context * g = gguf_init_from_file(path, { true, ctx ? ctx : &own });
    std::remove(path);
    const bool ok = g != nullptr;
    if (own) { ggml_free(own); }
    if (out) { *out = g; } else { gguf_free(g); }
    return ok;
}

static void test_safetensors() {
    const std::string a = R"("a.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[5,17]})", text = R"("text":{"dtype":"U8","shape":[5],"data_offsets":[0,5]})";
    const std::string good = R"({"__metadata__":{"format":"pt","x":"{\"y\": [1]}"}, )" + a + "," + text + "}  ";
    gguf_context * g = nullptr;
    ggml_context * ctx = nullptr;
    assert(read_safetensors(good, 17, 0, &g, &ctx));
    assert(gguf_get_n_tensors(g) == 2 && gguf_get_n_kv(g) == 0 && gguf_get_data_offset(g) == 8 + good.size());
    const ggml_tensor * t = ggml_get_tensor(ctx, "a.weight");
    assert(t->type == GGML_TYPE_BF16 && t->ne[0] == 3 && t->ne[1] == 2 && gguf_get_tensor_offset(g, gguf_find_tensor(g, "a.weight")) == 5);
    assert(ggml_nbytes(ggml_get_tensor(ctx, "text")) == 5);
    gguf_free(g);
    ggml_free(ctx);
    assert(!read_safetensors(good, 16)); // cut
    assert(!read_safetensors(good, 17, 1 << 30)); // a header longer than the file
    assert(!read_safetensors("{" + a.substr(0, a.size() - 5), 17));
    assert(!read_safetensors(R"({"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[5,16]}})", 17)); // the place does not fit the shape
    assert(!read_safetensors(R"({"a":{"dtype":"BF16","shape":[4611686018427387904,4],"data_offsets":[0,0]}})", 17));
    assert(!read_safetensors(R"({"a":{"dtype":"C64","shape":[1],"data_offsets":[0,8]}})", 17));
}

// Gemma 4 with its tokenizer.json: two layers with a window and one without
static void test_gemma4() {
    ggml_context * ctx = ggml_init({ 1 << 20, nullptr, true });
    gguf_context * g = gguf_init_empty();
    auto add = [&](const std::string & name, int64_t a, int64_t b) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, a, b);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    add("model.embed_tokens.weight", 3840, 8);
    for (int il = 0; il < 3; il++) {
        const std::string l = "model.layers." + std::to_string(il) + ".";
        const int64_t head = il == 2 ? 512 : 256;
        add(l + "input_layernorm.weight", 3840, 1);
        add(l + "layer_scalar", 1, 1);
        add(l + "mlp.gate_proj.weight", 3840, 15360);
        add(l + "self_attn.q_norm.weight", head, 1);
        add(l + "self_attn.q_proj.weight", 3840, 16 * head);
        add(l + "self_attn.k_proj.weight", 3840, il == 2 ? head : 8 * head);
    }
    assert(gguf_compat_bare_fork(g).empty()); // not known without its tokenizer
    add("tokenizer_json", 1, 1);
    const std::string arch = gguf_compat_bare_fork(g);
    assert(!arch.empty());
    gguf_compat_bare_kv_fork(g, [&](const std::string & name, int dim) { return ggml_get_tensor(ctx, name.c_str())->ne[dim]; }, [](const std::string &) {
        return std::string(R"({"model":{"vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"a":3,"b":4,"<0x41>":5,"<|channel>":6},"merges":[["a","b c"],"b a"]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":6,"content":"<|channel>","special":true}]})");
    });
    const std::pair<const char *, int64_t> want[] = { { "block_count", 3 }, { "embedding_length", 3840 }, { "feed_forward_length", 15360 }, { "attention.head_count", 16 }, { "attention.key_length", 512 },
        { "attention.key_length_swa", 256 }, { "rope.dimension_count", 512 }, { "rope.dimension_count_swa", 256 } };
    for (const auto & w : want) { assert(gguf_compat_int(g, std::string("gemma4.") + w.first, -1) == w.second); }
    const int32_t * kv = (const int32_t *) gguf_get_arr_data(g, gguf_find_key(g, "gemma4.attention.head_count_kv"));
    const int8_t * windowed = (const int8_t *) gguf_get_arr_data(g, gguf_find_key(g, "gemma4.attention.sliding_window_pattern"));
    assert(kv[0] == 8 && kv[1] == 8 && kv[2] == 1 && windowed[0] && windowed[1] && !windowed[2]);
    const int64_t tokens = gguf_find_key(g, "tokenizer.ggml.tokens"), merges = gguf_find_key(g, "tokenizer.ggml.merges");
    const int32_t * types = (const int32_t *) gguf_get_arr_data(g, gguf_find_key(g, "tokenizer.ggml.token_type"));
    assert(gguf_get_arr_n(g, tokens) == 8 && std::string(gguf_get_arr_str(g, tokens, 4)) == "b" && std::string(gguf_get_arr_str(g, tokens, 7)) == "[PAD7]");
    assert(types[0] == 3 && types[3] == 1 && types[5] == 6 && types[6] == 4 && types[7] == 5);
    assert(std::string(gguf_get_arr_str(g, merges, 0)) == "a b\xC4\xA0" "c" && std::string(gguf_get_arr_str(g, merges, 1)) == "b a");
    assert(gguf_compat_tensor_fork(arch, "model.layers.12.post_attention_layernorm.weight") == "blk.12.post_attention_norm.weight");
    assert(gguf_compat_tensor_fork(arch, "model.layers.12.pre_feedforward_layernorm.weight") == "blk.12.ffn_norm.weight");
    assert(gguf_compat_tensor_fork(arch, "model.layers.1.layer_scalar") == "blk.1.layer_output_scale.weight");
    assert(gguf_compat_skip_tensor_fork(arch, "tokenizer_json") && gguf_compat_skip_tensor_fork(arch, "text_embedding_projection.video_aggregate_embed.weight"));
    assert(!gguf_compat_skip_tensor_fork(arch, "model.norm.weight"));
    gguf_free(g);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    test_safetensors();
    test_gemma4();
    test_tekken();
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
