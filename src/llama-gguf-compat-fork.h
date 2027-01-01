#pragma once
// fork: GGUF files written by another tool for an architecture we have: their arch name, keys and tensor names mapped to ours at load, in memory (the file
// is never rewritten). User: ERNIE 5.5 Flash in the converted layout (Lowkey-Loki/Ernie-5.5-Flash-Preview-Custom-IQ4_XS-GGUF, arch "ernie55")
// against upstream PR 31925's converter ("ernie5_5"). Same model: the differences are names, where the MLA sizes are kept, the MLA marker in compress_ratios
// (-2 there, 0 here) and the VHA head mix kept as its two factors U, V (ours: the product I + V U^T; src/models/ernie5-5.cpp runs the factors as they are).
#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

std::string gguf_compat_qwen2_merges(); // llama-qwen2-merges-fork.cpp
void gguf_compat_tekken(gguf_context * g, const std::string & data, size_t n_vocab); // llama-tokenizer-json-fork.cpp
void gguf_compat_tokenizer_json(gguf_context * g, const std::string & json, size_t n_vocab); // llama-tokenizer-json-fork.cpp

// Qwen3-VL as the picture models publish it: weights alone, by the names of Hugging Face, often without the last layers and the output norm (MiniMax H3)
static constexpr const char * GGUF_COMPAT_QWEN3VL = "Qwen3-VL, weights alone";

// Gemma 4 as LTX 2.5 publishes it: a safetensors file with its tokenizer.json as a tensor and the matrix that turns its states into rows for the picture network
static constexpr const char * GGUF_COMPAT_GEMMA4 = "Gemma 4, weights and tokenizer.json";

// Breeze TTS 2 in one file: its backbone is a Qwen3 that reads rows and hands out states, the other networks of the file are read by tools/mtmd
static constexpr const char * GGUF_COMPAT_BREEZE = "breeze-tts-2";

// Higgs Audio v3 TTS in one file: a Qwen3 that reads tokens and rows and hands out states, its codes and its codec are read by tools/mtmd
static constexpr const char * GGUF_COMPAT_HIGGS = "higgs-tts";

// OmniVoice: a Qwen3 that sees the whole text and the whole sound at once and fills in the codes of the sound; its tables of codes are read by tools/mtmd
static constexpr const char * GGUF_COMPAT_OMNIVOICE = "omnivoice-lm";

// Voxtral TTS in one file: a Ministral reads tokens and rows, its words lie in a tensor
static constexpr const char * GGUF_COMPAT_VOXTRAL = "voxtral_tts";

// a file without settings: which model it is by its tensors, "" when unknown. Voxtral has settings, but its words are in a tensor too
static inline std::string gguf_compat_bare_fork(const gguf_context * g) {
    if (const int64_t i = gguf_find_key(g, "general.architecture"); i >= 0 && gguf_get_val_str(g, i) == std::string(GGUF_COMPAT_VOXTRAL)) { return GGUF_COMPAT_VOXTRAL; }
    if (gguf_find_key(g, "general.architecture") >= 0 || gguf_find_tensor(g, "model.layers.0.self_attn.q_norm.weight") < 0) { return ""; }
    if (gguf_find_tensor(g, "model.layers.0.layer_scalar") >= 0 && gguf_find_tensor(g, "tokenizer_json") >= 0) { return GGUF_COMPAT_GEMMA4; }
    return gguf_find_tensor(g, "visual.pos_embed.weight") >= 0 ? GGUF_COMPAT_QWEN3VL : "";
}

// the settings of Gemma 4 without experts and without embeddings per layer
template <typename F> static inline void gguf_compat_gemma4_kv_fork(gguf_context * g, uint32_t n_layer, F && size_of) {
    const std::string o = "gemma4.";
    auto of  = [&](uint32_t il, const char * name, int dim) { return size_of("model.layers." + std::to_string(il) + "." + name + ".weight", dim); };
    auto set = [&](const char * key, int64_t v) { gguf_set_val_u32(g, (o + key).c_str(), (uint32_t) v); };
    const int64_t head = of(0, "self_attn.q_norm", 0); // of a layer with a window: the whole ones have other heads and no values of their own
    std::vector<int8_t>  windowed(n_layer);
    std::vector<int32_t> n_kv(n_layer);
    int64_t whole = head;
    for (uint32_t il = 0; il < n_layer; il++) {
        const int64_t h = of(il, "self_attn.q_norm", 0);
        windowed[il] = h == head;
        n_kv[il]     = (int32_t) (of(il, "self_attn.k_proj", 1) / h);
        whole        = std::max(whole, h);
    }
    gguf_set_val_str(g, "general.architecture", "gemma4");
    set("block_count",                         n_layer);
    set("context_length",                      262144);
    set("embedding_length",                    of(0, "input_layernorm", 0));
    set("embedding_length_per_layer_input",    0);
    set("feed_forward_length",                 of(0, "mlp.gate_proj", 1));
    set("attention.head_count",                of(0, "self_attn.q_proj", 1) / head);
    set("attention.key_length",                whole);
    set("attention.value_length",              whole);
    set("attention.key_length_swa",            head);
    set("attention.value_length_swa",          head);
    set("attention.sliding_window",            1024);
    set("attention.shared_kv_layers",          0);
    set("rope.dimension_count",                whole);
    set("rope.dimension_count_swa",            head);
    gguf_set_val_f32(g, (o + "rope.freq_base").c_str(),     1000000.0f);
    gguf_set_val_f32(g, (o + "rope.freq_base_swa").c_str(), 10000.0f);
    gguf_set_val_f32(g, (o + "attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_f32(g, (o + "final_logit_softcapping").c_str(), 30.0f);
    gguf_set_arr_data(g, (o + "attention.head_count_kv").c_str(), GGUF_TYPE_INT32, n_kv.data(), n_kv.size());
    gguf_set_arr_data(g, (o + "attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL, windowed.data(), windowed.size());
    gguf_set_val_str (g, "tokenizer.ggml.model", "gemma4");
    gguf_set_val_u32 (g, "tokenizer.ggml.bos_token_id", 2);
    gguf_set_val_u32 (g, "tokenizer.ggml.eos_token_id", 1);
    gguf_set_val_u32 (g, "tokenizer.ggml.unknown_token_id", 3);
    gguf_set_val_u32 (g, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(g, "tokenizer.ggml.add_space_prefix", false);
}

// the settings and the tokenizer of such a file: sizes from its tensors, the rest is the same in all sizes of the model. size_of(name, dim): of a tensor. bytes_of(name): its data
template <typename F, typename B> static inline void gguf_compat_bare_kv_fork(gguf_context * g, F && size_of, B && bytes_of) {
    if (gguf_compat_bare_fork(g) == GGUF_COMPAT_VOXTRAL) {
        gguf_set_val_str(g, "general.architecture", "llama");
        for (const auto & [from, to] : { std::make_pair("n_layers", "block_count"), { "dim", "embedding_length" }, { "hidden_dim", "feed_forward_length" }, { "n_heads", "attention.head_count" }, { "n_kv_heads", "attention.head_count_kv" },
                { "head_dim", "attention.key_length" }, { "head_dim", "attention.value_length" }, { "head_dim", "rope.dimension_count" } }) {
            const int64_t i = gguf_find_key(g, (std::string("voxtral_tts.llm.") + from).c_str());
            if (i < 0) { throw std::runtime_error(std::string("this file of Voxtral TTS lacks voxtral_tts.llm.") + from); }
            gguf_set_val_u32(g, (std::string("llama.") + to).c_str(), gguf_get_val_u32(g, i));
        }
        gguf_set_val_u32 (g, "llama.context_length", 131072);
        gguf_set_val_f32 (g, "llama.rope.freq_base", 1000000.0f);
        gguf_set_val_f32 (g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_bool(g, "llama.states_only", true);
        gguf_compat_tekken(g, bytes_of("tokenizer.tekken.vocab_tensor"), (size_t) size_of("token_embd.weight", 1));
        return;
    }
    uint32_t n_layer = 0;
    while (gguf_find_tensor(g, ("model.layers." + std::to_string(n_layer) + ".input_layernorm.weight").c_str()) >= 0) { n_layer++; }
    if (gguf_compat_bare_fork(g) == GGUF_COMPAT_GEMMA4) {
        gguf_compat_gemma4_kv_fork(g, n_layer, size_of);
        gguf_compat_tokenizer_json(g, bytes_of("tokenizer_json"), (size_t) size_of("model.embed_tokens.weight", 1));
        return;
    }
    const std::string l = "model.layers.0.", o = "qwen3vl.";
    const uint32_t head = (uint32_t) size_of(l + "self_attn.q_norm.weight", 0);
    auto set = [&](const char * key, int64_t v) { gguf_set_val_u32(g, (o + key).c_str(), (uint32_t) v); };
    gguf_set_val_str(g, "general.architecture", "qwen3vl");
    gguf_set_val_bool(g, "qwen3vl.cut", gguf_find_tensor(g, "model.norm.weight") < 0);
    set("block_count",             n_layer);
    set("context_length",          262144);
    set("embedding_length",        size_of(l + "input_layernorm.weight", 0));
    set("feed_forward_length",     size_of(l + "mlp.gate_proj.weight", 1));
    set("attention.head_count",    size_of(l + "self_attn.q_proj.weight", 1) / head);
    set("attention.head_count_kv", size_of(l + "self_attn.k_proj.weight", 1) / head);
    set("attention.key_length",    head);
    set("attention.value_length",  head);
    gguf_set_val_f32(g, (o + "rope.freq_base").c_str(), 5000000.0f);
    gguf_set_val_f32(g, (o + "attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    const int32_t sections[4] = { 24, 20, 20, 0 }; // time, row, column of the 64 pairs of a head
    gguf_set_arr_data(g, (o + "rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);

    // the bytes, printable ones first, then a token for each merge, then the special ones
    std::vector<std::string> tokens, merges;
    auto utf8 = [](int c) { return c < 128 ? std::string(1, (char) c) : std::string{ (char) (0xC0 | c >> 6), (char) (0x80 | (c & 63)) }; };
    auto printable = [](int b) { return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174; };
    for (int b = 0; b < 256; b++) { if (printable(b)) { tokens.push_back(utf8(b)); } }
    for (int b = 0, n = 256; b < 256; b++) { if (!printable(b)) { tokens.push_back(utf8(n++)); } }
    const std::string all = gguf_compat_qwen2_merges();
    for (size_t at = 0; at < all.size();) {
        const size_t end = all.find('\n', at);
        merges.push_back(all.substr(at, end - at));
        std::string t = merges.back();
        t.erase(t.find(' '), 1);
        tokens.push_back(t);
        at = end + 1;
    }
    std::vector<int32_t> types(tokens.size(), 1);
    const uint32_t first = (uint32_t) tokens.size();
    for (const char * t : { "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
            "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
            "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>", "</think>" }) {
        tokens.push_back(t);
        types.push_back(t[1] == '|' ? 3 : 4); // control, user defined
    }
    const size_t n_vocab = std::max(tokens.size(), (size_t) size_of("model.embed_tokens.weight", 1));
    while (tokens.size() < n_vocab) {
        tokens.push_back("[PAD" + std::to_string(tokens.size()) + "]");
        types.push_back(5); // unused
    }
    auto set_list = [&](const char * key, const std::vector<std::string> & v) {
        std::vector<const char *> p;
        for (const auto & s : v) { p.push_back(s.c_str()); }
        gguf_set_arr_str(g, key, p.data(), p.size());
    };
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen2");
    set_list("tokenizer.ggml.tokens", tokens);
    set_list("tokenizer.ggml.merges", merges);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32 (g, "tokenizer.ggml.bos_token_id", first);
    gguf_set_val_u32 (g, "tokenizer.ggml.padding_token_id", first);
    gguf_set_val_u32 (g, "tokenizer.ggml.eos_token_id", first + 2);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
}

// our name of a file's architecture, nullptr when the file uses ours
static inline const char * gguf_compat_arch_fork(const std::string & arch) {
    return arch == "ernie55" ? "ernie5_5" : arch == GGUF_COMPAT_BREEZE || arch == GGUF_COMPAT_HIGGS || arch == GGUF_COMPAT_OMNIVOICE ? "qwen3" : nullptr;
}

// our name of one of its tensors
static inline std::string gguf_compat_tensor_fork(const std::string & arch, const std::string & name) {
    if (arch == GGUF_COMPAT_OMNIVOICE) { return name.compare(0, 4, "llm.") == 0 ? gguf_compat_tensor_fork(GGUF_COMPAT_QWEN3VL, "model." + name.substr(4)) : name; }
    if (arch == GGUF_COMPAT_QWEN3VL || arch == GGUF_COMPAT_GEMMA4) {
        static const struct { const char * from, * to; } whole[] = { { "model.embed_tokens.weight", "token_embd.weight" }, { "model.norm.weight", "output_norm.weight" }, { "lm_head.weight", "output.weight" } };
        for (const auto & r : whole) { if (name == r.from) { return r.to; } }
        static const struct { const char * from, * to; } of_layer[] = {
            { "input_layernorm", "attn_norm" }, { "post_attention_layernorm", "ffn_norm" }, { "self_attn.q_proj", "attn_q" }, { "self_attn.k_proj", "attn_k" }, { "self_attn.v_proj", "attn_v" },
            { "self_attn.o_proj", "attn_output" }, { "self_attn.q_norm", "attn_q_norm" }, { "self_attn.k_norm", "attn_k_norm" },
            { "mlp.gate_proj", "ffn_gate" }, { "mlp.up_proj", "ffn_up" }, { "mlp.down_proj", "ffn_down" },
        };
        static const struct { const char * from, * to; } of_gemma4[] = { // the same name means another norm there
            { "post_attention_layernorm.weight", "post_attention_norm.weight" }, { "pre_feedforward_layernorm.weight", "ffn_norm.weight" }, { "post_feedforward_layernorm.weight", "post_ffw_norm.weight" },
            { "layer_scalar", "layer_output_scale.weight" },
        };
        const std::string begin = "model.layers.";
        const size_t dot = name.find('.', begin.size());
        if (name.compare(0, begin.size(), begin) == 0 && dot != std::string::npos) {
            for (const auto & r : of_gemma4) { if (arch == GGUF_COMPAT_GEMMA4 && name.substr(dot + 1) == r.from) { return "blk." + name.substr(begin.size(), dot - begin.size()) + "." + r.to; } }
            for (const auto & r : of_layer) { if (name.substr(dot + 1) == std::string(r.from) + ".weight") { return "blk." + name.substr(begin.size(), dot - begin.size()) + "." + r.to + ".weight"; } }
        }
        return name;
    }
    if (arch == GGUF_COMPAT_BREEZE) { // it has no token embeddings, as no token is ever looked up: the output matrix of the first codes takes their place
        return name == "backbone.codebook0_head.weight" ? "token_embd.weight" : name.compare(0, 9, "backbone.") == 0 ? name.substr(9) : name;
    }
    if (arch != "ernie55") { return name; }
    static const struct { const char * from, * to; } ren[] = {
        { ".ffn_exp_scale.weight",   ".exp_scale.weight"       },
        { ".ffn_latent_norm.weight", ".ffn_routed_norm.weight" },
        { ".attn_vha_u.weight",      ".attn_vha.u"             },   // the factors under ATTN_VHA with their own suffix (no new tensor enum)
        { ".attn_vha_v.weight",      ".attn_vha.v"             },
    };
    for (const auto & r : ren) {
        const size_t n = strlen(r.from);
        if (name.size() > n && name.compare(name.size() - n, n, r.from) == 0) { return name.substr(0, name.size() - n) + r.to; }
    }
    return name;
}

static inline int64_t gguf_compat_int(const gguf_context * g, const std::string & key, int64_t dflt) {
    const int64_t i = gguf_find_key(g, key.c_str());
    if (i < 0) { return dflt; }
    switch (gguf_get_kv_type(g, i)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, i);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, i);
        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(g, i);
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(g, i);
        default:               return dflt;
    }
}

// the file holds the merges and the plain tokens, not the special ones behind them
static inline void gguf_compat_higgs_kv_fork(gguf_context * g) {
    static const struct { const char * from, * to; } sizes[] = { { "n_layers", "block_count" }, { "max_pos", "context_length" }, { "d_model", "embedding_length" }, { "ff_dim", "feed_forward_length" },
        { "n_heads", "attention.head_count" }, { "n_kv_heads", "attention.head_count_kv" }, { "head_dim", "attention.key_length" }, { "head_dim", "attention.value_length" } };
    for (const auto & r : sizes) { gguf_set_val_u32(g, (std::string("qwen3.") + r.to).c_str(), (uint32_t) gguf_compat_int(g, std::string("higgs.text.") + r.from, 0)); }
    for (const auto & r : { std::make_pair("rope_theta", "rope.freq_base"), std::make_pair("rms_norm_eps", "attention.layer_norm_rms_epsilon") }) {
        const int64_t i = gguf_find_key(g, (std::string("higgs.text.") + r.first).c_str());
        if (i >= 0) { gguf_set_val_f32(g, (std::string("qwen3.") + r.second).c_str(), gguf_get_val_f32(g, i)); }
    }
    gguf_set_val_bool(g, "qwen3.states_only", true);

    const int64_t has = gguf_find_key(g, "tokenizer.ggml.tokens");
    std::vector<std::string> tokens;
    for (size_t i = 0; has >= 0 && i < gguf_get_arr_n(g, has); i++) { tokens.push_back(gguf_get_arr_str(g, has, i)); }
    std::vector<int32_t> types(tokens.size(), 1);
    for (const char * t : { "endoftext", "im_start", "im_end", "object_ref_start", "object_ref_end", "box_start", "box_end", "quad_start", "quad_end", "vision_start", "vision_end", "vision_pad",
        "image_pad", "video_pad", "tool_call", "/tool_call", "fim_prefix", "fim_middle", "fim_suffix", "fim_pad", "repo_name", "file_sep",
        "asr", "streaming_asr", "tts", "streaming_tts", "audio_cont_txt", "audio", "audio_end", "text", "text_end", "eoc", "user", "assistant", "system", "await_audio",
        "ref_audio", "ref_text", "emotion:elation", "emotion:amusement", "emotion:enthusiasm", "emotion:determination", "emotion:pride", "emotion:contentment",
        "emotion:affection", "emotion:relief", "emotion:contemplation", "emotion:confusion", "emotion:surprise", "emotion:awe", "emotion:longing", "emotion:arousal",
        "emotion:anger", "emotion:fear", "emotion:disgust", "emotion:bitterness", "emotion:sadness", "emotion:shame", "emotion:helplessness", "env:music", "env:noise",
        "style:singing", "style:shouting", "style:whispering", "sfx:cough", "sfx:laughter", "sfx:crying", "sfx:screaming", "sfx:burping", "sfx:humming", "sfx:sigh",
        "sfx:sniff", "sfx:sneeze", "prosody:speed_very_slow", "prosody:speed_slow", "prosody:speed_fast", "prosody:speed_very_fast", "prosody:pitch_low",
        "prosody:pitch_high", "prosody:pause", "prosody:long_pause", "chatml", "prosody:expressive_high", "prosody:expressive_low" }) {
        const std::string name = t;
        tokens.push_back(name.find("tool_call") != std::string::npos ? "<" + name + ">" : "<|" + name + "|>");
        types.push_back(3);
    }
    const size_t n_vocab = std::max<size_t>(tokens.size(), gguf_compat_int(g, "higgs.text.vocab_size", 0));
    while (tokens.size() < n_vocab) { tokens.push_back("[PAD" + std::to_string(tokens.size()) + "]"); types.push_back(5); } // unused
    std::vector<const char *> all;
    for (const auto & t : tokens) { all.push_back(t.c_str()); }
    gguf_set_arr_str (g, "tokenizer.ggml.tokens", all.data(), all.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_str (g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str (g, "tokenizer.ggml.pre", "qwen2");
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
}

// every "<from>." key copied to "<to>.", then the keys whose meaning differs set as ours reads them; general.architecture becomes ours
static inline void gguf_compat_kv_fork(gguf_context * g, const std::string & from, const char * to) {
    const std::string pf = from + ".";
    const int64_t n_kv = gguf_get_n_kv(g);   // the copies go to the end: only the file's own keys are walked
    for (int64_t i = 0; i < n_kv; ++i) {
        const std::string key = gguf_get_key(g, i);
        if (key.compare(0, pf.size(), pf) != 0) { continue; }
        const std::string nk = std::string(to) + "." + key.substr(pf.size());
        switch (gguf_get_kv_type(g, i)) {
            case GGUF_TYPE_UINT8:   gguf_set_val_u8  (g, nk.c_str(), gguf_get_val_u8  (g, i)); break;
            case GGUF_TYPE_INT8:    gguf_set_val_i8  (g, nk.c_str(), gguf_get_val_i8  (g, i)); break;
            case GGUF_TYPE_UINT16:  gguf_set_val_u16 (g, nk.c_str(), gguf_get_val_u16 (g, i)); break;
            case GGUF_TYPE_INT16:   gguf_set_val_i16 (g, nk.c_str(), gguf_get_val_i16 (g, i)); break;
            case GGUF_TYPE_UINT32:  gguf_set_val_u32 (g, nk.c_str(), gguf_get_val_u32 (g, i)); break;
            case GGUF_TYPE_INT32:   gguf_set_val_i32 (g, nk.c_str(), gguf_get_val_i32 (g, i)); break;
            case GGUF_TYPE_UINT64:  gguf_set_val_u64 (g, nk.c_str(), gguf_get_val_u64 (g, i)); break;
            case GGUF_TYPE_INT64:   gguf_set_val_i64 (g, nk.c_str(), gguf_get_val_i64 (g, i)); break;
            case GGUF_TYPE_FLOAT32: gguf_set_val_f32 (g, nk.c_str(), gguf_get_val_f32 (g, i)); break;
            case GGUF_TYPE_FLOAT64: gguf_set_val_f64 (g, nk.c_str(), gguf_get_val_f64 (g, i)); break;
            case GGUF_TYPE_BOOL:    gguf_set_val_bool(g, nk.c_str(), gguf_get_val_bool(g, i)); break;
            case GGUF_TYPE_STRING:  { const std::string s = gguf_get_val_str(g, i); gguf_set_val_str(g, nk.c_str(), s.c_str()); break; }
            case GGUF_TYPE_ARRAY: {
                const enum gguf_type t = gguf_get_arr_type(g, i);
                const size_t n = gguf_get_arr_n(g, i);
                if (t == GGUF_TYPE_STRING) {
                    std::vector<std::string> s(n);
                    std::vector<const char *> p(n);
                    for (size_t j = 0; j < n; ++j) { s[j] = gguf_get_arr_str(g, i, j); p[j] = s[j].c_str(); }
                    gguf_set_arr_str(g, nk.c_str(), p.data(), n);
                } else {
                    const char * d = (const char *) gguf_get_arr_data(g, i);
                    const size_t es = t == GGUF_TYPE_UINT16 || t == GGUF_TYPE_INT16 ? 2 : t == GGUF_TYPE_UINT32 || t == GGUF_TYPE_INT32 || t == GGUF_TYPE_FLOAT32 ? 4 :
                                      t == GGUF_TYPE_UINT64 || t == GGUF_TYPE_INT64 || t == GGUF_TYPE_FLOAT64 ? 8 : 1;   // gguf.h has no public type size
                    std::vector<char> v(d, d + n * es);   // a copy: setting a key may move the array it came from
                    gguf_set_arr_data(g, nk.c_str(), t, v.data(), n);
                }
                break;
            }
            default: break;
        }
    }
    gguf_set_val_str(g, "general.architecture", to);
    if (from == GGUF_COMPAT_HIGGS) { gguf_compat_higgs_kv_fork(g); }
    if (from == GGUF_COMPAT_OMNIVOICE) { // the file has the words, not which of them are special
        gguf_set_val_bool(g, "qwen3.attention.causal", false);
        gguf_remove_key(g, "general.file_type"); // it is a word there, a number here
        const int64_t has = gguf_find_key(g, "tokenizer.ggml.tokens");
        std::vector<int32_t> types;
        for (size_t i = 0; has >= 0 && i < gguf_get_arr_n(g, has); i++) {
            const std::string t = gguf_get_arr_str(g, has, i);
            types.push_back(t.size() > 4 && t.compare(0, 2, "<|") == 0 && t.compare(t.size() - 2, 2, "|>") == 0 ? 3 : 1);
        }
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
        gguf_set_val_str (g, "tokenizer.ggml.pre", "qwen2");
        gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    }
    if (from == GGUF_COMPAT_BREEZE) {
        static const struct { const char * from, * to; } sizes[] = { { "n_layers", "block_count" }, { "max_pos", "context_length" }, { "d_model", "embedding_length" }, { "ff_dim", "feed_forward_length" },
            { "n_heads", "attention.head_count" }, { "n_kv_heads", "attention.head_count_kv" }, { "head_dim", "attention.key_length" }, { "head_dim", "attention.value_length" } };
        const std::string o = std::string(to) + ".";
        for (const auto & r : sizes) { gguf_set_val_u32(g, (o + r.to).c_str(), (uint32_t) gguf_compat_int(g, std::string("breeze.bb.") + r.from, 0)); }
        for (const auto & r : { std::make_pair("rope_theta", "rope.freq_base"), std::make_pair("rms_norm_eps", "attention.layer_norm_rms_epsilon") }) {
            const int64_t i = gguf_find_key(g, (std::string("breeze.bb.") + r.first).c_str());
            if (i >= 0) { gguf_set_val_f32(g, (o + r.second).c_str(), gguf_get_val_f32(g, i)); }
        }
        gguf_set_val_bool(g, (o + "states_only").c_str(), true);
        gguf_set_val_bool(g, (o + "classifier_free_guidance").c_str(), true); // an instruction is followed by comparing with the text without it
        gguf_set_val_str (g, "tokenizer.ggml.model", "gemma4");
        gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
        gguf_set_val_bool(g, "tokenizer.ggml.add_space_prefix", false);
    }
    if (from == "ernie55") {
        const std::string o = std::string(to) + ".attention.";
        const int64_t kv_lora = gguf_compat_int(g, pf + "attention.mla.kv_lora_rank", 512);
        const int64_t rope    = gguf_compat_int(g, pf + "attention.mla.rope_dimension_count", 64);
        const int64_t nope    = gguf_compat_int(g, pf + "attention.mla.key_length_nope", 192);
        const int64_t v_mla   = gguf_compat_int(g, pf + "attention.mla.value_length", 256);
        const int64_t head    = gguf_compat_int(g, pf + "attention.key_length", 512);   // theirs: the sliding-window layers' head size
        gguf_set_val_u32(g, (o + "kv_lora_rank").c_str(),       (uint32_t) kv_lora);
        gguf_set_val_u32(g, (o + "key_length_mla").c_str(),     (uint32_t) (nope + rope));
        gguf_set_val_u32(g, (o + "value_length_mla").c_str(),   (uint32_t) v_mla);
        gguf_set_val_u32(g, (o + "key_length_swa").c_str(),     (uint32_t) head);
        gguf_set_val_u32(g, (o + "value_length_swa").c_str(),   (uint32_t) gguf_compat_int(g, pf + "attention.value_length", head));
        gguf_set_val_u32(g, (o + "key_length").c_str(),         (uint32_t) (kv_lora + rope));   // ours: the full layers' cache row [kv latent | rope]
        gguf_set_val_u32(g, (o + "value_length").c_str(),       (uint32_t) kv_lora);
        if (gguf_find_key(g, (o + "head_count_kv").c_str()) < 0) { gguf_set_val_u32(g, (o + "head_count_kv").c_str(), 1); }   // one KV head (the DSV4 converter's)
        const int64_t ci = gguf_find_key(g, (o + "compress_ratios").c_str());
        if (ci >= 0 && gguf_get_kv_type(g, ci) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, ci) == GGUF_TYPE_INT32) {
            const int32_t * d = (const int32_t *) gguf_get_arr_data(g, ci);
            std::vector<int32_t> r(d, d + gguf_get_arr_n(g, ci));
            for (auto & x : r) { x = x < 0 ? 0 : x; }   // theirs marks the MLA layers -2, ours 0
            gguf_set_arr_data(g, (o + "compress_ratios").c_str(), GGUF_TYPE_INT32, r.data(), r.size());
        }
    }
}

// tensors of such a file that hold metadata, not weights (read into keys by fork/ernie55_sidecar.py): left out of the model's tensors
static inline bool gguf_compat_skip_tensor_fork(const std::string & arch, const std::string & name) {
    return (arch == GGUF_COMPAT_VOXTRAL && name.compare(0, 4, "blk.") != 0 && name != "token_embd.weight" && name != "output_norm.weight") || (arch == GGUF_COMPAT_HIGGS && (name == "output.weight" || name.compare(0, 6, "fused_") == 0 || name.compare(0, 6, "codec.") == 0)) ||
        (arch == GGUF_COMPAT_OMNIVOICE && name.compare(0, 6, "audio_") == 0) ||
        (arch == GGUF_COMPAT_BREEZE && (name.compare(0, 9, "backbone.") != 0 || name == "backbone.audio_embd.weight")) ||
        (arch == "ernie55" && name.compare(0, 16, "output.multimax_") == 0) || (arch == GGUF_COMPAT_QWEN3VL && name.compare(0, 7, "visual.") == 0) ||
        (arch == GGUF_COMPAT_GEMMA4 && name.compare(0, 6, "model.") != 0); // shortcut: a bare file reads no pictures and no sound
}

// a file without a tokenizer: the keys of tokenizer.gguf beside it (fork/ernie55_sidecar.py makes it from the release's tokenizer.json) added to its keys
static inline bool gguf_compat_sidecar_fork(gguf_context * g, const std::string & model_path) {
    if (gguf_find_key(g, "tokenizer.ggml.model") >= 0) { return false; }
    const size_t sl = model_path.find_last_of("/\\");
    const std::string side = (sl == std::string::npos ? std::string() : model_path.substr(0, sl + 1)) + "tokenizer.gguf";
    gguf_init_params p = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * s = gguf_init_from_file(side.c_str(), p);
    if (!s) { return false; }
    const std::string arch_keep = gguf_get_val_str(g, gguf_find_key(g, "general.architecture"));
    gguf_set_kv(g, s);
    gguf_set_val_str(g, "general.architecture", arch_keep.c_str());
    gguf_free(s);
    return true;
}

// a draft file without a tokenizer (Ergo's published DSpark draft): the tokenizer.* keys it lacks come from its target, or from tokenizer.gguf beside the
// target. Its own keys stay (the mask token)
static inline bool gguf_compat_target_vocab_fork(gguf_context * g, const std::string & target_path) {
    if (target_path.empty() || gguf_find_key(g, "tokenizer.ggml.model") >= 0) { return false; }
    const size_t sl = target_path.find_last_of("/\\");
    const std::string beside = (sl == std::string::npos ? std::string() : target_path.substr(0, sl + 1)) + "tokenizer.gguf";
    for (const std::string & f : { target_path, beside }) {
        gguf_init_params p = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * s = gguf_init_from_file(f.c_str(), p);
        const bool has = s && gguf_find_key(s, "tokenizer.ggml.model") >= 0;
        if (has) {
            for (int64_t i = gguf_get_n_kv(s) - 1; i >= 0; --i) {
                const std::string k = gguf_get_key(s, i);
                if (k.compare(0, 10, "tokenizer.") != 0 || gguf_find_key(g, k.c_str()) >= 0) { gguf_remove_key(s, k.c_str()); }
            }
            gguf_set_kv(g, s);
        }
        if (s) { gguf_free(s); }
        if (has) { return true; }
    }
    return false;
}
