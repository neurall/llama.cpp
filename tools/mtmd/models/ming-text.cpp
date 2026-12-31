#include "../mtmd-gen-image.h"

#include "gguf.h"
#include "llama-cpp.h"
#include "../../../src/llama-gguf-compat-fork.h"

#include <cmath>
#include <stdexcept>

// The text encoder of Ming-Image: Ling-mini, a mixture of experts, reads the prompt and then 256 rows that the model learned to ask it with. A small transformer behind it makes the rows
// for the network of them. The rows of the picture have a router of their own, so no text model runs it. Ported from stable-diffusion.cpp.

static constexpr int IMAGE_BEGINS = 157158, IMAGE_ENDS = 157159, IMAGE_ROW = 157157; // tokens
static constexpr float LING_EPS = 1e-6f;

// the tokens of a prompt, by the tokenizer.json of the file
std::vector<int32_t> mtmd_gen_image_ming_tokens(const std::string & tokenizer_json, int n_vocab, const std::string & prompt) {
    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.architecture", "llama");
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g.get(), "tokenizer.ggml.pre",   "bailingmoe2");
    gguf_compat_tokenizer_json(g.get(), tokenizer_json, n_vocab);
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr words(llama_model_init_from_user(g.get(), [](ggml_tensor *, void *) {}, nullptr, params));
    if (!words) {
        throw std::runtime_error("the tokenizer of the text encoder cannot be read");
    }
    const std::string text = u8"<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>" + prompt + "<|role_end|><role>ASSISTANT</role>";
    std::vector<int32_t> res(text.size());
    const int n = llama_tokenize(llama_model_get_vocab(words.get()), text.data(), (int32_t) text.size(), res.data(), (int32_t) res.size(), /* add_special */ false, /* parse_special */ true);
    if (n <= 0) {
        throw std::runtime_error("the prompt cannot be cut into tokens");
    }
    res.resize(n);
    return res;
}

mtmd_gen_image_ming_rows mtmd_gen_image_ming_places(const std::vector<int32_t> & prompt) {
    static constexpr int n_asked = mtmd_graph_ming_text::n_asked, n_turns = mtmd_graph_ming_text::n_turns;
    mtmd_gen_image_ming_rows res;
    res.tokens = prompt;
    res.tokens.push_back(IMAGE_BEGINS);
    const int first = (int) res.tokens.size(), n = first + n_asked + 1;
    res.tokens.insert(res.tokens.end(), n_asked, IMAGE_ROW);
    res.tokens.push_back(IMAGE_ENDS);
    for (int i = 0; i < n; i++) {
        const bool asked = i >= first && i < first + n_asked;
        const int  time = asked ? first : i == n - 1 ? first + 1 : i, col = asked ? i - (n_asked / 2 - 1) : time; // the rows are one line of a picture, counted from the token behind the start
        for (int j = 0; j < n_turns; j++) {
            const float angle = (float) (j < 24 && j % 2 ? col : time) * (1.0f / std::pow(600000.0f, (float) j / n_turns));
            res.cos.push_back(std::cos(angle));
            res.sin.push_back(std::sin(angle));
        }
    }
    return res;
}

// x: [head size, heads, rows]. The first values of a head turn with those n_turns behind them, the rest stays
static ggml_tensor * turned(ggml_context * ctx, ggml_tensor * x, ggml_tensor * c, ggml_tensor * s) {
    const int64_t half = c->ne[0];
    auto values = [&](int64_t at, int64_t n) { return ggml_view_3d(ctx, x, n, x->ne[1], x->ne[2], x->nb[1], x->nb[2], at * x->nb[0]); };
    ggml_tensor * a = values(0, half), * b = values(half, half);
    ggml_tensor * res = ggml_concat(ctx, ggml_sub(ctx, ggml_mul(ctx, a, c), ggml_mul(ctx, b, s)), ggml_add(ctx, ggml_mul(ctx, a, s), ggml_mul(ctx, b, c)), 0);
    return ggml_concat(ctx, res, values(2 * half, x->ne[0] - 2 * half), 0);
}

ggml_tensor * mtmd_graph_ming_text::linear(const std::string & name, ggml_tensor * x) const {
    x = ggml_mul_mat(ctx0, weight("text." + name + ".weight"), x);
    return has("text." + name + ".bias") ? ggml_add(ctx0, x, weight("text." + name + ".bias")) : x;
}

ggml_tensor * mtmd_graph_ming_text::normed(const std::string & name, ggml_tensor * x, float eps) const {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), weight("text." + name + ".weight"));
}

ggml_tensor * mtmd_graph_ming_text::mlp(const std::string & name, ggml_tensor * x) const {
    return linear(name + ".down_proj", ggml_swiglu_split(ctx0, linear(name + ".gate_proj", x), linear(name + ".up_proj", x)));
}

// q, k, v: [head size, heads, rows]
ggml_tensor * mtmd_graph_ming_text::attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) const {
    const float scale = mtmd_half_sum_scale((int) k->ne[2]); // it sums in half precision
    auto turn = [&](ggml_tensor * x) { return ggml_permute(ctx0, x, 0, 2, 1, 3); };
    ggml_tensor * a = ggml_flash_attn_ext(ctx0, turn(q), turn(ggml_cast(ctx0, k, GGML_TYPE_F16)), turn(ggml_cast(ctx0, ggml_scale(ctx0, v, scale), GGML_TYPE_F16)), mask,
            1.0f / std::sqrt((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    return ggml_reshape_2d(ctx0, ggml_scale(ctx0, a, 1.0f / scale), q->ne[0] * q->ne[1], q->ne[2]);
}

ggml_tensor * mtmd_graph_ming_text::outside_groups(ggml_context * ctx, ggml_tensor * asked) {
    static constexpr int n_group = 8, n_group_used = 4;
    const int64_t n = asked->ne[1], n_each = asked->ne[0] / n_group;
    auto best = [&](ggml_tensor * x, int k) { // the k largest values of each row, the largest first
        ggml_tensor * at = ggml_argsort_top_k(ctx, x, k);
        return ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, x, 1, x->ne[0], x->ne[1]), at), k, x->ne[1]);
    };
    ggml_tensor * of_group = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, best(ggml_reshape_2d(ctx, asked, n_each, n_group * n), 2)), n_group, n);
    ggml_tensor * least    = best(of_group, n_group_used);
    least = ggml_cont(ctx, ggml_view_2d(ctx, least, 1, n, least->nb[1], (n_group_used - 1) * least->nb[0]));
    ggml_tensor * out = ggml_step(ctx, ggml_sub(ctx, ggml_repeat(ctx, least, of_group), of_group)); // 1: this group is not used
    out = ggml_reshape_3d(ctx, ggml_scale(ctx, out, -1e30f), 1, n_group, n);
    return ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, out, n_each, n_group, n, 1), n_each * n_group, n);
}

ggml_tensor * mtmd_graph_ming_text::experts(const std::string & name, ggml_tensor * x, int first) const {
    static constexpr int   n_used = 8;
    static constexpr float scale  = 2.5f;
    const int64_t n = x->ne[1], n_embd = x->ne[0];
    ggml_tensor * score = nullptr, * asked = nullptr; // [experts, rows]. The second one only chooses
    auto route = [&](const char * gate, int64_t from, int64_t to) {
        ggml_tensor * s = ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, weight("text." + name + gate + ".proj.weight"), ggml_view_2d(ctx0, x, n_embd, to - from, x->nb[1], from * x->nb[1])));
        ggml_tensor * a = ggml_add(ctx0, s, weight("text." + name + gate + ".expert_bias"));
        score = score ? ggml_concat(ctx0, score, s, 1) : s;
        asked = asked ? ggml_concat(ctx0, asked, a, 1) : a;
    };
    route(".gate", 0, first);
    route(".image_gate", first, first + n_asked);
    route(".gate", first + n_asked, n);

    ggml_tensor * chosen = ggml_argsort_top_k(ctx0, ggml_add(ctx0, asked, outside_groups(ctx0, asked)), n_used); // [used, rows]
    ggml_tensor * part   = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, score->ne[0], n), chosen), n_used, n);
    part = ggml_scale(ctx0, ggml_div(ctx0, part, ggml_sum_rows(ctx0, part)), scale);

    ggml_tensor * y = ggml_swiglu(ctx0, ggml_mul_mat_id(ctx0, weight("text." + name + ".experts.gate_up_proj.weight"), ggml_reshape_3d(ctx0, x, n_embd, 1, n), chosen));
    y = ggml_mul(ctx0, ggml_mul_mat_id(ctx0, weight("text." + name + ".experts.down_proj.weight"), y, chosen), ggml_reshape_3d(ctx0, part, 1, n_used, n));
    ggml_tensor * out = mlp(name + ".shared_experts", x);
    for (int i = 0; i < n_used; i++) {
        out = ggml_add(ctx0, out, ggml_view_2d(ctx0, y, n_embd, n, y->nb[2], i * y->nb[1]));
    }
    return out;
}

ggml_cgraph * mtmd_graph_ming_text::build(int n_prompt) {
    GGML_ASSERT(lanes.empty());
    static constexpr int d_head = 128;
    const int first = n_prompt + 1, n = first + n_asked + 1; // the first of the rows that ask, all rows
    ggml_tensor * tokens = input(GGML_TYPE_I32, "inp_tokens", n);
    ggml_tensor * mask   = input(GGML_TYPE_F16, "inp_mask", n, n);
    ggml_tensor * c      = input(GGML_TYPE_F32, "inp_cos", n_turns, 1, n), * s = input(GGML_TYPE_F32, "inp_sin", n_turns, 1, n);
    ggml_tensor * place  = input(GGML_TYPE_I32, "inp_place", n_asked);

    ggml_tensor * x = ggml_get_rows(ctx0, weight("text.thinker.embed_tokens.weight"), tokens);
    const int64_t n_embd = x->ne[0];
    auto some = [&](ggml_tensor * x, int from, int count) { return ggml_view_2d(ctx0, x, x->ne[0], count, x->nb[1], from * x->nb[1]); };
    x = ggml_concat(ctx0, ggml_concat(ctx0, some(x, 0, first), weight("text.query_tokens"), 1), some(x, first + n_asked, 1), 1);
    ggml_tensor * read = nullptr; // of the prompt: what goes into two of the layers and what comes out behind the last one, behind each other
    int il = 0;
    for (;; il++) {
        const std::string name = "thinker.layers." + std::to_string(il);
        if (!has("text." + name + ".input_layernorm.weight")) {
            break;
        }
        if (il == 5 || il == 12) {
            read = read ? ggml_concat(ctx0, read, some(x, 0, n_prompt), 0) : some(x, 0, n_prompt);
        }
        ggml_tensor * qkv = linear(name + ".attention.query_key_value", normed(name + ".input_layernorm", x, LING_EPS));
        const int64_t n_head = n_embd / d_head, n_head_kv = (qkv->ne[0] - n_embd) / (2 * d_head);
        auto heads = [&](int64_t at, int64_t count) { return ggml_view_3d(ctx0, qkv, d_head, count, n, d_head * qkv->nb[0], qkv->nb[1], at * d_head * qkv->nb[0]); };
        ggml_tensor * q = turned(ctx0, normed(name + ".attention.q_norm", heads(0, n_head), LING_EPS), c, s);
        ggml_tensor * k = turned(ctx0, normed(name + ".attention.k_norm", heads(n_head, n_head_kv), LING_EPS), c, s);
        x = ggml_add(ctx0, x, linear(name + ".attention.dense", attention(q, k, heads(n_head + n_head_kv, n_head_kv), mask)));
        ggml_tensor * y = normed(name + ".post_attention_layernorm", x, LING_EPS);
        x = ggml_add(ctx0, x, has("text." + name + ".mlp.gate_proj.weight") ? mlp(name + ".mlp", y) : experts(name + ".mlp", y, first));
    }
    if (il <= 12) {
        throw std::runtime_error("the text encoder has only " + std::to_string(il) + " layers");
    }
    x = normed("thinker.norm", x, LING_EPS);
    ggml_tensor * direct = linear("proj_directvlm.1", normed("proj_directvlm.0", ggml_concat(ctx0, read, some(x, 0, n_prompt), 0), 1e-5f));

    // all of the rows that asked see each other
    x = linear("proj_in", some(x, first, n_asked));
    for (il = 0;; il++) {
        const std::string name = "connector.layers." + std::to_string(il);
        if (!has("text." + name + ".input_layernorm.weight")) {
            break;
        }
        ggml_tensor * y = normed(name + ".input_layernorm", x, LING_EPS);
        auto heads = [&](const char * proj) {
            ggml_tensor * h = linear(name + ".self_attn." + proj, y);
            return ggml_reshape_3d(ctx0, h, d_head, h->ne[0] / d_head, n_asked);
        };
        auto placed = [&](ggml_tensor * h) { return ggml_rope_ext(ctx0, h, place, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f); };
        x = ggml_add(ctx0, x, linear(name + ".self_attn.o_proj", attention(placed(heads("q_proj")), placed(heads("k_proj")), heads("v_proj"), nullptr)));
        x = ggml_add(ctx0, x, mlp(name + ".mlp", normed(name + ".post_attention_layernorm", x, LING_EPS)));
    }
    x = linear("proj_out", normed("connector.norm", x, LING_EPS));
    return finish(ggml_concat(ctx0, ggml_pad(ctx0, x, (int) (direct->ne[0] - x->ne[0]), 0, 0, 0), direct, 1));
}
