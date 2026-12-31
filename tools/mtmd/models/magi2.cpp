#include "../mtmd-gen-image.h"

#include <algorithm>
#include <cmath>

// MAGI 2: clips with sound from a description. The rows of the clip, of its sound and of the prompt go through one transformer together. Each row is four streams that every attention and
// every MLP mixes anew; the MLPs are 16 heads that choose 8 of 256 experts each. Ported from the inference code of Sand AI.

static constexpr int   MG_HEAD = 128, MG_WIDE = 160; // values of a head; with room for the key that stands for nothing
static constexpr int   MG_TURNED = 96;               // the first values of a head turn with the place, the others do not: the width of the network / the heads that ask (6144 / 64)
static constexpr int   MG_USED = 8;                  // experts of a head
static constexpr float MG_SHARE = 5.16f, MG_EPS = 1e-6f;

int mtmd_graph_magi::latent_frames(int n_frames) { return (n_frames - 1 + 3) / 4 + 1; }
int mtmd_graph_magi::sound_rows(int n_latent) { return std::max(1, (int) std::ceil((1 + 4 * (n_latent - 1)) / fps * (44100.0 / 1024.0))); }

float mtmd_graph_magi::level_shifted(float level, float from, float to) {
    const float t = level / (from - (from - 1.0f) * level); // the even step of it
    return to * t / (1.0f + (to - 1.0f) * t);
}

std::vector<float> mtmd_graph_magi::waves(const std::vector<float> & levels) {
    static constexpr int n = n_time / 2;
    std::vector<float> res;
    for (const float level : levels) {
        for (int k = 0; k < 2; k++) {
            for (int i = 0; i < n; i++) {
                const float angle = 1000.0f * level * std::exp(-std::log(10000.0f) * i / n);
                res.push_back(k == 0 ? std::cos(angle) : std::sin(angle));
            }
        }
    }
    return res;
}

mtmd_graph_magi::places_t mtmd_graph_magi::places(int n_latent, int rows, int cols, int n_sound, int n_text) {
    static constexpr int n = MG_TURNED / 8;
    static constexpr double units = 5.0; // of the axis of time in a second
    places_t res;
    auto add = [&](double order, double t, double y, double x) {
        for (const double at : { order, t, y, x }) {
            for (int i = 0; i < n; i++) {
                const float angle = (float) at * (1.0f / std::pow(10000.0f, (float) i / n));
                res.cos.push_back(std::cos(angle));
                res.sin.push_back(std::sin(angle));
            }
        }
    };
    const double seconds = std::max((1.0 + 4.0 * (n_latent - 1)) / fps, n_sound * 1024.0 / 44100.0);
    for (int t = 0; t < n_latent; t++) { // the first one is one frame, the others share the rest
        const double at = t == 0 ? 0.0 : 1.0 / fps + (seconds - 1.0 / fps) / (n_latent - 1) * (t - 0.5);
        for (int y = 0; y < rows; y++) { for (int x = 0; x < cols; x++) { add(0, at * units, y - (rows - 1) / 2.0, x - (cols - 1) / 2.0); } }
    }
    for (int i = 0; i < n_sound; i++) { add(1, (i + 0.5) * seconds / n_sound * units, 0, 0); }
    for (int i = 0; i < n_text; i++)  { add((n_sound > 0 ? 2 : 1) + i, 0, 0, 0); }
    return res;
}

// rows of the last dimension
ggml_tensor * mtmd_graph_magi::rows(ggml_tensor * x, int64_t from, int64_t n) const {
    return x->ne[2] > 1 ? ggml_view_3d(ctx0, x, x->ne[0], x->ne[1], n, x->nb[1], x->nb[2], from * x->nb[2]) : ggml_view_2d(ctx0, x, x->ne[0], n, x->nb[1], from * x->nb[1]);
}

// f for the rows of each kind with the name of their weights, or once where all kinds share them
ggml_tensor * mtmd_graph_magi::by_kind(const std::string & name, ggml_tensor * x, const std::function<ggml_tensor * (const std::string &, ggml_tensor *)> & f) const {
    if (has(name + ".weight")) { return f(name, x); }
    ggml_tensor * res = nullptr;
    const int dim = x->ne[2] > 1 ? 2 : 1;
    for (int k = 0, from = 0; k < 3; from += n_of[k++]) {
        if (n_of[k] == 0) { continue; }
        ggml_tensor * y = f(name + "." + std::to_string(k), rows(x, from, n_of[k]));
        res = res ? ggml_concat(ctx0, res, y, dim) : y;
    }
    return res;
}

ggml_tensor * mtmd_graph_magi::linear(const std::string & name, ggml_tensor * x) const {
    return by_kind(name, x, [&](const std::string & name, ggml_tensor * x) {
        return ggml_mul_mat_ext(ctx0, weight(name + ".weight"), x, has(name + ".scale") ? weight(name + ".scale") : nullptr, nullptr);
    });
}

ggml_tensor * mtmd_graph_magi::normed(const std::string & name, ggml_tensor * x) const {
    return by_kind(name, x, [&](const std::string & name, ggml_tensor * x) { return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, MG_EPS), weight(name + ".weight")); });
}

// gate and value stand behind each other in the first dimension
ggml_tensor * mtmd_graph_magi::gated(ggml_tensor * x) const {
    const int64_t n = x->ne[0] / 2;
    auto half = [&](int i) { return ggml_view_4d(ctx0, x, n, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], i * n * x->nb[0]); };
    ggml_tensor * gate = ggml_clamp(ctx0, ggml_cont(ctx0, half(0)), -INFINITY, 7.0f), * value = ggml_clamp(ctx0, ggml_cont(ctx0, half(1)), -7.0f, 7.0f);
    gate = ggml_mul(ctx0, gate, ggml_sigmoid(ctx0, ggml_scale(ctx0, gate, 1.702f)));
    return ggml_mul(ctx0, gate, ggml_scale_bias(ctx0, value, 1.0f, 1.0f));
}

void mtmd_graph_magi::each(const std::function<void(size_t j)> & f) {
    for (size_t j = 0; j < lanes_of(lane_rows).size(); j++) {
        on_lane(j, [&](int from, int to) {
            for (int k = 0, base = 0; k < 3; base += n_all[k++]) { n_of[k] = std::max(0, std::min(to, base + n_all[k]) - std::max(from, base)); }
            f(j);
        });
    }
}

// the parts of all cards behind each other
ggml_tensor * mtmd_graph_magi::joined(const parts_t & x, int dim) const {
    ggml_tensor * res = nullptr;
    for (ggml_tensor * t : x) { res = res ? ggml_concat(ctx0, res, t, dim) : t; }
    return res;
}

// A card's queue keeps its order: what another card reads of it has to be sent before its next long work, not behind it. So all parts come first in the graph, then all copies
mtmd_graph_magi::parts_t mtmd_graph_magi::exchanged(const std::vector<parts_t> & x, int dim) {
    parts_t res(x.size());
    if (x.size() > 1) {
        for (const parts_t & reads : x) {
            for (ggml_tensor * t : reads) { ggml_build_forward_expand(gf, t); }
        }
    }
    each([&](size_t j) { res[j] = joined(x[j], dim); });
    if (x.size() > 1) {
        for (ggml_tensor * t : res) { ggml_build_forward_expand(gf, t); }
    }
    return res;
}

mtmd_graph_magi::parts_t mtmd_graph_magi::attention(const std::string & name, parts_t x, const parts_t & c, const parts_t & s) {
    const int64_t n = lane_rows, n_heads = weight(name + ".sinks")->ne[0];
    parts_t open(x.size()), q(x.size()), k(x.size()), v(x.size());
    int64_t n_kv = 0; // each of them serves some heads that ask
    each([&](size_t j) {
        const int64_t n = x[j]->ne[1];
        x[j] = normed(name + ".pre_norm", x[j]);
        open[j] = ggml_sigmoid(ctx0, linear(name + ".linear_g", x[j])); // how much of each head goes on
        ggml_tensor * qkv = linear(name + ".linear_qkv", x[j]);
        n_kv = (qkv->ne[0] / MG_HEAD - n_heads) / 2;
        auto part = [&](int64_t from, int64_t n_head) { return ggml_view_3d(ctx0, qkv, MG_HEAD, n_head, n, MG_HEAD * qkv->nb[0], qkv->nb[1], from * MG_HEAD * qkv->nb[0]); };
        auto turned = [&](ggml_tensor * y) {
            y = ggml_cont(ctx0, y);
            const int64_t half = MG_TURNED / 2;
            ggml_tensor * a = ggml_view_3d(ctx0, y, half, y->ne[1], n, y->nb[1], y->nb[2], 0), * b = ggml_view_3d(ctx0, y, half, y->ne[1], n, y->nb[1], y->nb[2], half * y->nb[0]);
            ggml_tensor * still = ggml_view_3d(ctx0, y, MG_HEAD - MG_TURNED, y->ne[1], n, y->nb[1], y->nb[2], MG_TURNED * y->nb[0]);
            ggml_tensor * res   = ggml_concat(ctx0, ggml_sub(ctx0, ggml_mul(ctx0, a, c[j]), ggml_mul(ctx0, b, s[j])), ggml_add(ctx0, ggml_mul(ctx0, b, c[j]), ggml_mul(ctx0, a, s[j])), 0);
            return ggml_concat(ctx0, res, still, 0);
        };
        q[j] = turned(normed(name + ".q_norm", part(0, n_heads)));
        k[j] = turned(normed(name + ".k_norm", part(n_heads, n_kv)));
        v[j] = ggml_cont(ctx0, part(n_heads + n_kv, n_kv));
    });
    const parts_t keys = exchanged(std::vector<parts_t>(x.size(), k), 2), values = exchanged(std::vector<parts_t>(x.size(), v), 2);
    each([&](size_t j) { // its rows ask those of all cards
        // One more key has a fixed closeness for each head and no value. It is 1 in a place where all others are 0, and there each q has that closeness
        const float scale = 1.0f / std::sqrt((float) MG_HEAD);
        const int64_t own = x[j]->ne[1];
        ggml_tensor * close = ggml_pad(ctx0, ggml_scale(ctx0, ggml_reshape_3d(ctx0, weight(name + ".sinks"), 1, n_heads, 1), 1.0f / scale), MG_WIDE - MG_HEAD - 1, 0, 0, 0);
        ggml_tensor * ask = ggml_concat(ctx0, q[j], ggml_repeat_4d(ctx0, close, MG_WIDE - MG_HEAD, n_heads, own, 1), 0);
        ggml_tensor * key = ggml_pad(ctx0, keys[j], MG_WIDE - MG_HEAD, 0, 1, 0);
        ggml_tensor * place = ggml_view_3d(ctx0, key, 1, n_kv, 1, key->nb[1], key->nb[2], n * key->nb[2] + MG_HEAD * key->nb[0]);
        key = ggml_acc(ctx0, key, ggml_scale_bias(ctx0, ggml_cont(ctx0, place), 0.0f, 1.0f), key->nb[1], key->nb[2], key->nb[3], n * key->nb[2] + MG_HEAD * key->nb[0]);
        ggml_tensor * val = ggml_scale(ctx0, ggml_pad(ctx0, values[j], MG_WIDE - MG_HEAD, 0, 1, 0), mtmd_half_sum_scale((int) n));
        auto half = [&](ggml_tensor * y) { return ggml_permute(ctx0, ggml_cast(ctx0, y, GGML_TYPE_F16), 0, 2, 1, 3); };
        ggml_tensor * out = ggml_flash_attn_ext(ctx0, ggml_permute(ctx0, ask, 0, 2, 1, 3), half(key), half(val), nullptr, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        out = ggml_scale(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, out, MG_HEAD, n_heads, own, out->nb[1], out->nb[2], 0)), 1.0f / mtmd_half_sum_scale((int) n));
        out = ggml_mul(ctx0, out, ggml_reshape_3d(ctx0, open[j], 1, n_heads, own));
        x[j] = linear(name + ".linear_proj", ggml_reshape_2d(ctx0, out, MG_HEAD * n_heads, own));
    });
    return x;
}

int mtmd_graph_magi::first_head(size_t card, size_t n_cards, int n_heads) { return (int) (n_heads * card / n_cards); }

// Each card has the experts of some heads and computes them for all rows
mtmd_graph_magi::parts_t mtmd_graph_magi::experts(const std::string & name, parts_t x) {
    const size_t n_cards = x.size();
    int n_heads = 0;
    while (has(name + ".moe_mlp." + std::to_string(n_heads) + ".router.weight")) { n_heads++; }
    std::vector<parts_t> in(n_cards, parts_t(n_cards)), done = in; // [reads][writes]
    each([&](size_t j) {
        x[j] = linear(name + ".split_linear", x[j]);
        const int64_t width = x[j]->ne[0] / n_heads;
        for (size_t i = 0; i < n_cards; i++) {
            const int first = first_head(i, n_cards, n_heads), count = first_head(i + 1, n_cards, n_heads) - first;
            in[i][j] = n_cards == 1 ? x[j] : ggml_cont(ctx0, ggml_view_2d(ctx0, x[j], count * width, x[j]->ne[1], x[j]->nb[1], first * width * x[j]->nb[0]));
        }
    });
    const parts_t read = exchanged(in, 1);
    each([&](size_t j) {
        ggml_tensor * res = heads(name, read[j], first_head(j, n_cards, n_heads), first_head(j + 1, n_cards, n_heads));
        for (size_t i = 0, at = 0; i < n_cards; at += x[i++]->ne[1]) { done[i][j] = n_cards == 1 ? res : ggml_cont(ctx0, rows(res, at, x[i]->ne[1])); }
    });
    const parts_t answers = exchanged(done, 0);
    each([&](size_t j) { x[j] = linear(name + ".merge_linear", answers[j]); });
    return x;
}

// the heads [from, to), x: what they read
ggml_tensor * mtmd_graph_magi::heads(const std::string & name, ggml_tensor * x, int from_head, int to_head) const {
    const int64_t n = x->ne[1];
    ggml_tensor * res = nullptr;
    for (int h = from_head; h < to_head; h++) {
        const std::string head = name + ".moe_mlp." + std::to_string(h) + ".";
        const int64_t width = weight(head + "router.weight")->ne[0];
        ggml_tensor * in     = ggml_cont(ctx0, ggml_view_2d(ctx0, x, width, n, x->nb[1], (h - from_head) * width * x->nb[0]));
        ggml_tensor * score  = ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, weight(head + "router.weight"), in));
        ggml_tensor * chosen = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, ggml_add(ctx0, score, weight(head + "router.expert_bias")), MG_USED)); // [used, rows], without gaps
        ggml_tensor * share  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, score->ne[0], n), chosen), MG_USED, n);
        share = ggml_scale(ctx0, ggml_div(ctx0, share, ggml_sum_rows(ctx0, share)), MG_SHARE);

        static constexpr int64_t n_piece = 2048; // rows at once: an expert's hidden values are 128 KiB a row
        ggml_tensor * out = nullptr;
        for (int64_t from = 0; from < n; from += n_piece) {
            const int64_t count = std::min(n_piece, n - from);
            ggml_tensor * ids = ggml_cont(ctx0, ggml_view_2d(ctx0, chosen, MG_USED, count, chosen->nb[1], from * chosen->nb[1]));
            ggml_tensor * y = ggml_mul_mat_id_ext(ctx0, weight(head + "W_gate_up.weight"), ggml_reshape_3d(ctx0, ggml_view_2d(ctx0, in, width, count, in->nb[1], from * in->nb[1]), width, 1, count), ids, weight(head + "W_gate_up.scale"), nullptr);
            y = ggml_mul_mat_id_ext(ctx0, weight(head + "W_down.weight"), gated(y), ids, weight(head + "W_down.scale"), nullptr);
            y = ggml_mul(ctx0, y, ggml_reshape_3d(ctx0, ggml_view_2d(ctx0, share, MG_USED, count, share->nb[1], from * share->nb[1]), 1, MG_USED, count));
            ggml_tensor * sum = nullptr;
            for (int i = 0; i < MG_USED; i++) {
                ggml_tensor * one = ggml_view_2d(ctx0, y, width, count, y->nb[2], i * y->nb[1]);
                sum = sum ? ggml_add(ctx0, sum, one) : one;
            }
            out = out ? ggml_concat(ctx0, out, sum, 1) : sum;
        }
        res = res ? ggml_concat(ctx0, res, out, 0) : out;
    }
    return res;
}

mtmd_graph_magi::parts_t mtmd_graph_magi::mlp(const std::string & name, parts_t x) {
    const bool dense = !has(name + ".split_linear.weight");
    parts_t shared(x.size());
    each([&](size_t j) {
        x[j] = normed(name + ".pre_norm", x[j]);
        if (dense) {
            x[j] = linear(name + ".down_proj", gated(linear(name + ".gate_up_proj", x[j])));
            return;
        }
        shared[j] = linear(name + ".shared_down_proj", gated(linear(name + ".shared_gate_up_proj", x[j])));
        shared[j] = ggml_add(ctx0, shared[j], linear(name + ".modality_down_proj", gated(linear(name + ".modality_gate_up_proj", x[j]))));
    });
    if (dense) { return x; }
    x = experts(name, x);
    each([&](size_t j) { x[j] = ggml_add(ctx0, x[j], shared[j]); });
    return x;
}

// x: all streams of a row behind each other. f reads one mixture of them; its result goes into each of them, which are mixed too
mtmd_graph_magi::parts_t mtmd_graph_magi::mixed(const std::string & name, parts_t all, const std::function<parts_t (parts_t)> & f) {
    parts_t one_of(all.size()), backs(all.size()), shares(all.size());
    auto stream = [&](ggml_tensor * x, int i) { return ggml_view_2d(ctx0, x, x->ne[0] / n_streams, x->ne[1], x->nb[1], i * (x->ne[0] / n_streams) * x->nb[0]); };
    auto factor = [&](ggml_tensor * of, int i) { return ggml_view_2d(ctx0, of, 1, of->ne[1], of->nb[1], i * of->nb[0]); };
    auto sum_of = [&](ggml_tensor * x, ggml_tensor * of, int first) {
        ggml_tensor * sum = nullptr;
        for (int j = 0; j < n_streams; j++) {
            ggml_tensor * y = ggml_mul(ctx0, stream(x, j), factor(of, first + j));
            sum = sum ? ggml_add(ctx0, sum, y) : y;
        }
        return sum;
    };
    each([&](size_t card) {
        ggml_tensor * x = all[card];
        const int64_t n = x->ne[1];
        ggml_tensor * h = ggml_add(ctx0, linear(name + ".proj", ggml_rms_norm(ctx0, x, MG_EPS)), weight(name + ".bias"));
        auto some = [&](int64_t from, int64_t count) { return ggml_cont(ctx0, ggml_view_2d(ctx0, h, count, n, h->nb[1], from * h->nb[0])); };
        ggml_tensor * in = ggml_sigmoid(ctx0, some(0, n_streams)), * back = ggml_scale(ctx0, ggml_sigmoid(ctx0, some(n_streams, n_streams)), 2.0f);

        // which part of each stream goes into each: rows and columns with a sum of 1. A factor for each row and each column finds them, in 20 rounds
        ggml_tensor * m  = ggml_soft_max(ctx0, ggml_reshape_3d(ctx0, some(2 * n_streams, n_streams * n_streams), n_streams, n_streams, n)); // [from, to, rows]
        ggml_tensor * mt = ggml_cont(ctx0, ggml_permute(ctx0, m, 1, 0, 2, 3)), * one = ggml_fill(ctx0, ggml_reshape_3d(ctx0, in, n_streams, 1, n), 1.0f), * to = one, * from = one;
        for (int i = 0; i < 20; i++) {
            from = ggml_div(ctx0, one, ggml_reshape_3d(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, mt, to)), n_streams, 1, n));
            to   = ggml_div(ctx0, one, ggml_reshape_3d(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, m, from)), n_streams, 1, n));
        }
        m = ggml_mul(ctx0, ggml_mul(ctx0, m, from), ggml_reshape_3d(ctx0, to, 1, n_streams, n));

        one_of[card] = sum_of(x, in, 0);
        backs[card]  = back;
        shares[card] = ggml_reshape_2d(ctx0, m, n_streams * n_streams, n);
    });
    const parts_t added = f(one_of);
    each([&](size_t card) { // all that the mixing reads stands before it in the graph: its nodes follow each other and a backend can compute them in one kernel
        for (ggml_tensor * t : { added[card], backs[card], shares[card] }) { ggml_build_forward_expand(gf, t); }
        ggml_tensor * res = nullptr;
        for (int i = 0; i < n_streams; i++) {
            ggml_tensor * y = ggml_add(ctx0, sum_of(all[card], shares[card], i * n_streams), ggml_mul(ctx0, added[card], factor(backs[card], i)));
            res = res ? ggml_concat(ctx0, res, y, 0) : y;
        }
        all[card] = res;
    });
    return all;
}

// shortcut: several GPUs share only layers between the first and the last part, those are the large ones
ggml_cgraph * mtmd_graph_magi::build_velocity(int n_clip, int n_sound, int n_text) {
    make_room(lanes_of(n_clip + n_sound + n_text).size(), 24);
    n_all = n_of = { n_clip, n_sound, n_text };
    ggml_tensor * out = nullptr;
    const int n = n_clip + n_sound + n_text;
    lane_rows = n;
    const size_t n_cards = lanes_of(n).size();
    ggml_tensor * c = input(GGML_TYPE_F32, "inp_cos", MG_TURNED / 2, 1, n), * s = input(GGML_TYPE_F32, "inp_sin", MG_TURNED / 2, 1, n);
    parts_t x(n_cards), cs(n_cards), ss(n_cards);
    const int n_layer = model.hparams.n_layer, last = to > 0 ? to : layers_of(n_layer);
    GGML_ASSERT(n_cards == 1 || (from > 0 && last < layers_of(n_layer)));
    ggml_tensor * all = from > 0 && here.empty() ? input(GGML_TYPE_F32, "inp_rows", n_streams * model.hparams.n_embd, n) : nullptr;
    int at = 0;
    each([&](size_t j) {
        const int own = n_of[0] + n_of[1] + n_of[2];
        cs[j] = n_cards == 1 ? c : rows(c, at, own);
        ss[j] = n_cards == 1 ? s : rows(s, at, own);
        x[j]  = !here.empty() ? here[j] : all ? (n_cards == 1 ? all : rows(all, at, own)) : first_rows();
        at += own;
    });
    for (int il = from; il < last; il++) {
        const std::string name = "dit.block.layers." + std::to_string(il) + ".";
        x = mixed(name + "mhc_attn", x, [&](parts_t y) { return attention(name + "attention", y, cs, ss); });
        x = mixed(name + "mhc_mlp",  x, [&](parts_t y) { return mlp(name + "mlp", y); });
    }
    if (!here.empty()) {
        each([&](size_t j) { ggml_build_forward_expand(gf, ggml_cpy(ctx0, x[j], here[j])); });
        return gf;
    }
    on_lane(0, [&](int, int) {
        out = joined(x, 1);
        if (last < layers_of(n_layer)) { return; }
        auto end = [&](const char * name, int from, int count) {
            ggml_tensor * y = ggml_mul_mat(ctx0, weight(std::string("dit.post_adapter.final_linear_") + name + ".weight"), ggml_rms_norm(ctx0, rows(out, from, count), MG_EPS));
            return ggml_reshape_1d(ctx0, y, ggml_nelements(y));
        };
        out = ggml_concat(ctx0, end("audio", n_clip, n_sound), end("video", 0, n_clip), 0);
    });
    return finish(out);
}

// the rows of the clip, the sound and the text as the first layer reads them
ggml_tensor * mtmd_graph_magi::first_rows() const {
    ggml_tensor * clip  = input(GGML_TYPE_F32, "inp_latent", n_latent, n_all[0]), * sound = input(GGML_TYPE_F32, "inp_sound", n_sound_values, n_all[1]);
    ggml_tensor * text  = input(GGML_TYPE_F32, "inp_text", weight("dit.pre_adapter.text_embedder.weight")->ne[0], n_all[2]), * time = input(GGML_TYPE_F32, "inp_time", n_time, 3), * x = nullptr;
    int kind = 0;
    for (const auto & [name, in] : { std::pair<const char *, ggml_tensor *>{ "video", clip }, { "audio", sound }, { "text", text } }) {
        const std::string of = std::string("dit.pre_adapter.") + name + "_embedder";
        ggml_tensor * y = ggml_add(ctx0, ggml_mul_mat(ctx0, weight(of + ".weight"), in), weight(of + ".bias"));
        const int64_t width = y->ne[0];
        y = ggml_view_2d(ctx0, y, width - n_time, y->ne[1], y->nb[1], n_time * y->nb[0]); // in the place of its first values stands the noise level
        y = ggml_concat(ctx0, ggml_repeat_4d(ctx0, ggml_view_2d(ctx0, time, n_time, 1, time->nb[1], kind++ * time->nb[1]), n_time, y->ne[1], 1, 1), y, 0);
        x = x ? ggml_concat(ctx0, x, y, 1) : y;
    }
    return x;
}

ggml_tensor * mtmd_graph_magi_sound::before(ggml_tensor * x) {
    static constexpr int n_head_values = 32;
    static constexpr float eps = 1e-5f;
    const int64_t width = x->ne[0], n = x->ne[1], n_head = width / n_head_values;
    ggml_tensor * pos = input(GGML_TYPE_I32, "inp_pos", n);
    x = ggml_add(ctx0, ggml_mul(ctx0, x, weight("sound.std")), weight("sound.mean"));
    for (int il = 0; has("sound.transformers.layers." + std::to_string(il) + ".pre_norm.gamma"); il++) {
        const std::string name = "sound.transformers.layers." + std::to_string(il) + ".";
        auto normed = [&](const char * of) { return ggml_mul(ctx0, ggml_norm(ctx0, x, eps), weight(name + of + ".gamma")); };
        ggml_tensor * qkv = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, weight(name + "self_attn.to_qkv.weight"), normed("pre_norm")), n_head_values, n_head, 3, n);
        auto part = [&](int i) { return ggml_cont(ctx0, ggml_view_3d(ctx0, qkv, n_head_values, n_head, n, qkv->nb[1], qkv->nb[3], i * qkv->nb[2])); };
        auto turned = [&](ggml_tensor * y) { return ggml_permute(ctx0, ggml_rope_ext(ctx0, y, pos, nullptr, n_head_values, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f), 0, 2, 1, 3); };
        ggml_tensor * share = ggml_mul_mat(ctx0, turned(part(1)), turned(part(0)));
        ggml_prec_set_acc(share, GGML_PREC_F32);
        share = ggml_soft_max_ext(ctx0, share, nullptr, 1.0f / std::sqrt((float) n_head_values), 0.0f);
        ggml_tensor * y = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, part(2), 1, 2, 0, 3)), share);
        y = ggml_cont_2d(ctx0, ggml_permute(ctx0, y, 0, 2, 1, 3), width, n);
        x = ggml_add(ctx0, x, ggml_mul_mat(ctx0, weight(name + "self_attn.to_out.weight"), y));
        y = ggml_add(ctx0, ggml_mul_mat(ctx0, weight(name + "ff.ff.0.proj.weight"), normed("ff_norm")), weight(name + "ff.ff.0.proj.bias"));
        auto half = [&](int i) { return ggml_view_2d(ctx0, y, y->ne[0] / 2, n, y->nb[1], i * y->nb[1] / 2); };
        y = ggml_mul(ctx0, half(0), ggml_silu(ctx0, ggml_cont(ctx0, half(1))));
        x = ggml_add(ctx0, x, ggml_add(ctx0, ggml_mul_mat(ctx0, weight(name + "ff.ff.2.weight"), y), weight(name + "ff.ff.2.bias")));
    }
    return x;
}
