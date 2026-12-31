// the picture and video networks cut over several cards by the matrix split of the text models, against the same network run whole. The cards are CPU backends
#include "testing.h"

#include "mtmd-gen-image.h"
#include "mtmd-split.h"
#include "mtmd-split-plan.h"
#include "mtmd-lane-card.h"
#include "llama-fork.h"

#include "../ggml/src/ggml-matrix-split-fork.h"
#include "../src/llama-layerlist-fork.h"

#include <cmath>
#include <cstring>
#include <random>
#include <sstream>

// ggml/src/ggml-backend.cpp
extern "C" GGML_API void ggml_backend_sched_reserve_size_placed_fork(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);

LLAMA_API size_t llama_layer_pool_room_fork(ggml_backend_dev_t dev); // src/llama-moecache-fork.cpp
LLAMA_API void llama_pool_who_fork(int kind, const char * who);
LLAMA_API bool llama_layer_pool_lay_fork(const llama_layer_list_fork & ll, size_t front);
LLAMA_API void llama_layer_pool_lift_fork(void);
LLAMA_API void llama_layer_pool_close_fork(void);
extern "C" GGML_API size_t ggml_backend_pool_left_fork(ggml_backend_dev_t dev);
LLAMA_API bool llama_media_hold_fork(ggml_backend_dev_t dev, size_t bytes, ggml_backend_buffer_t * buf, size_t * at, size_t was[2]);
LLAMA_API void llama_media_drop_fork(ggml_backend_dev_t dev, const size_t was[2]);

static constexpr int d_head = 128, n_head = 4, n_embd = d_head * n_head, n_layer = 2, n_ff = 4 * n_embd, n_text_embd = 48, n_values = 16;

static ggml_backend_buffer_type_t host_buft = nullptr; // set: the cards are real ones, what goes up to them lies in pinned memory

struct network {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    mtmd_gen_image_weights weights;
    std::mt19937 rng { 1 };

    network() {
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 256, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ctx.reset(ggml_init(params));
    }
    void add(const std::string & name, int64_t n0, int64_t n1 = 1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, ("v.gen.dit." + name).c_str());
        weights["v.gen.dit." + name] = t;
    }
    void linear(const std::string & name, int64_t n_in, int64_t n_out, bool bias) {
        add(name + ".weight", n_in, n_out);
        if (bias) {
            add(name + ".bias", n_out);
        }
    }
    void fill(ggml_backend_t host) {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), host_buft ? host_buft : ggml_backend_get_default_buffer_type(host)));
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & [name, t] : weights) {
            const bool norm = name.find("norm_q") != std::string::npos || name.find("norm_k") != std::string::npos || name.find("norm3.weight") != std::string::npos;
            std::normal_distribution<float> d(norm ? 1.0f : 0.0f, norm ? 0.1f : 1.0f / std::sqrt((float) t->ne[0]));
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                ((float *) t->data)[i] = d(rng);
            }
        }
    }
};

static void make_wan(network & n, int n_layer = ::n_layer) {
    n.linear("patch_embedding", n_values, n_embd, true);
    n.linear("text_embedding.0", n_text_embd, n_embd, true);
    n.linear("text_embedding.2", n_embd, n_embd, true);
    n.linear("time_embedding.0", 256, n_embd, true);
    n.linear("time_embedding.2", n_embd, n_embd, true);
    n.linear("time_projection.1", n_embd, 6 * n_embd, true);
    n.linear("head.head", n_embd, n_values, true);
    n.add("head.modulation", n_embd, 2);
    for (int il = 0; il < n_layer; il++) {
        const std::string b = "blocks." + std::to_string(il);
        n.add(b + ".modulation", n_embd, 6);
        n.add(b + ".norm3.weight", n_embd);
        n.add(b + ".norm3.bias", n_embd);
        for (const char * a : { ".self_attn", ".cross_attn" }) {
            for (const char * m : { ".q", ".k", ".v", ".o" }) {
                n.linear(b + a + m, n_embd, n_embd, true);
            }
            n.add(b + a + ".norm_q.weight", n_embd);
            n.add(b + a + ".norm_k.weight", n_embd);
        }
        n.linear(b + ".ffn.0", n_embd, n_ff, true);
        n.linear(b + ".ffn.2", n_ff, n_embd, true);
    }
}

static void make_qwen(network & n, int n_layer = ::n_layer) {
    n.linear("time_text_embed.timestep_embedder.linear_1", 256, n_embd, false);
    n.linear("time_text_embed.timestep_embedder.linear_2", n_embd, n_embd, false);
    n.linear("modulation.1", n_embd, 4 * n_embd, false);
    n.add("txt_in.text_norm.weight", n_text_embd);
    n.linear("txt_in.in_layer", n_text_embd, n_embd, false);
    n.linear("txt_in.out_layer", n_embd, n_embd, false);
    n.linear("img_in", n_values, n_embd, false);
    n.linear("norm_out.linear", n_embd, n_embd, false);
    n.linear("proj_out", n_embd, n_values, false);
    for (int il = 0; il < n_layer; il++) {
        const std::string b = "transformer_blocks." + std::to_string(il);
        for (const char * m : { ".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0" }) {
            n.linear(b + m, n_embd, n_embd, false);
        }
        n.add(b + ".attn.norm_q.weight", d_head);
        n.add(b + ".attn.norm_k.weight", d_head);
        n.linear(b + ".img_mlp.gate_up", n_embd, 2 * n_ff, false);
        n.linear(b + ".img_mlp.out", n_ff, n_embd, false);
    }
}

// the parts of the weights on the cards
struct cut_weights {
    std::vector<float> shares;
    std::vector<ggml_context_ptr> ctx;
    std::vector<ggml_backend_buffer_ptr> buf;
    std::map<std::pair<const ggml_tensor *, size_t>, ggml_tensor *> part;
    bool in_ram = false; // the weights of the layers have no part on a card

    ggml_msplit_state state(const ggml_tensor * t) const {
        const auto rule = mtmd_split_rule_of(t->name, t->ne[0], d_head, 32);
        return mtmd_split_state(rule, rule.axis < 0 ? 0 : t->ne[rule.axis], shares);
    }
    cut_weights(const network & n, const std::vector<float> & shares, const std::vector<ggml_backend_t> & cards) : shares(shares) {
        for (size_t j = 0; j < shares.size(); j++) {
            ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 512, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
            ctx.emplace_back(ggml_init(params));
            for (const auto & [name, t] : n.weights) {
                const auto st = state(t);
                part[{ t, j }] = ggml_msplit_part_shape(ctx[j].get(), t, &st, shares.size(), j);
            }
            buf.emplace_back(ggml_backend_alloc_ctx_tensors(ctx[j].get(), cards[j]));
            for (const auto & [name, t] : n.weights) {
                const auto st = state(t);
                ggml_tensor * p = part.at({ t, j });
                if (st.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                    ggml_backend_tensor_set(p, t->data, 0, ggml_nbytes(t));
                    continue;
                }
                std::vector<float> own(ggml_nelements(p));
                int64_t from = 0, to = 0; // along the axis, in the whole and in the part
                for (size_t s = 0; s < st.n_segments; s++) {
                    for (size_t c = 0; c < shares.size(); c++) {
                        const int64_t n_c = st.ne[s * shares.size() + c];
                        for (int64_t i = 0; c == j && i < n_c; i++) {
                            for (int64_t r = 0; r < (st.axis == 0 ? t->ne[1] : t->ne[0]); r++) {
                                const int64_t a = st.axis == 0 ? (from + i) + r * t->ne[0] : r + (from + i) * t->ne[0];
                                const int64_t b = st.axis == 0 ? (to   + i) + r * p->ne[0] : r + (to   + i) * p->ne[0];
                                own[b] = ((const float *) t->data)[a];
                            }
                        }
                        from += n_c;
                        to   += c == j ? n_c : 0;
                    }
                }
                ggml_backend_tensor_set(p, own.data(), 0, ggml_nbytes(p));
            }
        }
    }
};

static void compare(testing & t, const std::string & what, const network & n, const std::function<ggml_cgraph * (bool split, int n_chunks)> & build, const std::function<void(ggml_cgraph *)> & set_inputs,
        const std::vector<ggml_backend_t> & cards, const std::vector<std::vector<int>> & rows_ways, const std::function<ggml_cgraph * (const std::vector<int> & rows)> & build_rows) {
    ggml_backend_t host = cards[0];
    const std::vector<ggml_backend_t> on(cards.begin() + (host_buft ? 1 : 0), cards.end());
    const int   n_runs = host_buft ? 4 : 2;
    const float step   = host_buft ? 1.0f / 256 : 1.0f / 1024; // cards round otherwise than the CPU that made the reference
    size_t size = 0;
    auto run_whole = [&](int n_chunks) {
        ggml_cgraph * gf = build(false, n_chunks);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(host)));
        ggml_gallocr_alloc_graph(alloc.get(), gf);
        size = ggml_gallocr_get_buffer_size(alloc.get(), 0);
        set_inputs(gf);
        ggml_backend_graph_compute(host, gf);
        ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        return res;
    };
    const std::vector<float> whole = run_whole(1);
    const size_t size_whole = size;
    float largest = 0.0f;
    for (float v : whole) {
        largest = std::max(largest, std::fabs(v));
    }
    t.assert_true(what + ": the result is not empty", std::isfinite(largest) && largest > 1e-4f);

    // one step of the half precision of keys and values; a value that is not a number counts as different
    auto same = [&](const float * got) {
        for (size_t i = 0; i < whole.size(); i++) {
            if (!(std::fabs(whole[i] - got[i]) <= largest * step)) {
                return false;
            }
        }
        return true;
    };
    for (int n_chunks : { 4, 16 }) {
        const auto got = run_whole(n_chunks);
        t.assert_true(what + " in " + std::to_string(n_chunks) + " parts: equal to the whole", same(got.data()));
        t.assert_true(what + " in " + std::to_string(n_chunks) + " parts: less memory, " + std::to_string(size) + " of " + std::to_string(size_whole), size < size_whole);
    }

    // the rows of the tokens on several cards
    for (const std::vector<int> & rows : rows_ways) {
        ggml_cgraph * gf = build_rows(rows);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(host)));
        ggml_gallocr_alloc_graph(alloc.get(), gf);
        set_inputs(gf);
        ggml_backend_graph_compute(host, gf);
        t.assert_true(what + ": " + std::to_string(rows.size()) + " cards with rows up to " + std::to_string(rows[0]) + ": equal to the whole",
                same((const float *) ggml_graph_get_tensor(gf, "out")->data));
    }

    for (const std::vector<float> & shares : { std::vector<float>{ 3, 1 }, std::vector<float>{ 1, 1 }, std::vector<float>{ 1, 1, 2 } }) {
        if (shares.size() > on.size()) {
            continue;
        }
        cut_weights cut(n, shares, on);
        std::string name = what;
        for (float s : shares) {
            name += " " + std::to_string((int) s);
        }
        auto leaf = [](const ggml_tensor * t, void * ud) { return ((cut_weights *) ud)->state(t); };
        auto part = [](const ggml_tensor * t, size_t card, void * ud) -> ggml_tensor * {
            const auto & parts = ((cut_weights *) ud)->part;
            if (((cut_weights *) ud)->in_ram && std::string(t->name).find("blocks.") != std::string::npos) {
                return nullptr;
            }
            const auto it = parts.find({ t, card });
            return it == parts.end() ? nullptr : it->second;
        };
        std::vector<ggml_backend_t> used(on.begin(), on.begin() + shares.size());
        ggml_msplit * m = ggml_msplit_new(used.data(), used.size(), host, leaf, part, &cut);
        ggml_cgraph * gs = build(true, shares.size() == 3 ? 4 : 1);
        const bool ok = ggml_msplit_cut(m, gs);
        t.assert_true(name + ": cut", ok);
        if (ok) {
            for (int again = 0; again < n_runs; again++) {
                set_inputs(gs);
                t.assert_true(name + ": runs", ggml_msplit_run(m) == GGML_STATUS_SUCCESS);
            }
            t.assert_true(name + ": equal to the whole", same((const float *) ggml_graph_get_tensor(gs, "out")->data));
            t.assert_true(name + ": sums", ggml_msplit_n_sums(m) >= 2 * n_layer);
        }
        // the layers wait in RAM: the cards get their parts piece by piece, in less room than all of them take
        size_t peak = ggml_msplit_peak(m, 0);
        cut.in_ram = true;
        ggml_msplit_late(m, true);
        for (bool ahead : { false, true }) { // the parts of the next piece have their places beside the piece that computes
        const std::string how = ahead ? ", layers in RAM, sent ahead" : ", layers in RAM";
        ggml_msplit_late_ahead(m, ahead);
        gs = build(true, shares.size() == 3 ? 4 : 1);
        const bool ok_ram = ggml_msplit_cut(m, gs);
        t.assert_true(name + how + ": cut", ok_ram);
        if (ok_ram) {
            for (int again = 0; again < n_runs; again++) {
                set_inputs(gs);
                t.assert_true(name + how + ": runs", ggml_msplit_run(m) == GGML_STATUS_SUCCESS);
            }
            t.assert_true(name + how + ": equal to the whole", same((const float *) ggml_graph_get_tensor(gs, "out")->data));
            const size_t sent = ggml_msplit_late_bytes(m, 0), more = ggml_msplit_peak(m, 0) - std::min(peak, ggml_msplit_peak(m, 0));
            t.assert_true(name + how + ": " + std::to_string(sent) + " bytes sent in " + std::to_string(more) + " more bytes of room", sent > 0 && more < (ahead ? sent : sent * 3 / 4));
        }
        }
        ggml_msplit_free(m);
    }
}

static void set_input(ggml_cgraph * gf, const std::string & name, const void * data, size_t size) {
    ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
    GGML_ASSERT(t && ggml_nbytes(t) == size);
    ggml_backend_tensor_set(t, data, 0, size);
}

// CUDA0,CUDA1: the matrix split on these cards, from the third run on as a recording
int main(int argc, char ** argv) {
    testing t(std::cout);
    ggml_backend_load_all();
    std::vector<ggml_backend_ptr> owned;
    std::vector<ggml_backend_t> cards;
    for (int i = 0; i < 3; i++) {
        owned.emplace_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        cards.push_back(owned.back().get());
    }
    if (argc > 1) {
        cards.resize(1); // the host
        std::stringstream names(argv[1]);
        for (std::string name; std::getline(names, name, ','); ) {
            owned.emplace_back(ggml_backend_init_by_name(name.c_str(), nullptr));
            GGML_ASSERT(owned.back());
            cards.push_back(owned.back().get());
        }
        host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(cards[1]));
        GGML_ASSERT(host_buft);
    }
    t.test("only the layers that the rule knows are cut", [](testing & t) {
        const auto cut = [](const char * name) { return mtmd_split_rule_of(name, 4096, 128, 32).axis >= 0; };
        for (const char * name : { "blocks.0.self_attn.q.weight", "blocks.0.cross_attn.o.weight", "transformer_blocks.0.attn.to_out.0.weight" }) { t.assert_true(name, cut(name)); }
        // a part of LTX's layers was cut, by the head size of the picture: their gates did not fit
        for (const char * layer : { "attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn", "video_to_audio_attn" }) {
            for (const char * m : { "to_q", "to_k", "to_v", "to_out.0", "to_gate_logits", "q_norm" }) {
                const std::string name = std::string("transformer_blocks.0.") + layer + "." + m + ".weight";
                t.assert_true(name, !cut(name.c_str()));
            }
        }
    });
    mtmd_model model;
    model.hparams.n_embd  = n_embd;
    model.hparams.n_head  = n_head;
    model.hparams.n_layer = n_layer;
    model.hparams.eps     = 1e-6f;
    model.hparams.projection_dim = n_text_embd;

    t.test("shares", [](testing & t) {
        using counts = std::vector<int64_t>;
        t.assert_true("equal",            mtmd_split_counts(512, 128, { 1, 1 }) == counts({ 256, 256 }));
        t.assert_true("whole units",      mtmd_split_counts(384, 128, { 1, 1 }) == counts({ 256, 128 }));
        t.assert_true("the rest",         mtmd_split_counts(200, 64,  { 1, 1 }) == counts({ 128, 72 }));
        t.assert_true("a card with none", mtmd_split_counts(200, 64,  { 1, 0 }) == counts({ 200, 0 }));
    });
    t.test("video network", [&](testing & t) {
        network n;
        make_wan(n);
        n.fill(cards[0]);
        static constexpr int n_tokens = 768, n_given = 192;
        const auto latent = mtmd_gen_image_philox(1, n_tokens * n_values), text = mtmd_gen_image_philox(2, n_text_embd * mtmd_graph_wan::n_text);
        std::vector<int32_t> pos[3];
        mtmd_gen_image_video_positions(4, 12, 16, pos);
        const float times[2] = { 700.0f, 0.0f };
        std::unique_ptr<mtmd_graph_wan> graphs[2];
        compare(t, "video", n, [&](bool split, int n_chunks) {
            graphs[split] = std::make_unique<mtmd_graph_wan>(model, n.weights);
            graphs[split]->n_chunks = n_chunks;
            graphs[split]->split = split;
            return graphs[split]->build_velocity(n_tokens, n_given);
        }, [&](ggml_cgraph * gf) {
            set_input(gf, "inp_latent", latent.data(), latent.size() * sizeof(float));
            set_input(gf, "inp_text", text.data(), text.size() * sizeof(float));
            set_input(gf, "inp_time", times, sizeof(times));
            for (int i = 0; i < 3; i++) {
                set_input(gf, "inp_pos_" + std::to_string(i), pos[i].data(), pos[i].size() * sizeof(int32_t));
            }
        }, cards, { { 384, n_tokens }, { 100, n_tokens }, { 192, 500, n_tokens } }, [&](const std::vector<int> & rows) { // inside, before and at the end of the given frame
            graphs[0] = std::make_unique<mtmd_graph_wan>(model, n.weights);
            for (int to : rows) {
                graphs[0]->lanes.push_back({ &n.weights, to });
            }
            return graphs[0]->build_velocity(n_tokens, n_given);
        });
    });
    t.test("picture network", [&](testing & t) {
        network n;
        make_qwen(n);
        n.fill(cards[0]);
        static constexpr int n_text = 8;
        const auto layout = mtmd_gen_image_layout_build(std::vector<int32_t>(n_text, 0), { { 16, 24 } });
        const auto latent = mtmd_gen_image_philox(1, 384 * n_values), text = mtmd_gen_image_philox(2, n_text_embd * n_text);
        const float times[2] = { 700.0f, 0.0f };
        std::unique_ptr<mtmd_graph_qwen_image> graphs[2];
        compare(t, "picture", n, [&](bool split, int n_chunks) {
            graphs[split] = std::make_unique<mtmd_graph_qwen_image>(model, n.weights);
            graphs[split]->n_chunks = n_chunks;
            return graphs[split]->build_velocity({ { &layout, n_text, nullptr } });
        }, [&](ggml_cgraph * gf) {
            set_input(gf, "inp_latent", latent.data(), latent.size() * sizeof(float));
            set_input(gf, "inp_text", text.data(), text.size() * sizeof(float));
            set_input(gf, "inp_time", times, sizeof(times));
            for (const auto & s : layout.segments) {
                if (s.image >= 0) {
                    continue;
                }
                std::vector<ggml_fp16_t> mask((size_t) s.end * (s.end - s.start), ggml_fp32_to_fp16(0.0f));
                for (int q = s.start; q < s.end; q++) {
                    std::fill(mask.begin() + (size_t) (q - s.start) * s.end + q + 1, mask.begin() + (size_t) (q - s.start + 1) * s.end, ggml_fp32_to_fp16(-INFINITY));
                }
                set_input(gf, "inp_mask_" + std::to_string(s.start), mask.data(), mask.size() * sizeof(ggml_fp16_t));
            }
            for (int i = 0; i < 3; i++) {
                set_input(gf, "inp_pos_" + std::to_string(i), layout.pos[i].data(), layout.pos[i].size() * sizeof(int32_t));
            }
        }, cards, { { 200, 392 }, { n_text, 392 }, { 100, 300, 392 } }, [&](const std::vector<int> & rows) {
            graphs[0] = std::make_unique<mtmd_graph_qwen_image>(model, n.weights);
            for (int to : rows) {
                graphs[0]->lanes.push_back({ &n.weights, to });
            }
            return graphs[0]->build_velocity({ { &layout, n_text, nullptr } });
        });
    });
    // the layers in parts, each with the rows of the one before (--moe stepreuse), alone and on several cards: the bits of the network in one piece
    t.test("the middle layers of a network from an earlier step", [&](testing & t) {
        model.hparams.n_layer = 4; // two of them lie between the first and the last one
        for (bool video : { true, false }) {
            network n;
            video ? make_wan(n, 4) : make_qwen(n, 4);
            n.fill(cards[0]);
            static constexpr int n_tokens = 384, n_text = 8;
            const auto layout = mtmd_gen_image_layout_build(std::vector<int32_t>(n_text, 0), { { 16, 24 } });
            const auto latent = mtmd_gen_image_philox(1, n_tokens * n_values), text = mtmd_gen_image_philox(2, n_text_embd * mtmd_graph_wan::n_text);
            std::vector<int32_t> pos[3];
            mtmd_gen_image_video_positions(2, 12, 16, pos);
            const float times[2] = { 700.0f, 0.0f };
            std::vector<ggml_fp16_t> mask(n_text * n_text, ggml_fp32_to_fp16(0.0f));
            for (int q = 0; q < n_text; q++) {
                std::fill(mask.begin() + q * n_text + q + 1, mask.begin() + (q + 1) * n_text, ggml_fp32_to_fp16(-INFINITY));
            }
            auto run = [&](const std::vector<float> & latent, const mtmd_gen_image_graph::middle * mid, bool lanes, float * change_in, float * change_added) {
                mtmd_graph_wan w(model, n.weights);
                mtmd_graph_qwen_image q(model, n.weights);
                mtmd_gen_image_graph & g = video ? (mtmd_gen_image_graph &) w : q;
                g.mid = mid;
                std::map<const ggml_tensor *, int> card;
                if (lanes) {
                    g.lanes = { { &n.weights, 150 }, { &n.weights, video ? n_tokens : n_tokens + n_text } };
                    g.place = [&](size_t i, ggml_tensor * t) { card[t] = (int) i; };
                }
                ggml_cgraph * gf = video ? w.build_velocity(n_tokens, 0) : q.build_velocity({ { &layout, n_text, nullptr } });
                if (lanes) { // the order that several cards get
                    mtmd_lane_order(gf, [&](ggml_tensor * t) { return card.count(t) ? card[t] : -1; });
                }
                ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cards[0])));
                GGML_ASSERT(ggml_gallocr_alloc_graph(alloc.get(), gf));
                set_input(gf, "inp_latent", latent.data(), latent.size() * sizeof(float));
                set_input(gf, "inp_text", text.data(), n_text_embd * (video ? mtmd_graph_wan::n_text : n_text) * sizeof(float));
                if (!video) {
                    set_input(gf, "inp_mask_0", mask.data(), mask.size() * sizeof(ggml_fp16_t));
                }
                set_input(gf, "inp_time", times, (video ? 1 : 2) * sizeof(float));
                for (int i = 0; i < 3; i++) {
                    const auto & p = video ? pos[i] : layout.pos[i];
                    set_input(gf, "inp_pos_" + std::to_string(i), p.data(), p.size() * sizeof(int32_t));
                }
                GGML_ASSERT(ggml_backend_graph_compute(cards[0], gf) == GGML_STATUS_SUCCESS);
                const ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
                std::vector<float> res(ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                auto change = [&](const char * name, float * to) {
                    float sum[2] = { 0.0f, 0.0f }, v[2];
                    for (size_t j = 0; to && j < mid->seen.size(); j++) {
                        ggml_backend_tensor_get(ggml_graph_get_tensor(gf, (name + std::to_string(j)).c_str()), v, 0, sizeof(v));
                        sum[0] += v[0];
                        sum[1] += v[1];
                    }
                    if (to) {
                        *to = std::sqrt(sum[0] / sum[1]);
                    }
                };
                change("change_in_", change_in);
                change("change_added_", change_added);
                return res;
            };
            for (bool lanes : { false, true }) {
                const std::string what = std::string(video ? "video" : "picture") + (lanes ? ", rows of two cards" : "");
                const int n_rows = video ? n_tokens : n_tokens + n_text;
                ggml_init_params params = { ggml_tensor_overhead() * 4, nullptr, true };
                ggml_context_ptr ctx(ggml_init(params));
                mtmd_gen_image_graph::middle mid;
                for (int rows : lanes ? std::vector<int>{ 150, n_rows - 150 } : std::vector<int>{ n_rows }) {
                    mid.seen.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, rows));
                    mid.added.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, rows));
                }
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cards[0]));
                ggml_backend_buffer_clear(buf.get(), 0);
                auto close_to = latent;
                close_to[5] += 0.5f;
                float in = -1.0f, added = -1.0f;
                const auto whole = run(latent, nullptr, lanes, nullptr, nullptr);
                t.assert_true(what + ": keeping them changes nothing", run(latent, &mid, lanes, &in, &added) == whole);
                t.assert_true(what + ": all is new", in == 1.0f && added == 1.0f);
                mid.take = true;
                const auto again = run(latent, &mid, lanes, &in, nullptr);
                double d = 0.0, a = 0.0;
                for (size_t i = 0; i < whole.size(); i++) {
                    d += (again[i] - whole[i]) * (again[i] - whole[i]);
                    a += whole[i] * whole[i];
                }
                t.assert_true(what + ": taken for the same input they give the same", in == 0.0f && std::sqrt(d / a) < 1e-4);
                run(close_to, &mid, lanes, &in, nullptr);
                t.assert_true(what + ": another input is told", in > 0.0f && in < 1.0f);
                mid.take = false;
                float in2 = -1.0f;
                run(close_to, &mid, lanes, &in2, &added);
                t.assert_true(what + ": computed, the same change of the input and one of what they add", in2 == in && added > 0.0f && added < 1.0f);
            }
        }
        model.hparams.n_layer = n_layer;
    });
    // the passes of a step in one graph: what each gives alone, first with its text, then from the kept keys and values
    t.test("picture network, two passes in one graph", [&](testing & t) {
        network n;
        make_qwen(n);
        n.fill(cards[0]);
        const std::vector<int> n_text = { 8, 5 };
        const mtmd_gen_image_layout layouts[2] = {
            mtmd_gen_image_layout_build(std::vector<int32_t>(n_text[0], 0), { { 16, 24 } }), mtmd_gen_image_layout_build(std::vector<int32_t>(n_text[1], 0), { { 16, 24 } }) };
        const auto latent = mtmd_gen_image_philox(1, 384 * n_values), text = mtmd_gen_image_philox(2, n_text_embd * 13);
        const float times[2] = { 700.0f, 0.0f };
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 64, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(params));
        std::vector<mtmd_gen_image_prefix> kept[2] = { std::vector<mtmd_gen_image_prefix>(2), std::vector<mtmd_gen_image_prefix>(2) }; // of one graph for both, of one for each
        for (auto & k : kept) {
            for (int p = 0; p < 2; p++) {
                for (int il = 0; il < n_layer; il++) {
                    k[p].k.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, n_embd / n_head, n_head, n_text[p]));
                    k[p].v.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, n_embd / n_head, n_head, n_text[p]));
                }
            }
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cards[0]));
        auto run = [&](std::vector<mtmd_gen_image_prefix> & k, int from, int to) {
            mtmd_graph_qwen_image g(model, n.weights);
            std::vector<mtmd_gen_image_pass> passes;
            for (int p = from; p < to; p++) { passes.push_back({ &layouts[p], n_text[p], &k[p] }); }
            const bool reuse = k[from].filled;
            ggml_cgraph * gf = g.build_velocity(passes);
            ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cards[0])));
            ggml_gallocr_alloc_graph(alloc.get(), gf);
            std::vector<float> latents;
            std::vector<int32_t> pos[3];
            int base = 0, rows = 0;
            for (int p = from; p < to; p++) {
                latents.insert(latents.end(), latent.begin(), latent.end());
                for (int i = 0; i < 3; i++) { pos[i].insert(pos[i].end(), layouts[p].pos[i].begin() + (reuse ? n_text[p] : 0), layouts[p].pos[i].end()); }
                std::vector<ggml_fp16_t> mask((size_t) n_text[p] * n_text[p], ggml_fp32_to_fp16(0.0f));
                for (int q = 0; q < n_text[p]; q++) { std::fill(mask.begin() + q * n_text[p] + q + 1, mask.begin() + (q + 1) * n_text[p], ggml_fp32_to_fp16(-INFINITY)); }
                if (!reuse) { set_input(gf, "inp_mask_" + std::to_string(base), mask.data(), mask.size() * sizeof(ggml_fp16_t)); }
                base += layouts[p].n_tokens();
                rows += n_text[p];
            }
            set_input(gf, "inp_latent", latents.data(), latents.size() * sizeof(float));
            set_input(gf, "inp_time", times, sizeof(times));
            if (!reuse) { set_input(gf, "inp_text", text.data() + (from == 0 ? 0 : n_text[0] * n_text_embd), rows * n_text_embd * sizeof(float)); }
            for (int i = 0; i < 3; i++) { set_input(gf, "inp_pos_" + std::to_string(i), pos[i].data(), pos[i].size() * sizeof(int32_t)); }
            ggml_backend_graph_compute(cards[0], gf);
            int n_mul = 0;
            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) { n_mul += ggml_graph_node(gf, i)->op == GGML_OP_MUL_MAT; }
            for (int p = from; p < to; p++) { k[p].filled = true; }
            const ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
            return std::make_pair(std::vector<float>((const float *) out->data, (const float *) out->data + ggml_nelements(out)), n_mul);
        };
        for (const char * how : { "with their texts", "from the kept rows" }) {
            const auto both = run(kept[0], 0, 2);
            auto one = run(kept[1], 0, 1);
            const auto two = run(kept[1], 1, 2);
            t.assert_true(std::string(how) + ": the texts matter", one.first != two.first);
            t.assert_true(std::string(how) + ": as many products as one pass", both.second == one.second);
            one.first.insert(one.first.end(), two.first.begin(), two.first.end());
            float largest = 0.0f, off = both.first.size() == one.first.size() ? 0.0f : INFINITY;
            for (size_t i = 0; i < one.first.size() && off < INFINITY; i++) {
                largest = std::max(largest, std::fabs(one.first[i]));
                off     = std::max(off, std::fabs(one.first[i] - both.first[i]));
            }
            t.assert_true(std::string(how) + ": equal to each pass alone", largest > 1e-4f && off <= largest / 1024);
        }
    });
    t.test("the cards take turns in the graph", [](testing & t) {
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 8);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        std::map<const ggml_tensor *, int> card, of; // of: also of the views
        ggml_tensor * x[2];
        for (int j = 0; j < 2; j++) { // three matmuls of one card, then three of the other
            x[j] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 8);
            for (int i = 0; i < 3; i++) {
                x[j] = ggml_mul_mat(ctx.get(), w, ggml_view_2d(ctx.get(), x[j], 8, 8, x[j]->nb[1], 0)); // the view has no place
                card[x[j]] = j;
                x[j] = ggml_cast(ctx.get(), x[j], GGML_TYPE_F32); // reads itself
                card[x[j]] = j;
            }
            ggml_build_forward_expand(gf, x[j]);
        }
        ggml_tensor * sum = ggml_add(ctx.get(), x[0], x[1]);
        card[sum] = 0;
        ggml_build_forward_expand(gf, sum);
        const int n = ggml_graph_n_nodes(gf);
        for (int i = n - 1, j = 0; i >= 0; i--) {
            of[ggml_graph_node(gf, i)] = j = card.count(ggml_graph_node(gf, i)) ? card[ggml_graph_node(gf, i)] : j;
        }
        mtmd_lane_order(gf, [&](ggml_tensor * t) { return card.count(t) ? card[t] : -1; });
        std::string turns;
        std::map<const ggml_tensor *, int> at;
        bool after = true, starts = true;
        for (int i = 0; i < n; i++) {
            const ggml_tensor * o = ggml_graph_node(gf, i);
            at[o] = i;
            for (const ggml_tensor * s : o->src) {
                after = after && (!s || s->op == GGML_OP_NONE || at.count(s));
            }
            turns += o->op == GGML_OP_MUL_MAT ? std::to_string(card[o]) : "";
            starts = starts && (o->op != GGML_OP_MUL_MAT || of.at(ggml_graph_node(gf, i - 1)) != card[o]);
        }
        t.assert_true("one matmul each: " + turns, turns == "010101");
        t.assert_true("a turn starts with its matmul", starts);
        t.assert_true("each operation once, behind what it reads", after && (int) at.size() == n && at.at(sum) == n - 1);
    });
    t.test("both cards compute before one reads what the other made", [](testing & t) {
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 8);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        std::map<const ggml_tensor *, int> card;
        std::string turns;
        ggml_tensor * k[2], * q[2], * joint[2];
        for (int j = 0; j < 2; j++) { // keys of each card, then each card's queries and the keys of both
            card[k[j] = ggml_mul_mat(ctx.get(), w, w)] = j;
            ggml_build_forward_expand(gf, k[j]);
        }
        for (int j = 0; j < 2; j++) {
            card[q[j] = ggml_mul_mat(ctx.get(), w, w)] = j;
            card[joint[j] = ggml_concat(ctx.get(), k[0], ggml_view_2d(ctx.get(), k[1], 8, 8, k[1]->nb[1], 0), 1)] = j; // the view has no place
            ggml_build_forward_expand(gf, q[j]);
            ggml_build_forward_expand(gf, joint[j]);
        }
        mtmd_lane_order(gf, [&](ggml_tensor * t) { return card.count(t) ? card[t] : -1; });
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            const ggml_tensor * o = ggml_graph_node(gf, i);
            turns += o == k[0] ? "k0 " : o == k[1] ? "k1 " : o == q[0] ? "q0 " : o == q[1] ? "q1 " : o == joint[0] ? "j0 " : o == joint[1] ? "j1 " : "";
        }
        t.assert_true("the order: " + turns, turns == "k0 k1 q0 q1 j0 j1 ");
    });
    t.test("a graph is measured on the cards its builder chose", [&](testing & t) {
        if (cards.size() < 3 || ggml_backend_get_default_buffer_type(cards[1]) == ggml_backend_get_default_buffer_type(cards[2])) {
            return; // needs two memories
        }
        ggml_backend_t both[3] = { cards[1], cards[2], cards[0] };
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(both, nullptr, 3, 64, false, true));
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1 << 20);
        ggml_set_input(a);
        ggml_backend_sched_reset(sched.get());
        ggml_tensor * b = ggml_sqr(ctx.get(), a);
        ggml_backend_sched_set_tensor_backend(sched.get(), b, both[1]);
        ggml_set_output(b);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, b);
        size_t sizes[3] = { 0, 0, 0 };
        ggml_backend_sched_reserve_size_placed_fork(sched.get(), gf, sizes);
        t.assert_true("the second card has the work", sizes[1] >= ggml_nbytes(b) && sizes[0] < ggml_nbytes(b));
    });
    t.test("the time of all layers from one layer and from two", [](testing & t) {
        int n_runs = 0;
        // two GPUs, seconds of a layer and of the rest of the network. The first run of a length is slower
        auto time = [&](int all, double a, double b, double rest) {
            n_runs = 0;
            int before = 0;
            return mtmd_time_by_length(all, [&, before](int n) mutable {
                const double cold = n == before ? 0.0 : 5.0;
                before = n;
                n_runs++;
                return std::vector<double>{ cold + n * a + rest, cold + n * b + rest };
            });
        };
        const auto big = time(40, 0.213, 0.426, 0.01);
        t.assert_true("40 long layers", std::fabs(big[0] - 40 * 0.213 - 0.01) < 1e-9 && std::fabs(big[1] - 40 * 0.426 - 0.01) < 1e-9);
        t.assert_true("... from four runs, not one more", n_runs == 4);
        const auto tiny = time(32, 0.008, 0.004, 0.002);
        t.assert_true("32 short layers", std::fabs(tiny[0] - 32 * 0.008 - 0.002) < 1e-9 && std::fabs(tiny[1] - 32 * 0.004 - 0.002) < 1e-9);
        t.assert_true("... until the clocks are up", n_runs > 2 + 20 + 11 && n_runs < 2 + 22 + 14);
        t.assert_true("one layer is the network", std::fabs(time(1, 0.213, 0.426, 0.01)[0] - 0.223) < 1e-9);
        t.assert_true("it cannot run", mtmd_time_by_length(40, [](int) { return std::vector<double>(); }).empty());
        t.assert_true("no stamps: asked once", mtmd_time_by_length(40, [&](int) { n_runs++; return std::vector<double>{ 0.0, 0.0 }; }) == std::vector<double>({ 0.0, 0.0 }));
    });
    // GB and seconds; the first ones are the 6 GB picture network on 2 GB GPUs as measured: 0.26 s a pass with all weights there, 1.3 GB of room
    t.test("what each way to share a step costs a GPU", [](testing & t) {
        static constexpr double weights = 6.27;
        const std::vector<gpu_now> tiny(2, { "", 26.7, 1.3 }), slow_beside_fast = { { "", 26.0, 1.3 }, { "", 6.0, 5.0 } };
        auto one = [](double seconds, const gpu_now & gpu) {
            gpu_share s;
            s.compute = seconds;
            s.weights = weights;
            s.sent    = s.lacks(gpu);
            return s.end(gpu, true);
        };
        auto matrices = [](const std::vector<gpu_now> & gpus, size_t n_passes, double crosses) {
            job_way w;
            w.costs  = [=](const std::vector<double> & s) { return mtmd_costs_matrices(s, gpus, weights, weights, crosses / 2.0, 0.0, n_passes); };
            w.report = [=](const std::vector<double> & s, std::vector<int> & to) {
                std::vector<gpu_share> res(s.size());
                for (size_t j = 0; j < s.size(); j++) {
                    const double own = (to[j] - (j == 0 ? 0 : to[j - 1])) / (double) to.back();
                    res[j].compute = s[j] * own;
                    res[j].weights = weights * own;
                    res[j].crosses = crosses;
                    res[j].sends   = (int) n_passes;
                }
                return res;
            };
            return w;
        };
        const auto even = job_divide(matrices(tiny, 1, 0.7), 2000, { 0.26, 0.26 }, tiny, true);
        t.assert_true("matrices: equal GPUs, equal parts", even.pieces(0) == 1000 && even.pieces(1) == 1000);
        t.assert_true("... faster than one of them", way_pick({ one(0.26, tiny[0]), even.seconds }) == 1);
        const std::vector<gpu_now> large(2, { "", 26.7, 24.0 });
        t.assert_true("... little to compute and many sums: slower", way_pick({ 0.05, job_divide(matrices(large, 1, 0.7), 2000, { 0.05, 0.05 }, large, true).seconds }) == 0);
        const auto uneven = job_divide(matrices(slow_beside_fast, 1, 0.0), 2000, { 0.2, 0.6 }, slow_beside_fast, true);
        const double a = std::max(uneven.shares[0].compute, uneven.shares[0].sent / 26.0), b = std::max(uneven.shares[1].compute, uneven.shares[1].sent / 6.0);
        t.assert_true("... a third of the speed: the smaller part, both end together", uneven.pieces(1) < uneven.pieces(0) && uneven.pieces(1) > 0 && std::fabs(a - b) < 0.01 * a);
        t.assert_true("... faster than the fast one alone", uneven.seconds < one(0.2, slow_beside_fast[0]));
        const std::vector<gpu_now> none(2, { "", 26.0, 0.0 });
        t.assert_true("... without room beside the work: equal parts, all sent", job_divide(matrices(none, 1, 0.0), 2000, { 0.2, 0.2 }, none, true).pieces(0) == 1000);

        const auto some = mtmd_costs_matrices({ 0.2, 0.2 }, large, 4.0, 3.0, 2.67, 1.0, 1)[0];
        t.assert_true("... a quarter of the weights is not cut: all of its time stays, and the sums cross there and back", std::fabs(some.a - 0.15) < 1e-9 && std::fabs(some.k - 0.05 - 0.2) < 1e-9);
        t.assert_true("... and its bytes take room", std::fabs(mtmd_costs_matrices({ 0.2, 0.2 }, { { "", 26.7, 3.5 } , { "", 26.7, 3.5 } }, 4.0, 3.0, 0.0, 1.0, 1)[0].cap - 0.5) < 1e-9);

        // the rows of a step of two passes with 20 and 6 rows of text
        using borders = std::vector<int>;
        using passes  = std::vector<std::pair<int, int>>;
        auto rows = [](const std::vector<double> & seconds, const std::vector<gpu_now> & gpus, const passes & p, bool at_passes) {
            double n = 0.0, sum = 0.0;
            for (const auto & pass : p) {
                n += pass.first;
            }
            borders to;
            for (double share : dsb_target(mtmd_costs_rows(seconds, gpus, 0.0), 1.0, 1.0 / n, -1)) {
                sum += share;
                to.push_back((int) std::lround(n * sum));
            }
            mtmd_cut_rows(to, p, at_passes);
            return to;
        };
        const passes two = { { 1044, 20 }, { 1030, 6 } };
        const auto at = rows({ 0.26, 0.26 }, tiny, two, true), in = rows({ 0.2, 0.6 }, slow_beside_fast, two, false);
        t.assert_true("rows: a pass for each GPU, nothing crosses", at == borders({ 1044, 2074 }) && mtmd_rows_sent(at, two) == 0);
        t.assert_true("... by their speed, the keys and values of the pass that is cut cross", std::abs(in[0] - 1556) <= 1 && in[1] == 2074 && mtmd_rows_sent(in, two) == 515);
        t.assert_true("... one pass has no border inside", rows({ 0.26, 0.26 }, tiny, { { 3510, 0 } }, true) == borders({ 0, 3510 }) || rows({ 0.26, 0.26 }, tiny, { { 3510, 0 } }, true) == borders({ 3510, 3510 }));
        t.assert_true("... the text stays together", rows({ 0.27, 0.26 }, tiny, { { 1000, 0 }, { 1000, 30 } }, false)[0] == 981 && rows({ 0.26, 0.2626 }, tiny, { { 1000, 0 }, { 1000, 30 } }, false)[0] == 1000);
        const std::vector<gpu_now> three(3, { "", 26.7, 24.0 });
        const auto third = rows({ 0.26, 0.26, 0.26 }, three, two, false);
        t.assert_true("... three GPUs", third == borders({ 691, 1383, 2074 }) && mtmd_rows_sent(third, two) == 1044 / 2 + 1030 / 2);
        t.assert_true("... two passes on three GPUs: one is left out", rows({ 0.26, 0.26, 0.26 }, three, two, true) == borders({ 1044, 1044, 2074 }));
        t.assert_true("... keys and values: half of them there and back for two, two thirds for three", std::fabs(mtmd_costs_rows({ 1, 1 }, tiny, 26.7)[0].k - 1.0) < 1e-9 && std::fabs(mtmd_costs_rows({ 1, 1, 1 }, three, 26.7)[0].k - 4.0 / 3.0) < 1e-9);

        // a frame of 52 cells: a GPU between two others computes more beyond its borders, so it has fewer cells of its own
        // layers in turn against rows and matrices, two equal GPUs without room for weights. C: seconds to compute all on one, S: to send all over one link
        auto step_of = [](double C, double S, const char * way) {
            const double link = 25.0;
            const std::vector<gpu_now> two = { { "", link, 1.0 }, { "", link, 1.0 } };
            std::vector<gpu_share> shares(2);
            if (std::string(way) == "layers") {
                shares = mtmd_shares_layers({ C, C }, { 18, 18 }, S * link, 0.0, 1.0);
            } else {
                for (auto & s : shares) {
                    s.compute = C / 2;
                    s.weights = S * link * (std::string(way) == "rows" ? 1.0 : 0.5);
                    s.work    = 1.0;
                }
            }
            double res = 0.0;
            for (size_t j = 0; j < 2; j++) {
                shares[j].sent = shares[j].lacks(two[j]);
                res = std::max(res, shares[j].end(two[j], true));
            }
            return res;
        };
        auto same = [](double a, double b) { return std::fabs(a - b) < 1e-9; };
        t.assert_true("layers in turn: all of the computing, half of the sending", same(step_of(23, 10, "layers"), 23) && same(step_of(4, 10, "layers"), 5));
        t.assert_true("the computing takes longer: rows and matrices win", same(step_of(23, 10, "rows"), 11.5) && same(step_of(23, 10, "matrices"), 11.5));
        t.assert_true("the sending takes longer: layers in turn beat rows, matrices are as good", step_of(4, 10, "layers") < step_of(4, 10, "rows") && same(step_of(4, 10, "matrices"), 5));
        { // the planner picks by what it measured: one layer on each GPU first, then what the steps really took
            double clock = 0.0;
            gpu_planner planner;
            planner.clock = [&]() { return clock; };
            gpu_job job;
            job.name   = "network";
            job.key    = "8 steps";
            job.pieces = 36;
            job.runs   = 8;
            auto pick = [&](double C, double link, double crossing) {
                job.time = [=](const std::vector<size_t> & gpus) { return std::vector<double>(gpus.size(), C); };
                job.ways = mtmd_ways_of_layers(36, 250.0, 0.1, crossing, 16.0);
                const std::vector<gpu_now> two = { { "", link, 20.0 }, { "", link, 20.0 } };
                return job.ways[planner.plan(job, two, true, false).way].name;
            };
            t.assert_equal("computing takes longest: the GPUs share each layer", std::string(MTMD_LAYERS_SHARED), pick(23.0, 25.0, 0.1));
            planner.ran("network", MTMD_LAYERS_SHARED, 1.0, 30.0);
            t.assert_equal("that took 30 s a step instead of 12: next time in turn", std::string(MTMD_LAYERS_IN_TURN), pick(23.0, 25.0, 0.1));
            planner.ran("network", MTMD_LAYERS_IN_TURN, 1.0, 35.0);
            t.assert_equal("and that 35 s: back to the faster one", std::string(MTMD_LAYERS_SHARED), pick(23.0, 25.0, 0.1));
            job.name = "a network that exchanges much";
            t.assert_equal("the exchange costs more than it saves: in turn", std::string(MTMD_LAYERS_IN_TURN), pick(4.0, 25.0, 5.0));
        }
        t.assert_true("a GPU without layers takes no part", mtmd_shares_layers({ 4, 0 }, { 36, 0 }, 1.0, 0.0, 1.0)[1].compute == 0.0);
        const auto cells = mtmd_costs_cells({ 1, 1, 1 }, 52, 3.0);
        t.assert_true("frames: what lies beyond the borders", std::fabs(cells[0].k - 3.0 / 52) < 1e-9 && std::fabs(cells[1].k - 6.0 / 52) < 1e-9 && std::fabs(cells[2].k - 3.0 / 52) < 1e-9);
        const auto s = dsb_target(cells, 1.0, 1.0 / 52, -1);
        t.assert_true("... all end together", std::fabs(s[0] + cells[0].k - s[1] - cells[1].k) < 1e-6 && std::fabs(s[0] - s[2]) < 1e-6 && s[1] < s[0]);
        // photos: each one whole on one GPU, no GPU's memory is asked for (the chat model has it)
        auto photos = [](const std::vector<int> & tokens, const std::vector<double> & seconds) {
            gpu_job job;
            job.name  = "photos";
            job.share = true;
            for (int n : tokens) {
                job.pieces = n + (job.key.empty() ? 0 : job.pieces);
                job.key += std::to_string(n) + " ";
            }
            job.size = job.pieces;
            job.time = [seconds](const std::vector<size_t> &) { return seconds; }; // the start: all at once
            job.ways = { mtmd_way_photos(tokens, 1e9) };
            gpu_planner planner;
            planner.clock = []() { return 0.0; };
            return planner.plan(job, std::vector<gpu_now>(seconds.size(), { "", 26e9, 0.0 }), false, false).taken().to;
        };
        t.assert_true("photos: ten on two equal GPUs", photos(std::vector<int>(10, 100), { 1.0, 1.0 }) == borders({ 500, 1000 }));
        t.assert_true("... four GPUs", photos(std::vector<int>(8, 100), { 1.0, 1.0, 1.0, 1.0 }) == borders({ 200, 400, 600, 800 }));
        t.assert_true("... none is cut", photos({ 700, 100, 200 }, { 1.0, 1.0 }) == borders({ 700, 1000 }));
        t.assert_true("... one photo: the faster GPU", photos({ 100 }, { 1.0, 0.5 }) == borders({ 0, 100 }) && photos({ 100 }, { 0.5, 1.0 }) == borders({ 100, 100 }));
        t.assert_true("... a GPU without a speed takes no part", photos({ 100, 100 }, { 1.0, 0.0 }) == borders({ 200, 200 }));

        t.assert_true("... a GPU that takes no part has no border", mtmd_neighbours({ true, false, true }, 0) == 1 && mtmd_neighbours({ false, false, true }, 2) == 0 && mtmd_neighbours({ true, true, true }, 1) == 2);
    });
    t.test("a model goes, then the pool of a second card is opened", [&](testing & t) { // the text encoder went, then the network asked for the other card: a null weight was read
        if (argc <= 1 || cards.size() < 3) {
            return; // needs two real cards
        }
        llama_moe_set_opt("pool-first", "1");
        llama_moe_set_opt("pool-tail", "1");
        ggml_backend_dev_t first = ggml_backend_get_device(cards[1]), second = ggml_backend_get_device(cards[2]);
        t.assert_true("the first card has a pool", llama_layer_pool_room_fork(first) > 0);
        {
            ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 4, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
            ggml_context_ptr ctx(ggml_init(params));
            for (int i = 0; i < 2; i++) {
                ggml_set_name(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1 << 20), ("blk." + std::to_string(i) + ".weight").c_str());
            }
            llama_pool_who_fork(2, "weights");
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(first)));
            llama_pool_who_fork(0, "a graph");
            t.assert_true("the model's weights", buf != nullptr);
        }
        t.assert_true("the second card has a pool", llama_layer_pool_room_fork(second) > 0);
    });
    t.test("a network's weights and graphs are blocks of the one pool", [&](testing & t) { // needs a real card; the pools are open from the test before
        if (argc <= 1 || cards.size() < 3) {
            return;
        }
        const size_t M = 1 << 20;
        ggml_backend_dev_t dev = ggml_backend_get_device(cards[1]);
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 8, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(params));
        llama_layer_list_fork list; // two stages of three weights
        list.owner     = ctx.get();
        list.devs      = { dev };
        list.layer_dev = { dev, dev };
        list.n_layer   = 2;
        list.ram_fixed = true;
        for (int i = 0; i < 6; i++) {
            ggml_set_name(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (i + 1) * 9 * M), ("w" + std::to_string(i)).c_str());
        }
        ggml_backend_buffer_ptr ram(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_host_buffer_type(dev)));
        std::vector<ggml_tensor *> w;
        std::vector<void *> home;
        for (ggml_tensor * x = ggml_get_first_tensor(ctx.get()); x; x = ggml_get_next_tensor(ctx.get(), x)) {
            memset(x->data, 17 + (int) w.size(), ggml_nbytes(x));
            home.push_back(x->data);
            list.add(x, w.size() < 3 ? 0 : 1, -1, 0);
            w.push_back(x);
        }
        auto on_card = [&]() {
            bool ok = true;
            for (size_t i = 0; i < w.size(); i++) {
                std::vector<uint8_t> got(ggml_nbytes(w[i]));
                ggml_backend_tensor_get(w[i], got.data(), 0, got.size());
                ok = ok && !ggml_backend_buffer_is_host(w[i]->buffer) && std::all_of(got.begin(), got.end(), [&](uint8_t v) { return v == 17 + i; });
            }
            return ok;
        };
        auto at_home = [&]() {
            bool ok = true;
            for (size_t i = 0; i < w.size(); i++) {
                ok = ok && w[i]->data == home[i] && w[i]->buffer == ram.get();
            }
            return ok;
        };
        const size_t room = llama_layer_pool_room_fork(dev), free = ggml_backend_pool_left_fork(dev);
        t.assert_true("it is laid", llama_layer_pool_lay_fork(list, 64 * M) && on_card());
        const std::vector<void *> places = { w[0]->data, w[5]->data };
        t.assert_true("what it does not use is free", ggml_backend_pool_left_fork(dev) >= free - (64 + 54 + 135 + 8) * M);
        t.assert_true("the room counts what it has", llama_layer_pool_room_fork(dev) == room);
        ggml_backend_buffer_t buf = nullptr;
        size_t at = 0, was[2] = { 0, 0 };
        t.assert_true("the run grows for a graph", llama_media_hold_fork(dev, 200 * M, &buf, &at, was) && buf && ggml_backend_buffer_get_size(buf) >= 200 * M && on_card());
        llama_media_drop_fork(dev, was);
        llama_layer_pool_lift_fork();
        t.assert_true("lifted: each weight at its own place, the blocks count as free", at_home() && ggml_backend_pool_left_fork(dev) == free);
        t.assert_true("laid again: the sets stood there", llama_layer_pool_lay_fork(list, 64 * M) && places == std::vector<void *>({ w[0]->data, w[5]->data }) && on_card());
        llama_layer_pool_lift_fork();
        {
            ggml_backend_buffer_ptr all(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), free)); // a text model that needs it all
            t.assert_true("somebody needs their blocks: they go", all && ggml_backend_pool_left_fork(dev) < free && at_home());
            t.assert_true("no room for the network then", !llama_layer_pool_lay_fork(list, 64 * M) && at_home());
        }
        t.assert_true("and it is laid once more", llama_layer_pool_lay_fork(list, 64 * M) && on_card());
        llama_layer_pool_close_fork();
        t.assert_true("closed: all of it is free", at_home() && ggml_backend_pool_left_fork(dev) == free && llama_layer_pool_room_fork(dev) == room);
    });

    return t.summary();
}
