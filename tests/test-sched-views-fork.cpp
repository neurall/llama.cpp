// test-sched-views-fork: what every layer of a graph reads crosses to a card once, though each layer cuts a view of its own of it.
// The failure it guards: a copy is made per tensor, and every layer's view is a tensor of its own. MiniMax M3.1's 60 layers sent the same 100 MB of attention mask from card to card and
// 100 MB from host memory to each card once per layer, in every pass. A tensor that is written between the layers (a KV cache) must cross again each time.
// The cards here are the CPU under two other names; no GPU, no model.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static std::map<std::string, int> g_copies;   // by the name of the tensor that was copied to a card

struct card {
    ggml_backend_t             be;
    ggml_backend_device        dev;
    ggml_backend_buffer_type   buft;
};
static card g_card[2];

static void count_set(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const char * a = strchr(t->name, '#'), * b = a ? strrchr(t->name, '#') : nullptr;   // "backend#name#copy" (the scheduler)
    if (a && b > a) { g_copies[std::string(a + 1, b)]++; }
    memcpy((char *) t->data + offset, data, size);
}
template <int I> static ggml_backend_buffer_type_t card_get_buft(ggml_backend_dev_t) { return &g_card[I].buft; }
template <int I> static bool card_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &g_card[I].buft; }
static enum ggml_backend_dev_type card_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static ggml_backend_buffer_t card_alloc(ggml_backend_buffer_type_t bt, size_t size) {
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    b->buft = bt;
    b->iface.set_tensor = count_set;
    b->iface.cpy_tensor = nullptr;
    return b;
}
template <int I> static void card_init() {
    card & c = g_card[I];
    c.be  = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    c.dev = *ggml_backend_get_device(c.be);
    c.dev.iface.get_type        = card_type;
    c.dev.iface.get_buffer_type = card_get_buft<I>;
    c.dev.iface.supports_buft   = card_supports_buft<I>;
    c.buft = *ggml_backend_cpu_buffer_type();
    c.buft.device = &c.dev;
    c.buft.iface.alloc_buffer = card_alloc;
    c.be->device = &c.dev;
}

static const int64_t N = 24, T = 8, H = T/2;   // cells, tokens, the second card's tokens
static const int     L = 5;                    // layers

// one pass over L layers; two: with both cards, else all of it on the CPU. Returns the result
static std::vector<float> pass(ggml_backend_t cpu, bool two) {
    ggml_backend_t bes[3] = { g_card[0].be, g_card[1].be, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(two ? bes : &cpu, nullptr, two ? 3 : 1, 256, false, true);
    ggml_context * w = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * kv = ggml_new_tensor_2d(w, GGML_TYPE_F32, N, T);   // on the first card, written by every layer
    ggml_set_name(kv, "kv");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(w, two ? g_card[0].be : cpu);
    ggml_backend_buffer_clear(buf, 0);

    ggml_context * c = ggml_init({ 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * g = ggml_new_graph(c);
    ggml_tensor * mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, T);
    ggml_set_input(mask); ggml_set_name(mask, "mask");
    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, N, H);
    ggml_set_input(x); ggml_set_name(x, "x");
    const auto on = [&](int b, ggml_tensor * t) { if (two) { ggml_backend_sched_set_tensor_backend(sched, t, bes[b]); } return t; };
    ggml_tensor * mf = on(0, ggml_scale(c, mask, 2.0f));   // computed on the first card for the whole pass
    const auto rows = [&](ggml_tensor * t, const char * name) { ggml_tensor * v = ggml_view_2d(c, t, N, H, t->nb[1], H*t->nb[1]); ggml_set_name(v, name); return v; };
    ggml_tensor * h = x;
    for (int il = 0; il < L; il++) {
        ggml_tensor * a = on(0, ggml_scale(c, h, 0.5f));
        ggml_tensor * st = ggml_cpy(c, a, rows(kv, "kv-write"));   // the layer's rows go into the memory on the first card
        ggml_build_forward_expand(g, st);
        ggml_tensor * k = on(1, ggml_add(c, rows(kv, "kv-rows"), rows(mask, "mask-rows")));
        h = on(1, ggml_add(c, k, rows(mf, "mf-rows")));
        ggml_build_forward_expand(g, h);
    }
    ggml_set_output(h);
    ggml_backend_sched_alloc_graph(sched, g);
    std::vector<float> m(N*T), xs(N*H), out(N*H);
    for (size_t i = 0; i < m.size();  i++) { m[i]  = 0.25f*(float) (i % 11); }
    for (size_t i = 0; i < xs.size(); i++) { xs[i] = 1.0f + (float) (i % 7); }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(x, xs.data(), 0, ggml_nbytes(x));
    g_copies.clear();
    const bool ran = ggml_backend_sched_graph_compute(sched, g) == GGML_STATUS_SUCCESS;
    ggml_backend_tensor_get(h, out.data(), 0, ggml_nbytes(h));
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_free(w);
    return ran ? out : std::vector<float>();
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    card_init<0>();
    card_init<1>();
    const std::vector<float> want = pass(cpu, false), got = pass(cpu, true);
    int failed = 0;
    const auto check = [&](bool ok, const char * what, int n, int of) { printf("%s: %s: %d (should be %d)\n", ok ? "ok" : "FAILED", what, n, of); failed += !ok; };
    check(g_copies["mask-rows"] == 1, "copies of an input's rows that every layer reads", g_copies["mask-rows"], 1);
    check(g_copies["mf-rows"]   == 1, "copies of rows the other card computed once",      g_copies["mf-rows"],   1);
    check(g_copies["kv-rows"]   == L, "copies of rows every layer writes again",          g_copies["kv-rows"],   L);
    const bool same = !want.empty() && want == got;
    printf("%s: the result on two cards is the one-device result\n", same ? "ok" : "FAILED");
    failed += !same;
    for (card & c : g_card) { ggml_backend_free(c.be); }
    ggml_backend_free(cpu);
    return failed ? 1 : 0;
}
