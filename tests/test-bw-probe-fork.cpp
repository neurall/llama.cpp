// The engine's bandwidth probes against the most this machine reaches on the same path, measured here another way. Every rate the planner calculates
// with comes from these probes, so a probe that times a slower path than the real traffic prices every upload or read wrong. A probe outside 90-110% of
// its reference fails.
//   PCIe upload, per GPU: the moe cache's link probe (llama_moe_link_gbs_fork) and the GPU probe (llama_gpu_probe_fork, alone and with every GPU of its
//     backend at once) against the expert stream's path: async uploads from the card's pinned host buffer type, back to back, one wait
//     (ggml_backend_tensor_set_async + ggml_backend_synchronize, as fork/iobench/uploadbench.cpp); the cards at once start together on a barrier
//   VRAM, per GPU: the memory-speed probe (llama_moe_vram_probe_gbs_fork) against the faster of a ggml copy kernel and the backend's own
//     device-to-device copy, 256 MiB, bytes read plus written
//   RAM read: the engine's probe (llama_moe_ram_probe_gbs_fork) against a second run of the same code (src/llama-ramprobe-fork.h: 1 GiB by 1/4, 1/2,
//     3/4 and all hardware threads, started on a barrier, the fastest): the exported call measures what the engine measures, and it repeats
// PC1 2026-11-17 (2x RTX 3090, PCIe 4.0 x16): the Vulkan link probe read 15.0-15.7 GB/s (a synchronous write into BAR-mapped VRAM is a CPU copy), the
// stream 26.7 on both cards and both queues; CUDA 26.7 both ways.
#include "ggml.h"
#include "ggml-backend.h"
#include "../src/llama-gpu-probe-fork.h"
#include "../src/llama-ramprobe-fork.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

double llama_moe_link_gbs_fork(ggml_backend_dev_t d);         // src/llama-moecache-fork.cpp
double llama_moe_vram_probe_gbs_fork(ggml_backend_dev_t d);
double llama_moe_ram_probe_gbs_fork(void);

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int g_fails = 0;
// ref2: the reference measured again after the probe (0: once). The probe passes within 10% of either: a machine whose load moves between the two
// measurements (other builds beside a build's tests: the all-cards upload read 113% of a reference taken a minute earlier, 2026-12-16) moves the
// reference too, while a probe that measures something else stays outside both
static void check(const std::string & who, const char * what, double probe, double ref, double ref2 = 0.0) {
    const double lo = ref2 > 0.0 ? std::min(ref, ref2) : ref, hi = std::max(ref, ref2);
    const bool ok = lo > 0.0 && probe >= 0.9 * lo && probe <= 1.1 * hi;
    printf("%-8s %-30s probe %7.2f GB/s, reference %7.2f GB/s", who.c_str(), what, probe, ref);
    if (ref2 > 0.0) { printf(" then %7.2f", ref2); }
    printf(" (%4.0f%%): %s\n", ref > 0.0 ? 100.0 * probe / ref : 0.0, ok ? "ok" : "FAIL");
    g_fails += ok ? 0 : 1;
}

constexpr size_t UP_BYTES = 64u << 20;

struct card {
    ggml_backend_dev_t    dev  = nullptr;
    ggml_backend_t        be   = nullptr;
    ggml_backend_buffer_t host = nullptr, vram = nullptr;
    ggml_context *        ctx  = nullptr;
    ggml_tensor *         t    = nullptr;
    const char *          src  = nullptr;
    bool init(ggml_backend_dev_t d) {
        dev = d;
        be = ggml_backend_dev_init(d, nullptr);
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(d);
        host = hb ? ggml_backend_buft_alloc_buffer(hb, UP_BYTES) : nullptr;
        vram = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(d), UP_BYTES);
        if (!be || !host || !vram) {
            return false;
        }
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) UP_BYTES);
        ggml_backend_tensor_alloc(vram, t, ggml_backend_buffer_get_base(vram));
        src = (const char *) ggml_backend_buffer_get_base(host);
        return true;
    }
    ~card() {
        if (ctx) { ggml_free(ctx); }
        if (host) { ggml_backend_buffer_free(host); }
        if (vram) { ggml_backend_buffer_free(vram); }
        if (be) { ggml_backend_free(be); }
    }
};

// `copies` async uploads of 64 MiB back to back, one wait: GB/s
static double upload(card & c, int copies) {
    const double t0 = now_s();
    for (int k = 0; k < copies; ++k) {
        ggml_backend_tensor_set_async(c.be, c.t, c.src, 0, UP_BYTES);
    }
    ggml_backend_synchronize(c.be);
    return (double) copies * UP_BYTES / (now_s() - t0) / 1e9;
}

static double upload_alone(card & c) {
    upload(c, 2);   // the first use of the host buffer by this card
    double best = 0.0;
    for (int r = 0; r < 5; ++r) {   // the best of 5, as the probe
        best = std::max(best, upload(c, 8));
    }
    return best;
}

// every card of `cards` uploading at once, a thread each: 3 rounds, in each every card uploads copy after copy from a common start until a 100 ms window
// closes (all cards overlap the whole window); each card's rate in the round with the highest sum, as the probe takes it (other traffic only lowers it)
static std::vector<double> upload_together(std::vector<card *> & cards) {
    std::vector<double> rate(cards.size(), 0.0), cur(cards.size(), 0.0);
    std::atomic<size_t> ready{0}, finished{0};
    std::atomic<int>    round{-1};
    std::atomic<bool>   stop{false};
    const int rounds = 3;
    std::vector<std::thread> th;
    for (size_t i = 0; i < cards.size(); ++i) {
        th.emplace_back([&, i] {
            upload(*cards[i], 1);
            ready.fetch_add(1);
            for (int r = 0; r < rounds; ++r) {
                while (round.load() < r) { std::this_thread::yield(); }
                int copies = 0;
                const double t0 = now_s();
                while (!stop.load()) { upload(*cards[i], 1); ++copies; }
                cur[i] = (double) copies * UP_BYTES / (now_s() - t0) / 1e9;
                finished.fetch_add(1);
            }
        });
    }
    while (ready.load() < cards.size()) { std::this_thread::yield(); }
    double best = -1.0;
    for (int r = 0; r < rounds; ++r) {
        stop.store(false);
        round.store(r);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        stop.store(true);
        while (finished.load() < cards.size() * (size_t) (r + 1)) { std::this_thread::yield(); }
        double sum = 0.0;
        for (double x : cur) { sum += x; }
        if (sum > best) { best = sum; rate = cur; }
    }
    for (auto & t : th) { t.join(); }
    return rate;
}

// the faster of a ggml copy kernel and the backend's device-to-device copy, 256 MiB each way: GB/s of bytes read plus written
static double vram_reference(ggml_backend_dev_t d, ggml_backend_t be) {
    const int64_t row = 16384, rows = (256ll << 20) / (row * (int64_t) sizeof(float));
    ggml_init_params ip = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row, rows);
    ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row, rows);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, x, y));
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(d));
    double kernel = 0.0, copy = 0.0;
    const double bytes = 2.0 * (double) ggml_nbytes(x);
    for (int r = 0; b && r < 6; ++r) {   // the first round of each warms up
        double t0 = now_s();
        ggml_backend_graph_compute(be, gf);
        const double tk = now_s() - t0;
        t0 = now_s();
        ggml_backend_tensor_copy(x, y);
        const double tc = now_s() - t0;
        if (r > 0) {
            kernel = std::max(kernel, bytes / tk / 1e9);
            copy   = std::max(copy, bytes / tc / 1e9);
        }
    }
    if (b) { ggml_backend_buffer_free(b); }
    ggml_free(ctx);
    return std::max(kernel, copy);
}


int main() {
    ggml_backend_load_all();
    // the settle rule (ram_probe_settled_fork): W10 starts read 30-44 GB/s against a median of 47.5 when other start work ran beside the probe
    // (134 of 2311 server logs, 2026-12-18): a round that still lifts the best beyond its own spread is not the end
    if (ram_probe_settled_fork(43.97, 47.40, 1.0)) { fprintf(stderr, "FAIL: a round that lifted 43.97 to 47.40 GB/s (spread 1.0) ended the probe\n"); return 1; }
    if (!ram_probe_settled_fork(47.40, 47.60, 0.9)) { fprintf(stderr, "FAIL: a round within its own spread did not end the probe\n"); return 1; }
    check("RAM", "read", llama_moe_ram_probe_gbs_fork(), ram_read_probe_fork());   // one code (llama-ramprobe-fork.h): the engine's call against a second run

    std::vector<std::vector<ggml_backend_dev_t>> by_reg;   // the GPUs of each backend
    std::vector<ggml_backend_reg_t> regs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_reg_t rg = ggml_backend_dev_backend_reg(d);
        size_t r = 0;
        while (r < regs.size() && regs[r] != rg) { ++r; }
        if (r == regs.size()) { regs.push_back(rg); by_reg.emplace_back(); }
        by_reg[r].push_back(d);
    }
    int gpus = 0;
    for (const auto & devs : by_reg) {
        std::vector<card> cards(devs.size());
        std::vector<card *> ok;
        std::vector<double> alone;
        for (size_t i = 0; i < devs.size(); ++i) {
            if (!cards[i].init(devs[i])) {
                printf("%-8s no backend or no pinned host buffer: skipped\n", ggml_backend_dev_name(devs[i]));
                continue;
            }
            ok.push_back(&cards[i]);
            alone.push_back(upload_alone(cards[i]));
        }
        const std::vector<double> together = ok.size() > 1 ? upload_together(ok) : alone;
        std::vector<ggml_backend_dev_t> probe_devs;
        for (card * c : ok) { probe_devs.push_back(c->dev); }
        const std::vector<llama_gpu_probe_fork_result> probe = llama_gpu_probe_fork(probe_devs);
        std::vector<double> alone2;   // the references again, after the probes (check: ref2)
        for (card * c : ok) { alone2.push_back(upload_alone(*c)); }
        const std::vector<double> together2 = ok.size() > 1 ? upload_together(ok) : alone2;
        for (size_t i = 0; i < ok.size(); ++i) {
            const std::string nm = ggml_backend_dev_name(ok[i]->dev);
            check(nm, "PCIe upload, link probe", llama_moe_link_gbs_fork(ok[i]->dev), alone[i], alone2[i]);
            check(nm, "PCIe upload, GPU probe", probe[i].h2d_gbs, alone[i], alone2[i]);

            // the reference again after the probe (ref2): a card coming out of idle ramps its memory clock during the first one (CUDA0 474 then 798 GB/s, 2026-12-18)
            const double vref = vram_reference(ok[i]->dev, ok[i]->be);
            const double vprobe = llama_moe_vram_probe_gbs_fork(ok[i]->dev);
            check(nm, "VRAM read + write", vprobe, vref, vram_reference(ok[i]->dev, ok[i]->be));
            ++gpus;
        }
        if (ok.size() > 1) {   // the limit the cards share (host RAM, the CPU's PCIe paths): the sum while all upload; how it splits between them moves round to round
            double p = 0.0, r1 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < ok.size(); ++i) { p += probe[i].h2d_conc_gbs; r1 += together[i]; r2 += together2[i]; }
            check("all", "PCIe upload, sum of all cards", p, r1, r2);
        }
    }
    printf("%d GPUs, %d checks failed\n", gpus, g_fails);
    return g_fails ? 1 : 0;
}
