#pragma once

// Fork: per-GPU probe and the prefill layer plan built from it (see llama-gpu-probe-fork.cpp for the reasoning).

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <string>
#include <vector>

struct llama_gpu_probe_fork_result {
    ggml_backend_dev_t dev = nullptr;
    size_t index = 0;            // position in the vector given to llama_gpu_probe_fork() (the order of the subset table)
    std::string name;
    double h2d_gbs      = 0.0;   // bulk host->device upload (32 MB, pinned source) with this card alone
    double h2d_conc_gbs = 0.0;   // the same upload while every probed card uploads at once: shared root complex, chipset uplink and RAM contention
    double lat_us       = 0.0;   // median time of one small (4 KB) synchronous upload: the fixed cost of a hand-off between layers
    double compute      = 0.0;   // compute throughput of a small quantised matmul through the backend's own kernels (weight bytes x tokens per second); only the ratio between cards means anything
    double compute_sust = 0.0;   // the same graph in a 3 s burst, the rate over its last 1.5 s: the clocks a power-capped card holds in a long pass (the short batch above reads a
                                 // x4 card at 220 W 6% slow, the burst 20%). The dense split's start shares come from this ratio. Stored in moe-state.ini per card (section
                                 // "gpu <PCI id> <model name>", key probe=2) and measured only when that section is missing
    double res_us       = 0.0;   // result latency: one token's activations up (16 KB), one small quantised matmul, the result down (4 KB), end to end and
                                 // synchronous (median). What a card costs whoever waits for its result in decode: link latency both ways and compute in ONE
                                 // number, so cards rank right whatever makes them slow (a fast card in a narrow slot, a slow card in a wide one)
};

// The compute rate the card picks read: the sustained one where measured, else the short batch. The short batch of the card probed first can run before its clocks
// rise: two like cards on equal links read 8.80 and 12.68 TB*token/s (sustained 13.14 and 13.25, the two-card machine), the offload pick's 30% gate dropped CUDA0, and a
// fresh state file moved the offload card and the experts' upload home from one start to the next. The dense split reads the same rate (dsplit_mm_rate).
static inline double llama_gpu_probe_rate_fork(const llama_gpu_probe_fork_result & r) { return r.compute_sust > 0.0 ? r.compute_sust : r.compute; }

// The offload card among the local GPUs (the card big-batch ops on host weights go to, and the experts' home with the cache): the fastest link among the cards within
// 30% of the best compute (a shared-memory GPU's upload is a memcpy, it says nothing about what the card can compute: Radeon 780M 29 GB/s against an RTX 4060's 13,
// at 1/11 of its compute). Links within 15% count as equal: identical setups keep the first GPU. `probe[i].index` is the card's position in `link`; without a probe
// every card is a candidate and the link decides. Returns a position in `link`.
static inline size_t llama_offload_pick_fork(const std::vector<double> & link, const std::vector<llama_gpu_probe_fork_result> & probe) {
    std::vector<double> rate(link.size(), 0.0);
    for (const auto & r : probe) { if (r.index < rate.size()) { rate[r.index] = llama_gpu_probe_rate_fork(r); } }
    const double top = rate.empty() ? 0.0 : *std::max_element(rate.begin(), rate.end());
    size_t pick = 0;
    double best = -1.0;
    for (size_t k = 0; k < link.size(); ++k) {
        if (rate[k] >= 0.7 * top && (best < 0.0 || link[k] > 1.15 * best)) { pick = k; best = link[k]; }
    }
    return pick;
}

// Runs the probe on every GPU (about 1 s per card) and remembers the results for llama_gpu_probe_find_fork().
// `conc` (optional) receives, for every subset of cards (bit i of the mask = card i, mask 1..2^n-1), the upload rate in GB/s of each member while exactly that
// subset uploads at once (conc[mask][i], 0 for non-members). A subset of one is the card alone. This is the measured cost of sharing the root complex, the
// chipset uplink and RAM: how much a card takes away from the others.
std::vector<llama_gpu_probe_fork_result> llama_gpu_probe_fork(const std::vector<ggml_backend_dev_t> & gpus, std::vector<std::vector<double>> * conc = nullptr);

// The subset table of the last llama_gpu_probe_fork() call (see its `conc` argument).
const std::vector<std::vector<double>> & llama_gpu_probe_conc_fork();

// Host -> device upload rate of one card in GB/s, timed the way the expert stream uploads: async from the card's pinned host buffer type, then one wait.
// Measured once per process and device (64 MiB, the fastest of four copies after a warm-up); the moe cache's link rates and the prompt offload card's pick
// read it.
LLAMA_API double llama_link_gbs_fork(ggml_backend_dev_t dev);
// Results of an earlier llama_gpu_probe_fork() for this device, or nullptr.
const llama_gpu_probe_fork_result * llama_gpu_probe_find_fork(ggml_backend_dev_t dev);

// What the plan needs to know about the model (all from tensor sizes and hyper-parameters, available before any buffer is allocated).
struct llama_prefill_model_fork {
    int    n_layer             = 0;
    double expert_bytes_layer  = 0.0;   // routed experts of one layer, bytes
    double dense_bytes_layer   = 0.0;   // everything else of one layer (attention, norms, router, shared expert), bytes
    double n_expert            = 0.0;
    double n_used              = 0.0;   // experts used per token
    double n_embd              = 0.0;   // activation width: what crosses between two cards at a layer boundary, per token
    double kv_bytes_token_layer = 0.0;  // K and V bytes one token adds to one layer: they move from a card left out of the prefill to the layer's owner afterwards
    double n_tokens            = 0.0;   // tokens of the prompt the plan is made for
    double pass_tokens         = 0.0;   // tokens of one prefill pass (micro-batch); the prompt runs in ceil(n_tokens / pass_tokens) passes; 0 = one pass
    bool   pipelined           = false; // consecutive passes overlap on different cards (a pass on one card while the next pass runs on another). The engine does not do
                                        // this today (nsys, GLM and MiMo: no overlap between passes), so by default the passes are summed: T = passes x one pass. Without this
                                        // the plan cannot "balance stages" by handing a slow-link card most of the layers, which was the 86% x4 share of the first model.
    double slow_scale          = 0.75;  // factor on the upload-rate share of every member that is not on the fastest link (see llama_prefill_plan_fork); measured calibration, --moe split-slow-scale
    double fastest_prefill_tps = 0.0;   // measured prefill tokens per second of the fastest card alone on this model (0 = unknown: estimated from the synthetic probe)
    std::vector<double> owner_share;    // share of the layers each card owns in the decode layout (the default split); empty = equal
};

// Shares of the layers (sum 1, one entry per probe result, in the order given) that minimise the modelled time of one prefill pass of m.n_tokens tokens.
// A share of 0 means the card is left out of prefill: nothing is uploaded to it during the pass, so the remaining cards get its bandwidth. Empty when fewer
// than two cards were probed or the probe data is unusable. `conc` is the subset table of llama_gpu_probe_fork() (empty: the all-cards rate of each card is
// used for every subset). `log` receives the lines explaining the numbers, including for each card of the chosen set what it steals, what it pays back per token
// and after how many tokens its fixed costs are paid back.
std::vector<float> llama_prefill_plan_fork(const std::vector<const llama_gpu_probe_fork_result *> & cards, const std::vector<std::vector<double>> & conc,
                                           const llama_prefill_model_fork & m, std::vector<std::string> * log);

// Verdict of the last llama_prefill_plan_fork() for the expert-parallel prompt split (--moe prefill-split): 1 = some card pays, 0 = none does, -1 = not decided.
// A card joins the split only if the compute it takes over per layer is worth more than the activations it costs: the hidden state goes to the card and the
// partial result comes back, 2 x tokens x n_embd x 4 bytes over the card's own link (measured by the probe), plus its latency. Both sides grow with the number of
// tokens, so the verdict does not depend on the prompt length, only on the link, the card's compute and the model. Replaces a fixed "speedup >= 1.25 and links within 0.7".
int llama_prefill_split_verdict_fork();

// Memory side of the prefill on one card (a P-card, a card that computes the prompt): keep its dense weights resident, or stream them through a window of two
// layers like the experts? Streaming frees VRAM for a longer micro-batch and for the K/V of a long prompt, and costs dense_bytes / upload rate of extra traffic per pass.
struct llama_prefill_mem_fork {
    double vram_bytes             = 0.0;   // VRAM the pass may use on this card (total minus the CUDA context and what the system needs)
    double dense_bytes_total      = 0.0;   // dense weights of every layer this card computes in the prefill
    double dense_bytes_layer      = 0.0;   // dense weights of one layer
    double ring_bytes             = 0.0;   // the expert staging ring (3 expert tensors)
    double kv_bytes_per_token     = 0.0;   // K and V of one token for all layers this card computes
    double scratch_bytes_per_token = 0.0;  // compute scratch of one token of a micro-batch (about 65 KB measured on GLM)
    double n_tokens               = 0.0;   // prompt length
    double ub_cap                 = 0.0;   // the largest micro-batch worth considering (the context, or the user's -ub)
    double pass_fixed_us          = 0.0;   // `a`: cost of one pass that does not scale with the tokens and is not hidden (measured: upload exposure, launch gaps)
    double upload_gbs             = 0.0;   // the card's upload rate
};
struct llama_prefill_mem_choice {
    bool   feasible      = false;   // some micro-batch fits at all
    bool   stream_dense  = false;
    double ub            = 0.0;     // micro-batch the choice allows
    double passes        = 0.0;
    double extra_us      = 0.0;     // cost that depends on the choice: passes x (a + streamed dense traffic)
    const char * reason  = "";
};
llama_prefill_mem_choice llama_prefill_mem_plan_fork(const llama_prefill_mem_fork & m);

// Modelled time (microseconds) of the whole prompt for a given split of the layers over the cards (one share per card, summing to 1), without any search; -1 on bad input.
double llama_prefill_plan_eval_fork(const std::vector<const llama_gpu_probe_fork_result *> & cards, const std::vector<std::vector<double>> & conc,
                                    const llama_prefill_model_fork & m, const std::vector<double> & split);
