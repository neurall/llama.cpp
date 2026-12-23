#pragma once
// fork: a draft's experts on a card that keeps only part of them. The draft's area in the pool holds the most used ones in `n_slots` places (one more place of
// zeros behind them), all of them are in host memory. A pick the card holds is computed there, the others on the CPU; each side gives zeros for the other's picks
// and the two are added. Built by draft_exps_split (llama-context.cpp), read by build_moe_ffn. --moe draft-exps=N: the places a layer (0: every expert), auto: llama_draft_exps_auto_fork
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

struct llama_draft_exps_fork {
    int                        il      = -1;
    ggml_backend_dev_t         dev     = nullptr;
    int32_t                    n_slots = 0;
    ggml_tensor *              up = nullptr, * gate = nullptr, * down = nullptr;         // the model's tensors, in host memory
    ggml_tensor *              card_up = nullptr, * card_gate = nullptr, * card_down = nullptr;
    ggml_tensor *              dev_table  = nullptr;   // I32 [1, n_expert]: the expert's place on the card, n_slots: it has none
    ggml_tensor *              host_table = nullptr;   // the same for the CPU's product, which skips the experts with a place
    std::vector<int32_t>       slot_of;                // the same, the copy the refresh works on
    std::vector<int64_t>       cnt;                    // the draft's picks of each expert
    int64_t                    n_tok = 0, next = 64;   // draft tokens counted this request, the count the next refresh waits for
    std::string                key;                    // the counts in the state file
};
// the share of the layer with this up tensor, null: the layer is whole on its card (llama-context.cpp)
const llama_draft_exps_fork * llama_draft_exps_lookup_fork(const ggml_tensor * up);

// does a prompt take the draft's part of the pool? Yes when its passes beside the draft are shorter than the prompt, and yes while no prompt graph was measured on
// these pools: `pass` is a guess then. NemoChonk Flash's first request (2026-12-22) was planned as one pass beside the draft, its split pass did not fit and all
// experts stayed on one card: 833 i/s against 997 in the second. A prompt on the decode chain (at most `chain` tokens) streams nothing: the draft stays
static inline bool llama_draft_lend_wanted_fork(int32_t n_left, int32_t pass, bool measured, int32_t chain) {
    if (n_left <= std::max(chain, 1)) { return false; }
    return !measured || (pass > 0 && pass < n_left);
}

// the target's smallest prompt pass does not fit beside the draft: do its weights go out for the prompts (true) or for good? img: a host copy to bring them back
// from, out: gone already, per card with weights; n: times this was asked before. A fit that fails again and again would copy them in and out for nothing
static inline bool llama_draft_out_first_fork(const std::vector<bool> & img, const std::vector<bool> & out, int n) {
    if (img.empty() || n >= 3) { return false; }
    for (size_t i = 0; i < img.size(); ++i) { if (!img[i] || out[i]) { return false; } }
    return true;
}

// --moe draft-exps=auto (user 2026-12-23): a draft that takes at most its share of the pool's room on its card keeps all its experts there (0), a bigger one the most
// used that fit in that share beside its other weights, an eighth of them at least. keep: what the target needs of the room to run at all, whatever the share (GLM 5.3 on
// 8 GB, 2026-12-23: 70 % left 152 MiB for a 512-token graph of 259, the start aborted). pct: the share, --moe draft-share=PCT; half is a first guess, to be learned. n_layer: the draft's expert layers on the card, each: one expert's bytes
static inline int32_t llama_draft_exps_auto_fork(int64_t n_expert, int64_t n_layer, size_t each, size_t other, size_t room, int pct = 50, size_t keep = 0) {
    if (n_expert <= 0 || n_layer <= 0 || each == 0 || room == 0) { return 0; }
    const size_t part = std::min(room / 100 * (size_t) std::min(std::max(pct, 1), 100), room - std::min(room, keep));
    if (other + (size_t) (n_expert * n_layer) * each <= part) { return 0; }
    const int64_t n = other < part ? (int64_t) ((part - other) / each) / n_layer : 0;
    return (int32_t) std::min(n_expert, std::max<int64_t>({ n, n_expert / 8, 1 }));
}

// the experts that should have a place after these counts: (expert, place) of each newcomer. A newcomer takes the place of the least used expert, and only when it
// was used more: equal counts move nothing
static inline std::vector<std::pair<int32_t, int32_t>> llama_draft_exps_swaps_fork(const std::vector<int64_t> & cnt, const std::vector<int32_t> & slot_of, int32_t n_slots) {
    std::vector<int32_t> in, out;
    for (int32_t e = 0; e < (int32_t) slot_of.size(); ++e) { (slot_of[e] < n_slots ? in : out).push_back(e); }
    std::stable_sort(in.begin(),  in.end(),  [&](int32_t a, int32_t b) { return cnt[a] < cnt[b]; });
    std::stable_sort(out.begin(), out.end(), [&](int32_t a, int32_t b) { return cnt[a] > cnt[b]; });
    std::vector<std::pair<int32_t, int32_t>> r;
    for (size_t i = 0; i < std::min(in.size(), out.size()) && cnt[out[i]] > cnt[in[i]]; ++i) { r.push_back({ out[i], slot_of[in[i]] }); }
    return r;
}

// the hot map of a draft's layer, one counter an expert, over requests and restarts (user 2026-12-23): halved at each new request, so it follows the topics of
// the last few requests and never overflows; the next start fills the places from it instead of with experts 0..N-1
static inline void llama_draft_exps_halve_fork(std::vector<int64_t> & cnt) { for (int64_t & c : cnt) { c >>= 1; } }
static inline std::string llama_draft_exps_text_fork(const std::vector<int64_t> & cnt) {
    std::string s;
    for (int64_t c : cnt) { s += (s.empty() ? "" : " ") + std::to_string(c); }
    return s;
}
// false (cnt untouched): not one count per expert
static inline bool llama_draft_exps_parse_fork(const std::string & s, std::vector<int64_t> & cnt) {
    std::vector<int64_t> v;
    for (const char * p = s.c_str(); *p; ) {
        char * end = nullptr;
        const long long c = strtoll(p, &end, 10);
        if (end == p || c < 0) { return false; }
        v.push_back(c);
        for (p = end; *p == ' '; ++p) {}
    }
    if (v.size() != cnt.size()) { return false; }
    cnt = std::move(v);
    return true;
}
