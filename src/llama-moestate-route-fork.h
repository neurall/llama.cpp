#pragma once

// Routing of the learned state over two files (src/llama-moestate-fork.cpp): the heat of a model (the hot.<layer> keys) depends on the weights and the prompts only, so
// every machine can share one file of it (--moe heat=FILE, LLAMA_MOE_HEAT); everything else the engine learns (placement, tuned values, run records, probes) depends on
// the hardware and stays in the file of this machine (--moe state=FILE, run.py puts it in fork/cfg/<hardware key>/). With no heat file both go to the state file as before.

#include <string>
#include <utility>
#include <vector>

using moe_state_kv = std::vector<std::pair<std::string, std::string>>;

inline bool moe_state_is_heat_key(const std::string & key) {
    return key.compare(0, 4, "hot.") == 0;
}

// A speed of this machine that a start measures itself: links, drives, kernels, passes, the values tuned on them. Read back it is wrong as soon as a cooler, a clock, a power limit or a card
// changed (user 2026-12-26), so only what the running process wrote counts. Not among them: how the model is used (hot, run), what a crash taught, memory needs, and what only requests
// can teach (a draft's gain). The key may stand behind a place prefix ("place.<cards>.v3.link.."): each name is looked for at the start of any part
inline bool moe_state_is_speed_key(const std::string & key) {
    static const char * const names[] = { "dsf.", "dsplit_calib", "dsplit_arm", "dsplit_tune", "dsplit_zw", "pp.rls.", "pp.dec", "batch.cost", "link.", "ssd_max_gbs.", "ssd_fill_pct.", "rd_qd.", "rd_blk_kb.",
        "rd_gap_kb.", "rd_hole_kb.", "read_threads.", "tune.", "threads_walk", "kernel_pick.", "cpu_rows_pick.", "cs.cap_err.", "vram_gbs.", "vram_rd_gbs.", "ram_read_gbs.", "h2d_gbs.", "d2h_gbs." };
    if (moe_state_is_heat_key(key)) { return false; }
    for (const char * n : names) {
        const size_t at = key.find(n);
        if (at == 0 || (at != std::string::npos && key[at - 1] == '.')) { return true; }
    }
    return false;
}

// one write of mixed keys in two: the heat keys and the rest, each in its order
inline void moe_state_split(const moe_state_kv & in, moe_state_kv & heat, moe_state_kv & rest) {
    heat.clear();
    rest.clear();
    for (const auto & p : in) {
        (moe_state_is_heat_key(p.first) ? heat : rest).push_back(p);
    }
}

// one section read from both files: the keys of the hardware file, with its hot.* keys replaced by those of the heat file; a heat file with no key leaves the hardware
// file's own hot.* in place (the heat of before the split is still read until the first write)
inline moe_state_kv moe_state_merge(const moe_state_kv & hw, const moe_state_kv & heat) {
    moe_state_kv out;
    for (const auto & p : hw) {
        if (heat.empty() || !moe_state_is_heat_key(p.first)) {
            out.push_back(p);
        }
    }
    for (const auto & p : heat) {
        if (moe_state_is_heat_key(p.first)) {
            out.push_back(p);
        }
    }
    return out;
}
