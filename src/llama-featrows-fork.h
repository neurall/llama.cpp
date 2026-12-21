#pragma once
// fork: the rows of the planner's feature bids (llama-featbid-fork.h): every switch that is off by default and can change a token's time, with its class
// and the measurement behind it. A feature joins the bidding by getting an estimator in its row; until then its row says what it waits for, and the
// planner's log says so at every start (user 2026-12-21: "make sure no beneficial feature is opt-in only behind a switch", "add each as a separate
// item that needs to be tested"). The numbers are the ones measured when the row was written; the switch names are the ones the code reads
// (an all-capitals name is an environment variable, any other a --moe key).
//
// Groups: 1 the precision of the attention's Q.K product (one at a time); 2 where a layer's expert matmuls run across the cards (one rule at a time).

#include "llama-featbid-fork.h"

static inline const std::vector<fb_feature> & fb_rows() {
    static const std::vector<fb_feature> rows = {
        // id, switch, class, when its switch is read, estimator version, exclusive group, needs, estimator, the measurement behind the class
        { "F1",  "GGML_SCHED_BELL_DEFER",      FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "one drive shared by the dense and the bell's reads lost (W10 Ergo decode 13.1 against 11.7-12.0 s a token); never run on several drives" },
        { "F2",  "one-range",                  FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "older paired rows: decode +5.2% median of 8 cells, prompt mixed; no pair on the current code" },
        { "F3",  "draft-card",                 FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "an MTP draft's experts on the card: never ran the layer on the card in a measured cell" },
        { "F4",  "GGML_PF_COUNT",              FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "+11.4 card hit points on GLM 12k, its speed never measured" },
        { "F5",  "LLAMA_MOE_RD_ENGINE",        FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "io_uring reads against the async ones: never measured" },
        { "F6",  "attn-split",                 FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "prompt +2.1% median, one cell 0.14x: bound by the link between the cards" },
        { "F7",  "sparse-gate-decode",         FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "decode -2.2% over 3 cells on an older build" },
        { "F8",  "GGML_CUDA_EW_CHAIN",         FB_ALGO_OFF, FB_AT_START, 1, 0, nullptr, nullptr, "lost every measured on/off pair (2026-11-25)" },
        { "F9",  "GGML_CUDA_MM_MULTI",         FB_ALGO_OFF, FB_AT_START, 1, 0, nullptr, nullptr, "lost every measured on/off pair (2026-11-25)" },
        { "F10", "LLAMA_SPEC_CUM",             FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "lost on Qwen3.8 MTP (12k prompt 59-62 against 67-70 o/s, 2026-12-20), cause not known" },
        { "F11", "state-late",                 FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "prompt -2.7%, decode +2.2% over 3 cells on an older build" },
        { "F12", "split-pieces",               FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "prompt -7.7% over 7 cells on an older build" },
        { "F13", "split-pass",                 FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "lost to the share-cut split (2026-10-25): bound by the cards' balance" },
        { "F14", "expert-owner",               FB_BIDS,     FB_AT_START, 1, 2, nullptr, nullptr, "prompt -12% in 1 cell: bound by the link and the host's upload rate" },
        { "F15", "LLAMA_MOE_WEIGHT_INPLACE",   FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "prompt 4846 against 5084 i/s in 1 pair" },
        { "F16", "split-experts-layers",       FB_NO_PAIR,  FB_AT_START, 1, 2, nullptr, nullptr, "whole layers on the helper card: never measured on its own" },
        { "F17", "GGML_PF_RELEASE",            FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "decode +1.3% in 1 row" },
        { "F18", "stage-shrink",               FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "decode -50% in 1 row" },
        { "F19", "LLAMA_KV_START_QUARTER",     FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "Inkling 79 against 87 o/s in 1 pair" },
        { "F20", "GGML_CUDA_FATTN_KQ_F8",      FB_BIDS,     FB_AT_START, 1, 1, nullptr, nullptr, "8-bit float Q.K, Ada cards and newer: its accuracy and speed are not measured" },
        { "F21", "GGML_CUDA_FATTN_KQ_I8",      FB_BIDS,     FB_AT_START, 1, 1, nullptr, nullptr, "8-bit integer Q.K: its accuracy and speed are not measured" },
        { "F21", "GGML_CUDA_FATTN_KQ_I4",      FB_BIDS,     FB_AT_START, 1, 1, nullptr, nullptr, "4-bit integer Q.K: its accuracy and speed are not measured" },
        { "F21", "GGML_CUDA_FATTN_KQ_I4EMU",   FB_BIDS,     FB_AT_START, 1, 1, nullptr, nullptr, "4-bit integer Q.K on 8-bit instructions: its accuracy and speed are not measured" },
        { "F22", "GGML_VK_IGPU_HOST_IMPORT",   FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "an iGPU reads the host RAM it shares in place: needs a machine with one" },
        { "F23", "GGML_CUDA_INK_FUSE",         FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "the fork's Inkling fusions before upstream's: never measured" },
        { "F24", "GGML_CUDA_HEAP_PINNED",      FB_BUG_OFF,  FB_AT_START, 1, 0, nullptr, nullptr, "a copy across two 64 MiB registration pieces failed" },
        { "F27", "GGML_CPU_GPU_SHAPE",         FB_ALGO_OFF, FB_AT_START, 1, 0, nullptr, nullptr, "the CPU's dots in the card's order of sums, for bit-equal checks: no speed" },
        { "F28", "lm-carry-pin",               FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "layer-major's carried rows in pinned memory: never measured" },
        { "F29", "lm-hold-class",              FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "the ring's class keeps a whole layer in front of the tail: never measured in decode" },
        { "F30", "pv2-swap-land",              FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "GLM 3.5 +1.5%, Qwen3.8 IQ3_S -1% (first request hit 90.2-90.7 against 92.1-93.0%): bound by the model's card hit" },
        { "F31", "bounce-kb",                  FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "256 KB halves the upload time and cost GLM 3.0 16%: its copy takes RAM bandwidth from the CPU experts" },
        { "F33", "preheat",                    FB_BUG_OFF,  FB_AT_START, 1, 0, nullptr, nullptr, "the server's warm-up stopped it and request 1 followed at once: 2 experts read in 11 s" },
        { "F34", "lm-experts",                 FB_BUG_OFF,  FB_AT_START, 1, 0, nullptr, nullptr, "Ergo 8 GB: the walk stopped after its first super-chunk; Kimi K3.1: NaN logits at the second 32k call" },
        { "F38", "side-reads",                 FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "gave nothing on DeepSeek 12k: bound by how many reads the drive serves at once" },
        { "F39", "pin-lazy",                   FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "the pinned part read lazily: its load time and first request are not measured" },
        { "F42", "dynhot",                     FB_ALGO_OFF, FB_AT_START, 1, 0, nullptr, nullptr, "the router beat the stored hot maps in the simulator (2026-11-02)" },
        { "F43", "ring-keep-hot",              FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "MiMo 12k decode 35.2/34.1 against 37.0 o/s, Qwen3.8 IQ4_XS within noise (2026-11-15): bound by the cache's size for the model" },
        { "F44", "room-shrink",                FB_BUG_OFF,  FB_AT_START, 1, 0, nullptr, nullptr, "Qwen3.8 12k on two cards: every prompt pass after the shrink ran its MoE three times (2689 to 1714 i/s)" },
        { "F45", "pswap",                      FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "the swap of experts by the prompt's own uses: never measured on the current code" },
        { "F46", "prefill-split",              FB_NO_PAIR,  FB_AT_START, 1, 2, nullptr, nullptr, "the expert-only split, off since 2026-10-23; whether the planner's split of experts covers it is not checked" },
        { "F47", "GGML_PF_SLICES",             FB_BUG_OFF,  FB_AT_START, 1, 0, nullptr, nullptr, "takes its pointer arrays from the CUDA pool: illegal memory access in the Qwen3.8 perplexity run" },
        { "F48", "lm-hold-fit",                FB_BUG_OFF,  FB_AT_START, 1, 0, nullptr, nullptr, "a simulated 8 GB card aborted at a 15543-token call, Kimi K3.1 on two cards failed its reserve mid-call" },
        { "F49", "lm-split",                   FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr, "layer-major's FFN half over both cards (Ergo, Qwen4): not measured" },
        { "F51", "mmvq-tune",                  FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, nullptr, "times the one-token matvec's block heights at load and keeps the quickest: in the code since 2026-11-19, never run in a measured cell" },
    };
    return rows;
}
