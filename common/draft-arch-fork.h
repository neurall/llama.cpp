#pragma once
// fork: architectures that are only ever a draft model. They read the target model's embeddings and output (llama_context needs ctx_other for
// them), so given with -m alone they cannot start (common_init_result says so once instead of failing the fit as out of memory).
#include <string>

inline bool common_arch_draft_only_fork(const std::string & arch) {
    return arch == "dflash" || arch == "eagle3" || arch == "gemma4-assistant" || arch == "hy_v4_next_dfly";
}

// A draft without a KV of its own: every layer reads the KV of one of the target's last layers, so all of it belongs on the card that holds those. Split over
// both cards as any model, three of Gemma 4's four draft layers sat on the other card and fetched 96 MiB of KV over PCIe for every drafted token: 4.0 of the
// 6.0 ms of a draft step (kernel times, two RTX 3090). devs_a, devs_b: the cards of the last two target layers (the window's and the full one).
inline bool common_arch_shares_kv_fork(const std::string & arch) { return arch == "gemma4-assistant"; }
inline const void * common_draft_card_fork(const std::string & arch, bool user_card, int n_cards, const void * dev_a, const void * dev_b) {
    return common_arch_shares_kv_fork(arch) && !user_card && n_cards > 1 && dev_a == dev_b ? dev_a : nullptr;   // nullptr: placed as any model
}
