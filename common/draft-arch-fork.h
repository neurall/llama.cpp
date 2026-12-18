#pragma once
// fork: architectures that are only ever a draft model. They read the target model's embeddings and output (llama_context needs ctx_other for
// them), so given with -m alone they cannot start (common_init_result says so once instead of failing the fit as out of memory).
#include <string>

inline bool common_arch_draft_only_fork(const std::string & arch) {
    return arch == "dflash" || arch == "eagle3" || arch == "gemma4-assistant";
}
