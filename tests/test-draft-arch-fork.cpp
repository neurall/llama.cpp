// fork: a draft model given as the main model (llama-cli -m dspark-Inkling-2-Mini-Q8_0.gguf, W10 2026-12-18) failed the fit and three placement
// retries as "out of memory". common_arch_draft_only_fork names the architectures that only run beside a target.
#include "draft-arch-fork.h"

#include <cstdio>

int main() {
    int bad = 0;
    for (const char * a : {"dflash", "eagle3", "gemma4-assistant"}) { if (!common_arch_draft_only_fork(a)) { printf("FAIL %s should be draft-only\n", a); ++bad; } }
    for (const char * a : {"inkling2", "qwen4exp", "qwen35moe", "llama", "clip", ""}) { if (common_arch_draft_only_fork(a)) { printf("FAIL %s is not draft-only\n", a); ++bad; } }
    if (!bad) { printf("ok\n"); }
    return bad ? 1 : 0;
}
