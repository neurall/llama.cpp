// fork: a draft model given as the main model (llama-cli -m dspark-Inkling-2-Mini-Q8_0.gguf, the 8 GB laptop) failed the fit and three placement
// retries as "out of memory". common_arch_draft_only_fork names the architectures that only run beside a target.
#include "draft-arch-fork.h"

#include <cstdio>

int main() {
    int bad = 0;
    for (const char * a : {"dflash", "eagle3", "gemma4-assistant"}) { if (!common_arch_draft_only_fork(a)) { printf("FAIL %s should be draft-only\n", a); ++bad; } }
    for (const char * a : {"inkling2", "qwen4exp", "qwen35moe", "llama", "clip", ""}) { if (common_arch_draft_only_fork(a)) { printf("FAIL %s is not draft-only\n", a); ++bad; } }
    {   // a draft that reads the target's KV goes whole to the card that holds it; the user's own card, one card and other drafts stay as they were
        const int a = 0, b = 0;
        const bool ok = common_draft_card_fork("gemma4-assistant", false, 2, &b, &b) == &b && !common_draft_card_fork("gemma4-assistant", true, 2, &b, &b) &&
                        !common_draft_card_fork("gemma4-assistant", false, 1, &a, &a) && !common_draft_card_fork("gemma4-assistant", false, 2, &a, &b) &&
                        !common_draft_card_fork("dflash", false, 2, &b, &b);
        if (!ok) { printf("FAIL the card of a draft that reads the target's KV\n"); ++bad; }
    }
    if (!bad) { printf("ok\n"); }
    return bad ? 1 : 0;
}
