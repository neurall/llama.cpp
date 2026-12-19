// common/spec-mtp-fork.h: when an asked MTP draft leaves the speculative types before the target context is made
#include "../common/spec-mtp-fork.h"
#include <cassert>
#include <cstdio>

int main() {
    assert( common_spec_mtp_drop_fork(true,  false, 0));   // Inkling 2 Mini: no MTP layers, no draft file: dropped
    assert(!common_spec_mtp_drop_fork(true,  false, 1));   // Qwen3.8 / MiMo: own MTP layers: kept
    assert(!common_spec_mtp_drop_fork(true,  true,  0));   // a draft file runs as the MTP draft: kept
    assert(!common_spec_mtp_drop_fork(false, false, 0));   // MTP not asked: nothing to drop
    printf("test-spec-mtp-fork: ok\n");
    return 0;
}
