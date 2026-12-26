// fork: ggml/src/ggml-cuda/slow-kernel-fork.h: when a slow kernel is a fault worth a line, and that the line comes once
#include "../ggml/src/ggml-cuda/slow-kernel-fork.h"

#include <cstdio>

int main() {
    int bad = 0;
    const auto check = [&](const char * what, bool ok) { printf("  %-70s %s\n", what, ok ? "OK" : "FAILED"); bad += !ok; };
    check("a prompt pass on the slow kernel", slow_kernel_fork(12416, true, false));
    check("the smallest pass the fast kernels take", slow_kernel_fork(64, true, false));
    check("not on the fast kernel", !slow_kernel_fork(12416, true, true));
    check("not on a card without the fast kernel", !slow_kernel_fork(12416, false, false));
    check("not for an answer's token or a draft's rows", !slow_kernel_fork(1, true, false) && !slow_kernel_fork(17, true, false));
    const std::string a = slow_kernel_line_fork(0, "lightning_indexer", "the keys are f32", 12416);
    check("the line names card, op, tokens and reason", a == "SLOW KERNEL: CUDA0: lightning_indexer, a pass of 12416 tokens: the keys are f32\n");
    check("once", slow_kernel_line_fork(0, "lightning_indexer", "the keys are f32", 8192).empty());
    check("again for another card, op or reason", !slow_kernel_line_fork(1, "lightning_indexer", "the keys are f32", 64).empty() &&
            !slow_kernel_line_fork(0, "gated_delta_net", "the keys are f32", 64).empty() && !slow_kernel_line_fork(0, "lightning_indexer", "9 heads", 64).empty());
    printf("%s\n", bad ? "slow kernels: FAILED" : "slow kernels: all passed");
    return bad != 0;
}
