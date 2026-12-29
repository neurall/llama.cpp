// fork: the CUDA module choice (ggml/src/ggml-cuda/cuda-score-fork.h): which per-architecture module the loader takes for the cards
#include "../ggml/src/ggml-cuda/cuda-score-fork.h"
#include <cstdio>
#include <cstdlib>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    const std::string fat = "75-virtual,80-virtual,86-real,89-real,90-virtual,120a-real,103-real,121a-real";
    // parse: kinds and the arch-specific suffix
    auto l = cuda_arch_list_parse_fork(fat);
    CHECK(l.size() == 8 && l[0].virt && !l[0].real && l[2].real && !l[2].virt && l[5].cc == 120 && l[5].exact);
    auto b = cuda_arch_list_parse_fork("86");
    CHECK(b.size() == 1 && b[0].real && b[0].virt);
    // levels: own cubin 3, older minor of the major 2 (sm86 cubin on an RTX 40), PTX only 1, nothing 0
    CHECK(cuda_arch_level_fork(cuda_arch_list_parse_fork("86-real"), 86) == 3);
    CHECK(cuda_arch_level_fork(cuda_arch_list_parse_fork("86-real"), 89) == 2);
    CHECK(cuda_arch_level_fork(cuda_arch_list_parse_fork("86-real"), 75) == 0);   // a cubin never runs on an older card
    CHECK(cuda_arch_level_fork(cuda_arch_list_parse_fork("86-real"), 120) == 0);  // nor on another major
    CHECK(cuda_arch_level_fork(cuda_arch_list_parse_fork("75-virtual"), 120) == 1);
    CHECK(cuda_arch_level_fork(cuda_arch_list_parse_fork("120a-real"), 121) == 0); // arch-specific: exact only
    CHECK(cuda_arch_level_fork(cuda_arch_list_parse_fork("121a-real"), 121) == 3);
    // the two-card machine, two RTX 3090: the sm86 module beats the fat one (both native, fewer targets), the sm89 module cannot run
    const std::vector<int> pc1 = { 86, 86 };
    CHECK(cuda_variant_score_fork("86-real", pc1) > cuda_variant_score_fork(fat, pc1));
    CHECK(cuda_variant_score_fork("89-real", pc1) == 0);
    // RTX 4090: its own sm89 module beats the sm86 one (older minor), the PTX module last
    const std::vector<int> ada = { 89 };
    CHECK(cuda_variant_score_fork("89-real", ada) > cuda_variant_score_fork("86-real", ada));
    CHECK(cuda_variant_score_fork("86-real", ada) > cuda_variant_score_fork("75-virtual", ada));
    // 3090 + 5090: no single-architecture module runs both natively; the fat module does and wins
    const std::vector<int> mix = { 86, 120 };
    CHECK(cuda_variant_score_fork("86-real", mix) == 0);
    CHECK(cuda_variant_score_fork("120a-real", mix) == 0);
    CHECK(cuda_variant_score_fork(fat, mix) > cuda_variant_score_fork("75-virtual", mix));
    // no card, or an empty list (a module built without the define): 0, the loader falls back to the plain module
    CHECK(cuda_variant_score_fork("86-real", {}) == 0);
    CHECK(cuda_variant_score_fork("", pc1) == 0);
    // HIP: exact gfx only; feature suffixes ignored; a family module beats the all-targets one; a card outside the list gives 0
    const std::string rdna3 = "gfx1100;gfx1101;gfx1102;gfx1103", all = "gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1151;gfx1201";
    CHECK(hip_variant_score_fork(rdna3, { "gfx1103" }) > 0);                                 // Radeon 780M
    CHECK(hip_variant_score_fork(rdna3, { "gfx1100:sramecc-:xnack-" }) > 0);                 // gcnArchName carries features
    CHECK(hip_variant_score_fork(rdna3, { "gfx1103" }) > hip_variant_score_fork(all, { "gfx1103" }));
    CHECK(hip_variant_score_fork(rdna3, { "gfx1030" }) == 0);                                // RX 6800 on an RDNA3 module
    CHECK(hip_variant_score_fork(rdna3, { "gfx1100", "gfx1201" }) == 0);                     // RX 7900 + RX 9070: only the module with both
    CHECK(hip_variant_score_fork(all, { "gfx1100", "gfx1201" }) > 0);
    CHECK(hip_variant_score_fork("gfx110", { "gfx1100" }) == 0);                             // no prefix match
    CHECK(hip_variant_score_fork("", { "gfx1100" }) == 0);
    if (fails) { fprintf(stderr, "%d failed\n", fails); return 1; }
    printf("test-cuda-score-fork: all passed\n");
    return 0;
}
