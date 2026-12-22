// fork: the compiler-neutral kernel name (ggml/src/ggml-cuda/kfile-neutral-fork.h): a Windows host library's name matches the Linux kernel file's
#include "../ggml/src/ggml-cuda/kfile-neutral-fork.h"

#include <cstdio>
#include <cstdlib>

static int fails = 0;
static void same(const char * what, const char * a, const char * b) {
    const bool ok = ggml_kf_neutral(a) == ggml_kf_neutral(b);
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    fails += !ok;
}

int main() {
    // CUB's segmented sort (argsort): W10 nvcc with MSVC names it with long long (x/y) and libcu++'s __hidden namespace, the sm75 kernel file
    // compiled on Linux with long (l/m) and without it (2026-12-18, first rocketllama.zip pack)
    same("CUB three-way partition, W10 vs Linux sm75",
         "_ZN3cub16_V_300403_SM_7506detail19three_way_partition29DeviceThreeWayPartitionKernelINS2_26policy_selector_from_typesIjiEEN6thrust16_V_300403_SM_75017counting_iteratorIjNS7_11use_defaultES9_S9_NS7_20__compile_time_valueILi1EEEEEPjSD_N4cuda3std3__48__hidden16reverse_iteratorISD_EESD_NS0_13ScanTileStateIyLb1EEENS1_14segmented_sort22LargeSegmentsSelectorTIiNSE_3__416strided_iteratorINSO_17counting_iteratorIixLi0ELi0ELi0EEEiEESS_EENSM_22SmallSegmentsSelectorTIiSS_SS_EEiNS2_19streaming_context_tIxEEEEvT0_T1_T2_T3_T4_T5_T6_T7_T8_iT9_",
         "_ZN3cub16_V_300403_SM_7506detail19three_way_partition29DeviceThreeWayPartitionKernelINS2_26policy_selector_from_typesIjiEEN6thrust16_V_300403_SM_75017counting_iteratorIjNS7_11use_defaultES9_S9_NS7_20__compile_time_valueILi1EEEEEPjSD_N4cuda3std3__416reverse_iteratorISD_EESD_NS0_13ScanTileStateImLb1EEENS1_14segmented_sort22LargeSegmentsSelectorTIiNSE_3__416strided_iteratorINSN_17counting_iteratorIilLi0ELi0ELi0EEEiEESR_EENSL_22SmallSegmentsSelectorTIiSR_SR_EEiNS2_19streaming_context_tIlEEEEvT0_T1_T2_T3_T4_T5_T6_T7_T8_iT9_");
    same("CUB init kernel, int64 as y vs m",
         "_ZN3cub16_V_300403_SM_7506detail19three_way_partition33DeviceThreeWayPartitionInitKernelINS0_13ScanTileStateIyLb1EEEPjEEvT_iT0_",
         "_ZN3cub16_V_300403_SM_8606detail19three_way_partition33DeviceThreeWayPartitionInitKernelINS0_13ScanTileStateImLb1EEEPjEEvT_iT0_");
    const bool distinct = ggml_kf_neutral("_Z7acc_f32PKfS0_Pflllllllll") != ggml_kf_neutral("_Z7acc_f16PKfS0_Pflllllllll");
    printf("%s two kernels stay apart\n", distinct ? "ok  " : "FAIL");
    fails += !distinct;
    {   // the source of a .cu file: the kernels only GB10's folder has (no common source) and those in no file stay out of the choice
        const std::vector<std::string> iq1 = { "mmq-instance-iq1_s" }, two = { "mmvq", "mmq-instance-iq1_s" }, gb10, other = { "mmvq" };
        int absent = 0;
        const bool ok = ggml_kf_common_source({ &iq1, &gb10, &two, nullptr }, absent) == "mmq-instance-iq1_s" && absent == 2 &&
                        ggml_kf_common_source({ &iq1, &other }, absent).empty() && ggml_kf_common_source({ &gb10 }, absent).empty();
        if (!ok) { printf("FAIL: the source of a file with kernels of one card type only\n"); return 1; }
    }
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
