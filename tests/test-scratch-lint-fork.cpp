// fork (bug-log 53): every CUDA source that takes pool memory has a scratch mirror the pool's lend counts (ggml_backend_cuda_nodes_scratch_fork).
// Class: a kernel path that takes pool scratch with no mirror spills to the device pool, outside the block pool (Inkling 2's fused depth mix and
// loop controller took 100-1024 bytes a decode graph: "SCRATCH SHORT"). A file passes when it defines a `*_scratch_fork(` function that ggml-cuda.cu
// calls, or is listed below with the reason it has none. Source lint, no GPU.
// Second rule: a hidden buffer (add_scratch, upstream #34122) is no output and no source of a node, so the stream plan sees it only when
// ggml_cuda_stream_unit_fork notes it (NemoChonk MTP, NaN, 2026-12-21). The one caller known there is allowed; another one turns this red.
// argv[1]: another ggml-cuda directory to check (the test is shown failing on the old source).
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <map>
#include <regex>
#include <string>

static std::string read_file(const std::string & path) {
    std::string src;
    if (FILE * fp = fopen(path.c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    return src;
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/') + 1) + "../ggml/src/ggml-cuda";
    // files that take pool memory with their mirror elsewhere, or none by design
    const std::map<std::string, std::string> allow = {
        { "common.cuh",             "defines ggml_cuda_pool_alloc" },
{ "common-context.cuh",     "defines ggml_cuda_pool_alloc (upstream 140 split common.cuh)" },
        { "ggml-cuda.cu",           "holds the mirrors (ggml_backend_cuda_nodes_scratch_fork)" },
        { "mmvq.cu",                "mirror: ggml_cuda_mm_scratch_fork / ggml_cuda_mmvq_q8_take_fork in ggml-cuda.cu" },
        { "mmf.cu",                 "mirror: ggml_cuda_mm_scratch_fork in ggml-cuda.cu" },
        { "mmq.cuh",                "mirror: ggml_cuda_mmq_scratch_fork (mmq.cu)" },
        { "fattn-common.cu",        "mirror: plan mode (ggml_cuda_fattn_plan_fork); launch_fattn_impl moved here from fattn-common.cuh" },
        { "allreduce.cu",           "tensor-parallel all-reduce: no lend (see ggml_backend_cuda_nodes_scratch_fork)" },
        { "conv2d.cu",              "vision op: no lend" },
        { "conv3d.cu",              "vision op: no lend" },
        { "cross-entropy-loss.cu",  "training op: no lend" },
        { "out-prod.cu",            "training op: no lend" },
        { "fp8.cu",                 "KNOWN GAP (bug-log 53): FP8 weights, no model in a gate list" },
    };
    // the lend calls the mirrors from ggml-cuda.cu, and through ggml_cuda_mm_scratch_fork from mm.cu (upstream 140 moved the matmul dispatch there)
    const std::string main_src = read_file(dir + "/ggml-cuda.cu") + read_file(dir + "/mm.cu");
    if (main_src.empty()) { fprintf(stderr, "cannot read %s/ggml-cuda.cu\n", dir.c_str()); return 1; }
    DIR * d = opendir(dir.c_str());
    if (!d) { fprintf(stderr, "cannot open %s\n", dir.c_str()); return 1; }
    const std::regex def(R"(size_t\s+(ggml_cuda_\w+_scratch_fork)\s*\()");
    int fails = 0, files = 0, hidden = 0;
    while (dirent * e = readdir(d)) {
        const std::string name = e->d_name;
        const bool src = (name.size() > 3 && name.compare(name.size() - 3, 3, ".cu") == 0) || (name.size() > 4 && name.compare(name.size() - 4, 4, ".cuh") == 0);
        if (!src) { continue; }
        const std::string s = read_file(dir + "/" + name);
        for (size_t at = s.find("->add_scratch("); at != std::string::npos; at = s.find("->add_scratch(", at + 1)) { ++hidden; }
        if (s.find("ggml_cuda_pool_alloc") == std::string::npos) { continue; }
        ++files;
        if (allow.count(name)) { continue; }
        bool ok = false;
        for (std::sregex_iterator it(s.begin(), s.end(), def), end; it != end; ++it) {
            const std::string fn = (*it)[1];
            if (main_src.find(fn + "(") != std::string::npos) { ok = true; } else { fprintf(stderr, "note %s: %s is not called by ggml-cuda.cu (a helper of another mirror)\n", name.c_str(), fn.c_str()); }
        }
        if (!ok) { fprintf(stderr, "FAIL %s: takes pool memory, no scratch mirror the lend calls\n", name.c_str()); ++fails; }
    }
    closedir(d);
    printf("%d files take pool memory, %d without a mirror\n", files, fails);
    if (hidden != 1 || main_src.find("ggml_cuda_convert_read_fork(") == std::string::npos) {
        fprintf(stderr, "FAIL %d callers of add_scratch (1 known: ggml_cuda_convert_add_scratch): note who writes and reads a new hidden buffer in ggml_cuda_stream_unit_fork\n", hidden);
        ++fails;
    }
    return fails == 0 && files > 0 ? 0 : 1;
}
