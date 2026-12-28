// fork (bug-log 54): a CUDA backend entry point works on its card's stream, and the caller may have left another card current: cudaMemcpy2DAsync on
// card 1's stream with card 0 current is "invalid argument" (DeepSeek V4 Flash, two cards, the expert ring's 2d upload). Class rule, checked on the source:
// every ggml_backend_cuda_* function that takes a ggml_backend_t and touches its stream or a CUDA stream/event/copy call makes the card current first
// (ggml_cuda_set_device before the first such use). argv[1]: another ggml-cuda.cu to check (the test is shown failing on the old source).
// Second rule, on all sources beside it: no copy reads a row of zeros on a kernel's stack through a pointer that may also be VRAM. nvcc 13.4 drops the writes to that row
// (the attention's rows behind the end of K/V, NaN in Qwen4 Exp and NemoChonk, 2026-12-28): zeros are written where they are needed.
#include <cstdio>
#include <filesystem>
#include <regex>
#include <string>

static int g_fail = 0;
static void report(const char * what, bool ok, const std::string & d = "") { printf("%s  %s%s%s\n", ok ? "OK  " : "FAIL", what, d.empty() ? "" : ": ", d.c_str()); g_fail += !ok; }

int main(int argc, char ** argv) {
    const std::string self = __FILE__;
    const std::string path = argc > 1 ? argv[1] : self.substr(0, self.rfind('/') + 1) + "../ggml/src/ggml-cuda/ggml-cuda.cu";
    std::string src;
    if (FILE * f = fopen(path.c_str(), "r")) { char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) { src.append(b, k); } fclose(f); }
    report("source read", !src.empty(), path);
    if (src.empty()) { return 1; }
    const std::regex head(R"(\nstatic [^\n;{]*?\b(ggml_backend_cuda_\w+)\s*\(\s*ggml_backend_t\s+\w+[^{;]*\)\s*\{)");
    const char * uses[] = { "stream()", "cudaMemcpy", "cudaStream", "cudaEvent" };
    int n_fn = 0, bad = 0;
    std::string where;
    for (auto it = std::sregex_iterator(src.begin(), src.end(), head); it != std::sregex_iterator(); ++it) {
        const size_t lo = (size_t) (it->position() + it->length());
        const size_t hi = src.find("\n}\n", lo);
        const std::string body = src.substr(lo, hi == std::string::npos ? std::string::npos : hi - lo);
        size_t first = std::string::npos;
        for (const char * u : uses) { first = std::min(first, body.find(u)); }
        if (first == std::string::npos) { continue; }
        n_fn++;
        const size_t set = body.find("ggml_cuda_set_device");
        if (set == std::string::npos || set > first) { bad++; where += "\n      " + (*it)[1].str(); }
    }
    report("entry points that use a stream found", n_fn >= 10, std::to_string(n_fn));
    report("each makes its card current before its first stream use", bad == 0, std::to_string(bad) + " without" + where);

    int n_file = 0, n_row = 0;
    std::string rows;
    const std::regex stack_row(R"(=\s*(\([\w\s*]+\)\s*)?&?zero\s*;)");
    for (const auto & e : std::filesystem::directory_iterator(std::filesystem::path(path).parent_path())) {
        if (e.path().extension() != ".cu" && e.path().extension() != ".cuh") { continue; }
        n_file++;
        std::string text;
        if (FILE * f = fopen(e.path().string().c_str(), "r")) { char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) { text.append(b, k); } fclose(f); }
        const int n = (int) std::distance(std::sregex_iterator(text.begin(), text.end(), stack_row), std::sregex_iterator());
        if (n) { n_row += n; rows += "\n      " + e.path().filename().string(); }
    }
    report("kernel sources read", n_file > 20, std::to_string(n_file));
    report("no pointer to a row of zeros on the stack", n_row == 0, std::to_string(n_row) + " found" + rows);
    return g_fail == 0 ? 0 : 1;
}
