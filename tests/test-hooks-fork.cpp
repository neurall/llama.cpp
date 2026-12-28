// fork: the scheduler's hook pointers (ggml-backend.cpp, set by the expert cache) are NULL whenever nothing set them: mode=stock, --fork off, a model the cache
// does not serve. bug-log 52: the pageable read fallback called g_moe_read_fn with no test, on the path taken exactly when the hook is missing (DeepSeek V4 and
// MiniMax M3.1 died at the first prompt, "segfault at 0 ip 0"). Class rule, checked on the source: every call of a hook g_X_fn sits in a function that tests
// g_X_fn for NULL before the call, or behind that hook's named guard (a helper or a flag only set when the hook is). A new hook follows the same rule.
// argv[1]: another ggml-backend.cpp to check (the test is shown failing on the old source).
#include <cstdio>
#include <map>
#include <regex>
#include <string>
#include <vector>

static int g_fail = 0;
static void report(const char * what, bool ok, const std::string & detail = "") {
    printf("%s  %s%s%s\n", ok ? "OK  " : "FAIL", what, detail.empty() ? "" : ": ", detail.c_str());
    if (!ok) { g_fail++; }
}

int main(int argc, char ** argv) {
    std::string path = argc > 1 ? argv[1] : std::string(__FILE__).substr(0, std::string(__FILE__).rfind('/') + 1) + "../ggml/src/ggml-backend.cpp";
    std::string src;
    if (FILE * fp = fopen(path.c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { src.append(buf, n); } fclose(fp); }
    report("source read", !src.empty(), path);
    if (src.empty()) { return 1; }

    // the hooks: file-scope pointers of a *_fn_t type that start NULL
    std::vector<std::string> hooks;
    const std::regex decl(R"(static\s+\w+_fn_t\s+(g_\w+)\s*=\s*NULL\s*;)");
    for (auto it = std::sregex_iterator(src.begin(), src.end(), decl); it != std::sregex_iterator(); ++it) { hooks.push_back((*it)[1]); }
    report("hooks found", hooks.size() >= 4, std::to_string(hooks.size()));

    // a guard other than a literal NULL test, per hook: a helper that tests it, or a flag that is only set when the hook is (each named where it is set)
    const std::map<std::string, std::vector<std::string>> named = {
        { "g_alloc_phase_fn", { "ggml_backend_alloc_phase_on(" } },   // tests g_alloc_phase_fn != NULL
        { "g_stamp_fn",       { "cs_set", "ch_set", "ut1_dst" } },     // set only under g_stamp_fn != NULL (the pass stamps)
    };

    // split into top-level functions: a line that starts in column 0 and has '(' opens one
    struct fn_t { std::string head; size_t lo, hi; };
    std::vector<fn_t> fns;
    for (size_t pos = 0, nl; pos < src.size(); pos = nl + 1) {
        nl = src.find('\n', pos);
        if (nl == std::string::npos) { nl = src.size(); }
        const char c = src[pos];
        if (c != ' ' && c != '\t' && c != '}' && c != '/' && c != '#' && c != '\n' && src.substr(pos, nl - pos).find('(') != std::string::npos) {
            if (!fns.empty()) { fns.back().hi = pos; }
            fns.push_back({ src.substr(pos, std::min<size_t>(90, nl - pos)), pos, src.size() });
        }
    }
    int bad = 0, calls = 0;
    std::string where;
    for (const std::string & h : hooks) {
        const std::regex call("\\b" + h + "\\s*\\(");
        const std::regex test("(\\b" + h + "\\s*(&&|\\?|!=\\s*NULL|==\\s*NULL|!=\\s*nullptr|==\\s*nullptr|\\)))|(!\\s*" + h + "\\b)");
        for (auto it = std::sregex_iterator(src.begin(), src.end(), call); it != std::sregex_iterator(); ++it) {
            const size_t at = (size_t) it->position();
            calls++;
            const fn_t * f = nullptr;
            for (const fn_t & x : fns) { if (x.lo <= at && at < x.hi) { f = &x; } }
            if (!f) { bad++; where += "\n      " + h + " outside a function"; continue; }
            const std::string before = src.substr(f->lo, at - f->lo);
            bool ok = std::regex_search(before, test);
            if (!ok && named.count(h)) { for (const std::string & g : named.at(h)) { ok = ok || before.find(g) != std::string::npos; } }
            if (!ok) { bad++; where += "\n      " + h + " in " + f->head; }
        }
    }
    report("calls found", calls >= hooks.size(), std::to_string(calls));
    report("every hook call is behind its NULL test", bad == 0, std::to_string(bad) + " unguarded" + where);

    // the buffer of dense weights is planned with the speed of the card's link: the rate that only a model with experts has read 0 for every picture network, and the plan never ran (2026-12-28)
    std::string pool;
    if (FILE * fp = fopen((path.substr(0, path.find("ggml/src/")) + "src/llama-moecache-fork.cpp").c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { pool.append(buf, n); } fclose(fp); }
    const size_t ring = pool.find("static dense_ring_fork dense_ring_of("), end = ring == std::string::npos ? ring : pool.find("\n}", ring);
    const std::string body = end == std::string::npos ? "" : pool.substr(ring, end - ring);
    report("the dense buffer is planned with a link speed that is always measured", body.find("early_link_gbs(dev)") != std::string::npos && body.find("llama_moe_cache_link_gbs_fork") == std::string::npos, "");

    // a start times no pass longer than the model has positions: Kokoro's table ends at 512, the pipeline's probe read row 1023 (2026-12-28)
    std::string ctx;
    if (FILE * fp = fopen((path.substr(0, path.find("ggml/src/")) + "src/llama-context.cpp").c_str(), "r")) { char buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, fp)) > 0) { ctx.append(buf, n); } fclose(fp); }
    for (const std::string fn : { "LLAMA_API int llama_pipe_probe_begin_fork(", "LLAMA_API int llama_split_ratio_pass_fork(" }) {
        const size_t at = ctx.find(fn), to = at == std::string::npos ? at : ctx.find("\n}", at);
        report("the passes of a start end where the model's positions end", to != std::string::npos && ctx.substr(at, to - at).find("start_pass_most_fork(ctx)") != std::string::npos, fn);
    }
    return g_fail == 0 ? 0 : 1;
}
