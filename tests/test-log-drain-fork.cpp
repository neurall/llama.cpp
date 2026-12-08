// fork (bug-log 52): an abort must not lose the log lines queued before it. The log writes on a worker thread; ggml_cuda_error's device, function and
// statement lines were queued, the process died, and the server log showed "CUDA error" alone. Checks: (1) common_log_flush writes every queued line to
// the file, also lines added from many threads right before it; (2) the abort callback (common/common.cpp moe_auto_abort_cb) flushes before anything else.
#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
static void report(const char * what, bool ok, const std::string & d = "") { printf("%s  %s%s%s\n", ok ? "OK  " : "FAIL", what, d.empty() ? "" : ": ", d.c_str()); g_fail += !ok; }

int main() {
    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/test-log-drain-fork.txt";
    std::remove(path.c_str());
    common_log_set_file(common_log_main(), path.c_str());
    const int n_thread = 8, n_msg = 2000;   // more than the queue's start size: the queue grows and wraps
    std::vector<std::thread> th;
    for (int i = 0; i < n_thread; i++) { th.emplace_back([i] { for (int j = 0; j < n_msg; j++) { LOG_ERR("drain %d %d\n", i, j); } }); }
    for (auto & t : th) { t.join(); }
    common_log_flush(common_log_main());
    int n = 0;
    if (FILE * f = fopen(path.c_str(), "r")) { char buf[256]; while (fgets(buf, sizeof buf, f)) { n += strstr(buf, "drain ") != nullptr; } fclose(f); }
    report("every queued line is in the file after the flush", n == n_thread * n_msg, std::to_string(n) + " of " + std::to_string(n_thread * n_msg));

    std::string src;
    { std::string p = __FILE__; p = p.substr(0, p.rfind('/') + 1) + "../common/common.cpp";
      if (FILE * f = fopen(p.c_str(), "r")) { char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) { src.append(b, k); } fclose(f); } }
    const size_t f0 = src.find("static void moe_auto_abort_cb(const char * msg) {");
    const size_t f1 = f0 == std::string::npos ? f0 : src.find("\n}\n", f0);
    const std::string body = f0 == std::string::npos ? "" : src.substr(f0, f1 - f0);
    const size_t fl = body.find("common_log_flush(common_log_main());");
    const size_t first_print = std::min(body.find("fprintf"), body.find("LOG_"));
    report("the abort callback flushes the log before it prints or decides", fl != std::string::npos && fl < first_print);
    common_log_free(common_log_main());
    std::remove(path.c_str());
    return g_fail == 0 ? 0 : 1;
}
