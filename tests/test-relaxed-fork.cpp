// Unit test of relaxed_fork (src/llama-relaxed-fork.h): counters several threads add to lose nothing, a statistic written under its lock and read without
// it is never torn. Meant to run under ThreadSanitizer too (-fsanitize=thread): no report. No GPU, no model.
#include "../src/llama-relaxed-fork.h"

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    {   // two upload workers count copies (cs_n_cp): every one counted
        relaxed_fork<uint64_t> n;
        std::vector<std::thread> w;
        for (int t = 0; t < 4; ++t) { w.emplace_back([&] { for (int i = 0; i < 100000; ++i) { n++; } }); }
        for (auto & x : w) { x.join(); }
        CHECK(n == 400000u);
        n += 5; n -= 2;
        CHECK(n.load() == 400003u);
    }
    {   // a link rate: the workers' EMA under the upload queue lock, the planner reads it without the lock; values stay in the range written
        relaxed_fork<double> g;
        std::mutex mu;
        bool stop = false;
        std::thread rd([&] {
            for (;;) {
                const double v = g;
                if (!(v == 0.0 || (v >= 10.0 && v <= 30.0))) { g_fail++; fprintf(stderr, "FAIL torn or invented %g\n", v); }
                std::lock_guard<std::mutex> lk(mu);
                if (stop) { break; }
            }
        });
        std::vector<std::thread> w;
        for (int t = 0; t < 2; ++t) {
            w.emplace_back([&, t] {
                for (int i = 0; i < 50000; ++i) {
                    std::lock_guard<std::mutex> lk(mu);
                    const double s = t ? 30.0 : 10.0;
                    g = g == 0.0 ? s : 0.9 * g + 0.1 * s;
                }
            });
        }
        for (auto & x : w) { x.join(); }
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        rd.join();
        CHECK(g >= 10.0 && g <= 30.0);
    }
    {   // a ternary of a number and a statistic is a number (the explicit constructor)
        relaxed_fork<double> g; g = 2.5;
        const bool have = true;
        const double v = have ? g : 1.0;
        CHECK(v == 2.5);
        relaxed_fork<double> a[2];
        CHECK(a[0] == 0.0 && a[1] == 0.0);
        relaxed_fork<double> c = g;   // copies read once
        CHECK(c == 2.5);
    }
    if (g_fail) { fprintf(stderr, "test-relaxed-fork: %d failed\n", g_fail); return 1; }
    printf("test-relaxed-fork: ok\n");
    return 0;
}
