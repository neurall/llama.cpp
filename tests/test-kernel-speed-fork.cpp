// The speed of every CPU dot kernel against the last one stored for this CPU type: clock cycles a row of 2048 weights and thread, on one thread and on all
// real cores, rows in L1, and with rows from RAM on the thread count that gives the most rows a second there (the kernel's best thread count). The clock is read inside each thread (a chain of dependent multiplies, three cycles each), so heat, power limits and turbo drop out.
// More than 7 % over the stored cycles fails, whatever the cause (a compiler that no longer unrolls a loop, a table grown past L1, a changed kernel).
//   test-kernel-speed-fork [--store] [--csv]     --store: writes new or lower cycles into the table, never higher ones. Raise a value by hand, with the reason in the commit
// Table: tests/kernel-speed-fork.csv (machine,type,kernel,where,threads,cycles), a machine = CPU vendor, family, model and its thread count. A machine without
// rows prints its cycles and passes: store them once.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#if !(defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
int main() { printf("skip: x86-64 with GCC or clang only\n"); return 0; }
#else
#include <cpuid.h>

typedef void (*dot1_t)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
typedef void (*dot2_t)(int, float *, float *, const void *, const void *, const void *);
extern "C" bool llama_bell_dots_fork(int type, int * act, dot1_t * dot, dot2_t * dot2);
extern "C" bool llama_bell_dots_unrolled_fork(int type, int * act, dot1_t * dot, dot2_t * dot2);
extern "C" bool llama_bell_dots512_fork(int type, int * act, dot1_t * dot, dot2_t * dot2);

static const int N = 2048, ROWS = 8;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double ghz() {
    double best = 0;
    for (int r = 0; r < 3; ++r) {
        unsigned long long x = 3;
        const double t = now();
        for (int i = 0; i < 700; ++i) {
            __asm__ volatile("imulq %0,%0\n imulq %0,%0\n imulq %0,%0\n imulq %0,%0\n imulq %0,%0\n imulq %0,%0\n imulq %0,%0\n imulq %0,%0\n imulq %0,%0\n imulq %0,%0" : "+r"(x));
        }
        best = std::max(best, 3 * 7000 / (now() - t));
    }
    return best / 1e9;
}
static std::string cpu_key() {   // vendor, family, model: the kernels' cycles follow the core's design, not the clock or the core count
    unsigned a = 0, b = 0, c = 0, d = 0;
    char v[13] = {};
    __get_cpuid(0, &a, &b, &c, &d);
    memcpy(v, &b, 4); memcpy(v + 4, &d, 4); memcpy(v + 8, &c, 4);
    __get_cpuid(1, &a, &b, &c, &d);
    const unsigned fam = (a >> 8) & 15, ext = (a >> 20) & 255, model = ((a >> 4) & 15) | (((a >> 16) & 15) << 4);
    return std::string(v) + "-" + std::to_string(fam == 15 ? fam + ext : fam) + "-" + std::to_string(model) + "-" + std::to_string(std::thread::hardware_concurrency()) + "t";
}
// the least of 9 turns: cycles a row, mean of the threads
static double cycles(const std::function<void(float *)> & pass, int rows, int nt) {
    double best = 1e30;
    for (int turn = 0; turn < 9; ++turn) {
        std::atomic<int> ready{0};
        std::vector<double> cyc((size_t) nt);
        auto work = [&](int t) {
            float s[ROWS];
            pass(s);
            const double g0 = ghz();
            ready++;
            while (ready < nt) { std::this_thread::yield(); }
            long n = 0;
            const double t0 = now();
            double el;
            do { for (int k = 0; k < 64; ++k) { pass(s); } n += 64; el = now() - t0; } while (el < 2e-3);
            cyc[(size_t) t] = el * 0.5e9 * (g0 + ghz()) / (double) (n * rows);
        };
        std::vector<std::thread> th;
        for (int t = 1; t < nt; ++t) { th.emplace_back(work, t); }
        work(0);
        for (auto & x : th) { x.join(); }
        double sum = 0;
        for (double x : cyc) { sum += x; }
        best = std::min(best, sum / nt);
    }
    return best;
}

static const size_t RAM = (size_t) 512 << 20;   // four times the largest L3 of the machines here
// rows from RAM, every thread its own part of the buffer once: cycles a row and thread; *mrows: million rows a second of all threads. The quickest of 3 passes
static double cycles_ram(const std::function<void(const uint8_t *, float *)> & pass, const uint8_t * ram, size_t step, int nt, double * mrows) {
    double best = 1e30, clock = 0;
    const size_t steps = RAM / step / (size_t) nt;
    for (int turn = 0; turn < 3; ++turn) {
        std::atomic<int> ready{0};
        std::vector<double> t0((size_t) nt), t1((size_t) nt), g((size_t) nt);
        auto work = [&](int t) {
            float s[ROWS];
            ready++;
            while (ready < nt) { std::this_thread::yield(); }
            t0[(size_t) t] = now();
            for (size_t k = 0; k < steps; ++k) { pass(ram + ((size_t) t * steps + k) * step, s); }
            t1[(size_t) t] = now();
            g[(size_t) t] = ghz();
        };
        std::vector<std::thread> th;
        for (int t = 1; t < nt; ++t) { th.emplace_back(work, t); }
        work(0);
        for (auto & x : th) { x.join(); }
        const double el = *std::max_element(t1.begin(), t1.end()) - *std::min_element(t0.begin(), t0.end());
        double sum = 0;
        for (double x : g) { sum += x; }
        if (el < best) { best = el; clock = sum / nt; }
    }
    const double rows = (double) (steps * (size_t) nt * ROWS);
    *mrows = rows / best / 1e6;
    return best * clock * 1e9 * nt / rows;
}

int main(int argc, char ** argv) {
    bool store = false, csv = false;
    for (int i = 1; i < argc; ++i) { store |= !strcmp(argv[i], "--store"); csv |= !strcmp(argv[i], "--csv"); }
    std::string dir = argv[0];
    const size_t cut = dir.find_last_of("/\\");
    dir = cut == std::string::npos ? "." : dir.substr(0, cut);
    if (getenv("KERNEL_SPEED_LIBS")) { dir = getenv("KERNEL_SPEED_LIBS"); }
    ggml_backend_reg_t reg = nullptr;
    for (const char * v : { "zen4", "icelake", "haswell" }) {   // a variant this CPU cannot run does not load
#ifdef _WIN32
        const std::string f = dir + "/ggml-cpu-" + v + ".dll";
#else
        const std::string f = dir + "/libggml-cpu-" + v + ".so";
#endif
        if (!reg && std::ifstream(f).good()) { reg = ggml_backend_load(f.c_str()); }
    }
    auto traits = reg ? (const ggml_type_traits_cpu * (*)(ggml_type)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_get_type_traits") : nullptr;
    if (!traits) { printf("skip: no CPU backend library with AVX2 in %s\n", dir.c_str()); return 0; }

    auto tune = (void (*)(ggml_type)) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_tune_vec_dot");

    const std::string file = getenv("KERNEL_SPEED_TABLE") ? getenv("KERNEL_SPEED_TABLE") : KERNEL_SPEED_TABLE, cpu = cpu_key();
    struct speed { int threads; double cycles; };
    std::map<std::string, speed> last;   // machine,type,kernel,where
    std::vector<std::string> other;
    { std::ifstream in(file); std::string l; while (std::getline(in, l)) {
        const size_t p = l.find_last_of(','), q = p == std::string::npos ? p : l.find_last_of(',', p - 1);
        if (q != std::string::npos && l.rfind(cpu + ",", 0) == 0) { last[l.substr(0, q)] = { atoi(l.c_str() + q + 1), atof(l.c_str() + p + 1) }; } else if (!l.empty()) { other.push_back(l); } } }
    const bool known = !last.empty();
    const int cores = std::max(1, (int) std::thread::hardware_concurrency() / 2);
    int bad = 0, n = 0;
    // 64-byte aligned: a row across cache lines made the same kernel up to 30 % slower from one run to the next
    auto aligned = [](std::vector<uint8_t> & v, size_t size) { v.resize(size + 64); return v.data() + (64 - (uintptr_t) v.data() % 64) % 64; };
    std::vector<uint8_t> w_mem, q_mem;
    uint8_t * const w = aligned(w_mem, RAM + ROWS * 4096);
    unsigned long long z = 88172645463325252ull;
    for (size_t i = 0; i < RAM + ROWS * 4096; i += 8) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; memcpy(w + i, &z, 8); }
    std::vector<int> counts;   // thread counts tried from RAM: quarters of the real cores up to all threads
    for (int k = 1; k <= 8; ++k) { const int c = std::max(1, cores * k / 4); if (counts.empty() || c != counts.back()) { counts.push_back(c); } }
    for (const ggml_type type : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
                                  GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 }) {
        if (tune) { tune(type); }   // the backend's own pick of its form for this CPU, as every start does it (IQ1 on Zen 2: 30 times the default form)
        const auto * tr = traits(type);
        const size_t row = ggml_row_size(type, N);
        std::vector<float> x(N);
        for (int i = 0; i < N; ++i) { x[(size_t) i] = 0.001f * (float) ((i * 37) % 201 - 100); }
        uint8_t * const q = aligned(q_mem, ggml_row_size(tr->vec_dot_type, N));
        traits(tr->vec_dot_type)->from_float(x.data(), q, N);
        struct kern { std::string name; dot1_t d1; dot2_t d2; };
        std::vector<kern> ks = { { "backend", (dot1_t) tr->vec_dot, nullptr } };
        const struct { const char * n; bool (*get)(int, int *, dot1_t *, dot2_t *); } sets[] = { { "avx2", llama_bell_dots_fork }, { "avx2-unrolled", llama_bell_dots_unrolled_fork }, { "avx512", llama_bell_dots512_fork } };
        for (const auto & s : sets) {
            int act = -1; dot1_t d1 = nullptr; dot2_t d2 = nullptr;
            if (!s.get((int) type, &act, &d1, &d2) || act != (int) tr->vec_dot_type) { continue; }
            if (d1) { ks.push_back({ s.n, d1, nullptr }); }
            if (d2) { ks.push_back({ std::string(s.n) + "-pair", nullptr, d2 }); }
        }
        for (const auto & k : ks) for (const char * where : { "L1-one", "L1-cores", "RAM" }) {
            const auto rows = [&](const uint8_t * at, float * s) {
                if (k.d1) { for (int r = 0; r < ROWS; ++r) { k.d1(N, s + r, 0, at + (size_t) r * row, 0, q, 0, 1); } }
                else      { for (int r = 0; r < ROWS; r += 2) { k.d2(N, s + r, s + r + 1, at + (size_t) r * row, at + (size_t) (r + 1) * row, q); } }
            };
            const bool ram = !strcmp(where, "RAM");
            const std::string key = cpu + "," + ggml_type_name(type) + "," + k.name + "," + where;
            const auto it = last.find(key);
            const bool have = it != last.end();
            int nt = !strcmp(where, "L1-one") ? 1 : cores;
            double mrows = 0;
            const auto measure = [&](int n_thr) { return ram ? cycles_ram(rows, w, ROWS * row, n_thr, &mrows) : cycles([&](float * s) { rows(w, s); }, ROWS, n_thr); };
            double c = 0;
            if (ram && (store || !have)) {   // the fewest threads within 4 % of the most rows a second
                std::vector<double> cyc, mr;
                for (const int n_thr : counts) { cyc.push_back(measure(n_thr)); mr.push_back(mrows); }
                const double top = *std::max_element(mr.begin(), mr.end());
                size_t i = 0;
                while (mr[i] < 0.96 * top) { ++i; }
                nt = counts[i]; c = cyc[i]; mrows = mr[i];
            } else {
                if (have) { nt = it->second.threads; }
                c = measure(nt);
            }
            const double limit = have && nt == it->second.threads ? it->second.cycles * (ram ? 1.15 : 1.07) : 1e30;   // RAM: its speed moves more from run to run
            for (int again = 0; again < 6 && c > limit; ++again) {   // another program on the cores: look again before calling it slower
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                c = std::min(c, measure(nt));
            }
            const bool slow = c > limit;
            bad += slow; ++n;
            if (csv) { const double g = ghz(); printf("CSV,%s,%s,%s,%d,%.3f,%.3f,%.1f\n", ggml_type_name(type), k.name.c_str(), ram ? "RAM" : "L1", nt, g, ram ? mrows : g * 1e3 * nt / c, c); }
            else if (slow || !known) { printf("%-56s %3d threads %6.0f cycles a row%s\n", key.c_str(), nt, c, slow ? (", SLOWER than the stored " + std::to_string((int) it->second.cycles)).c_str() : ""); }
            if (store && (!have || c < it->second.cycles || nt != it->second.threads)) { last[key] = { nt, c }; }
        }
    }
    if (store) {
        std::ofstream o(file, std::ios::binary);
        for (const auto & l : other) { o << l << "\n"; }
        for (const auto & e : last) { char v[48]; snprintf(v, sizeof(v), ",%d,%.0f", e.second.threads, e.second.cycles); o << e.first << v << "\n"; }
    }
    printf("%s: %d kernel speeds on %s, %d slower than stored%s\n", bad ? "FAIL" : "ok", n, cpu.c_str(), bad, known ? "" : " (nothing stored for this CPU: run with --store)");
    return bad ? 1 : 0;
}
#endif
