// swapsim_rounds TRACE [--req N] [--mib M] [--link G] [--cpu G] [--settle N] [--threads N]
// Admission variants of the card cache on one recorded answer with drafts: --moe uniqdump=PATH,uniqtrace=N,uniqrounds=1 writes PATH.trace, "req R layer L tokens T:"
// then the rows of each round behind a '|'. Every variant replays the same rounds from the same empty pool, its lifetime counts warmed by the request before
// (the engine's swap rules, src/llama-swapsim-fork.h). No model, no card. A round's first row is the sure token.
#include "llama-swapsim-fork.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
typedef std::vector<std::vector<int32_t>> row_t;   // layer -> picks
typedef std::vector<std::vector<row_t>> req_t;     // round -> rows
static req_t load(const std::string & path, int want, int & n_lay, int & n_exp) {
    std::ifstream f(path); std::string line; std::map<int, std::vector<std::vector<std::vector<int32_t>>>> lay;   // layer -> round -> rows
    while (std::getline(f, line)) {
        int r = 0, l = 0, t = 0;
        if (sscanf(line.c_str(), "req %d layer %d tokens %d:", &r, &l, &t) != 3 || r != want) { continue; }
        std::istringstream is(line.substr(line.find(':') + 1)); std::string w; auto & v = lay[l];
        while (is >> w) {
            if (w == "|") { v.push_back({}); continue; }
            if (v.empty()) { fprintf(stderr, "no round marks in %s\n", path.c_str()); exit(1); }
            std::vector<int32_t> ids; std::istringstream ws(w); std::string x;
            while (std::getline(ws, x, ',')) { ids.push_back(atoi(x.c_str())); n_exp = std::max(n_exp, ids.back() + 1); }
            v.back().push_back(ids);
        }
    }
    req_t out; if (lay.empty()) { return out; }
    size_t n = SIZE_MAX; for (auto & [l, v] : lay) { n = std::min(n, v.size()); }
    n_lay = (int) lay.size(); out.resize(n);
    int li = 0;
    for (auto & [l, v] : lay) {
        for (size_t i = 0; i < n; ++i) {
            if (li == 0) { out[i].assign(v[i].size(), row_t(lay.size())); }
            for (size_t r = 0; r < v[i].size() && r < out[i].size(); ++r) { out[i][r][li] = v[i][r]; }
        }
        li++;
    }
    return out;
}
struct var { int rows, admit, budget; double gw; int policy, window, blocks; double hit = 0, up = 0, ev = 0, cpu = 0, ms = 0; };
int main(int argc, char ** argv) {
    std::string path = argv[1]; int req = 1, thr = 16, settle = 100; double mib = 2.2, link = 13.4, cpu = 47.0; std::vector<int> blocks = { 1190 };
    for (int i = 2; i + 1 < argc; i += 2) { const std::string a = argv[i]; const char * v = argv[i + 1];
        if (a == "--req") { req = atoi(v); } else if (a == "--mib") { mib = atof(v); } else if (a == "--link") { link = atof(v); } else if (a == "--cpu") { cpu = atof(v); }
        else if (a == "--settle") { settle = atoi(v); } else if (a == "--threads") { thr = atoi(v); }
        else if (a == "--blocks") { blocks.clear(); std::stringstream ss(v); std::string x; while (std::getline(ss, x, ',')) { blocks.push_back(atoi(x.c_str())); } } }
    int nl = 0, ne = 0; const req_t warm = load(path, req - 1, nl, ne), run = load(path, req, nl, ne);
    size_t rows = 0; for (auto & r : run) { rows += r.size(); }
    printf("%zu rounds, %.2f rows a round, %d layers, %d experts; warmed by %zu rounds\n", run.size(), run.empty() ? 0.0 : (double) rows / run.size(), nl, ne, warm.size());
    std::vector<var> V;
    for (int b : blocks) { for (int pol : { 0, 1 }) { for (int rw : { 0, 1, 2 }) { for (int ad : { 1, 2, 3, 4, 6, 8 }) { for (double gw : { 16.0, 64.0, 256.0 }) { for (int bu : { 1, 2, 4, 8, 16 }) {
        if (pol == 1 && gw != 16.0) { continue; }
        V.push_back({ rw, ad, bu, gw, pol, 64, b }); } } } } } }
    std::atomic<size_t> next{0}; std::vector<std::thread> T;
    for (int t = 0; t < thr; ++t) { T.emplace_back([&]() { for (size_t q; (q = next++) < V.size();) {
        var & v = V[q]; swapsim s; for (int l = 0; l < nl; ++l) { s.add_layer(ne, 0, 0, mib * 1048576.0); }
        s.free_blocks[0] = v.blocks; s.link_bytes_us = { link * 1e3 }; s.cpu_bytes_us = cpu * 1e3; s.margin = { 0 };
        s.k.rows = v.rows; s.k.admit = v.admit; s.k.budget = v.budget; s.k.gweight = v.gw; s.k.policy = v.policy; s.k.window = v.window; s.k.jit = 0;
        const auto go = [&](const req_t & R, size_t mark, swapsim_out & at) { size_t i = 0; for (auto & r : R) { if (i++ == mark) { at = s.out; } std::vector<const row_t *> p; for (auto & x : r) { p.push_back(&x); } s.round(p.data(), p.size()); } };
        swapsim_out o0; go(warm, SIZE_MAX, o0); go(run, settle, o0); const swapsim_out & o = s.out; const double n = (double) std::max<uint64_t>(1, o.tokens - o0.tokens);
        v.hit = 100.0 * (o.hits - o0.hits) / std::max<uint64_t>(1, o.picks - o0.picks); v.up = (o.bg_bytes + o.jit_bytes - o0.bg_bytes - o0.jit_bytes) / n / 1048576.0 / mib;
        v.ev = (o.evictions - o0.evictions) / n; v.cpu = (o.cpu_bytes - o0.cpu_bytes) / n / 1048576.0; v.ms = v.cpu * 1048576.0 / (cpu * 1e6) + v.up * mib * 1048576.0 / (link * 1e6); } }); }
    for (auto & t : T) { t.join(); }
    const char * R[] = { "every token", "once a round", "sure token only" };
    printf("blocks,policy,counted,admit,weight,budget,hit_pct,uploads_round,evictions_round,cpu_mib_round,cost_ms_round\n");
    for (auto & v : V) { printf("%d,%s,%s,%d,%.0f,%d,%.1f,%.2f,%.2f,%.1f,%.2f\n", v.blocks, v.policy ? "crf" : "add", R[v.rows], v.admit, v.gw, v.budget, v.hit, v.up, v.ev, v.cpu, v.ms); }
}
