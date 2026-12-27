// Fork: the planner replay test on the live decision code (user 2026-12-15: "replay inputs to planner and estimators as unittest and trigger failure if sudden bad decision per
// model ... on every change to planner or estimators rerun unittest prior commit"). No GPU, no model.
//
// Fixtures: tests/planner-ppdi/*.ppdi, written by fork tools/planner_fixtures.py from the server logs of rotation runs (--moe pp-check=2: every call
// size of a known prompt ran once on the planner's pick and once on each option). One line per planner call:
//   CALL model=M prompt=P tokens=N cells=C ms=path:ms,path:ms,... | PPDI v1 ...
// ms: the measured time of the call on each option (milliseconds, the fastest of its runs). The PPDI part is every input of the planner's decision.
//
// Per call: the record is replayed through the current estimators (pp_up_of) and pp_decide (llama-ppreplay-fork.h).
//   - Estimators unchanged and the pick differs from the logged one: the record misses an input (logger bug): FAIL.
//   - The pick moved: its measured time against the logged pick's. Worse by more than 5% of the best option: FAIL. A pick into an option with no
//     measurement at that size: FAIL (rerun the rotation for that model and prompt, then refresh the fixture).
//   - The same pick: passes (the logged regret is the baseline; a model's known misses are listed, not failed).
// Usage: test-planner-ppdi-fork [fixture dir or files...] (default: the planner-ppdi directory next to this source).

#include "../src/llama-ppreplay-fork.h"

#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <string>
#include <vector>

// the planner's path names (pp_path_name in llama-moecache-fork.cpp; that file pulls libllama)
static std::string pp_path_name(int p) {
    if (p < 0) { return "none"; }
    return p == PP_RING ? "stream" : p == PP_MIX ? "stream, mix" : p == PP_CHAIN ? "prompt chain" : p == PP_DENSE ? "dense" : p == PP_DEC ? "decode chain"
         : p == PP_LP ? "stream, layer parallel" : "stream, k x" + std::to_string(1 << (p - PP_K));
}
static std::string field(const std::string & l, const char * k) {
    const std::string pat = std::string(" ") + k + "=";
    size_t i = l.find(pat);
    if (i == std::string::npos) { return ""; }
    i += pat.size();
    size_t e = l.find(' ', i);
    return l.substr(i, e == std::string::npos ? std::string::npos : e - i);
}

struct model_sum { int calls = 0, moved = 0, better = 0, fails = 0; double regret_logged = 0.0, regret_now = 0.0; };

static int replay_file(const std::string & path, std::map<std::string, model_sum> & sums, bool verbose) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return 1; }
    int fails = 0;
    std::string l;
    int ln = 0;
    while (std::getline(f, l)) {
        ++ln;
        if (l.rfind("CALL ", 0) != 0) { continue; }
        const size_t bar = l.find(" | ");
        if (bar == std::string::npos) { fprintf(stderr, "%s:%d: no PPDI part\n", path.c_str(), ln); ++fails; continue; }
        const std::string head = l.substr(0, bar), ppdi = l.substr(bar + 3);
        const std::string model = field(head, "model"), prompt = field(head, "prompt"), tok = field(head, "tokens"), cells = field(head, "cells");
        std::map<int, double> ms;
        {
            const std::string m = field(head, "ms");
            size_t i = 0;
            while (i < m.size()) {
                size_t c = m.find(':', i), e = m.find(',', i);
                if (c == std::string::npos) { break; }
                ms[atoi(m.substr(i, c - i).c_str())] = atof(m.substr(c + 1, e == std::string::npos ? std::string::npos : e - c - 1).c_str());
                if (e == std::string::npos) { break; }
                i = e + 1;
            }
        }
        pp_di_rec r;
        if (!pp_di_parse(ppdi.c_str(), r)) { fprintf(stderr, "%s:%d: PPDI does not parse\n", path.c_str(), ln); ++fails; continue; }
        double up_now[PP_PATHS] = {};
        const pp_decide_out o = pp_di_replay(r, up_now);
        bool est_changed = false;
        for (int p = 0; p < PP_PATHS; ++p) {
            if (r.in.cand[p] && std::fabs(up_now[p] - r.up[p]) > 1e-6 * std::max(1.0, std::fabs(r.up[p]))) { est_changed = true; }
        }
        double best = -1.0;
        for (auto & kv : ms) { if (best < 0.0 || kv.second < best) { best = kv.second; } }
        const std::string key = model + " " + prompt;
        model_sum & S = sums[key];
        S.calls++;
        const bool has_old = ms.count(r.pick) > 0, has_new = ms.count(o.path) > 0;
        if (has_old) { S.regret_logged += ms[r.pick] - best; }
        const char * verdict = nullptr;
        if (o.path == r.pick) {
            if (has_old) { S.regret_now += ms[r.pick] - best; }
        } else {
            S.moved++;
            if (!est_changed) {
                verdict = "FAIL the replay does not reproduce the logged pick with the same estimates: the PPDI record misses an input";
            } else if (!has_new) {
                verdict = "FAIL the new pick has no measurement at this size: rerun the rotation for this model and prompt, then refresh the fixture";
            } else {
                S.regret_now += ms[o.path] - best;
                const double old_ms = has_old ? ms[r.pick] : best;
                if (ms[o.path] > old_ms + 0.05 * best) { verdict = "FAIL the new pick is slower than the logged one by more than 5% of the best"; }
                else if (ms[o.path] < old_ms) { S.better++; }
            }
        }
        if (verdict) { S.fails++; fails++; }
        if (verdict || verbose) {
            printf("  %-28s %-8s %6s tokens at %6s cells: logged %-14s %8.1f ms, now %-14s %8.1f ms, best %8.1f ms%s%s\n", model.c_str(), prompt.c_str(),
                   tok.c_str(), cells.c_str(), pp_path_name(r.pick).c_str(), has_old ? ms[r.pick] : -1.0, pp_path_name(o.path).c_str(),
                   has_new ? ms[o.path] : -1.0, best, verdict ? "\n    " : "", verdict ? verdict : "");
        }
    }
    return fails;
}

// Qwen4 35B, 6 GB card, 16 GB of RAM, 3511 tokens (2026-12-27): the stream's first pass took 12.2 s and measured the drives at 0.59 GB/s. It must teach the path at the
// estimate of that rate; learned at the old one the next call expected 73 s and ran the prompt chain (33 s expected, 19.5 taken)
static int slow_drive_counts_once() {
    const double n = 3511, took = 12.2e6, c = 45.74, th0[4] = { 0.0, c, 1.0, 1.0 }, fl[4] = { 64.0 * c, 0.0, 0.0, 0.0 };
    pp_metrics m; m.n = n; m.comp_us_tok = c; m.ssd_gbs = 4.68; m.U = 2.092e6; m.M = 7.277e9;
    const double chain = 33.2e6, rate = m.M / took / 1e3;
    auto next = [&](bool fixed) {
        pp_repricer rp; rp.keep(m, 0.0, 1.3);
        dsf_rls r; rls_init(r, 4, th0, fl);
        double phi[4] = { 1.0, n, 0.0, pp_up_of(m, PP_RING, 0.0, 1.3) };
        if (fixed) { phi[3] = rp.up(PP_RING, rate); }
        rls_update(r, phi, took);
        phi[3] = rp.up(PP_RING, rate);   // the next call is priced at the measured rate either way
        return rls_pred(r, phi, nullptr);
    };
    const double was = next(false), now = next(true);
    const bool ok = was > chain && now < 1.1 * took && now > 0.9 * took;
    printf("a slow drive counts once: next stream pass %.1f s (learned at the old estimate: %.1f s), took %.1f s: %s\n", now / 1e6, was / 1e6, took / 1e6, ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    std::vector<std::string> files;
    bool verbose = false;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) { if (!strcmp(argv[i], "-v")) { verbose = true; } else { args.push_back(argv[i]); } }
    if (args.empty()) {
        std::string src = __FILE__;
        args.push_back(src.substr(0, src.find_last_of('/') + 1) + "planner-ppdi");
    }
    for (const auto & a : args) {
        DIR * d = opendir(a.c_str());
        if (!d) { files.push_back(a); continue; }
        while (dirent * e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 5 && n.substr(n.size() - 5) == ".ppdi") { files.push_back(a + "/" + n); }
        }
        closedir(d);
    }
    // the round trip of the record itself: dump, parse, dump again gives the same line
    {
        pp_di_rec r;
        r.in.pm.n = 512; r.in.pm.U = 1234.5; r.in.pm.Ul = { 1.0, 2.0 }; r.in.cand[PP_RING] = true; r.in.mu[PP_RING] = 99.25; r.pick = PP_RING; r.Uk[3] = 7.0;
        r.has_st = true; r.st[1] = 3.5; r.bind();
        const std::string a = pp_di_dump(r);
        pp_di_rec b;
        const bool ok = pp_di_parse(a.c_str(), b) && pp_di_dump(b) == a;
        printf("PPDI round trip: %s\n", ok ? "OK" : "FAILED");
        if (!ok) { return 1; }
    }
    if (slow_drive_counts_once()) { return 1; }
    if (files.empty()) { printf("no fixtures found (tools/planner_fixtures.py writes them)\n"); return 0; }
    std::map<std::string, model_sum> sums;
    int fails = 0;
    for (const auto & f : files) { fails += replay_file(f, sums, verbose); }
    printf("\n%-40s %6s %6s %6s %6s %14s %14s\n", "model prompt", "calls", "moved", "better", "fails", "regret logged", "regret now");
    for (auto & kv : sums) {
        const model_sum & S = kv.second;
        printf("%-40s %6d %6d %6d %6d %11.0f ms %11.0f ms\n", kv.first.c_str(), S.calls, S.moved, S.better, S.fails, S.regret_logged, S.regret_now);
    }
    printf(fails ? "\nplanner replay: %d FAILED\n" : "\nplanner replay: all passed\n", fails);
    return fails ? 1 : 0;
}
