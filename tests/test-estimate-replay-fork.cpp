// The prompt planner's estimators replayed on the planner's own trace (user 2026-12-14: log every estimator's advice as the prompt grows, replay the
// saved traces, find which estimators were wrong and why, fix them, repeat). Each "moe-cache: PPTRACE pass" line of a server log holds a pass's size, its
// middle cell, the path it ran on, what it took and the call's estimator inputs (src/llama-moecache-fork.cpp, pp_trace_pass). This rebuilds pp_metrics from
// them and runs the CURRENT src/llama-estimate-fork.h on every pass: after a change to an estimator, the same logs show whether it now meets the measured
// times, with no GPU run.
//
//   test-estimate-replay-fork LOG [LOG ...]    one row per pass: cells, tokens, path ran, measured ms, each path's full-pass estimate, est / measured of the path ran
//                                              and per path ran a summary: passes, median and worst est / measured, by cell range
// Without arguments: the built-in checks below (the parser and one estimator case), so the test runs in the suite.
#include "../src/llama-estimate-fork.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct pass_row {
    double n = 0, cells = 0, took_us = 0;
    int pipeline = 0;
    std::string ran;
    pp_metrics m;
    std::map<std::string, double> logged_mean;   // the learned arm's mean at the time (us)
};

// "key value" after a marker, e.g. num_after(l, " U ") -> the number after it; NAN when missing
static double num_after(const std::string & l, const std::string & key) {
    const size_t p = l.find(key);
    if (p == std::string::npos) { return NAN; }
    return std::strtod(l.c_str() + p + key.size(), nullptr);
}

static bool parse_trace(const std::string & l, pass_row & r) {
    const size_t at = l.find("PPTRACE pass ");
    if (at == std::string::npos) { return false; }
    const std::string s = l.substr(at);
    r.n = num_after(s, "PPTRACE pass ");
    r.cells = num_after(s, ", cells ");
    r.took_us = num_after(s, ", took ");
    r.pipeline = (int) num_after(s, ", pipeline ");
    const size_t rp = s.find(", ran "), re = s.find(", took ");
    if (rp == std::string::npos || re == std::string::npos || re < rp) { return false; }
    r.ran = s.substr(rp + 6, re - rp - 6);
    const size_t in = s.find("; inputs ");
    if (in == std::string::npos) { return false; }
    const std::string x = " " + s.substr(in + 9, s.find(" | ", in) - in - 9) + " ";
    pp_metrics & m = r.m;
    m.n = r.n;
    m.comp_us_tok = num_after(x, " comp_us_tok "); m.ssd_gbs = num_after(x, " ssd_gbs ");
    m.U = num_after(x, " U "); m.M = num_after(x, " M "); m.Um = num_after(x, " Um "); m.Mm = num_after(x, " Mm ");
    m.up = num_after(x, " up "); m.cpu = num_after(x, " cpu "); m.ssd_miss = num_after(x, " ssd_miss ");
    m.wait_us = num_after(x, " wait "); m.chunk_us = num_after(x, " chunk ");
    m.dec_f = num_after(x, " dec_f "); m.dec_r = num_after(x, " dec_r "); m.dec_kc = num_after(x, " dec_kc ");
    for (int c = 0; c < 8; ++c) {
        const double ul = num_after(x, " Ul" + std::to_string(c) + " ");
        if (std::isnan(ul)) { break; }
        m.Ul.push_back(ul); m.Ml.push_back(num_after(x, " Ml" + std::to_string(c) + " ")); m.share.push_back(num_after(x, " share" + std::to_string(c) + " "));
    }
    for (size_t p = s.find(" | "); p != std::string::npos; p = s.find(" | ", p + 3)) {
        const size_t c = s.find(':', p + 3);
        if (c == std::string::npos) { break; }
        r.logged_mean[s.substr(p + 3, c - p - 3)] = num_after(s.substr(c), " mean ");
    }
    return !std::isnan(r.n) && !std::isnan(r.took_us) && !std::isnan(m.U);
}

// every path's estimate of a whole pass (us), from the current header: the times the planner's arms are priced against
static std::map<std::string, double> estimates(const pp_metrics & m) {
    std::map<std::string, double> e;
    e["stream"]         = estimate_fullstream_time_per_token(m) * m.n;
    e["stream, mix"]    = estimate_mix_time_per_token(m) * m.n;
    e["prompt chain"]   = estimate_router_time_per_token(m) * m.n;
    e["decode chain"]   = estimate_decodechain_time(m);
    if (!m.Ul.empty()) { e["stream, layer parallel"] = estimate_layerparallel_time(m); }
    return e;
}

static int self_test() {
    const std::string l = "0.21.637.893 W moe-cache: PPTRACE pass 1963 tokens, cells 981, ran stream, layer parallel, took 222000 us, pipeline 1; inputs comp_us_tok 112.200 a_us 0.000000 "
                          "ssd_gbs 0.00 U 1135000 M 0 Um 0 Mm 0 up 0 cpu 0 ssd_miss 0 wait 0 chunk 0 dec_f 0 dec_r 1.000 dec_kc 1.000 Ul0 0 Ml0 0 share0 0.500 Ul1 0 Ml1 0 share1 0.500"
                          " | stream: ok 0 est 1135000 mean 1700000 sd 10 runs 0 | stream, layer parallel: ok 1 est 0 mean 222000 sd 5 runs 1";
    pass_row r;
    assert(parse_trace(l, r));
    assert(r.n == 1963 && r.cells == 981 && r.ran == "stream, layer parallel" && r.took_us == 222000 && r.pipeline == 1);
    assert(r.m.U == 1135000 && r.m.Ul.size() == 2 && r.m.share[1] == 0.5);
    assert(r.logged_mean.at("stream") == 1700000 && r.logged_mean.at("stream, layer parallel") == 222000);
    // every expert on the cards (Ul 0): layer parallel is the cards' compute, no upload term
    const auto e = estimates(r.m);
    assert(std::fabs(e.at("stream, layer parallel") - 112.2 * 1963) < 1.0);
    // the stream copies the other card's layers (U): never below its upload
    assert(e.at("stream") >= 1135000);
    std::printf("test-estimate-replay-fork: built-in checks passed\n");
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { return self_test(); }
    struct agg { std::vector<double> r; };
    std::map<std::string, std::map<int, agg>> by;   // path ran -> cell bucket (log2 of cells) -> est / measured of that path
    std::printf("log\tcells\ttokens\tran\tpipeline\tmeasured_ms\test_ms\test/measured\tlearned_ms\tother estimates ms\n");
    for (int a = 1; a < argc; ++a) {
        std::ifstream f(argv[a]);
        std::string l, name = argv[a];
        name = name.substr(name.find_last_of('/') + 1);
        while (std::getline(f, l)) {
            pass_row r;
            if (!parse_trace(l, r) || r.took_us <= 0) { continue; }
            const auto e = estimates(r.m);
            const auto it = e.find(r.ran);
            const double est = it == e.end() ? NAN : it->second;
            const double lm = r.logged_mean.count(r.ran) ? r.logged_mean[r.ran] : NAN;
            std::ostringstream o;
            for (const auto & [k, v] : e) { if (k != r.ran) { o << k << " " << (long) (v / 1e3) << "; "; } }
            std::printf("%s\t%.0f\t%.0f\t%s\t%d\t%.1f\t%.1f\t%.2f\t%.1f\t%s\n", name.c_str(), r.cells, r.n, r.ran.c_str(), r.pipeline, r.took_us / 1e3, est / 1e3,
                        est / r.took_us, lm / 1e3, o.str().c_str());
            if (!std::isnan(est)) { by[r.ran][(int) std::log2(std::max(1.0, r.cells))].r.push_back(est / r.took_us); }
        }
    }
    std::printf("\npath ran\tcells from\tpasses\tmedian est/measured\tworst\n");
    for (auto & [path, bk] : by) {
        for (auto & [b, g] : bk) {
            std::sort(g.r.begin(), g.r.end());
            const double med = g.r[g.r.size() / 2];
            const double worst = std::fabs(std::log(g.r.front())) > std::fabs(std::log(g.r.back())) ? g.r.front() : g.r.back();
            std::printf("%s\t%d\t%zu\t%.2f\t%.2f\n", path.c_str(), 1 << b, g.r.size(), med, worst);
        }
    }
    return 0;
}
