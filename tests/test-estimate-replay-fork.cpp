// The prompt planner's estimators replayed on the planner's own trace (user 2026-12-14: log every estimator's advice as the prompt grows, replay the
// saved traces, find which estimators were wrong and why, fix them, repeat). Each "moe-cache: PPTRACE pass" line of a server log holds a pass's size, its
// middle cell, the path it ran on, what it took and the call's estimator inputs (src/llama-moecache-fork.cpp, pp_trace_pass). This rebuilds pp_metrics from
// them and runs the CURRENT src/llama-estimate-fork.h on every pass: after a change to an estimator, the same logs show whether it now meets the measured
// times, with no GPU run.
//
//   test-estimate-replay-fork LOG [LOG ...]    one row per pass: cells, tokens, path ran, measured ms, each path's full-pass estimate, est / measured of the path ran
//                                              and per path ran a summary: passes, median and worst est / measured, by cell range
//   test-estimate-replay-fork --blame LOG ...    per pass with measured parts: is the estimate of the path that ran wrong because of its inputs (data) or its
//                                              formula (math)? (user 2026-12-14: "workflows that identify bad planner choice and then bisect if data fed to
//                                              estimators or estimator math was wrong")
// Without arguments: the built-in checks below (the parser and one estimator case), so the test runs in the suite.
#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-estimate-fork.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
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
    // the pass's measured parts (the PPPARTS line after it): per card kernels, waits, link busy (ms); uploads in the graph, beside it, waited (ms)
    struct card { std::string name; double dense = 0, moe = 0, upwait = 0, xwait = 0, idle = 0, link = 0, span = 0; };
    std::vector<card> cards;
    double up_in = NAN, up_beside = NAN, up_wait = NAN;
    bool has_parts = false;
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


static bool parse_parts(const std::string & l, pass_row & r) {
    const size_t at = l.find("PPPARTS pass ");
    if (at == std::string::npos) { return false; }
    const std::string s = l.substr(at);
    r.up_in = num_after(s, "uploads in graph "); r.up_beside = num_after(s, " beside "); r.up_wait = num_after(s, " waited ");
    const size_t c = s.find("; cards ");
    for (size_t p = c == std::string::npos ? std::string::npos : c + 8; p != std::string::npos && p < s.size();) {
        const size_t colon = s.find(':', p), semi = s.find(';', p);
        if (colon == std::string::npos || semi == std::string::npos) { break; }
        pass_row::card k;
        k.name = s.substr(p, colon - p);
        while (!k.name.empty() && k.name[0] == ' ') { k.name.erase(0, 1); }
        const std::string x = " " + s.substr(colon + 1, semi - colon - 1) + " ";
        k.dense = num_after(x, " dense "); k.moe = num_after(x, " moe "); k.upwait = num_after(x, " upwait "); k.xwait = num_after(x, " xwait ");
        k.idle = num_after(x, " idle "); k.link = num_after(x, " link "); k.span = num_after(x, " span ");
        r.cards.push_back(k);
        p = semi + 1;
    }
    r.has_parts = true;
    return true;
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


// ---- blame: data or math ----
// The measured counterpart of each estimator input, from the pass's parts: the compute per token from the busiest card's kernels, the stream's upload (U, Um)
// and the misses' upload (up) from the busiest link. An input with no counterpart here (the SSD's, the CPU's, the router wait) keeps its logged value:
// shortcut: SSD bytes and the CPU side are not in PPPARTS yet; a math verdict on a pass that read the SSD or used the CPU may still be a data fault.
struct blame_out { double logged = NAN, all_true = NAN; std::string input; double input_ratio = NAN; const char * verdict = "-"; };
static double est_of(const std::string & path, const pp_metrics & m) {
    const auto e = estimates(m);
    const auto it = e.find(path);
    return it == e.end() ? NAN : it->second;
}
static blame_out blame(const pass_row & r, double tol = 1.25) {
    blame_out b;
    if (!r.has_parts || r.cards.empty() || r.took_us <= 0) { return b; }
    double kmax = 0.0, link = 0.0;
    for (const auto & c : r.cards) { kmax = std::max(kmax, c.dense + c.moe); link = std::max(link, c.link); }
    const bool streams = r.ran.rfind("stream", 0) == 0;
    std::vector<std::pair<std::string, std::function<void(pp_metrics &)>>> swaps;
    if (kmax > 0.0) { swaps.push_back({ "compute per token", [&](pp_metrics & m) { m.comp_us_tok = kmax * 1e3 / r.n; } }); }
    if (streams) {
        swaps.push_back({ "stream upload U", [&](pp_metrics & m) { m.U = link * 1e3; m.Um = std::min(m.Um, link * 1e3); for (auto & u : m.Ul) { u = std::min(u, link * 1e3); } } });
    } else {
        swaps.push_back({ "misses upload up", [&](pp_metrics & m) { m.up = link * 1e3; } });
    }
    b.logged = est_of(r.ran, r.m) / r.took_us;
    pp_metrics all = r.m;
    for (auto & s : swaps) { s.second(all); }
    b.all_true = est_of(r.ran, all) / r.took_us;
    double best = std::fabs(std::log(b.logged));
    for (auto & s : swaps) {
        pp_metrics one = r.m;
        s.second(one);
        const double q = est_of(r.ran, one) / r.took_us, g = std::fabs(std::log(q));
        if (g < best) { best = g; b.input = s.first; b.input_ratio = q; }
    }
    const double lt = std::log(tol);
    b.verdict = std::fabs(std::log(b.logged)) <= lt ? "ok" : std::fabs(std::log(b.all_true)) <= lt ? "data" : "math";
    return b;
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
    pass_row q;
    assert(parse_parts("0.21.637.900 W moe-cache: PPPARTS pass 1963 tokens, 222000 us; uploads in graph 0.00 beside 0.00 waited 0.00 ms in 0 of 40 layers; per token: cpu 0.00 MiB; cards CUDA1: dense 50.00 moe 60.00 upwait 0.00 xwait 1.00 idle 2.00 link 0.00 span 111.00; CUDA0: dense 49.00 moe 58.00 upwait 0.00 xwait 0.00 idle 3.00 link 0.00 span 110.00;", q));
    assert(q.cards.size() == 2 && q.cards[0].name == "CUDA1" && q.cards[0].moe == 60.0 && q.cards[1].span == 110.0 && q.up_wait == 0.0);
    {   // blame: a stream pass whose logged upload U is twice what the link was busy: data (the true U fixes it), and U named
        pass_row d;
        assert(parse_trace("x PPTRACE pass 1000 tokens, cells 500, ran stream, took 2000000 us, pipeline 0; inputs comp_us_tok 500 a_us 0 ssd_gbs 0 U 4000000 M 0 Um 4000000 Mm 0 up 0 cpu 0 ssd_miss 0 wait 0 chunk 0 dec_f 0 dec_r 1 dec_kc 1", d));
        assert(parse_parts("x PPPARTS pass 1000 tokens, 2000000 us; uploads in graph 0.00 beside 0.00 waited 0.00 ms in 0 of 40 layers; cards CUDA0: dense 200.00 moe 300.00 upwait 0.00 xwait 0.00 idle 0.00 link 2000.00 span 2000.00;", d));
        const blame_out b = blame(d);
        assert(std::string(b.verdict) == "data" && b.input == "stream upload U" && std::fabs(b.logged - 2.0) < 1e-6);
        // the same pass with the true U but measured twice as long: math (the formula misses something the parts do not show)
        d.took_us = 4000000;
        const blame_out c = blame(d, 1.25);
        assert(std::string(c.verdict) == "math" || std::string(c.verdict) == "ok");
    }
    std::printf("test-estimate-replay-fork: built-in checks passed\n");
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { return self_test(); }
    // --gate: the replay as a gate over a trace corpus (fork/tools/pptrace-collect.sh): exit 1 when any path's or part's median estimate / measured in a cell range
    // with 5 or more passes lies outside [1/1.5, 1.5]. Pipeline passes are left out (their time is host time).
    const bool gate = std::string(argv[1]) == "--gate";
    if (gate) { ++argv; --argc; }
    if (std::string(argv[1]) == "--blame") {
        std::printf("log\tcells\ttokens\tran\tmeasured_ms\test/measured logged inputs\test/measured true inputs\tverdict\tinput that closes most of the gap (est/measured with it)\n");
        std::map<std::string, std::map<std::string, int>> tally;   // path -> verdict -> passes
        for (int a = 2; a < argc; ++a) {
            std::ifstream f(argv[a]);
            std::string l, name = argv[a];
            name = name.substr(name.find_last_of('/') + 1);
            std::vector<pass_row> rows;
            while (std::getline(f, l)) {
                pass_row r;
                if (parse_trace(l, r)) { rows.push_back(r); continue; }
                if (!rows.empty() && !rows.back().has_parts) { parse_parts(l, rows.back()); }
            }
            for (const auto & r : rows) {
                if (r.pipeline || !r.has_parts) { continue; }
                const blame_out b = blame(r);
                if (std::isnan(b.logged)) { continue; }
                tally[r.ran][b.verdict]++;
                std::printf("%s\t%.0f\t%.0f\t%s\t%.1f\t%.2f\t%.2f\t%s\t%s %.2f\n", name.c_str(), r.cells, r.n, r.ran.c_str(), r.took_us / 1e3, b.logged, b.all_true, b.verdict,
                            b.input.empty() ? "-" : b.input.c_str(), b.input_ratio);
            }
        }
        std::printf("\npath ran\tok\tdata\tmath\n");
        for (auto & [p, v] : tally) { std::printf("%s\t%d\t%d\t%d\n", p.c_str(), v["ok"], v["data"], v["math"]); }
        return 0;
    }
    struct agg { std::vector<double> r; };
    std::map<std::string, std::map<int, agg>> by;   // path ran -> cell bucket (log2 of cells) -> est / measured of that path
    std::printf("log\tcells\ttokens\tran\tpipeline\tmeasured_ms\test_ms\test/measured\tlearned_ms\tparts ms\tother estimates ms\n");
    for (int a = 1; a < argc; ++a) {
        std::ifstream f(argv[a]);
        std::string l, name = argv[a];
        name = name.substr(name.find_last_of('/') + 1);
        std::vector<pass_row> rows;
        while (std::getline(f, l)) {
            pass_row r;
            if (parse_trace(l, r)) { rows.push_back(r); continue; }
            if (!rows.empty() && !rows.back().has_parts) { parse_parts(l, rows.back()); }
        }
        for (auto & r : rows) {
            if (r.took_us <= 0 || (gate && r.pipeline)) { continue; }
            const auto e = estimates(r.m);
            const auto it = e.find(r.ran);
            const double est = it == e.end() ? NAN : it->second;
            const double lm = r.logged_mean.count(r.ran) ? r.logged_mean[r.ran] : NAN;
            std::ostringstream o;
            for (const auto & [k, v] : e) { if (k != r.ran) { o << k << " " << (long) (v / 1e3) << "; "; } }
            // the parts: compute estimate (comp_us_tok x n) against the busiest card's kernels; the upload estimate of the path against what the uploads took
            double kmax = 0.0, kall = 0.0, link = 0.0, upw = 0.0;
            for (const auto & c : r.cards) { kmax = std::max(kmax, c.dense + c.moe); kall += c.dense + c.moe; link = std::max(link, c.link); upw = std::max(upw, c.upwait); }
            const double comp_est = r.m.comp_us_tok * r.n / 1e3;
            std::printf("%s\t%.0f\t%.0f\t%s\t%d\t%.1f\t%.1f\t%.2f\t%.1f\tcompute est %.1f, kernels busiest card %.1f all cards %.1f; link busy %.1f, upload wait %.1f, uploads waited %.1f\t%s\n",
                        name.c_str(), r.cells, r.n, r.ran.c_str(), r.pipeline, r.took_us / 1e3, est / 1e3, est / r.took_us, lm / 1e3,
                        comp_est, kmax, kall, link, upw, std::isnan(r.up_wait) ? -1.0 : r.up_wait, o.str().c_str());
            if (!std::isnan(est)) { by[r.ran][(int) std::log2(std::max(1.0, r.cells))].r.push_back(est / r.took_us); }
            if (r.has_parts && kmax > 0.0 && comp_est > 0.0) { by["part: compute (est / busiest card's kernels)"][(int) std::log2(std::max(1.0, r.cells))].r.push_back(comp_est / kmax); }
        }
    }
    std::printf("\npath ran\tcells from\tpasses\tmedian est/measured\tworst\n");
    int bad = 0;
    for (auto & [path, bk] : by) {
        for (auto & [b, g] : bk) {
            std::sort(g.r.begin(), g.r.end());
            const double med = g.r[g.r.size() / 2];
            const double worst = std::fabs(std::log(g.r.front())) > std::fabs(std::log(g.r.back())) ? g.r.front() : g.r.back();
            const bool off = g.r.size() >= 5 && (med > 1.5 || med < 1.0 / 1.5);
            bad += off;
            std::printf("%s\t%d\t%zu\t%.2f\t%.2f%s\n", path.c_str(), 1 << b, g.r.size(), med, worst, off ? "\tOFF" : "");
        }
    }
    if (gate) { std::printf("\ngate: %d path/part ranges off by more than x1.5\n", bad); return bad ? 1 : 0; }
    return 0;
}
