#pragma once

// Fork: the planner's replay record (user 2026-12-15: "replay inputs to planner and estimators as unittest and trigger failure if sudden bad decision per
// model ... the only way out from the neverending regression circle"). Every prompt call's decision logs one PPDI line with all of pp_decide's inputs and
// the metrics its estimators read; tests/test-planner-ppdi-fork.cpp replays those lines from known models and prompts (tests/planner-ppdi/*.ppdi)
// through the current estimators and pp_decide, and fails when a pick's measured time falls behind the stored baseline.

#include "llama-estimate-fork.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// The estimate a path's features carry (phi[3], us a pass), from the call's metrics: the one function both the planner (llama-moecache-fork.cpp) and the
// replay test price a path with, so an estimator change shows in the replay. drop_us: the queued uploads a prompt chain pass would drop; k_late: PP_K_LATE.
static inline double pp_up_of(const pp_metrics & m, int p, double drop_us, double k_late) {
    if (p == PP_RING) { return estimate_fullstream_upload_time(m); }
    if (p == PP_LP)   { return estimate_layerparallel_upload_time(m); }
    if (p == PP_MIX)  { return estimate_mix_upload_time(m); }
    if (p == PP_CHAIN) { return estimate_moe_miss_ongpu_time(m) + drop_us; }
    if (p == PP_DEC)  { return estimate_decodechain_time(m); }
    if (p >= PP_K && p < PP_K + PP_KN && m.Uk && m.Mk) { return estimate_predictor_upload_time(m, p - PP_K, k_late); }
    return 0.0;
}

// The metrics of a decided call, kept until its passes ran: a pass that also measured the drives' rate must teach its path with the estimate at that rate. Learned at
// the old estimate the slow drive counts twice, once in the path's coefficient and once in every later estimate: Qwen4 35B on a 6 GB card, 16 GB of RAM, the stream
// calculated 2.1 s at 4.68 GB/s and took 12.2; the next call priced it 12.6 s x 5.8 = 73 s and took the prompt chain, 19.5 s (2026-12-27).
struct pp_repricer {
    pp_metrics m;
    double Uk[PP_KN] = {}, Mk[PP_KN] = {}, drop = 0.0, k_late = 1.0;
    void keep(const pp_metrics & now, double drop_us, double late) {
        m = now; drop = drop_us; k_late = late;
        for (int i = 0; i < PP_KN; ++i) { Uk[i] = now.Uk ? now.Uk[i] : 0.0; Mk[i] = now.Mk ? now.Mk[i] : 0.0; }
        m.Uk = Uk; m.Mk = Mk;
    }
    double up(int p, double ssd_gbs) { m.ssd_gbs = ssd_gbs; return pp_up_of(m, p, drop, k_late); }
};

// One record: pp_decide's inputs with the storage its pointers need, and the planner's per-path state that turns an estimate into a mean.
struct pp_di_rec {
    pp_decide_in in;
    double Uk[PP_KN] = {}, Mk[PP_KN] = {};
    double st[3] = {};  bool has_st = false;     // pp_split_took row (split_took)
    double up[PP_PATHS] = {};                    // phi[3] the mean was priced with
    double th3[PP_PATHS] = {};                   // the path's learned coefficient on phi[3]
    double lor[PP_PATHS] = {};                   // pp_floor_time's ratio
    double raw[PP_PATHS] = {};                   // the learned prediction before the floors and the calibration
    double cal[PP_PATHS] = {};                   // the prior calibration applied (0: none, the path ran)
    double cfl = 0.0;                            // the compute floor: no path beats the measured compute (us)
    double drop = 0.0, k_late = 1.3;
    int pick = -1;                               // the path the call ran (after the overrides)
    bool has_raw = false;
    void bind() { in.pm.Uk = Uk; in.pm.Mk = Mk; in.split_took = has_st ? st : nullptr; }
};

static inline void pp_di_put(std::string & s, const char * k, const double * v, int n) {
    s += ' '; s += k; s += '=';
    char b[40];
    for (int i = 0; i < n; ++i) { snprintf(b, sizeof b, i ? ",%.17g" : "%.17g", v[i]); s += b; }
}
static inline void pp_di_putv(std::string & s, const char * k, const std::vector<double> & v) {
    if (v.empty()) { s += ' '; s += k; s += '='; return; }
    pp_di_put(s, k, v.data(), (int) v.size());
}
static inline std::string pp_di_dump(const pp_di_rec & r) {
    const pp_decide_in & d = r.in; const pp_metrics & m = d.pm;
    std::string s = "PPDI v1";
    const double sc[] = { m.n, m.comp_us_tok, m.ssd_gbs, m.U, m.M, m.Um, m.Mm, m.up, m.cpu, m.ssd_miss, m.wait_us, m.chunk_us, m.dec_f, m.dec_r, m.dec_kc };
    pp_di_put(s, "pm", sc, (int) (sizeof sc / sizeof sc[0]));
    pp_di_put(s, "Uk", m.Uk ? m.Uk : r.Uk, PP_KN); pp_di_put(s, "Mk", m.Mk ? m.Mk : r.Mk, PP_KN);
    pp_di_putv(s, "Ul", m.Ul); pp_di_putv(s, "Ml", m.Ml); pp_di_putv(s, "sh", m.share);
    double cand[PP_PATHS], kn[PP_PATHS], runs[PP_PATHS], tc[PP_PATHS];
    for (int p = 0; p < PP_PATHS; ++p) { cand[p] = d.cand[p]; kn[p] = d.kn[p]; runs[p] = d.runs[p]; tc[p] = (double) d.tc[p]; }
    pp_di_put(s, "cand", cand, PP_PATHS); pp_di_put(s, "mu", d.mu, PP_PATHS); pp_di_put(s, "var", d.var, PP_PATHS);
    pp_di_put(s, "kn", kn, PP_PATHS); pp_di_put(s, "runs", runs, PP_PATHS); pp_di_put(s, "tc", tc, PP_PATHS);
    const double fl[] = { d.R, d.xo, (double) d.sw_decides, (double) d.switch_on, (double) d.sw_in, d.ran_r, d.ran_s, (double) d.busy, (double) d.chain_short,
                          (double) d.no_staging, (double) d.cs_fits, (double) d.home_all, (double) d.pipe_on, (double) d.split_mode, d.cells, (double) d.v2,
                          (double) d.all_resident, (double) d.no_fetch_override, r.drop, r.k_late, (double) r.pick };
    pp_di_put(s, "fl", fl, (int) (sizeof fl / sizeof fl[0]));
    if (d.split_took) { pp_di_put(s, "st", d.split_took, 3); }
    pp_di_put(s, "up", r.up, PP_PATHS); pp_di_put(s, "th3", r.th3, PP_PATHS); pp_di_put(s, "lor", r.lor, PP_PATHS);
    pp_di_put(s, "raw", r.raw, PP_PATHS); pp_di_put(s, "cal", r.cal, PP_PATHS); pp_di_put(s, "cfl", &r.cfl, 1);
    return s;
}
// the values of key k in a PPDI line (false: key missing)
static inline bool pp_di_get(const char * line, const char * k, std::vector<double> & out) {
    out.clear();
    std::string pat = std::string(" ") + k + "=";
    const char * p = strstr(line, pat.c_str());
    if (!p) { return false; }
    p += pat.size();
    while (*p && *p != ' ' && *p != '\n' && *p != '\t') {
        char * e = nullptr;
        out.push_back(strtod(p, &e));
        if (e == p) { break; }
        p = *e == ',' ? e + 1 : e;
    }
    return true;
}
static inline bool pp_di_parse(const char * line, pp_di_rec & r) {
    if (!strstr(line, "PPDI v1")) { return false; }
    r = pp_di_rec();
    std::vector<double> v;
    pp_decide_in & d = r.in; pp_metrics & m = d.pm;
    if (!pp_di_get(line, "pm", v) || v.size() < 15) { return false; }
    m.n = v[0]; m.comp_us_tok = v[1]; m.ssd_gbs = v[2]; m.U = v[3]; m.M = v[4]; m.Um = v[5]; m.Mm = v[6]; m.up = v[7]; m.cpu = v[8]; m.ssd_miss = v[9];
    m.wait_us = v[10]; m.chunk_us = v[11]; m.dec_f = v[12]; m.dec_r = v[13]; m.dec_kc = v[14];
    if (pp_di_get(line, "Uk", v)) { for (size_t i = 0; i < v.size() && i < PP_KN; ++i) { r.Uk[i] = v[i]; } }
    if (pp_di_get(line, "Mk", v)) { for (size_t i = 0; i < v.size() && i < PP_KN; ++i) { r.Mk[i] = v[i]; } }
    pp_di_get(line, "Ul", m.Ul); pp_di_get(line, "Ml", m.Ml); pp_di_get(line, "sh", m.share);
    const auto arr = [&](const char * k, auto set) { if (pp_di_get(line, k, v) && v.size() >= PP_PATHS) { for (int p = 0; p < PP_PATHS; ++p) { set(p, v[p]); } return true; } return false; };
    bool ok = arr("cand", [&](int p, double x) { d.cand[p] = x != 0.0; })
           && arr("mu",   [&](int p, double x) { d.mu[p] = x; })
           && arr("var",  [&](int p, double x) { d.var[p] = x; })
           && arr("kn",   [&](int p, double x) { d.kn[p] = x != 0.0; })
           && arr("runs", [&](int p, double x) { d.runs[p] = (int) x; })
           && arr("tc",   [&](int p, double x) { d.tc[p] = (uint64_t) x; });
    if (!ok || !pp_di_get(line, "fl", v) || v.size() < 21) { return false; }
    d.R = v[0]; d.xo = v[1]; d.sw_decides = v[2] != 0; d.switch_on = v[3] != 0; d.sw_in = v[4] != 0; d.ran_r = v[5]; d.ran_s = v[6]; d.busy = v[7] != 0;
    d.chain_short = v[8] != 0; d.no_staging = v[9] != 0; d.cs_fits = v[10] != 0; d.home_all = v[11] != 0; d.pipe_on = v[12] != 0; d.split_mode = (int) v[13];
    d.cells = v[14]; d.v2 = v[15] != 0; d.all_resident = v[16] != 0; d.no_fetch_override = v[17] != 0; r.drop = v[18]; r.k_late = v[19]; r.pick = (int) v[20];
    if (pp_di_get(line, "st", v) && v.size() >= 3) { r.has_st = true; for (int i = 0; i < 3; ++i) { r.st[i] = v[i]; } }
    arr("up",  [&](int p, double x) { r.up[p] = x; });
    arr("th3", [&](int p, double x) { r.th3[p] = x; });
    arr("lor", [&](int p, double x) { r.lor[p] = x; });
    r.has_raw = arr("raw", [&](int p, double x) { r.raw[p] = x; });
    arr("cal", [&](int p, double x) { r.cal[p] = x; });
    if (pp_di_get(line, "cfl", v) && !v.empty()) { r.cfl = v[0]; }
    r.bind();
    return true;
}

// The replay of one record through the current estimators and pp_decide. Each candidate's mean is rebuilt the way the planner builds it
// (llama-moecache-fork.cpp, the pricing loop): the learned prediction moved by its coefficient times the change of the estimate (the RLS mean is linear
// in phi[3]), the compute floor, pp_floor_time, then the prior calibration. A path whose estimate did not change keeps its logged mean exactly.
// shortcut: the variance is kept as logged (it does not depend on phi[3]'s value alone); replay the learning sequence once it is a pure function.
static inline pp_decide_out pp_di_replay(pp_di_rec r, double * up_now = nullptr) {
    r.bind();
    for (int p = 0; p < PP_PATHS; ++p) {
        if (!r.in.cand[p]) { continue; }
        const double u = pp_up_of(r.in.pm, p, r.drop, r.k_late);
        if (up_now) { up_now[p] = u; }
        if (!r.has_raw || std::fabs(u - r.up[p]) <= 1e-6 * std::max(1.0, std::fabs(r.up[p]))) { continue; }
        double m = std::max(pp_compute_floor_of(p, r.cfl), r.raw[p] + r.th3[p] * (u - r.up[p]));
        m = pp_floor_time(m, r.lor[p], u);
        if (r.cal[p] > 0.0) { m *= r.cal[p]; }
        r.in.mu[p] = m;
    }
    return pp_decide(r.in);
}
