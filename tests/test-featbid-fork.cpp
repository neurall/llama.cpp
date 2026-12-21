// Self-check of the planner's feature bids (src/llama-featbid-fork.h): estimators bid a token time with their parameters, the planner takes the best,
// checks shared resources, keeps exclusive features apart and weighs each bidder by what its earlier claims delivered. No GPU, no model.
// build: cmake --build <dir> --target test-featbid-fork;  run: ctest -R test-featbid-fork
#include "../src/llama-featrows-fork.h"

#include <cstdio>

static int n_failed = 0;
static void check(const char * what, bool ok) {
    printf("  %-96s %s\n", what, ok ? "OK" : "FAILED");
    if (!ok) { n_failed++; }
}

// a request as PC1 measured MiMo 12k: 12454 prompt tokens at 0.54 ms, 1024 output tokens at 19 ms of which the CPU experts take 26%
static fb_time mimo_like() {
    fb_time t;
    t.tok[FB_PROMPT] = 12454; t.tok[FB_OUT] = 1024;
    t.ms[FB_PROMPT][FB_CARD_EXPERTS] = 0.19; t.ms[FB_PROMPT][FB_CARD_DENSE] = 0.17; t.ms[FB_PROMPT][FB_LINK] = 0.18;
    t.ms[FB_OUT][FB_CPU] = 5.0; t.ms[FB_OUT][FB_CARD_DENSE] = 9.0; t.ms[FB_OUT][FB_LINK] = 5.0;
    return t;
}

// ---- toy estimators ----
// the CPU experts' two kernels, as the kernel pick measures them: the dots are bound by compute (they scale with threads), the lookup tables by the
// bytes they read (they scale until the RAM rate is used up). Each proposes the thread count it is quickest at. cpu_work_ms: one thread's dot time
// for a token's misses; table_gb: the bytes the tables read for them
static fb_bid bid_dots(const fb_time &, const fb_facts & f) {
    fb_bid b;
    const double thr = f.at("threads");
    b.set(FB_OUT, FB_CPU, f.at("cpu_work_ms") / thr);
    b.threads = thr;
    char p[48]; snprintf(p, sizeof(p), "kernel=dots,threads=%.0f", thr); b.params = p;
    b.why = "dots: compute-bound, all threads";
    return b;
}
static fb_bid bid_tables(const fb_time &, const fb_facts & f) {
    fb_bid b;
    // compute: a quarter of the dots' per thread; bytes: the RAM rate is the ceiling. The quickest thread count is where the two meet
    const double one = 0.25 * f.at("cpu_work_ms"), bytes_ms = 1e3 * f.at("table_gb") / f.at("ram_gbs");
    const double thr = std::min(f.at("threads"), std::max(1.0, std::ceil(one / bytes_ms)));
    b.set(FB_OUT, FB_CPU, std::max(one / thr, bytes_ms));
    b.threads = thr; b.ram_gbs = f.at("ram_gbs") * std::min(1.0, bytes_ms / (one / thr));
    char p[48]; snprintf(p, sizeof(p), "kernel=tables,threads=%.0f", thr); b.params = p;
    b.why = "tables: bound by the RAM rate";
    return b;
}
// two features that each halve what is left of the upload time of an output token
static fb_bid bid_half_link(const fb_time & now, const fb_facts &) { fb_bid b; b.set(FB_OUT, FB_LINK, 0.5 * now.ms[FB_OUT][FB_LINK]); b.why = "halves the uploads"; return b; }
static fb_bid bid_half_link_b(const fb_time & now, const fb_facts &) { fb_bid b; b.set(FB_OUT, FB_LINK, 0.5 * now.ms[FB_OUT][FB_LINK]); b.why = "halves the uploads too"; return b; }
static fb_bid bid_dense(const fb_time & now, const fb_facts &) { fb_bid b; b.set(FB_OUT, FB_CARD_DENSE, 0.8 * now.ms[FB_OUT][FB_CARD_DENSE]); b.why = "a fifth off the dense time"; return b; }
static fb_bid bid_liar(const fb_time & now, const fb_facts &) { fb_bid b; b.set(FB_OUT, FB_CARD_DENSE, 0.5 * now.ms[FB_OUT][FB_CARD_DENSE]); b.why = "claims half the dense time"; return b; }
static fb_bid bid_threads24(const fb_time & now, const fb_facts &) { fb_bid b; b.set(FB_OUT, FB_LINK, 0.6 * now.ms[FB_OUT][FB_LINK]); b.threads = 24; b.why = "24 copy threads"; return b; }
static fb_bid bid_threads24_b(const fb_time & now, const fb_facts &) { fb_bid b; b.set(FB_OUT, FB_CARD_DENSE, 0.9 * now.ms[FB_OUT][FB_CARD_DENSE]); b.threads = 24; b.why = "24 threads elsewhere"; return b; }
static fb_bid bid_needs_fact(const fb_time &, const fb_facts & f) { fb_bid b; if (!f.has("ssd_gbs")) { b.why = "the drive's rate was not measured"; return b; } b.set(FB_OUT, FB_SSD, 0.0); return b; }

static int find(const std::vector<fb_feature> & F, const char * name) { for (size_t i = 0; i < F.size(); ++i) { if (!strcmp(F[i].name, name)) { return (int) i; } } return -1; }

int main() {
    const std::map<std::string, bool> nobody;
    const std::map<std::string, fb_claims> no_hist;
    const double MIN = 0.03, NOISE = 0.03;   // a feature has to save 3% of a request; repeats of a request spread by 3%
    fb_facts pc1;        // 32 threads, 124 GB/s of RAM
    pc1.v = { { "threads", 32 }, { "ram_gbs", 124 }, { "cpu_work_ms", 160 }, { "table_gb", 0.9 } };

    printf("no measured times: nothing bids\n");
    {
        const std::vector<fb_feature> F = { { "T1", "half-link", FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_half_link, "toy" } };
        const auto r = fb_solve(F, nobody, fb_time(), pc1, no_hist, MIN, NOISE);
        check("a model and machine without measured token times keeps every default", !r[0].on && r[0].why.find("no measured token times") != std::string::npos);
    }

    printf("classes\n");
    {
        const std::vector<fb_feature> F = {
            { "T1", "algo",    FB_ALGO_OFF, FB_AT_START, 1, 0, nullptr, bid_half_link, "lost every pair" },
            { "T2", "bug",     FB_BUG_OFF,  FB_AT_START, 1, 0, nullptr, bid_half_link, "NaN logits" },
            { "T3", "no-pair", FB_NO_PAIR,  FB_AT_START, 1, 0, nullptr, bid_half_link, "waits for its pair" },
            { "T4", "no-est",  FB_BIDS,     FB_AT_START, 1, 0, nullptr, nullptr,       "no estimator" },
            { "T5", "no-fact", FB_BIDS,     FB_AT_START, 1, 0, nullptr, bid_needs_fact, "toy" },
        };
        const auto r = fb_solve(F, nobody, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("worse by its method, a bug, no pair, no estimator: off, whatever the estimator would bid", !r[0].on && !r[1].on && !r[2].on && !r[3].on);
        check("an estimator that lacks a measured number bids nothing and says which", !r[4].on && r[4].why.find("drive's rate was not measured") != std::string::npos);
    }

    printf("one bidder, and the hand\n");
    {
        const std::vector<fb_feature> F = { { "T1", "half-link", FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_half_link, "toy" } };
        fb_time after;
        auto r = fb_solve(F, nobody, mimo_like(), pc1, no_hist, MIN, NOISE, &after);
        // uploads 5.0 -> 2.5 ms over 1024 output tokens = 2560 ms of 26185 ms: 9.8%
        check("a bidder that saves 9.8% of a request is on", r[0].on && std::fabs(r[0].claim - 2560.0 / mimo_like().request_ms()) < 1e-9);
        check("the predicted times carry its bid", std::fabs(after.ms[FB_OUT][FB_LINK] - 2.5) < 1e-9);
        check("without a history it is on trial", r[0].trial);
        r = fb_solve(F, { { "half-link", false } }, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("switched off by hand: off, whatever it bids", !r[0].on && r[0].user);
        const std::vector<fb_feature> G = { { "T2", "algo", FB_ALGO_OFF, FB_AT_START, 1, 0, nullptr, nullptr, "lost every pair" } };
        r = fb_solve(G, { { "algo", true } }, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("switched on by hand: on, whatever its class", r[0].on && r[0].user);
    }

    printf("two bidders on one time part\n");
    {
        const std::vector<fb_feature> F = {
            { "T1", "half-link",   FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_half_link,   "toy" },
            { "T2", "half-link-b", FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_half_link_b, "toy" },
        };
        std::map<std::string, fb_claims> h;
        for (const char * k : { "half-link", "half-link-b" }) { fb_claims c; c.ver = 1; for (int i = 0; i < FB_HIST; ++i) { c.push(0.05, 0.05); } h[k] = c; }
        fb_time after;
        auto r = fb_solve(F, nobody, mimo_like(), pc1, h, MIN, NOISE, &after);
        // the second bids on what the first left: 2.5 -> 1.25, never 5.0 -> 0 for the pair
        check("both win, the second on what the first left of the part", r[0].on && r[1].on && std::fabs(after.ms[FB_OUT][FB_LINK] - 1.25) < 1e-9);
        check("the second's claim is half the first's", std::fabs(r[1].claim - 0.5 * r[0].claim) < 1e-9);
        r = fb_solve(F, nobody, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("both unproven: one on trial at a time on a part, so its delivery can be told", r[0].on && !r[1].on && r[1].why.find("on trial") != std::string::npos);
        const std::vector<fb_feature> G = {
            { "T1", "half-link", FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_half_link, "toy" },
            { "T3", "dense",     FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_dense,     "toy" },
        };
        r = fb_solve(G, nobody, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("unproven bidders on different parts run together", r[0].on && r[1].on && r[0].trial && r[1].trial);
    }

    printf("exclusive kernels: each proposes its own thread count, the lower token time wins\n");
    {
        const std::vector<fb_feature> F = {
            { "K1", "kernel-dots",   FB_BIDS, FB_AT_START, 1, 7, nullptr, bid_dots,   "toy" },
            { "K2", "kernel-tables", FB_BIDS, FB_AT_START, 1, 7, nullptr, bid_tables, "toy" },
        };
        // PC1: dots 160 / 32 = 5.0 ms; tables: bytes 0.9 GB / 124 GB/s = 7.3 ms whatever the threads. The dots at 32 threads win
        fb_time t = mimo_like(); t.ms[FB_OUT][FB_CPU] = 9.0;   // what ran before: something slower than both
        auto r = fb_solve(F, nobody, t, pc1, no_hist, MIN, NOISE);
        check("124 GB/s of RAM: the dots on 32 threads", r[0].on && !r[1].on && r[0].params == "kernel=dots,threads=32" && r[1].why.find("excluded by kernel-dots") != std::string::npos);
        // ten times the RAM rate (user 2026-12-21: "many people have 10 times bigger mem bw"): tables 0.9 / 1240 = 0.73 ms need 40 / 0.73 = 56 threads, capped at 32: 1.25 ms
        fb_facts wide = pc1; wide.v["ram_gbs"] = 1240;
        r = fb_solve(F, nobody, t, wide, no_hist, MIN, NOISE);
        check("1240 GB/s of RAM: the tables", !r[0].on && r[1].on && r[1].params == "kernel=tables,threads=32");
        // a small CPU beside the same RAM: 4 threads. dots 160 / 4 = 40 ms; tables max(40 / 4, 7.3) = 10 ms
        fb_facts few = pc1; few.v["threads"] = 4;
        r = fb_solve(F, nobody, t, few, no_hist, MIN, NOISE);
        check("4 threads beside 124 GB/s: neither beats what ran (9 ms), so neither is switched on", !r[0].on && !r[1].on);
        t.ms[FB_OUT][FB_CPU] = 45.0;
        r = fb_solve(F, nobody, t, few, no_hist, MIN, NOISE);
        check("4 threads, against a slower start: the tables", r[1].on && !r[0].on);
        r = fb_solve(F, { { "kernel-tables", true } }, t, pc1, no_hist, MIN, NOISE);
        check("the tables switched on by hand exclude the dots", r[1].on && r[1].user && !r[0].on);
    }

    printf("needs\n");
    {
        const std::vector<fb_feature> F = {
            { "T1", "dense",     FB_BIDS, FB_AT_START, 1, 0, "half-link", bid_dense,     "toy" },
            { "T2", "half-link", FB_BIDS, FB_AT_START, 1, 0, nullptr,     bid_half_link, "toy" },
        };
        auto r = fb_solve(F, nobody, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("a feature that needs another waits for it, then bids", r[0].on && r[1].on);
        r = fb_solve(F, { { "half-link", false } }, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("its need switched off by hand: off", !r[0].on && r[0].why.find("needs half-link") != std::string::npos);
    }

    printf("shared resources\n");
    {
        const std::vector<fb_feature> F = {
            { "T1", "copy-threads",  FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_threads24,   "toy" },
            { "T2", "other-threads", FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_threads24_b, "toy" },
        };
        auto r = fb_solve(F, nobody, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("two bids of 24 threads on 32: the better one runs, the other is over capacity", r[0].on && !r[1].on && r[1].why.find("over capacity: threads") != std::string::npos);
        fb_facts unknown = pc1; unknown.v.erase("threads");
        r = fb_solve(F, nobody, mimo_like(), unknown, no_hist, MIN, NOISE);
        check("a resource nobody measured limits nothing", r[0].on && r[1].on);
    }

    printf("claims against deliveries\n");
    {
        const std::vector<fb_feature> F = {
            { "T1", "liar",  FB_BIDS, FB_AT_START, 2, 5, nullptr, bid_liar,  "toy" },
            { "T2", "dense", FB_BIDS, FB_AT_START, 1, 5, nullptr, bid_dense, "toy" },
        };
        auto r = fb_solve(F, nobody, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("taken at its word at first: the bigger claim wins the group", r[0].on && !r[1].on);
        // the liar claimed 17.6% four times and delivered 1%: its bid counts for 0.057 of its claim
        std::map<std::string, fb_claims> h;
        fb_claims c; c.ver = 2; for (int i = 0; i < 4; ++i) { c.push(0.176, 0.010); } h["liar"] = c;
        r = fb_solve(F, nobody, mimo_like(), pc1, h, MIN, NOISE);
        check("a bidder that delivered a seventeenth of its claims loses to the runner-up", !r[0].on && r[1].on && r[0].why.find("bid too small") != std::string::npos);
        check("its history says so", std::fabs(h["liar"].ratio(4) - 0.010 / 0.176) < 1e-9);
        fb_claims slower; slower.push(0.10, -0.04);
        check("a bidder that made the request slower delivered nothing", slower.ratio(8) == 0.0);
        // the estimator is fixed: version 3 drops the pairs of version 2
        const std::string stored = fb_claims_encode(c);
        const fb_claims same = fb_claims_decode(stored, 2), fixed = fb_claims_decode(stored, 3);
        check("stored pairs come back for the same estimator version", same.n == 4 && std::fabs(same.claim[3] - 0.176) < 1e-9 && std::fabs(same.got[0] - 0.010) < 1e-9);
        check("a fixed estimator (new version) starts with an empty history", fixed.n == 0 && fixed.ver == 3 && fixed.ratio(8) == 1.0);
        fb_claims full; for (int i = 0; i < FB_HIST + 3; ++i) { full.push(0.01 * i, 0.0); }
        check("the history keeps the last pairs", full.n == FB_HIST && std::fabs(full.claim[0] - 0.03) < 1e-9 && std::fabs(full.claim[FB_HIST - 1] - 0.10) < 1e-9);
        check("pairs to tell a claim from the noise: 4 at a claim equal to the noise, 1 at five times it, more than the history at a third", fb_pairs_needed(0.03, 0.03) == 4 && fb_pairs_needed(0.01, 0.05) == 1 && fb_pairs_needed(0.03, 0.01) == FB_HIST + 1);
        check("the margin is what the history can still check: 2 x noise / sqrt(8)", std::fabs(fb_margin(0.0, 0.03) - 0.06 / std::sqrt(8.0)) < 1e-12 && fb_margin(0.03, 0.03) == 0.03);
        // delivery: the bid's parts between the times without and with the feature
        fb_time before = mimo_like(), with = mimo_like();
        with.ms[FB_OUT][FB_CARD_DENSE] = 8.5; with.ms[FB_OUT][FB_LINK] = 9.0;   // the dense part fell by 0.5 ms; the uploads grew (another cause)
        const fb_bid b = bid_liar(before, pc1);
        check("delivered: only the parts the bid named", std::fabs(fb_delivered(before, with, b) - 1024 * 0.5 / before.request_ms()) < 1e-12);
        check("claimed: 4.5 ms of the dense part", std::fabs(fb_saves(before, b, before.request_ms()) - 1024 * 4.5 / before.request_ms()) < 1e-12);
    }

    printf("a small bid\n");
    {
        const std::vector<fb_feature> F = { { "T1", "other-threads", FB_BIDS, FB_AT_START, 1, 0, nullptr, bid_threads24_b, "toy" } };
        fb_time t = mimo_like(); t.ms[FB_OUT][FB_CARD_DENSE] = 2.0;   // a tenth of 2 ms over 1024 tokens: 1.1% of the request
        const auto r = fb_solve(F, nobody, t, pc1, no_hist, MIN, NOISE);
        check("a bid under the margin stays off and says what it lacks", !r[0].on && r[0].why.find("needs 3.0%") != std::string::npos);
    }
    printf("the rows\n");
    {
        const auto & R = fb_rows();
        bool names = true, groups = true, needs = true, why = true;
        std::map<int, int> members;
        for (size_t i = 0; i < R.size(); ++i) {
            for (size_t j = i + 1; j < R.size(); ++j) { names = names && strcmp(R[i].name, R[j].name) != 0; }
            if (R[i].group) { members[R[i].group]++; }
            needs = needs && (!R[i].needs || find(R, R[i].needs) >= 0);
            why = why && R[i].why && strlen(R[i].why) > 12;
        }
        for (const auto & m : members) { groups = groups && m.second >= 2; }
        check("every switch has one row, every group two members or more, every need a row, every row its measurement", names && groups && needs && why);
        // no row has an estimator yet: a measured request and no hand-set switch turn nothing on, and every row says what it waits for
        const auto r = fb_solve(R, nobody, mimo_like(), pc1, no_hist, MIN, NOISE);
        bool none = true, said = true;
        for (size_t i = 0; i < R.size(); ++i) { none = none && !r[i].on; said = said && !r[i].why.empty(); }
        check("no row has an estimator yet: nothing is switched on, and every row says why", none && said);
        const auto u = fb_solve(R, { { "GGML_CUDA_FATTN_KQ_I8", true } }, mimo_like(), pc1, no_hist, MIN, NOISE);
        check("a row switched on by hand is on", u[(size_t) find(R, "GGML_CUDA_FATTN_KQ_I8")].on);
    }
    if (n_failed) { printf("test-featbid-fork: %d FAILED\n", n_failed); return 1; }
    printf("test-featbid-fork: ok\n");
    return 0;
}
