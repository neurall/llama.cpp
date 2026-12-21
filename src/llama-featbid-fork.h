#pragma once
// fork: which of the switchable features run, decided before the first request from what was measured (user 2026-12-21: "we added many perks that never
// got turned on and measured", "constraints or triggers per feature", "write estimators for all such switches and the planner just asks all ... a
// bidding bus for token time, like an auction", "keep track for each bidder of its last n claims and deliveries ... bake that ratio into the ini").
//
// Every feature has a row: its estimator, and what it may not run beside. An estimator bids: what a time part of a prompt token or of an output token
// costs with the feature on, the parameters of its own it needs for that (a kernel variant, a thread count, a column minimum), and what it takes of the
// resources features share (threads, RAM and link bandwidth, card memory). The planner asks every one, takes the bid that saves the most of a request's
// time, lowers the parts that bid changes, and asks the rest again: two features that work on the same part cannot both claim it, and a part that is
// zero on this model and machine draws no bid, so nothing has to say which hardware a feature is for.
//
// What an estimator may decide: only parameters no other mechanism reads. A parameter features share (the pass size, the decode team's threads, one
// card or two, the card memory's split) stays with the planner; a feature states what it uses of it and the sum is held against what was measured.
//
// A bid is one mechanism timed alone, and such timings are wrong in known ways (a matrix in cache against one from RAM, alone against beside
// uploads). So each bidder's claims are held against what the request times then showed: its bid counts for claim x delivered / claimed over its last
// pairs, a bidder without enough pairs is on trial, and one time part carries one bidder on trial at a time, so what it delivered can be told from
// the others. The pairs are stored per bidder and estimator version (the list of estimators to fix); a fixed estimator gets a new version and an empty
// history.
//
// Nothing here turns a feature on that has no measured on/off pair behind its estimator: a row without one draws no bid and says which pair it waits for.
// Pure, no model, no card: tests/test-featbid-fork.cpp.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// the parts of a token's time a feature can work on (ms a token)
enum fb_part { FB_SSD, FB_LINK, FB_CPU, FB_CARD_EXPERTS, FB_CARD_DENSE, FB_WAIT, FB_DRAFT, FB_OTHER, FB_N_PARTS };
enum fb_phase { FB_PROMPT, FB_OUT, FB_N_PHASES };
static inline const char * fb_part_name(int p) {
    static const char * const n[FB_N_PARTS] = { "drive reads", "uploads", "CPU experts", "experts on the card", "dense on the card", "waits", "draft", "other" };
    return p >= 0 && p < FB_N_PARTS ? n[p] : "?";
}

// a request's time as measured on this model and machine: ms a token by part, and the tokens of each phase
struct fb_time {
    double ms[FB_N_PHASES][FB_N_PARTS] = {};
    double tok[FB_N_PHASES] = {};
    double request_ms() const {
        double t = 0;
        for (int ph = 0; ph < FB_N_PHASES; ++ph) { for (int p = 0; p < FB_N_PARTS; ++p) { t += tok[ph] * ms[ph][p]; } }
        return t;
    }
};

// measured numbers by name (GB/s, counts, MiB); a number nobody measured is absent, never assumed
struct fb_facts {
    std::map<std::string, double> v;
    bool   has(const char * k) const { return v.count(k) != 0; }
    double at(const char * k) const { const auto it = v.find(k); return it == v.end() ? 0.0 : it->second; }
};

struct fb_bid {
    bool        ok = false;                             // false: no bid, `why` names what is missing
    bool        has[FB_N_PHASES][FB_N_PARTS] = {};
    double      ms[FB_N_PHASES][FB_N_PARTS] = {};       // the part's ms a token with the feature on, where it changes it
    std::string params;                                 // its own parameters for that time: "threads=8,variant=t1pf"
    double      threads = 0, ram_gbs = 0, link_gbs = 0, vram_mib = 0;   // what it takes of the shared resources while it runs
    std::string why;                                    // the measurement or the model behind the numbers
    void set(int phase, int part, double v) { ok = true; has[phase][part] = true; ms[phase][part] = v; }
};

enum fb_class {
    FB_BIDS,         // its loss or gain depends on the hardware or the load: the estimator decides per machine
    FB_ALGO_OFF,     // worse on every machine measured, by its method: stays off
    FB_BUG_OFF,      // wrong output or a failure when on: off until fixed
    FB_NO_PAIR,      // never measured on against off: no bid until its pair exists
};
enum fb_scope { FB_AT_START, FB_AT_REQUEST, FB_IN_REQUEST };   // when its switch can change: read once at load, at a request's start, at any token

typedef fb_bid (*fb_bid_fn)(const fb_time & now, const fb_facts & facts);

struct fb_feature {
    const char * id;      // its entry in the switches register
    const char * name;    // the switch: a --moe key or an environment variable
    int          cls;     // fb_class
    int          scope;   // fb_scope
    int          ver;     // estimator version: a fixed estimator starts a new claim history
    int          group;   // features of one group exclude each other (0: none)
    const char * needs;   // the name of a feature that has to be on, or nullptr
    fb_bid_fn    bid;     // nullptr: no estimator yet
    const char * why;     // the pair behind its class, or the pair it waits for
};

// ---- claims against deliveries ----
#define FB_HIST 8
struct fb_claims {
    int    ver = 0, n = 0;
    double claim[FB_HIST] = {}, got[FB_HIST] = {};   // fractions of the request time, oldest first
    void push(double c, double g) {
        if (n == FB_HIST) { for (int i = 1; i < FB_HIST; ++i) { claim[i - 1] = claim[i]; got[i - 1] = got[i]; } n--; }
        claim[n] = c; got[n] = g; n++;
    }
    // delivered / claimed over the last `last` pairs; a bidder that made a request slower counts as delivering nothing. No pairs: taken at its word
    double ratio(int last) const {
        double c = 0, g = 0;
        for (int i = std::max(0, n - last); i < n; ++i) { c += claim[i]; g += got[i]; }
        return c > 0 ? std::max(0.0, g / c) : 1.0;
    }
};
// pairs it takes to tell a claim from the noise between repeats of one request (both as fractions of its time): the mean of k pairs is known to
// noise / sqrt(k), and half the claim has to stand out of that. More than the history holds: the claim cannot be checked (fb_margin refuses it)
static inline int fb_pairs_needed(double noise, double claim) {
    if (claim <= 0) { return FB_HIST + 1; }
    const double k = std::ceil(4.0 * noise * noise / (claim * claim));
    return k < 1 ? 1 : k > FB_HIST ? FB_HIST + 1 : (int) k;
}
// the least a bid has to save: what the caller asks for, and what the history's pairs can still tell from the noise
static inline double fb_margin(double min_win, double noise) { return std::max(min_win, 2.0 * noise / std::sqrt((double) FB_HIST)); }

static inline std::string fb_claims_encode(const fb_claims & h) {
    char b[48];
    snprintf(b, sizeof(b), "v%d", h.ver);
    std::string s = b;
    for (int i = 0; i < h.n; ++i) { snprintf(b, sizeof(b), " %.4f:%.4f", h.claim[i], h.got[i]); s += b; }
    return s;
}
// the stored pairs of estimator version `ver`; pairs of another version are the estimator before its fix: dropped
static inline fb_claims fb_claims_decode(const std::string & s, int ver) {
    fb_claims h;
    h.ver = ver;
    int v = -1, used = 0;
    if (sscanf(s.c_str(), "v%d%n", &v, &used) != 1 || v != ver) { return h; }
    for (const char * p = s.c_str() + used; *p; ) {
        double c = 0, g = 0; int u = 0;
        if (sscanf(p, " %lf:%lf%n", &c, &g, &u) != 2) { break; }
        h.push(c, g);
        p += u;
    }
    return h;
}

// what a bid's parts save of a request at times `now`, as a fraction of `whole_ms`
static inline double fb_saves(const fb_time & now, const fb_bid & b, double whole_ms) {
    double s = 0;
    for (int ph = 0; ph < FB_N_PHASES; ++ph) { for (int p = 0; p < FB_N_PARTS; ++p) { if (b.has[ph][p]) { s += now.tok[ph] * (now.ms[ph][p] - b.ms[ph][p]); } } }
    return whole_ms > 0 ? s / whole_ms : 0.0;
}
// what a feature delivered: the fall of the parts it bid on between the times measured without it and with it, as a fraction of the request without it.
// The token counts are the first request's: two requests of other lengths compare by their ms a token
static inline double fb_delivered(const fb_time & before, const fb_time & after, const fb_bid & b) {
    double s = 0;
    for (int ph = 0; ph < FB_N_PHASES; ++ph) { for (int p = 0; p < FB_N_PARTS; ++p) { if (b.has[ph][p]) { s += before.tok[ph] * (before.ms[ph][p] - after.ms[ph][p]); } } }
    const double whole = before.request_ms();
    return whole > 0 ? s / whole : 0.0;
}

struct fb_pick {
    bool        on = false, user = false, trial = false;
    double      claim = 0, trust = 1;   // the saving it bid (fraction of the request) and what its history lets stand of it
    std::string params, why;
    fb_bid      bid;                    // the winning bid, for the delivery check after the next request
};

// The picks, one per feature in the table's order. user: switches set by hand (name -> on); hist: claims by feature name; min_win: the least fraction of a
// request a feature has to save; noise: the spread between repeats of one request (fraction). after: the times the picks predict.
// Capacity comes from the facts "threads", "ram_gbs", "link_gbs" and "vram_mib"; one that was not measured limits nothing.
static inline std::vector<fb_pick> fb_solve(const std::vector<fb_feature> & F, const std::map<std::string, bool> & user, const fb_time & now, const fb_facts & facts,
                                            const std::map<std::string, fb_claims> & hist, double min_win, double noise, fb_time * after = nullptr) {
    enum { OPEN, ON, OFF };
    const size_t n = F.size();
    std::vector<fb_pick> out(n);
    std::vector<int> st(n, OPEN);
    std::vector<std::string> note(n);
    char buf[256];
    const double whole = now.request_ms(), need = fb_margin(min_win, noise);
    for (size_t i = 0; i < n; ++i) {
        const auto u = user.find(F[i].name);
        if (u != user.end()) { st[i] = u->second ? ON : OFF; out[i].on = u->second; out[i].user = true; out[i].why = "set by hand"; }
        else if (F[i].cls == FB_ALGO_OFF) { st[i] = OFF; out[i].why = std::string("stays off, worse by its method: ") + F[i].why; }
        else if (F[i].cls == FB_BUG_OFF)  { st[i] = OFF; out[i].why = std::string("off until fixed: ") + F[i].why; }
        else if (F[i].cls == FB_NO_PAIR) { st[i] = OFF; out[i].why = std::string("no bid, no on/off pair on the current code yet: ") + F[i].why; }
        else if (!F[i].bid)              { st[i] = OFF; out[i].why = std::string("no bid, no estimator yet: ") + F[i].why; }
        else if (whole <= 0) { st[i] = OFF; out[i].why = "no bid: no measured token times for this model and machine yet"; }
    }
    const auto index_of = [&](const char * name) { for (size_t j = 0; j < n; ++j) { if (!strcmp(F[j].name, name)) { return (int) j; } } return -1; };
    fb_time cur = now;
    double used[4] = {};                           // threads, RAM GB/s, link GB/s, card MiB the picks take
    bool trial_part[FB_N_PHASES][FB_N_PARTS] = {};   // a bidder on trial works on this part
    const char * const cap_key[4] = { "threads", "ram_gbs", "link_gbs", "vram_mib" };
    const auto take = [&](const fb_bid & b) {
        used[0] += b.threads; used[1] += b.ram_gbs; used[2] += b.link_gbs; used[3] += b.vram_mib;
        for (int ph = 0; ph < FB_N_PHASES; ++ph) { for (int p = 0; p < FB_N_PARTS; ++p) { if (b.has[ph][p]) { cur.ms[ph][p] = b.ms[ph][p]; } } }
    };
    // a feature switched on by hand runs whatever it bids: its parts and resources are taken first, the others bid on what is left
    for (size_t i = 0; i < n && whole > 0; ++i) {
        if (st[i] != ON || !F[i].bid) { continue; }
        const fb_bid b = F[i].bid(cur, facts);
        if (b.ok) { out[i].params = b.params; take(b); }
    }
    for (;;) {
        int best = -1;
        double best_eff = 0;
        fb_bid best_bid;
        fb_pick best_pick;
        for (size_t i = 0; i < n; ++i) {
            if (st[i] != OPEN) { continue; }
            const fb_feature & f = F[i];
            bool gone = false;
            for (size_t j = 0; j < n && !gone && f.group != 0; ++j) {
                if (j != i && st[j] == ON && F[j].group == f.group) { st[i] = OFF; out[i].why = (note[i].empty() ? "" : note[i] + "; ") + "excluded by " + F[j].name; gone = true; }
            }
            if (gone) { continue; }
            if (f.needs) {
                const int j = index_of(f.needs);
                if (j < 0 || st[(size_t) j] == OFF) { st[i] = OFF; out[i].why = std::string("needs ") + f.needs + ", which is off"; continue; }
                if (st[(size_t) j] == OPEN) { note[i] = std::string("needs ") + f.needs + ", which did not win"; continue; }
            }
            const fb_bid b = f.bid(cur, facts);
            if (!b.ok) { note[i] = "no bid: " + b.why; continue; }
            const auto h = hist.find(f.name);
            const double claim = fb_saves(cur, b, whole);
            const int pairs = fb_pairs_needed(noise, claim);
            const bool trial = h == hist.end() || h->second.n < pairs;
            const double trust = h == hist.end() ? 1.0 : h->second.ratio(pairs);
            const double eff = claim * trust;
            if (eff <= need) {
                snprintf(buf, sizeof(buf), "bid too small: saves %.1f%% of a request (%.1f%% claimed x %.2f delivered of its claims), needs %.1f%%", 100 * eff, 100 * claim, trust, 100 * need);
                note[i] = buf; continue;
            }
            const double want[4] = { b.threads, b.ram_gbs, b.link_gbs, b.vram_mib };
            int over = -1;
            for (int r = 0; r < 4 && over < 0; ++r) { if (want[r] > 0 && facts.has(cap_key[r]) && used[r] + want[r] > facts.at(cap_key[r])) { over = r; } }
            if (over >= 0) {
                snprintf(buf, sizeof(buf), "over capacity: %s %.1f taken + %.1f wanted of %.1f measured", cap_key[over], used[over], want[over], facts.at(cap_key[over]));
                note[i] = buf; continue;
            }
            bool shared = false;
            for (int ph = 0; ph < FB_N_PHASES && trial; ++ph) { for (int p = 0; p < FB_N_PARTS; ++p) { shared = shared || (b.has[ph][p] && trial_part[ph][p]); } }
            if (shared) { note[i] = "waits: another bidder is on trial for the same time part, one at a time so its delivery can be told"; continue; }
            if (eff > best_eff) {
                best = (int) i; best_eff = eff; best_bid = b;
                best_pick = fb_pick(); best_pick.on = true; best_pick.trial = trial; best_pick.claim = claim; best_pick.trust = trust; best_pick.params = b.params; best_pick.bid = b;
                snprintf(buf, sizeof(buf), "saves %.1f%% of a request%s: %s", 100 * eff, trial ? " (on trial: too few of its claims checked yet)" : "", b.why.c_str());
                best_pick.why = buf;
            }
        }
        if (best < 0) { break; }
        st[(size_t) best] = ON; out[(size_t) best] = best_pick;
        take(best_bid);
        for (int ph = 0; ph < FB_N_PHASES; ++ph) { for (int p = 0; p < FB_N_PARTS; ++p) { trial_part[ph][p] = trial_part[ph][p] || (best_bid.has[ph][p] && best_pick.trial); } }
    }
    for (size_t i = 0; i < n; ++i) { if (st[i] == OPEN) { out[i].why = note[i].empty() ? "no bid" : note[i]; } }
    if (after) { *after = cur; }
    return out;
}
