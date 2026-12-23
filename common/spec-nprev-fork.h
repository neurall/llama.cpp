// fork: a lookup draft from the longest earlier copy of the text's end (no model, no card). Every three tokens in a row of the history (the prompt, then
// the reply) are indexed with the WAYS newest places they ended at. A proposal takes the places where the last three tokens ended before, counts how many
// tokens back each agrees with the end of the text, and proposes what followed the longest one (the newest of equals). It also says how long that match
// was: a long match holds far more often than a short one, so the verify window is sized by it (spec_window_fork, common/spec-depth-fork.h).
// Against the n-gram map (ngram-mod): that one keeps one follower per n-gram and no match length, so the last writer of a short n-gram decides the draft
// and a 3-token match weighs as much as a 40-token one.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

struct spec_nprev_fork {
    static constexpr int WAYS = 4;    // places kept per three tokens, newest first
    static constexpr int WAYS6 = 16;  // places kept per six tokens: cold reads the WAYS newest, hot all of them (a copy far back in the prompt whose six
                                      // tokens came again in short pieces since)
    static constexpr int N_CAND = 1 + WAYS6 + 3 * WAYS;   // copies a proposal weighs at most: the cursor and all indexes

    int                  min_match = 3;    // shorter matches propose nothing (three tokens is what the index holds)
    int                  max_match = 64;   // tokens a match is counted back at most
    std::vector<int32_t> hist;

    template <int W> struct slot_t {
        uint32_t key = 0;        // 0: empty. Two texts under one key are told apart when the match is counted
        uint32_t end[W] = {};    // places + 1, newest first; 0: none
        int    n() const { int c = 0; while (c < W && end[c]) { ++c; } return c; }
        size_t pos(int w) const { return end[w] - 1; }
    };
    using slot  = slot_t<WAYS>;
    using slot6 = slot_t<WAYS6>;
    std::vector<slot> table;    // places where three tokens in a row ended
    std::vector<slot6> table6;   // (the vote only) more places where six tokens in a row ended: in code, three-token runs (indentation, braces) repeat so often that their
                                // WAYS places fill with short recent copies and miss the long one; six tokens find it first
    // places where 24, 12 and six tokens in a row ended, the longer asked first: with them the longest earlier copy is found in 99.4 % of the places, as a
    // suffix tree over the whole text finds it (13 recorded answers, 2026-12-22; three and six tokens alone: 91 %)
    static constexpr int N_LONG = 3;
    static constexpr int LONG[N_LONG] = { 24, 12, 6 };
    std::vector<slot> tlong[N_LONG];
    size_t            mask = 0;
    size_t            n_put = 0;         // places indexed since the tables were built: a place taken out again leaves its key, so the text's length does not say how full they are
    bool              vote = false;      // --moe spec-nprev=2: every copy votes for what followed it, weighed by the trust its match length earned
    double            trust[5] = { 0.45, 0.55, 0.70, 0.80, 0.90 };   // [match length 3, 4-5, 6-11, 12-23, 24+]: share of drafted tokens accepted (learned)
    double            floor_p = 0.35;    // a draft goes on while the chance all its tokens are accepted stays above this
    int               last_bucket = -1;  // the bucket of the last vote's draft: observe() teaches it
    double            heat = 0.0;        // the vote's recent accepted share (fast average): cold (< HOT) counts only copies of 6+ tokens from the cursor and
                                         // the six-token index; hot (a quoted stretch, e.g. code the reply copies) adds 3-token copies from the three-token index
    static constexpr double HOT = 0.4;
    bool              cursor_on = true;   // the copy the last proposal followed is tried first, moved on by the tokens since
    size_t            cur_end = 0, cur_at = 0;   // that copy's end, and the history's end then (0: none)

    void configure(int n_min, int n_max) {
        min_match = std::max(3, n_min);
        max_match = std::max(min_match, n_max);
    }
    void reset() { hist.clear(); table.clear(); table6.clear(); for (auto & t : tlong) { t.clear(); } mask = 0; n_put = 0; cur_at = 0; }

    // the history becomes these tokens: what it shares with them stays indexed, the rest is dropped and added
    void sync(const int32_t * tok, size_t n) {
        size_t same = 0;
        const size_t lim = std::min(n, hist.size());
        while (same < lim && hist[same] == tok[same]) { ++same; }
        if (same < hist.size()) {   // a cut (another request, an edited prompt): no slot may hold a place of the dropped part
            if (past && hist.size() - same >= 16) { past->add(hist.data() + (same > 64 ? same - 64 : 0), hist.size() - (same > 64 ? same - 64 : 0)); }
            const bool few = (hist.size() - same) * 4 < same;   // a chat turn drops its end: taken out of the index, a rebuild of 200k tokens held the request up
            for (size_t e = hist.size(); few && e-- > std::max<size_t>(same, 2);) { index(e, true); }
            hist.resize(same);
            cur_at = 0;
            if (!few) { build(); }
        }
        for (size_t i = same; i < n; ++i) { push(tok[i]); }
    }

    // text of earlier requests (the shared store, `past`): a piece goes behind the others, a token no text has between them so that no copy runs from one
    // into the next. The store has two halves: a full one becomes `older` and the half before it is dropped, so no index is built again for it
    static constexpr size_t KEEP = 1 << 20;   // tokens of earlier requests (user 2026-12-22), in two halves
    spec_nprev_fork * past = nullptr;               // where text cut from this history goes
    std::vector<const spec_nprev_fork *> others;    // the shared store and the other slots: searched for a longer copy than this history has
    spec_nprev_fork * older = nullptr;
    // the text without the long passages this half holds already (the same source file sent again and again filled the store). Only this half counts: text the
    // older half holds is stored again, so what comes back stays. CTX tokens of a dropped passage stay on both sides, so a match that runs over its edge still counts
    static constexpr size_t CTX = 64;
    std::vector<int32_t> without_known(const int32_t * tok, size_t n) const {
        const std::vector<int32_t> v(tok, tok + n);
        constexpr size_t K = 24;   // = LONG[0]
        if (n < 3 * CTX || hist.size() < 3 * CTX) { return v; }
        std::vector<int32_t> out;
        size_t done = 0;   // v before this is in `out` or dropped
        for (size_t i = 0; i + K <= n;) {
            size_t len = 0;
            const auto * s = find(tlong[0], keyn(v, i + K - 1, K));
            for (int w = 0; s && w < s->n(); ++w) {
                const size_t p = s->pos(w) + 1 - K;
                size_t l = 0;
                while (i + l < n && p + l < hist.size() && v[i + l] >= 0 && hist[p + l] == v[i + l]) { ++l; }
                len = std::max(len, l);
            }
            if (len < 3 * CTX) { i += std::max<size_t>(1, len >= K ? len - K + 1 : 1); continue; }
            const size_t a = i == 0 ? 0 : i + CTX, b = i + len == n ? n : i + len - CTX;   // nothing before or behind it: no edge to keep
            out.insert(out.end(), v.begin() + done, v.begin() + a);
            if (!out.empty() && b < n) { out.push_back(-1); }
            done = b;
            i += len;
        }
        out.insert(out.end(), v.begin() + done, v.end());
        return out;
    }
    void add(const int32_t * tok, size_t n) {
        if (n >= KEEP / 2) { tok += n - (KEEP / 2 - 1); n = KEEP / 2 - 1; }
        const std::vector<int32_t> fresh = without_known(tok, n);
        tok = fresh.data(); n = fresh.size();
        if (n == 0) { return; }
        if (hist.size() + n + 1 > KEEP / 2) {
            if (older) { std::swap(hist, older->hist); std::swap(table, older->table); std::swap(tlong, older->tlong); std::swap(mask, older->mask); std::swap(n_put, older->n_put); }
            reset();
        }
        push(-1);
        for (size_t i = 0; i < n; ++i) { push(tok[i]); }
    }
    // the longest copy here of the end of another text q; it must be longer than `len` tokens to be taken
    void longest_of(const std::vector<int32_t> & q, int & len, size_t & end) const {
        const size_t cur = q.size() - 1;
        if (table.empty()) { return; }
        const auto look = [&](const auto * s) {
            for (int w = 0; s && w < s->n(); ++w) {
                const size_t p = s->pos(w);
                int l = 0;
                while (l < max_match && l <= (int) p && l <= (int) cur && q[cur - l] >= 0 && hist[p - l] == q[cur - l]) { ++l; }
                if (l > len && p + 1 < hist.size() && hist[p + 1] >= 0) { len = l; end = p; }
            }
        };
        for (int j = 0; j < N_LONG; ++j) { if (len < LONG[j] && (int) cur + 1 >= LONG[j]) { look(find(tlong[j], keyn(q, cur, LONG[j]))); } }
        if (len < 3 && cur >= 2) { look(find(table, key3(q, cur))); }
    }

    static int bucket(int len) { return len < 4 ? 0 : len < 6 ? 1 : len < 12 ? 2 : len < 24 ? 3 : 4; }

    // a verify of the last vote's draft: n_drafted offered, n_accepted taken. Accepted tokens are successes, the first refused one a failure
    void observe(int n_drafted, int n_accepted) {
        if (last_bucket < 0 || n_drafted <= 0) { return; }
        const int tried = std::min(n_drafted, n_accepted + 1);
        const double rate = (double) n_accepted / tried;
        trust[last_bucket] += 0.05 * (rate - trust[last_bucket]);
        heat += 0.25 * (rate - heat);
        last_bucket = -1;
    }

    // up to max_k tokens that followed the longest earlier copy of the history's end with id_last after it (the token sampled last, not in the history
    // yet); returns how many, 0: no match of min_match tokens. match: tokens the copy agrees with
    int propose(int32_t id_last, int max_k, int32_t * out, int * match) {
        if (match) { *match = 0; }
        if (max_k <= 0 || hist.size() < 3 || table.empty()) { return 0; }
        hist.push_back(id_last);   // only the end being matched: not indexed, taken off again
        const size_t cur = hist.size() - 1;
        int    best_len = 0;
        size_t best_end = 0;
        size_t cand_p[N_CAND]; int cand_len[N_CAND]; int n_cand = 0;   // every distinct copy found (the vote reads them all)
        const auto eval = [&](size_t p) {
            if (p >= cur) { return; }
            for (int c = 0; c < n_cand; ++c) { if (cand_p[c] == p) { return; } }
            int len = 0;
            while (len < max_match && len <= (int) p && hist[cur - len] >= 0 && hist[p - len] == hist[cur - len]) { ++len; }
            if (len >= (vote && heat < HOT ? std::max(min_match, 6) : min_match)) { cand_p[n_cand] = p; cand_len[n_cand] = len; ++n_cand; }
            if (len > best_len) { best_len = len; best_end = p; }   // first found keeps equals: the cursor, then the newest
        };
        if (cursor_on && cur_at > 0 && cur > cur_at && cur - cur_at <= 256) { eval(cur_end + (cur - cur_at)); }
        for (int j = 0; j < (vote ? 2 : N_LONG) && best_len < std::min(LONG[j], max_match); ++j) {   // a copy of that many tokens is longer than any the shorter keys alone would find
            if ((int) cur + 1 < LONG[j]) { continue; }
            if (const slot * s = find(tlong[j], keyn_at(cur, LONG[j]))) { for (int w = 0; w < s->n(); ++w) { eval(s->pos(w)); } }
        }
        if (cur >= 5 && vote) {
            if (const slot6 * s6 = find(table6, key6_at(cur))) {
                const int n_read = heat >= HOT ? s6->n() : std::min(s6->n(), WAYS);
                for (int w = 0; w < n_read; ++w) { eval(s6->pos(w)); }
            }
        }
        if ((vote && heat >= HOT) || (!vote && best_len < std::min(LONG[2], max_match))) {
            if (const slot * s = find(table, key_at(cur))) { for (int w = 0; w < s->n(); ++w) { eval(s->pos(w)); } }
        }
        int k = 0;
        if (vote && n_cand > 0) {
            k = propose_vote(cur, cand_p, cand_len, n_cand, max_k, out, match);
            hist.pop_back();
            return k;
        }
        const std::vector<int32_t> * from = &hist;
        for (const auto * o : others) { const int was = best_len; o->longest_of(hist, best_len, best_end); if (best_len > was) { from = &o->hist; } }
        if (best_len >= min_match) {
            const size_t last = from == &hist ? cur : from->size() - 1;
            // what followed may run into the end itself (a text that repeats with a short period): reading up to cur is right
            for (size_t q = best_end + 1; q <= last && k < max_k && (*from)[q] >= 0; ++q) { out[k++] = (*from)[q]; }
            if (match) { *match = best_len; }
            cur_end = best_end; cur_at = from == &hist ? cur : 0;
        }
        hist.pop_back();
        return k;
    }

  private:
    // the vote: at each draft place every copy still alive offers what followed it, weighed by trust[its bucket]; the heaviest token is drafted and copies
    // that offered another die. The draft stops when the chance all its tokens hold (the product of trust x the winner's share of the live weight) falls
    // below floor_p, or a copy runs into the end
    int propose_vote(size_t cur, const size_t * cp, const int * cl, int n, int max_k, int32_t * out, int * match) {
        bool   alive[N_CAND];
        double wt[N_CAND];
        int max_len = 0;
        for (int c = 0; c < n; ++c) { max_len = std::max(max_len, cl[c]); }
        // a longer match is stronger evidence: each token short of the longest divides a copy's vote by 8; equally long copies add up
        for (int c = 0; c < n; ++c) { alive[c] = true; wt[c] = trust[bucket(cl[c])] / (double) (1ull << std::min(60, 3 * (max_len - cl[c]))); }
        double chance = 1.0;
        int k = 0, lead_len = 0;
        for (; k < max_k; ++k) {
            int32_t tok[N_CAND]; double w[N_CAND]; int lens[N_CAND]; int nt = 0; double w_all = 0.0;
            for (int c = 0; c < n; ++c) {
                if (!alive[c]) { continue; }
                const size_t q = cp[c] + 1 + k;
                if (q > cur) { alive[c] = false; continue; }
                w_all += wt[c];
                int j = 0;
                while (j < nt && tok[j] != hist[q]) { ++j; }
                if (j == nt) { tok[nt] = hist[q]; w[nt] = 0.0; lens[nt] = 0; ++nt; }
                w[j] += wt[c]; lens[j] = std::max(lens[j], cl[c]);
            }
            if (nt == 0) { break; }
            int b = 0;
            for (int j = 1; j < nt; ++j) { if (w[j] > w[b] || (w[j] == w[b] && lens[j] > lens[b])) { b = j; } }
            const double p = trust[bucket(lens[b])] * (w[b] / w_all);
            if (chance * p < floor_p) { break; }
            chance *= p;
            out[k] = tok[b];
            if (k == 0) { lead_len = lens[b]; }
            for (int c = 0; c < n; ++c) { if (alive[c] && hist[cp[c] + 1 + k] != tok[b]) { alive[c] = false; } }
        }
        if (k > 0) {
            last_bucket = bucket(lead_len);
            if (match) { *match = lead_len; }
            for (int c = 0; c < n; ++c) { if (alive[c] || c == 0) { cur_end = cp[c]; cur_at = cur; break; } }
        }
        return k;
    }

    static uint64_t mix(uint64_t x) {
        x ^= x >> 31; x *= 0x7fb5d329728ea185ull;
        x ^= x >> 27; x *= 0x81dadef4bc2dd44dull;
        return x ^ (x >> 33);
    }
    uint64_t key_at(size_t end) const { return key3(hist, end); }
    static uint64_t key3(const std::vector<int32_t> & hist, size_t end) {
        const uint64_t a = (uint32_t) hist[end - 2], b = (uint32_t) hist[end - 1], c = (uint32_t) hist[end];
        return mix(mix(a << 32 | b) + c) | 1ull;   // never 0; two different triples under one key are told apart when the match is counted
    }
    uint64_t key6_at(size_t end) const { return keyn_at(end, 6); }
    uint64_t keyn_at(size_t end, int n) const { return keyn(hist, end, n); }
    static uint64_t keyn(const std::vector<int32_t> & hist, size_t end, int n) {
        uint64_t h = 0x517cc1b727220a95ull;
        for (int i = n - 1; i >= 0; --i) { h = mix(h ^ ((uint64_t) (uint32_t) hist[end - i] + 0x9e3779b97f4a7c15ull)); }
        return h | 1ull;
    }
    static uint32_t key32(uint64_t k) { return (uint32_t) (k >> 32) | 1u; }
    template <class S> const S * find(const std::vector<S> & tab, uint64_t k) const {
        const uint32_t key = key32(k);
        for (size_t i = k & mask;; i = (i + 1) & mask) {
            const S & s = tab[i];
            if (s.key == key || s.key == 0) { return s.key == key ? &s : nullptr; }
        }
    }
    void index(size_t end, bool out = false) {   // out: takes the place out again, newest first (the older places it had pushed out stay lost)
        n_put += !out;
        put(table, key_at(end), end, out);
        if (vote && end >= 5) { put(table6, key6_at(end), end, out); }
        for (int j = 0; j < N_LONG; ++j) { if ((int) end + 1 >= LONG[j]) { put(tlong[j], keyn_at(end, LONG[j]), end, out); } }
    }
    template <class S> void put(std::vector<S> & tab, uint64_t k, size_t end, bool out) {
        constexpr int W = (int) (sizeof(S::end) / sizeof(uint32_t));
        const uint32_t key = key32(k);
        size_t i = k & mask;
        while (tab[i].key != 0 && tab[i].key != key) { i = (i + 1) & mask; }
        S & s = tab[i];
        if (out) {
            if (s.end[0] == (uint32_t) end + 1) { for (int w = 0; w < W; ++w) { s.end[w] = w + 1 < W ? s.end[w + 1] : 0; } }
            return;
        }
        s.key = key;
        for (int w = W - 1; w > 0; --w) { s.end[w] = s.end[w - 1]; }
        s.end[0] = (uint32_t) end + 1;
    }
    void push(int32_t t) {
        hist.push_back(t);
        if (table.empty() || (n_put + 1) * 4 > table.size() * 3) {   // at most three quarters full: the tables are built again, twice the history or more
            build();
        } else if (hist.size() >= 3) {
            index(hist.size() - 1);
        }
    }
    void build() {
        size_t cap = 1024;
        while (cap < hist.size() * 2) { cap <<= 1; }
        table.assign(cap, slot{});
        if (vote) { table6.assign(cap, slot6{}); }
        for (auto & t : tlong) { t.assign(cap, slot{}); }
        mask = cap - 1;
        n_put = 0;
        for (size_t e = 2; e < hist.size(); ++e) { index(e); }
    }
};

// The store of earlier requests in a file (--moe spec-copy-file=PATH): the texts only, 4 bytes a token; the tables are built again at load. `vocab` names the
// tokenizer, a file of another one is refused. The texts are users' prompts and answers: the file is its owner's to read. Returns the tokens written, -1: failed
static inline int64_t spec_nprev_save_fork(const std::string & path, uint64_t vocab, const std::vector<const std::vector<int32_t> *> & texts) {
    namespace fs = std::filesystem;
    const fs::path to = fs::u8path(path), tmp = fs::u8path(path + ".tmp");   // a server killed while it writes leaves the old file whole
    int64_t n_all = 0;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        std::error_code ec;
        fs::permissions(tmp, fs::perms::owner_read | fs::perms::owner_write, ec);   // before the first text goes in
        if (!f || ec) { return -1; }
        const uint64_t head[2] = { 0x31305950434b5053ull, vocab };   // "SPKCPY01"
        f.write((const char *) head, sizeof(head));
        for (const auto * t : texts) {
            const uint64_t n = t->size();
            if (n == 0) { continue; }
            f.write((const char *) &n, sizeof(n));
            f.write((const char *) t->data(), (std::streamsize) (n * sizeof(int32_t)));
            n_all += (int64_t) n;
        }
        f.flush();
        if (!f) { return -1; }
    }
    std::error_code ec;
    fs::rename(tmp, to, ec);
    return ec ? -1 : n_all;
}

// the texts of such a file go into the store; the tokens read, 0: no file, -1: refused (another tokenizer, a damaged file: nothing is taken from it)
static inline int64_t spec_nprev_load_fork(const std::string & path, uint64_t vocab, int32_t n_vocab, spec_nprev_fork & store) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path from = fs::u8path(path);
    const uint64_t size = fs::exists(from, ec) ? (uint64_t) fs::file_size(from, ec) : 0;
    if (size == 0 || ec) { return ec ? -1 : 0; }
    std::ifstream f(from, std::ios::binary);
    uint64_t head[2] = {}, at = sizeof(head);
    if (!f.read((char *) head, sizeof(head)) || head[0] != 0x31305950434b5053ull || head[1] != vocab) { return -1; }
    std::vector<std::vector<int32_t>> texts;
    int64_t n_all = 0;
    while (at < size) {
        uint64_t n = 0;
        if (!f.read((char *) &n, sizeof(n)) || n == 0 || n > (size - at - sizeof(n)) / sizeof(int32_t)) { return -1; }
        std::vector<int32_t> t(n);
        if (!f.read((char *) t.data(), (std::streamsize) (n * sizeof(int32_t)))) { return -1; }
        for (int32_t x : t) { if (x >= n_vocab) { return -1; } }
        at += sizeof(n) + n * sizeof(int32_t);
        n_all += (int64_t) n;
        texts.push_back(std::move(t));
    }
    for (const auto & t : texts) { store.add(t.data(), t.size()); }
    return n_all;
}
