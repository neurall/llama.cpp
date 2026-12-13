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
#include <vector>

struct spec_nprev_fork {
    static constexpr int WAYS = 4;   // places kept per three tokens, newest first

    int                  min_match = 3;    // shorter matches propose nothing (three tokens is what the index holds)
    int                  max_match = 64;   // tokens a match is counted back at most
    std::vector<int32_t> hist;

    struct slot {
        uint64_t key = 0;        // 0: empty
        uint32_t pos[WAYS] = {};
        uint8_t  n = 0;
    };
    std::vector<slot> table;    // places where three tokens in a row ended
    std::vector<slot> table6;   // places where six tokens in a row ended: in code, three-token runs (indentation, braces) repeat so often that their
                                // WAYS places fill with short recent copies and miss the long one; six tokens find it first
    size_t            mask = 0;
    bool              cursor_on = true;   // the copy the last proposal followed is tried first, moved on by the tokens since
    size_t            cur_end = 0, cur_at = 0;   // that copy's end, and the history's end then (0: none)

    void configure(int n_min, int n_max) {
        min_match = std::max(3, n_min);
        max_match = std::max(min_match, n_max);
    }
    void reset() { hist.clear(); table.clear(); table6.clear(); mask = 0; cur_at = 0; }

    // the history becomes these tokens: what it shares with them stays indexed, the rest is dropped and added
    void sync(const int32_t * tok, size_t n) {
        size_t same = 0;
        const size_t lim = std::min(n, hist.size());
        while (same < lim && hist[same] == tok[same]) { ++same; }
        if (same < hist.size()) {   // a cut (another request, an edited prompt): the kept part is indexed again, so no slot holds a place of the dropped part
            hist.resize(same);
            cur_at = 0;
            build();
        }
        for (size_t i = same; i < n; ++i) { push(tok[i]); }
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
        const auto eval = [&](size_t p) {
            if (p >= cur) { return; }
            int len = 0;
            while (len < max_match && len <= (int) p && hist[p - len] == hist[cur - len]) { ++len; }
            if (len > best_len) { best_len = len; best_end = p; }   // first found keeps equals: the cursor, then the newest
        };
        if (cursor_on && cur_at > 0 && cur > cur_at && cur - cur_at <= 256) { eval(cur_end + (cur - cur_at)); }
        if (cur >= 5 && best_len < max_match) {
            if (const slot * s6 = find(table6, key6_at(cur))) { for (int w = 0; w < s6->n; ++w) { eval(s6->pos[w]); } }
        }
        if (best_len < max_match) {
            if (const slot * s = find(table, key_at(cur))) { for (int w = 0; w < s->n; ++w) { eval(s->pos[w]); } }
        }
        int k = 0;
        if (best_len >= min_match) {
            // what followed may run into the end itself (a text that repeats with a short period): reading up to cur is right
            for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) { out[k++] = hist[q]; }
            if (match) { *match = best_len; }
            cur_end = best_end; cur_at = cur;
        }
        hist.pop_back();
        return k;
    }

  private:
    static uint64_t mix(uint64_t x) {
        x ^= x >> 31; x *= 0x7fb5d329728ea185ull;
        x ^= x >> 27; x *= 0x81dadef4bc2dd44dull;
        return x ^ (x >> 33);
    }
    uint64_t key_at(size_t end) const {
        const uint64_t a = (uint32_t) hist[end - 2], b = (uint32_t) hist[end - 1], c = (uint32_t) hist[end];
        return mix(mix(a << 32 | b) + c) | 1ull;   // never 0; two different triples under one key are told apart when the match is counted
    }
    uint64_t key6_at(size_t end) const {
        uint64_t h = 0x517cc1b727220a95ull;
        for (int i = 5; i >= 0; --i) { h = mix(h ^ ((uint64_t) (uint32_t) hist[end - i] + 0x9e3779b97f4a7c15ull)); }
        return h | 1ull;
    }
    const slot * find(const std::vector<slot> & tab, uint64_t key) const {
        for (size_t i = key & mask;; i = (i + 1) & mask) {
            const slot & s = tab[i];
            if (s.key == key || s.key == 0) { return s.key == key ? &s : nullptr; }
        }
    }
    void index(size_t end) {
        put(table, key_at(end), end);
        if (end >= 5) { put(table6, key6_at(end), end); }
    }
    void put(std::vector<slot> & tab, uint64_t key, size_t end) {
        size_t i = key & mask;
        while (tab[i].key != 0 && tab[i].key != key) { i = (i + 1) & mask; }
        slot & s = tab[i];
        s.key = key;
        for (int w = WAYS - 1; w > 0; --w) { s.pos[w] = s.pos[w - 1]; }
        s.pos[0] = (uint32_t) end;
        if (s.n < WAYS) { ++s.n; }
    }
    void push(int32_t t) {
        hist.push_back(t);
        if (hist.size() * 2 > table.size()) {   // at most half full: the table doubles and the history is indexed again
            build();
        } else if (hist.size() >= 3) {
            index(hist.size() - 1);
        }
    }
    void build() {
        size_t cap = 1024;
        while (cap < hist.size() * 4) { cap <<= 1; }
        table.assign(cap, slot{});
        table6.assign(cap, slot{});
        mask = cap - 1;
        for (size_t e = 2; e < hist.size(); ++e) { index(e); }
    }
};
