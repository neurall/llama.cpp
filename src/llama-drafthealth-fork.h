#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

// fork: how many of a drafter's words the model kept, by their place in the draft. The model draft and the copies are counted apart: their sum hid a draft that
// never wrote a word behind the copies' share
struct draft_health_fork {
    static constexpr int N = 16;
    uint64_t rounds = 0, drafted = 0, held = 0;
    uint64_t asked_at[N] = {}, held_at[N] = {};

    void round(int n_draft, int n_held) {
        if (n_draft <= 0) { return; }
        rounds++;
        drafted += n_draft;
        held    += n_held;
        for (int i = 0; i < n_draft && i < N; ++i) { asked_at[i]++; held_at[i] += i < n_held; }
    }
    void add(const draft_health_fork & o) {
        rounds += o.rounds; drafted += o.drafted; held += o.held;
        for (int i = 0; i < N; ++i) { asked_at[i] += o.asked_at[i]; held_at[i] += o.held_at[i]; }
    }
    double share() const { return drafted ? (double) held / drafted : 0.0; }
    // of the rounds with a word at this place, the share that kept it and all before it (as the makers of drafts publish it)
    double share_at(int i) const { return asked_at[i] ? (double) held_at[i] / asked_at[i] : 0.0; }
    std::string text() const {
        if (!drafted) { return "no word drafted"; }
        char b[96];
        snprintf(b, sizeof(b), "%llu of %llu words kept (%.0f%%), by place", (unsigned long long) held, (unsigned long long) drafted, 100.0 * share());
        std::string s = b;
        for (int i = 0; i < N && asked_at[i]; ++i) { snprintf(b, sizeof(b), "%s %.0f%%", i ? "," : "", 100.0 * share_at(i)); s += b; }
        return s;
    }
};

// fork: the largest numbers in a draft's attention over one injection and one draft call. What is stored in 16 bits must stay under 65504
struct draft_att_max_fork {
    double q = 0, k = 0, v = 0, in = 0;   // largest absolute value: queries, keys, values, what the draft reads of the target
    double q_row = 0, k_row = 0;          // longest row of one head: no score is larger than their product
    uint64_t bad = 0, n = 0;              // values that are not finite; tensors read
    bool overflow() const { return bad > 0 || k > 65504.0 || v > 65504.0 || q_row * k_row > 65504.0; }
};
