// the suffix lookup draft (common/spec-suffix-fork.h): its proposals against a search of the whole history, and the cases the index must get right
#include "../common/spec-suffix-fork.h"
#include <cassert>
#include <cstdio>
#include <random>
static int unbuf = (setvbuf(stdout, nullptr, _IONBF, 0), 0);

// the same rule by a search of the whole history: of the WAYS newest earlier places the last three tokens ended at, the longest match, the newest of equals
static int brute(const std::vector<int32_t> & h0, int32_t id_last, int min_match, int max_match, int max_k, int32_t * out, int * match) {
    std::vector<int32_t> h = h0; h.push_back(id_last);
    const size_t cur = h.size() - 1;
    *match = 0;
    if (h0.size() < 3) { return 0; }
    int best_len = 0, ways = 0; size_t best_end = 0;
    for (size_t p = cur; p-- > 2 && ways < spec_suffix_fork::WAYS;) {
        if (h[p] != h[cur] || h[p - 1] != h[cur - 1] || h[p - 2] != h[cur - 2]) { continue; }
        ++ways;
        int len = 0;
        while (len < max_match && len <= (int) p && h[p - len] == h[cur - len]) { ++len; }
        if (len > best_len) { best_len = len; best_end = p; }
    }
    if (best_len < min_match) { return 0; }
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) { out[k++] = h[q]; }
    *match = best_len;
    return k;
}

int main() {
    int32_t out[16]; int m = 0;
    {   // a passage of the prompt comes again: its next tokens are proposed, the match is as long as the copy
        spec_suffix_fork s;
        const std::vector<int32_t> t = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 3, 4, 5 };
        s.sync(t.data(), t.size());
        const int k = s.propose(6, 3, out, &m);
        printf("copy: %d tokens (%d %d %d), match %d\n", k, out[0], out[1], out[2], m);
        assert(k == 3 && out[0] == 7 && out[1] == 8 && out[2] == 9 && m == 4);
        assert(s.hist.size() == t.size());   // the sampled token was not kept
    }
    {   // the longer match wins over the newer one; equals keep the newer
        spec_suffix_fork s;
        const std::vector<int32_t> t = { 9, 8, 1, 2, 3, 70, 0, 0, 5, 1, 2, 3, 71, 0, 0, 9, 8, 1, 2 };
        s.sync(t.data(), t.size());
        int k = s.propose(3, 1, out, &m);
        printf("longest: follower %d, match %d\n", out[0], m);
        assert(k == 1 && out[0] == 70 && m == 5);
        const std::vector<int32_t> u = { 1, 2, 3, 70, 9, 1, 2, 3, 71, 8, 1, 2 };
        s.sync(u.data(), u.size());
        k = s.propose(3, 1, out, &m);
        printf("equals: follower %d, match %d\n", out[0], m);
        assert(k == 1 && out[0] == 71 && m == 3);
    }
    {   // a match shorter than asked proposes nothing
        spec_suffix_fork s; s.configure(5, 64);
        const std::vector<int32_t> t = { 1, 2, 3, 4, 9, 9, 9, 7, 2, 3 };
        s.sync(t.data(), t.size());
        assert(s.propose(4, 4, out, &m) == 0 && m == 0);
    }
    {   // a text that repeats with period 2: the proposal runs into the end itself
        spec_suffix_fork s;
        const std::vector<int32_t> t = { 5, 6, 5, 6, 5 };
        s.sync(t.data(), t.size());
        const int k = s.propose(6, 4, out, &m);
        printf("period 2: %d tokens (%d %d ...), match %d\n", k, out[0], out[1], m);
        assert(k == 2 && out[0] == 5 && out[1] == 6 && m == 4);
    }
    {   // the history is cut and goes on with other tokens: nothing of the dropped part is proposed or read
        spec_suffix_fork s;
        std::vector<int32_t> t = { 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 90, 91, 92, 93 };
        s.sync(t.data(), t.size());
        t.resize(8); for (int x : { 20, 21, 22, 1, 2, 3 }) { t.push_back(x); }
        s.sync(t.data(), t.size());
        const int k = s.propose(4, 4, out, &m);
        printf("after a cut: %d tokens (%d ...), match %d\n", k, out[0], m);
        assert(k == 4 && out[0] == 5 && m == 4);
    }
    // random texts of few distinct tokens (many repeats), grown token by token with cuts now and then: every proposal equals the search of the whole history
    std::mt19937 rng(7);
    long n_prop = 0, n_tok = 0;
    for (int alpha : { 3, 8, 40 }) {
        spec_suffix_fork s; s.configure(3, 12);
        std::vector<int32_t> t;
        for (int i = 0; i < 6000; ++i) {
            if (i % 997 == 996) { t.resize(t.size() / 2); }
            // half of the time a copy of an earlier stretch, else a random token
            if (t.size() > 20 && rng() % 2) { const size_t from = rng() % (t.size() - 8); for (int j = 0; j < 6; ++j) { t.push_back(t[from + j]); } }
            else { t.push_back((int32_t) (rng() % alpha)); }
            s.sync(t.data(), t.size());
            const int32_t last = (int32_t) (rng() % alpha);
            int32_t a[8], b[8]; int ma = 0, mb = 0;
            const int ka = s.propose(last, 7, a, &ma), kb = brute(t, last, 3, 12, 7, b, &mb);
            assert(ka == kb && ma == mb);
            for (int j = 0; j < ka; ++j) { assert(a[j] == b[j]); }
            n_prop += ka > 0; n_tok += ka;
        }
    }
    printf("random texts: %ld proposals, %ld tokens, all equal to the search of the whole history\n", n_prop, n_tok);
    assert(n_prop > 1000);
    {   // a long history: the table grows, a copy of its start is still found
        spec_suffix_fork s;
        std::vector<int32_t> t;
        for (int i = 0; i < 200000; ++i) { t.push_back((int32_t) (rng() % 100000)); }
        for (int i = 0; i < 10; ++i) { t.push_back(t[100 + i]); }
        s.sync(t.data(), t.size());
        const int k = s.propose(t[110], 7, out, &m);
        printf("200k tokens: %d tokens, match %d, table %zu slots\n", k, m, s.table.size());
        assert(k == 7 && out[0] == t[111] && m == 11);
    }
    printf("ok\n");
    return 0;
}
