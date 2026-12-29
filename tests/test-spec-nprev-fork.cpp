// the nprev lookup draft (common/spec-nprev-fork.h): its proposals against a search of the whole history, and the cases the index must get right
#undef NDEBUG   // a release build keeps the asserts
#include "../common/spec-nprev-fork.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
static int unbuf = (setvbuf(stdout, nullptr, _IONBF, 0), 0);

// the same rule by a search of the whole history: the WAYS newest earlier places the last 24 tokens ended at, then those of the last 12, six and three;
// the longest match, the first found of equals (the cursor is off here, it has its own case)
static int brute(const std::vector<int32_t> & h0, int32_t id_last, int min_match, int max_match, int max_k, int32_t * out, int * match) {
    std::vector<int32_t> h = h0; h.push_back(id_last);
    const size_t cur = h.size() - 1;
    *match = 0;
    if (h0.size() < 3) { return 0; }
    int best_len = 0; size_t best_end = 0;
    const auto eval = [&](size_t p) {
        int len = 0;
        while (len < max_match && len <= (int) p && h[p - len] == h[cur - len]) { ++len; }
        if (len > best_len) { best_len = len; best_end = p; }
    };
    for (int n : { 24, 12, 6, 3 }) {
        if (cur < (size_t) n - 1) { continue; }
        int ways = 0;
        for (size_t p = cur; p-- > (size_t) n - 1 && ways < spec_nprev_fork::WAYS;) {
            bool same = true;
            for (int i = 0; i < n && same; ++i) { same = h[p - i] == h[cur - i]; }
            if (same) { ++ways; eval(p); }
        }
    }
    if (best_len < min_match) { return 0; }
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) { out[k++] = h[q]; }
    *match = best_len;
    return k;
}

int main() {
    int32_t out[16]; int m = 0;
    {   // the store keeps a passage it holds already once; what is new around it stays, and a copy over the edge of the dropped part is still found
        std::mt19937 rng(5);
        std::vector<int32_t> file(20000);
        for (auto & x : file) { x = (int32_t) (rng() % 50000); }
        spec_nprev_fork st, old; st.older = &old;
        st.add(file.data(), file.size());
        const size_t one = st.hist.size();
        for (int r = 0; r < 10; ++r) { st.add(file.data(), file.size()); }
        assert(st.hist.size() == one);                      // ten more times the same: nothing stored
        std::vector<int32_t> ed(file.begin(), file.begin() + 9000);   // one edit in the middle, a new question at the end
        for (int i = 0; i < 30; ++i) { ed.push_back(60000 + i); }
        ed.insert(ed.end(), file.begin() + 9000, file.end());
        for (int i = 0; i < 40; ++i) { ed.push_back(70000 + i); }
        st.add(ed.data(), ed.size());
        printf("dedupe: %zu tokens for the file, %zu more for its edited copy of %zu\n", one, st.hist.size() - one, ed.size());
        assert(st.hist.size() - one < 400);
        for (size_t at : { (size_t) 100, (size_t) 8990, (size_t) 9010, (size_t) 9035, (size_t) 15000, ed.size() - 45 }) {   // every place of the edited copy is found again, matched as long as before
            spec_nprev_fork s; s.others = { &st, &old };
            const std::vector<int32_t> q(ed.begin() + (at > 64 ? at - 64 : 0), ed.begin() + at);
            s.sync(q.data(), q.size());
            const int k = s.propose(ed[at], 4, out, &m);
            assert(k == 4 && m == 64 && std::equal(out, out + 4, ed.begin() + at + 1));
        }
        std::vector<int32_t> fill(spec_nprev_fork::KEEP / 2 - 1000);   // the file ages into the older half: seen again, it is stored again
        for (auto & x : fill) { x = (int32_t) (rng() % 50000); }
        st.add(fill.data(), fill.size());
        const size_t was = st.hist.size();
        st.add(file.data(), file.size());
        assert(st.hist.size() != was && std::search(st.hist.begin(), st.hist.end(), file.begin(), file.begin() + 200) != st.hist.end());
        const auto t0 = std::chrono::steady_clock::now();   // the cost of a text of 150k new tokens
        std::vector<int32_t> big(150000);
        for (auto & x : big) { x = (int32_t) (rng() % 50000); }
        const auto same = st.without_known(big.data(), big.size());
        printf("dedupe: 150k new tokens looked up in %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        assert(same == big);
    }
    {   // the store of earlier requests goes through a file: a new server copies from it; another tokenizer's file and a cut file give nothing
        const std::string path = (std::filesystem::temp_directory_path() / ("spec-copy-test-" + std::to_string(std::random_device{}()) + ".bin")).string();
        std::vector<int32_t> a, b;
        for (int i = 0; i < 1000; ++i) { a.push_back(100 + i); b.push_back(5000 + i); }
        spec_nprev_fork none;
        assert(spec_nprev_load_fork(path, 7, 9000, none) == 0);   // no file yet
        assert(spec_nprev_save_fork(path, 7, { &a, &b }) == 2000);
        spec_nprev_fork store, older, s;
        store.older = &older;
        assert(spec_nprev_load_fork(path, 7, 9000, store) == 2000);
        s.others = { &store, &older };
        const std::vector<int32_t> t = { 1, 2, 5500, 5501, 5502 };
        s.sync(t.data(), t.size());
        const int k = s.propose(5503, 4, out, &m);
        printf("file: %d tokens (%d ...), match %d\n", k, out[0], m);
        assert(k == 4 && out[0] == 5504 && out[3] == 5507 && m == 4);
        spec_nprev_fork e;
        assert(spec_nprev_load_fork(path, 8, 9000, e) == -1 && e.hist.empty());   // another tokenizer
        assert(spec_nprev_load_fork(path, 7, 5100, e) == -1 && e.hist.empty());   // a token past the vocabulary
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 2);
        assert(spec_nprev_load_fork(path, 7, 9000, e) == -1 && e.hist.empty());
        std::filesystem::remove(path);
    }
    {   // a passage of the prompt comes again: its next tokens are proposed, the match is as long as the copy
        spec_nprev_fork s;
        const std::vector<int32_t> t = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 3, 4, 5 };
        s.sync(t.data(), t.size());
        const int k = s.propose(6, 3, out, &m);
        printf("copy: %d tokens (%d %d %d), match %d\n", k, out[0], out[1], out[2], m);
        assert(k == 3 && out[0] == 7 && out[1] == 8 && out[2] == 9 && m == 4);
        assert(s.hist.size() == t.size());   // the sampled token was not kept
    }
    {   // the longer match wins over the newer one; equals keep the newer
        spec_nprev_fork s;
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
        spec_nprev_fork s; s.configure(5, 64);
        const std::vector<int32_t> t = { 1, 2, 3, 4, 9, 9, 9, 7, 2, 3 };
        s.sync(t.data(), t.size());
        assert(s.propose(4, 4, out, &m) == 0 && m == 0);
    }
    {   // a text that repeats with period 2: the proposal runs into the end itself
        spec_nprev_fork s;
        const std::vector<int32_t> t = { 5, 6, 5, 6, 5 };
        s.sync(t.data(), t.size());
        const int k = s.propose(6, 4, out, &m);
        printf("period 2: %d tokens (%d %d ...), match %d\n", k, out[0], out[1], m);
        assert(k == 2 && out[0] == 5 && out[1] == 6 && m == 4);
    }
    {   // the history is cut and goes on with other tokens: nothing of the dropped part is proposed or read
        spec_nprev_fork s;
        std::vector<int32_t> t = { 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 90, 91, 92, 93 };
        s.sync(t.data(), t.size());
        t.resize(8); for (int x : { 20, 21, 22, 1, 2, 3 }) { t.push_back(x); }
        s.sync(t.data(), t.size());
        const int k = s.propose(4, 4, out, &m);
        printf("after a cut: %d tokens (%d ...), match %d\n", k, out[0], m);
        assert(k == 4 && out[0] == 5 && m == 4);
    }
    {   // more than WAYS newer places match six tokens of the end but not seven: the indexes miss the long copy, the cursor of the copy the last
        // proposal followed still finds it
        std::vector<int32_t> t;
        for (int i = 1; i <= 20; ++i) { t.push_back(i); }
        for (int d = 0; d <= spec_nprev_fork::WAYS; ++d) { for (int x : { 100 + d, 2, 3, 4, 5, 6, 7, 80 + d }) { t.push_back(x); } }
        t.push_back(1); t.push_back(2);
        for (bool cursor : { false, true }) {
            spec_nprev_fork s; s.cursor_on = cursor;
            std::vector<int32_t> u = t;
            s.sync(u.data(), u.size());
            int k = s.propose(3, 1, out, &m);
            assert(k == 1 && out[0] == 4 && m == 3);   // only the start has 1 2 3
            for (int x : { 3, 4, 5, 6 }) { u.push_back(x); }
            s.sync(u.data(), u.size());
            k = s.propose(7, 1, out, &m);
            printf("cursor %s: follower %d, match %d\n", cursor ? "on" : "off", out[0], m);
            assert(cursor ? (k == 1 && out[0] == 8 && m == 7) : (k == 1 && out[0] == 80 + spec_nprev_fork::WAYS && m == 6));
        }
    }
    {   // the vote: one short copy drafts one token (0.45, then 0.45^2 < 0.35); a long copy drafts on; three short copies outvote one longer one
        spec_nprev_fork s; s.vote = true;
        std::vector<int32_t> t = { 1, 2, 3, 40, 41, 42, 9, 9, 1, 2 };
        s.sync(t.data(), t.size());
        int k = s.propose(3, 4, out, &m);
        printf("vote cold, one short copy: %d tokens\n", k);
        assert(k == 0);   // cold: a 3-token copy is not trusted
        s.heat = 1.0;
        k = s.propose(3, 4, out, &m);
        printf("vote, one short copy: %d tokens (%d), match %d\n", k, out[0], m);
        assert(k == 1 && out[0] == 40 && m == 3);
        for (int i = 0; i < 40; ++i) { s.propose(3, 1, out, &m); s.observe(1, 1); }   // its drafts were all taken: the trust of 3-token matches grows
        k = s.propose(3, 4, out, &m);
        printf("vote, after 40 accepted drafts: %d tokens, trust %.2f\n", k, s.trust[0]);
        assert(k >= 3);
        std::vector<int32_t> u;
        for (int i = 0; i < 30; ++i) { u.push_back(200 + i); }
        u.push_back(7); for (int i = 0; i < 29; ++i) { u.push_back(200 + i); }
        spec_nprev_fork l; l.vote = true;   // cold: a 30-token copy counts
        l.sync(u.data(), u.size());
        k = l.propose(229, 8, out, &m);
        printf("vote, long copy: %d tokens (%d ...), match %d\n", k, out[0], m);
        assert(k == 8 && out[0] == 7 && out[1] == 200);   // trust 0.9 for a 30-token match: 0.9^8 = 0.43 stays above the floor
        std::vector<int32_t> v = { 5, 6, 1, 2, 3, 4, 50, 8, 1, 2, 3, 60, 8, 1, 2, 3, 60, 8, 1, 2, 3, 60, 8, 5, 6, 1, 2 };
        spec_nprev_fork w; w.vote = true; w.heat = 1.0; w.floor_p = 0.2;
        w.sync(v.data(), v.size());
        k = w.propose(3, 1, out, &m);
        printf("vote hot, three short against one longer: %d (match %d)\n", out[0], m);
        assert(k == 1 && out[0] == 4 && m == 5);   // two tokens longer: each short copy weighs 1/64
        std::vector<int32_t> v2 = { 7, 1, 2, 3, 60, 8, 1, 2, 3, 61, 8, 1, 2, 3, 62, 8, 9, 1, 2 };
        spec_nprev_fork x; x.vote = true; x.heat = 1.0;
        x.sync(v2.data(), v2.size());
        assert(x.propose(3, 1, out, &m) == 0);   // three equal short copies that disagree: 0.45 x 1/3 < 0.35, no draft
    }
    {   // reach: a 7-token copy at the start, then its last six tokens come again WAYS + 2 times with other neighbours. Cold reads the WAYS newest places of the
        // six tokens (all short); hot reads all 16 and finds the start
        std::vector<int32_t> t = { 1, 2, 3, 4, 5, 6, 7, 8 };
        for (int d = 0; d < spec_nprev_fork::WAYS + 2; ++d) { for (int x : { 300 + d, 2, 3, 4, 5, 6, 7, 400 + d }) { t.push_back(x); } }
        t.push_back(1); t.push_back(2); t.push_back(3); t.push_back(4); t.push_back(5); t.push_back(6);
        for (double h : { 0.0, 1.0 }) {
            spec_nprev_fork s; s.vote = true; s.heat = h; s.cursor_on = false; s.floor_p = 0.2;   // WAYS + 2 short copies against the long one
            s.sync(t.data(), t.size());
            const int k = s.propose(7, 1, out, &m);
            printf("reach, %s: %d tokens (%d), match %d\n", h > 0 ? "hot" : "cold", k, k ? out[0] : -1, m);
            if (h > 0) { assert(k == 1 && out[0] == 8 && m == 7); }
            else       { assert(k == 0 || out[0] != 8); }
        }
    }
    for (int len : { 13, 30 }) {   // a long copy at the start, then its last tokens come again 40 times with other neighbours: more than the three- and six-token places hold
        std::vector<int32_t> t;
        for (int i = 1; i <= len + 1; ++i) { t.push_back(i); }
        for (int d = 0; d < 40; ++d) { t.push_back(300 + d); for (int i = len - 7; i <= len; ++i) { t.push_back(i); } t.push_back(400 + d); }
        for (int i = 1; i < len; ++i) { t.push_back(i); }
        spec_nprev_fork s; s.cursor_on = false;
        s.sync(t.data(), t.size());
        const int k = s.propose(len, 1, out, &m);
        printf("a copy of %d tokens behind 40 short ones: next %d, match %d\n", len, k ? out[0] : -1, m);
        assert(k == 1 && out[0] == len + 1 && m == len);
    }
    {   // text of earlier requests: a new request drops it, a copy of it is still found; so is the text of another slot; pieces do not run into each other
        spec_nprev_fork past, older, a, b;
        past.older = &older;
        for (auto * x : { &a, &b }) { x->past = &past; x->others.push_back(&past); x->others.push_back(&older); }
        a.others.push_back(&b); b.others.push_back(&a);
        std::vector<int32_t> r1, r2 = { 1, 2, 3, 900, 901, 902, 903 };
        for (int i = 1; i <= 40; ++i) { r1.push_back(i); }
        a.sync(r1.data(), r1.size());
        a.sync(r2.data(), r2.size());   // the next request shares three tokens with the first
        for (int i = 20; i < 26; ++i) { r2.push_back(i); }
        a.sync(r2.data(), r2.size());
        int k = a.propose(26, 16, out, &m);
        printf("a copy from an earlier request: %d tokens (%d ...), match %d\n", k, k ? out[0] : -1, m);
        assert(k == 14 && out[0] == 27 && out[13] == 40 && m == 7);   // stops at the end of that request's text
        std::vector<int32_t> r3 = { 700, 701, 900, 901 };
        b.sync(r3.data(), r3.size());
        k = b.propose(902, 4, out, &m);
        assert(k == 4 && out[0] == 903 && out[1] == 20 && m == 3);   // from slot a's own text
        std::vector<int32_t> big(spec_nprev_fork::KEEP / 7, 5);
        double worst = 0.0, all = 0.0;
        for (int i = 0; i < 9; ++i) { for (size_t j = 0; j < big.size(); ++j) { big[j] = 1000 + (int) j * 7 + i; } const auto t0 = std::chrono::steady_clock::now(); past.add(big.data(), big.size()); const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            worst = std::max(worst, ms); all += ms; assert(past.hist.size() + older.hist.size() <= spec_nprev_fork::KEEP); }
        const auto mb = [](const spec_nprev_fork & x) { return (x.hist.capacity() * 4 + (x.table.size() + 3 * x.tlong[0].size()) * sizeof(spec_nprev_fork::slot)) / 1e6; };
        printf("store: %zu + %zu tokens, %.0f MB, %zu tokens added in %.0f ms on average, %.0f ms at most\n", past.hist.size(), older.hist.size(), mb(past) + mb(older), big.size(), all / 9, worst);
        assert(past.hist.size() + older.hist.size() > spec_nprev_fork::KEEP / 2);
        std::vector<int32_t> r4 = { 50, 1000 + 70 + 8, 1000 + 77 + 8, 1000 + 84 + 8 };
        b.sync(r4.data(), r4.size());
        k = b.propose(1000 + 91 + 8, 2, out, &m);
        assert(k == 2 && out[0] == 1000 + 98 + 8 && m == 4);   // the newest piece is still there after the store dropped its oldest half
        spec_nprev_fork c;   // no store: as before
        c.sync(r1.data(), r1.size()); c.sync(r2.data(), r2.size());
        assert(c.propose(26, 16, out, &m) == 0);
    }
    // copying rested from token 99 of the first answer on: the text goes in at the request's end all the same (common_speculative_remember_fork), so the
    // same answer again is copied to its end and not only to token 99
    for (const bool remembered : { false, true }) {
        spec_nprev_fork past, older, x;
        past.older = &older; x.past = &past; x.others = { &past, &older };
        std::vector<int32_t> prompt, answer;
        for (int i = 0; i < 1000; ++i) { prompt.push_back(10000 + i); }
        for (int i = 0; i < 480; ++i) { answer.push_back(20000 + i); }
        auto t = prompt;
        t.insert(t.end(), answer.begin(), answer.begin() + 99);
        x.sync(t.data(), t.size());
        t.insert(t.end(), answer.begin() + 99, answer.end());
        if (remembered) { x.sync(t.data(), t.size()); }
        auto t2 = prompt;   // the next request: the same prompt, the same answer
        x.sync(t2.data(), t2.size());
        int copied = 0;
        for (int i = 0; i < 479; ++i) {
            x.sync(t2.data(), t2.size());
            copied += x.propose(answer[i], 1, out, &m) == 1 && out[0] == answer[i + 1];
            t2.push_back(answer[i]);
        }
        printf("the same answer again, text %s at rest: %d of 479 tokens copied\n", remembered ? "kept" : "lost", copied);
        assert(remembered ? copied >= 470 : copied < 99);
    }
    // random texts of few distinct tokens (many repeats), grown token by token with cuts now and then: every proposal equals the search of the whole history
    std::mt19937 rng(7);
    long n_prop = 0, n_tok = 0;
    for (int alpha : { 3, 8, 40 }) {
        spec_nprev_fork s; s.configure(3, 12); s.cursor_on = false;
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
        spec_nprev_fork s;
        std::vector<int32_t> t;
        for (int i = 0; i < 200000; ++i) { t.push_back((int32_t) (rng() % 100000)); }
        for (int i = 0; i < 10; ++i) { t.push_back(t[100 + i]); }
        s.sync(t.data(), t.size());
        const int k = s.propose(t[110], 7, out, &m);
        printf("200k tokens: %d tokens, match %d, table %zu slots\n", k, m, s.table.size());
        assert(k == 7 && out[0] == t[111] && m == 11);
        // a chat turn: the last 1000 tokens go, others come. The index holds none of the dropped ones, and the request does not wait for a rebuild
        std::vector<int32_t> u(t.begin(), t.end() - 1000);
        const std::vector<int32_t> gone(t.end() - 1000, t.end() - 900);
        for (int i = 0; i < 300; ++i) { u.push_back(200000 + i); }
        for (int i = 0; i < 8; ++i) { u.push_back(gone[i]); }
        const auto t0 = std::chrono::steady_clock::now();
        s.sync(u.data(), u.size());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const int kg = s.propose(gone[8], 7, out, &m);
        for (int i = 0; i < 6; ++i) { u.push_back(200100 + i); }
        s.sync(u.data(), u.size());
        const int kn = s.propose(200106, 4, out, &m);
        printf("a chat turn at 200k tokens: %.1f ms, dropped text proposed: %d tokens, new text: %d (%d), match %d\n", ms, kg, kn, out[0], m);
        assert(kg == 0 && kn == 4 && out[0] == 200107 && m == 7 && ms < 60.0);
    }
    {   // one server, many requests: the same prompt, each time another answer. What an answer leaves in the index when it is taken out counts as full: the
        // fifth request searched a free slot for ever (Inkling, 2026-12-23)
        spec_nprev_fork s;
        std::vector<int32_t> u;
        for (int i = 0; i < 4400; ++i) { u.push_back((int32_t) (rng() % 100000)); }
        const std::vector<int32_t> prompt = u;
        for (int r = 0; r < 200; ++r) {
            u = prompt;
            for (int i = 0; i < 1000; ++i) { u.push_back(100000 + (int32_t) (rng() % 100000)); if (i % 10 == 0) { s.sync(u.data(), u.size()); } }
            s.sync(u.data(), u.size());
            size_t used = 0;
            for (const auto & x : s.table) { used += x.key != 0; }
            assert(used * 4 <= s.table.size() * 3 + 4 && s.table.size() <= 16384);
            assert(s.propose(prompt[100], 4, out, &m) == 0 || m >= 3);
        }
        u.insert(u.end(), prompt.begin() + 50, prompt.begin() + 80);
        s.sync(u.data(), u.size());
        const int k = s.propose(prompt[80], 4, out, &m);
        printf("200 requests on one prompt: table %zu slots, copy of the prompt found: %d tokens, match %d\n", s.table.size(), k, m);
        assert(k == 4 && out[0] == prompt[81] && m == 31);
    }
    printf("ok\n");
    return 0;
}
