// a model draft that rests while several users answer, and catches up later (common/spec-rest-fork.h): simulated answers, no GPU. Two drafts read the same texts: one after every
// round, one from what was kept while it rested. After each catch-up both must hold the same rows
#include "../common/spec-rest-fork.h"
#include <algorithm>
#include <cstdio>
#include <map>
#include <random>

static int fails = 0;
static void ok(bool c, const char * what) { if (!c) { if (fails++ < 10) { printf("FAIL: %s\n", what); } } }

using cell   = std::pair<int32_t, std::vector<float>>;   // token, state of the row before it
struct memory {                                          // a draft's memory of one user: positions without a gap, as the real one asks for
    std::map<int32_t, cell> at;
    bool read(int32_t pos, cell c) {
        if (!at.empty() && pos != at.rbegin()->first + 1) { return false; }
        at[pos] = std::move(c);
        return true;
    }
    void drop(int32_t from) { at.erase(at.lower_bound(from), at.end()); }
};
static std::vector<float> state_of(int32_t tok, int32_t pos, const std::vector<float> & before) {   // the main model's state: of the token, its place and all before it
    return { before[0] * 0.5f + (float) tok, before[1] * 0.25f + (float) pos };
}

struct sim {
    static constexpr int U = 3;
    std::mt19937 rnd;
    spec_rest_fork rest;
    bool resting = false;
    struct user { int32_t next = 0; std::vector<float> last = { 0.0f, 0.0f }; std::map<int32_t, std::vector<float>> h; memory every, kept; bool unknown = false; } us[U];
    int  most_rows = 0, catch_ups = 0, cuts = 0;
    explicit sim(int seed, size_t most) : rnd(seed) { rest.most = most; }
    int r(int n) { return (int) (rnd() % (unsigned) n); }

    void catch_up() {
        catch_ups += rest.any();
        ok(rest.out([&](size_t u, const std::deque<spec_rest_fork::row> & rows, bool empty_first) {
            most_rows = std::max(most_rows, (int) rows.size()); cuts += empty_first;
            if (empty_first) { us[u].kept.at.clear(); }
            us[u].unknown = empty_first && rows.empty();   // all that was kept is computed again: the draft starts at the next row, wherever that is
            for (const auto & x : rows) { if (!us[u].kept.read(x.pos, { x.id, x.h })) { return false; } }
            return true;
        }), "the kept rows go into the draft's memory without a gap");
        ok(!rest.any(), "nothing waits after a catch-up");
        same();
    }
    void same() {
        for (auto & u : us) {
            ok(u.every.at.size() == (size_t) u.next, "the draft that follows every round has read every row");
            if (u.kept.at.empty()) { ok(u.next == 0 || u.unknown, "a user who wrote is known to the draft that rested"); continue; }
            ok(u.kept.at.rbegin()->first == u.next - 1, "the draft that rested has read up to the last row");
            for (const auto & [pos, c] : u.kept.at) { ok(u.every.at.count(pos) && u.every.at[pos] == c, "both drafts hold the same token and state at a place"); }
        }
    }
    // one round: every user adds its last token and some guesses, the main model reads them, some guesses hold
    void round() {
        for (int i = 0; i < U; ++i) {
            auto & u = us[i];
            if (r(8) == 0) { continue; }   // this user waits
            const int guesses = r(3) ? 0 : r(6), held = guesses ? r(guesses + 1) : 0;
            const int32_t p0 = u.next;
            if (resting) { rest.from(i, p0); }
            std::vector<float> before = u.last;
            std::vector<std::vector<float>> h;
            for (int k = 0; k <= guesses; ++k) {
                const int32_t tok = r(50000);
                ok(u.every.read(p0 + k, { tok, before }), "the draft that follows reads without a gap");
                if (resting) { rest.add(i, tok, p0 + k, before.data(), before.size()); }
                else         { ok(u.kept.read(p0 + k, { tok, before }), "after a catch-up the draft follows every round again"); }
                h.push_back(before = state_of(tok, p0 + k, before));
            }
            rest.refused(i, resting ? guesses - held : 0);
            u.next = p0 + held + 1; u.last = h[held];
            for (int k = 0; k <= held; ++k) { u.h[p0 + k] = h[k]; }
            u.every.drop(u.next); u.kept.drop(u.next);   // the server takes the refused rows out of both models' memories
        }
    }
    // a user goes on from an earlier place of the text (a new request), or the last step is computed again
    void back(int i, bool catch_up_first) {
        auto & u = us[i];
        if (u.next == 0) { return; }
        if (catch_up_first) { catch_up(); }
        const int32_t p = catch_up_first ? r(u.next) : std::max(0, u.next - 1 - r(3));
        u.next = p; u.last = p > 0 ? u.h[p - 1] : std::vector<float>{ 0.0f, 0.0f };
        u.every.drop(p); u.kept.drop(p);
        u.unknown = u.unknown || u.kept.at.empty();   // back to before all the draft holds
        rest.from(i, p);
    }
};
int main() {
    int catch_ups = 0, cuts = 0;
    for (int seed = 0; seed < 300; ++seed) {
        sim s(seed, seed % 2 ? 512 : 20);
        for (int n = 0; n < 400; ++n) {
            if (s.r(40) == 0) { s.resting = !s.resting; if (!s.resting) { s.catch_up(); } }
            if (s.r(60) == 0) { s.back(s.r(sim::U), true); }
            if (s.r(90) == 0) { s.back(s.r(sim::U), false); }
            s.round();
        }
        s.catch_up();
        ok(s.most_rows <= (int) s.rest.most, "no more rows wait than one call of the draft takes");
        catch_ups += s.catch_ups; cuts += s.cuts;
    }
    ok(catch_ups > 1000 && cuts > 100, "the simulation met catch-ups and rows let go");
    printf("%s (%d catch-ups, %d of a user whose older rows were let go)\n", fails ? "FAILED" : "resting draft: all passed", catch_ups, cuts);
    return fails != 0;
}
