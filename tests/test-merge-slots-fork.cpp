// Unit test of the merges inside a recorded token (ggml/src/ggml-cuda/merge-slots-fork.h, the cut of its chunks in chunk-ramp-fork.h). No GPU: every order in which two
// cards can take their steps is walked.
#include "../ggml/src/ggml-cuda/chunk-ramp-fork.h"
#include "../ggml/src/ggml-cuda/merge-slots-fork.h"

#include <climits>
#include <cstdio>
#include <set>
#include <tuple>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

struct state {
    int t[2]  = { 0, 0 };                      // the merge each card is at, from the first one's number
    int pc[2] = { 0, 0 };                      // 0: writes its data, 1: raises its word, 2: waits for the other's, 3: reads the other's data
    int word[2] = { -1, -1 };
    int slot[2][2] = { { -1, -1 }, { -1, -1 } };   // which merge's data lies there
    std::vector<int> key() const { return { t[0], t[1], pc[0], pc[1], word[0], word[1], slot[0][0], slot[0][1], slot[1][0], slot[1][1] }; }
};
struct verdict { int stuck = 0, wrong = 0, done = 0; };

// all orders of the two cards' steps over n merges, the first with number `first` (a count that wraps)
static verdict walk(int n, int first, int n_slots, bool equal) {
    verdict v;
    std::set<std::vector<int>> seen;
    std::vector<state> todo(1);
    while (!todo.empty()) {
        state s = todo.back(); todo.pop_back();
        if (!seen.insert(s.key()).second) { continue; }
        if (s.t[0] == n && s.t[1] == n) { ++v.done; continue; }
        bool moved = false;
        for (int c = 0; c < 2; ++c) {
            if (s.t[c] == n) { continue; }
            const int  num = (int) ((unsigned) first + (unsigned) s.t[c]);
            const int  at  = n_slots == 2 ? ggml_cuda_merge_slot(num) : 0;
            const int  o   = 1 - c;
            const int  seen_word = (int) ((unsigned) first + (unsigned) s.word[o]);
            state x = s;
            if (s.pc[c] == 0) { x.slot[c][at] = s.t[c]; x.pc[c] = 1; }
            else if (s.pc[c] == 1) { x.word[c] = s.t[c]; x.pc[c] = 2; }
            else if (s.pc[c] == 2) {
                if (equal ? seen_word != num : !ggml_cuda_merge_there(seen_word, num)) { continue; }
                x.pc[c] = 3;
            } else {
                if (s.slot[o][at] != s.t[c]) { ++v.wrong; continue; }
                x.pc[c] = 0; x.t[c]++;
            }
            moved = true;
            todo.push_back(x);
        }
        if (!moved) { ++v.stuck; }
    }
    return v;
}

int main() {
    for (int first : { 1, 2, INT_MAX - 2 }) {   // the count wraps after 2^31 merges (about 4 days of answers without a pause)
        const verdict v = walk(6, first, 2, false);
        CHECK(v.done > 0 && v.stuck == 0 && v.wrong == 0);
    }
    // the per-call merge's rule ("equal") with one word for all merges: a card that looks late waits for ever
    CHECK(walk(6, 1, 2, true).stuck > 0);
    // one slot: a card reads the next merge's data
    { const verdict v = walk(6, 1, 1, false); CHECK(v.wrong > 0); }

    // the chunks end where a piece ends, take every piece once and grow with the ramp
    const std::vector<int> pieces(121, 22);   // Gemma 4 31B halved: 121 merges a token
    const std::vector<int> cuts = ggml_cuda_ramp_cuts(pieces, 64, 512);
    CHECK(!cuts.empty() && cuts.back() == (int) pieces.size());
    CHECK(cuts[0] == 3);            // 66 nodes, the first end at or behind 64
    for (size_t k = 1; k < cuts.size(); ++k) { CHECK(cuts[k] > cuts[k - 1] && (cuts[k] - cuts[k - 1]) * 22 < 512 + 22); }
    CHECK(cuts.size() < 12);
    CHECK((ggml_cuda_ramp_cuts({ 900, 10, 900 }, 64, 512) == std::vector<int>{ 1, 3 }));      // a piece longer than a chunk stays whole
    CHECK((ggml_cuda_ramp_cuts({ 5, 5, 5 }, 64, 512) == std::vector<int>{ 3 }));
    CHECK((ggml_cuda_ramp_cuts({ 5, 5, 5 }, 0, 0) == std::vector<int>{ 3 }));                  // no chunks: one
    if (g_fail) { fprintf(stderr, "%d failed\n", g_fail); return 1; }
    printf("ok: merges of a recorded token: every order of two cards, %zu chunks for 121 pieces\n", cuts.size());
    return 0;
}
