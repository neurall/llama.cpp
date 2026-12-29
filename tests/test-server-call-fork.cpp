// the tokens of one decode call when several users are served (tools/server/server-call-fork.h): a long prompt alone, answers and short prompts together
#include "../tools/server/server-call-fork.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <random>

struct tok { int32_t id_slot; };

static std::vector<tok> runs(std::initializer_list<std::pair<int, int>> r) {
    std::vector<tok> v;
    for (const auto & [slot, n] : r) { v.insert(v.end(), n, tok{ slot }); }
    return v;
}
static std::vector<int32_t> calls(const std::vector<tok> & v, int32_t n_batch, bool together = false) {
    std::vector<int32_t> c;
    for (int32_t off = 0; off < (int32_t) v.size(); off += c.back()) { c.push_back(server_call_len_fork(v, off, n_batch, together)); assert(c.back() > 0 && c.back() <= n_batch); }
    return c;
}

int main() {
    using V = std::vector<int32_t>;
    assert(calls(runs({ { 0, 1 } }), 2048) == V{ 1 });                                        // one user's answer
    assert(calls(runs({ { 0, 14000 } }), 16384) == V{ 14000 });                               // one user's prompt: as before
    assert(calls(runs({ { 0, 1 }, { 1, 1 }, { 2, 1 } }), 2048) == V{ 3 });                    // three answers in one pass
    assert(calls(runs({ { 0, 1 }, { 1, 9000 } }), 16384) == (V{ 1, 9000 }));                  // an answer beside a long prompt
    assert(calls(runs({ { 0, 1 }, { 1, 9000 }, { 2, 7383 } }), 16384) == (V{ 1, 9000, 7383 }));   // and a second one
    assert(calls(runs({ { 0, 1 }, { 1, 4 } }), 16384) == V{ 5 });                             // the last tokens of a prompt ride with the answers
    assert(calls(runs({ { 0, 1 }, { 1, 200 }, { 2, 300 }, { 3, 5000 }, { 4, 100 } }), 16384) == (V{ 501, 5000, 100 }));   // short prompts share a call
    assert(calls(runs({ { 0, 1 }, { 1, 3000 } }), 2048) == (V{ 1, 2048, 952 }));              // a batch cut in half after a refusal: pieces of the same prompt
    assert(calls(runs({ { 0, 9 }, { 1, 1023 } }), 2048) == V{ 1032 });
    // the pipeline over several cards: long prompts share a call, never with answers
    assert(calls(runs({ { 0, 13742 }, { 1, 13742 } }), 32768, true) == V{ 27484 });
    assert(calls(runs({ { 0, 1 }, { 1, 9000 }, { 2, 7000 }, { 3, 1 } }), 32768, true) == (V{ 1, 16000, 1 }));
    assert(calls(runs({ { 0, 9000 }, { 1, 9000 } }), 16384, true) == (V{ 16384, 1616 }));   // the batch's limit cuts the second
    assert(calls(runs({ { 0, 1 }, { 1, 300 } }), 2048, true) == V{ 301 });
    // every token once, a long run never shares a call
    std::mt19937 rnd(7);
    for (int t = 0; t < 2000; ++t) {
        std::vector<tok> v;
        for (int s = 0, n = 1 + rnd() % 8; s < n; ++s) { v.insert(v.end(), rnd() % 3 ? 1 + rnd() % 5 : 1 + rnd() % 6000, tok{ s }); }
        const int32_t nb = 256 << (rnd() % 7);
        int32_t off = 0;
        for (const int32_t c : calls(v, nb)) {
            const bool mixed = v[off].id_slot != v[off + c - 1].id_slot;
            if (mixed) {
                for (int32_t i = off, j; i < off + c; i = j) { for (j = i; j < (int32_t) v.size() && v[j].id_slot == v[i].id_slot; ++j) {} assert(j - i < k_server_long_run_fork); }
            }
            off += c;
        }
        assert(off == (int32_t) v.size());
    }
    printf("ok\n");
}
