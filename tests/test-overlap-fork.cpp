// fork: ovl_pick (src/llama-overlap-fork.h). Build: g++ -std=c++17 -O1 -Isrc tests/test-overlap-fork.cpp
#undef NDEBUG   // a release build keeps the asserts
#include "llama-overlap-fork.h"
#include <cassert>
#include <cstdio>

int main() {
    {   // expert 0 hot in both, 1 prompt only, 2 decode only, 3 both but decode share under half of prompt's
        const uint64_t p[6] = { 100, 100, 1, 80, 0, 0 };
        const uint64_t d[6] = { 100, 1, 100, 20, 0, 0 };
        auto s = ovl_pick(p, d, 6, 4, 8);
        assert(s.size() == 1 && s[0] == 0);
    }
    {   // order by the smaller share; cap cuts the tail
        const uint64_t p[4] = { 40, 30, 20, 10 };
        const uint64_t d[4] = { 30, 40, 10, 20 };
        auto s = ovl_pick(p, d, 4, 4, 2);
        assert(s.size() == 2 && s[0] == 0 && s[1] == 1);   // min shares 0.3, 0.3 (tie: lower id), then 0.1, 0.1
    }
    {   // outside the top k of either: out
        const uint64_t p[4] = { 50, 40, 9, 1 };
        const uint64_t d[4] = { 50, 1, 9, 40 };
        auto s = ovl_pick(p, d, 4, 2, 8);
        assert(s.size() == 1 && s[0] == 0);
    }
    {   // no decode counts: no set
        const uint64_t p[3] = { 5, 5, 5 }, d[3] = { 0, 0, 0 };
        assert(ovl_pick(p, d, 3, 3, 3).empty());
    }
    std::puts("test-overlap-fork: ok");
    return 0;
}
