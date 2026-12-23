// fork: the context sizes tried for a request longer than the context (common/ctx-grow-fork.h)
#undef NDEBUG   // a release build keeps the asserts
#include <cassert>
#include <cstdio>

#include "../common/ctx-grow-fork.h"

int main() {
    using v = std::vector<uint32_t>;
    // Glimmer on an 8 GB card, 2026-12-22: context 4096, prompt of 12685 tokens + 1024: the old rule cut the prompt to 3071 tokens
    assert(ctx_grow_steps_fork(4096, 12685 + 1024 + 1, 1048576) == (v{ 13824 }));
    // an answer without a limit that reached 3900 of 4096 tokens: doubled; near the model's maximum: up to it, then nothing more
    assert(ctx_grow_steps_fork(4096, 3900 + CTX_GROW_ANSWER_FORK + 1, 1048576, 3900 + 2 * CTX_GROW_NEAR_FORK).front() == 8192);
    assert(ctx_grow_steps_fork(4096, 3900 + CTX_GROW_ANSWER_FORK + 1, 5000, 3900 + 2 * CTX_GROW_NEAR_FORK).front() == 5000);
    assert(ctx_grow_steps_fork(5000, 4900 + CTX_GROW_ANSWER_FORK + 1, 5000, 4900 + 2 * CTX_GROW_NEAR_FORK).empty());
    assert(ctx_grow_steps_fork(4096, 5000, 1048576) == (v{ 8192, 5120 }));   // doubled, else just enough
    assert(ctx_grow_steps_fork(4096, 12685 + 4096 + 1, 1048576, 12685 + 256 + 1) == (v{ 16896, 13056 }));   // no limit asked: prompt + 4k, else a short answer
    assert(ctx_grow_steps_fork(4096, 1000 + 4096 + 1, 1048576, 1000 + 256 + 1) == (v{ 8192, 5120 }));       // the short answer fits already: no third step
    assert(ctx_grow_steps_fork(4096, 4096, 1048576).empty());                // fits
    assert(ctx_grow_steps_fork(4096, 9000, 4096).empty());                   // at the model's maximum or -ccap
    assert(ctx_grow_steps_fork(4096, 9000, 6000) == (v{ 6000 }));            // never past the cap: the server cuts what is still too long
    assert(ctx_grow_steps_fork(1u << 31, 1ull << 33, UINT32_MAX).back() == UINT32_MAX);   // no overflow
    printf("ok\n");
}
