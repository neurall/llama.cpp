#undef NDEBUG   // a release build keeps the asserts
#include "../src/llama-recr-takeback-fork.h"
#include <cassert>
#include <cstdio>

int main() {
    // a verify pass of 6 kept 2 rows pending; the next 1-token pass was refused: find_slot had set rs_rep 2, rs_pend 0 (a 1-token pass keeps none)
    uint32_t pend = 0, max = 0;
    llama_recr_take_back_fork(pend, max, 2);
    assert(pend == 2 && max == 0);   // the retry replays the 2 rows written before (the old rule left 0: the 2 tokens never reached the state)
    // a refused 2-token pass after nothing pending: find_slot had set rs_rep 0, rs_pend 2 (rows never written)
    pend = 2; max = 1;
    llama_recr_take_back_fork(pend, max, 0);
    assert(pend == 0 && max == 0);   // the retry replays nothing (the old rule replayed 2 unwritten rows: NaN)
    // Qwen3.8 27B with copying (n_rs_seq 16): a 512-token prompt pass builds without the pending rows, unless something is pending, its state is not in
    // place (the first pass of a prompt clears it) or a rollback can take the whole pass back
    assert( llama_rs_plain_pass_fork(true,  512, 16, 0, true));
    assert(!llama_rs_plain_pass_fork(true,  512, 16, 3, true));
    assert(!llama_rs_plain_pass_fork(false, 512, 16, 0, true));
    assert(!llama_rs_plain_pass_fork(true,   17, 16, 0, true));
    assert( llama_rs_plain_pass_fork(true,   18, 16, 0, true));
    assert(!llama_rs_plain_pass_fork(true,    1, 16, 0, false));   // the default; --moe rs-plain-one=1 turns it on
    assert( llama_rs_plain_pass_fork(true,    1, 16, 0, true));    // a round without a copy: nothing to replay, nothing to keep
    assert(!llama_rs_plain_pass_fork(true,    1, 16, 2, true));    // after a copy held in part: two tokens to replay
    assert(!llama_rs_plain_pass_fork(true,    2, 16, 0, true));
    printf("test-recr-takeback-fork: ok\n");
    return 0;
}
