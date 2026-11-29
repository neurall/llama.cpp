// --moe hc-q8 decision (src/llama-hcq8-fork.h): pure.
//   clang++ -std=c++17 -I src tests/test-hcq8-fork.cpp -o test-hcq8-fork && ./test-hcq8-fork
#include "llama-hcq8-fork.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>
int main() {
    assert(llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", true, 320, false));
    assert(llama_hcq8_wanted_fork(true, "blk.47.hc_ffn_down.weight", true, 10240, false));
    assert(llama_hcq8_wanted_fork(true, "output_hc_up.weight", true, 320, false));
    assert(!llama_hcq8_wanted_fork(false, "blk.7.hc_attn_up.weight", true, 320, false));   // switch off
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", false, 320, false));   // not BF16
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", true, 320, true));     // host buffer
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_up.weight", true, 330, false));    // not whole blocks
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_inject.weight", true, 10240, false));
    assert(!llama_hcq8_wanted_fork(true, "blk.7.hc_attn_norm.weight", true, 2560, false));
    assert(!llama_hcq8_wanted_fork(true, "blk.7.xhc_attn_up.weight", true, 320, false));   // a longer name ending the same
    assert(!llama_hcq8_wanted_fork(true, "blk.7.ffn_gate_inp.weight", true, 2560, false));
    // --moe dense-q8 (2026-11-29): ERNIE 5.5's dense BF16 matrices; the hc rule alone took none of them
    assert(!llama_hcq8_wanted_fork(true, "blk.3.attn_q_b.weight", true, 1024, false));
    assert(llama_denseq8_wanted_fork(true, "blk.3.attn_q_b.weight", true, 1024, false));
    assert(llama_denseq8_wanted_fork(true, "blk.3.attn_output_a.weight", true, 4096, false));
    assert(llama_denseq8_wanted_fork(true, "blk.5.ffn_down_shexp.weight", true, 2048, false));
    assert(llama_denseq8_wanted_fork(true, "blk.0.ffn_up.weight", true, 4096, false));
    assert(llama_denseq8_wanted_fork(true, "output.weight", true, 4096, false));
    assert(!llama_denseq8_wanted_fork(true, "blk.3.ffn_gate_inp.weight", true, 4096, false));       // the router
    assert(!llama_denseq8_wanted_fork(true, "blk.3.ffn_up_exps.weight", true, 4096, false));        // experts
    assert(!llama_denseq8_wanted_fork(true, "blk.3.indexer.attn_q_b.weight", true, 1024, false));   // the indexer
    assert(!llama_denseq8_wanted_fork(true, "token_embd.weight", true, 4096, false));
    assert(!llama_denseq8_wanted_fork(true, "blk.3.attn_k_b.weight", true, 192, false));
    assert(!llama_denseq8_wanted_fork(true, "blk.3.attn_q_b.weight", true, 1024, true));            // host buffer
    assert(!llama_denseq8_wanted_fork(false, "blk.3.attn_q_b.weight", true, 1024, false));          // switch off
    assert(!llama_denseq8_wanted_fork(true, "blk.3.attn_q_b.weight", false, 1024, false));          // not BF16
    printf("ok: hc-q8 decision\n");
    return 0;
}
