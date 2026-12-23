// a draft file without a tokenizer takes its target's tokenizer keys and keeps its own (src/llama-gguf-compat-fork.h)
#include "gguf.h"
#include "../src/llama-gguf-compat-fork.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>

int main() {
    const std::string target = "test-gguf-compat-target.gguf";
    gguf_context * t = gguf_init_empty();
    gguf_set_val_str(t, "general.architecture", "ergo");
    gguf_set_val_str(t, "tokenizer.ggml.model", "llama");
    const char * toks[] = { "a", "b" };
    gguf_set_arr_str(t, "tokenizer.ggml.tokens", toks, 2);
    gguf_set_val_u32(t, "tokenizer.ggml.mask_token_id", 9);
    assert(gguf_write_to_file(t, target.c_str(), true));
    gguf_free(t);

    gguf_context * d = gguf_init_empty();
    gguf_set_val_str(d, "general.architecture", "dflash");
    gguf_set_val_u32(d, "tokenizer.ggml.mask_token_id", 4);
    assert(!gguf_compat_target_vocab_fork(d, ""));
    assert( gguf_compat_target_vocab_fork(d, target));
    assert(gguf_get_arr_n(d, gguf_find_key(d, "tokenizer.ggml.tokens")) == 2);
    assert(gguf_get_val_u32(d, gguf_find_key(d, "tokenizer.ggml.mask_token_id")) == 4);
    assert(std::string(gguf_get_val_str(d, gguf_find_key(d, "general.architecture"))) == "dflash");
    assert(!gguf_compat_target_vocab_fork(d, target));   // it has one now
    gguf_free(d);
    std::remove(target.c_str());
    return 0;
}
