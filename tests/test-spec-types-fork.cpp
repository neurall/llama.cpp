// fork: common_speculative_types_from_gguf on a gguf without <arch>.block_count (an mmproj beside the model, arch clip): no type, no abort.
// The draft auto-pick reads every .gguf in the model's folder; reading key -1 aborted the server at start (Qwen3.6 UD + mmproj-F16.gguf, 2026-12-18).
#include "speculative.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static std::string write_gguf(const char * name, const char * arch, bool with_block_count) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch);
    if (with_block_count) { gguf_set_val_u32(g, (std::string(arch) + ".block_count").c_str(), 4); }
    const std::string path = std::string(name);
    const bool ok = gguf_write_to_file(g, path.c_str(), /*only_meta =*/ true);
    gguf_free(g);
    if (!ok) { printf("FAIL cannot write %s\n", path.c_str()); exit(1); }
    return path;
}

int main() {
    int fails = 0;
    const std::string clip = write_gguf("test-spec-types-clip.gguf", "clip", false);
    const auto t1 = common_speculative_types_from_gguf(clip);   // aborted before the fix
    printf("%s mmproj-like gguf (no clip.block_count): %zu types\n", t1.empty() ? "ok  " : "FAIL", t1.size());
    fails += !t1.empty();
    const std::string plain = write_gguf("test-spec-types-llama.gguf", "llama", true);
    const auto t2 = common_speculative_types_from_gguf(plain);   // 4 blocks, no nextn tensor: no MTP head
    printf("%s model without an MTP head: %zu types\n", t2.empty() ? "ok  " : "FAIL", t2.size());
    fails += !t2.empty();
    remove(clip.c_str()); remove(plain.c_str());
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
