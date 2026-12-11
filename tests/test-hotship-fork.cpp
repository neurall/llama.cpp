// fork: the shipped hot map's path (src/llama-hotship-fork.h)
#undef NDEBUG
#include "../src/llama-hotship-fork.h"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    const std::string sec = "Inkling-2-Mini-UD-IQ4_XS.gguf 15733756512";
    assert(llama_hotship_path_fork("/opt/llama/", nullptr, sec) == "/opt/llama/hotmaps/Inkling-2-Mini-UD-IQ4_XS.gguf_15733756512.ini");   // beside the program (old rule)
    assert(llama_hotship_path_fork("", nullptr, sec).empty());
    assert(llama_hotship_path_fork("/opt/llama/", "0", sec).empty());                                              // switched off
    assert(llama_hotship_path_fork("/opt/llama/", "D:\\maps\\ink.ini", sec) == "D:\\maps\\ink.ini");               // one file
    assert(llama_hotship_path_fork("/opt/llama/", "D:\\maps\\", sec) == "D:\\maps\\Inkling-2-Mini-UD-IQ4_XS.gguf_15733756512.ini");   // a folder
    assert(llama_hotship_path_fork("/x/", "/data/hot", sec) == "/data/hot/Inkling-2-Mini-UD-IQ4_XS.gguf_15733756512.ini");
    assert(llama_hotship_path_fork("/x/", nullptr, "").empty());
    // which counts a start ranks by: the user's own, plus the shipped map while their own hold fewer uses than it
    using C = std::vector<std::vector<uint64_t>>;
    const C ship = { { 100, 50 }, { 80, 20 } };                       // 250 uses
    C own;                                                            // none: the shipped map
    assert(llama_hotship_mix_fork(own, ship) && own == ship);
    own = { { 1, 9 }, { 0, 3 } };                                     // thin (13 uses): both
    assert(llama_hotship_mix_fork(own, ship) && (own == C{ { 101, 59 }, { 80, 23 } }));
    assert(!llama_hotship_mix_fork(own, ship));                       // the mix was saved as the user's own: never added twice
    own = { { 400, 0 }, { 0, 0 } };                                   // more uses than the shipped map: theirs alone
    assert(!llama_hotship_mix_fork(own, ship) && (own == C{ { 400, 0 }, { 0, 0 } }));
    own = { { 1 } };                                                  // another layout: left alone
    assert(!llama_hotship_mix_fork(own, ship));
    C none;
    assert(!llama_hotship_mix_fork(none, C{}) && none.empty());
    printf("test-hotship-fork: ok\n");
    return 0;
}
