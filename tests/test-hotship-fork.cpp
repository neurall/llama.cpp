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
    // another quantization or finetune of the model: the names agree before the first quantization word
    const auto fam = llama_hotship_family_fork;
    assert(fam("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf 83617662656", "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf_93682584224.ini") == 3);
    assert(fam("qwen3.8-flash-next-Q8_0.gguf 1", "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf_2.ini") == 3);
    assert(fam("Ling-3.2-flash-Q4_K_M.gguf 1", "Ling-3.2-flash-abliterated-Mix-189G.gguf_2.ini") == 3);       // a finetune
    assert(fam("GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf 1", "GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf_2.ini") == 3);
    assert(fam("Ergo-IQ2_XXS-onecard.gguf 1", "Ergo-Q4.gguf_2.ini") == 1);
    assert(fam("Qwen3.8-27B-Q4_0.gguf 1", "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf_2.ini") == 0);                   // another model of the same maker
    assert(fam("Kimi-K3.1-Pro-IQ1_S.gguf 1", "Kimi-K2-Pro-IQ1_S.gguf_2.ini") == 0);
    assert(fam("Q4_0.gguf 1", "Q8_0.gguf_2.ini") == 0);                                                      // no name left: no family
    printf("test-hotship-fork: ok\n");
    return 0;
}
