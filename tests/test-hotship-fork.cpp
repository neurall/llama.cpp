// fork: the shipped hot map's path (src/llama-hotship-fork.h)
#undef NDEBUG
#include "../src/llama-hotship-fork.h"
#include <cassert>
#include <cstdio>

int main() {
    const std::string sec = "Inkling-2-Mini-UD-IQ4_XS.gguf 15733756512";
    assert(llama_hotship_path_fork("/opt/llama/", nullptr, sec) == "/opt/llama/hotmaps/Inkling-2-Mini-UD-IQ4_XS.gguf_15733756512.ini");   // beside the program (old rule)
    assert(llama_hotship_path_fork("", nullptr, sec).empty());
    assert(llama_hotship_path_fork("/opt/llama/", "0", sec).empty());                                              // switched off
    assert(llama_hotship_path_fork("/opt/llama/", "D:\\maps\\ink.ini", sec) == "D:\\maps\\ink.ini");               // one file
    assert(llama_hotship_path_fork("/opt/llama/", "D:\\maps\\", sec) == "D:\\maps\\Inkling-2-Mini-UD-IQ4_XS.gguf_15733756512.ini");   // a folder
    assert(llama_hotship_path_fork("/x/", "/data/hot", sec) == "/data/hot/Inkling-2-Mini-UD-IQ4_XS.gguf_15733756512.ini");
    assert(llama_hotship_path_fork("/x/", nullptr, "").empty());
    printf("test-hotship-fork: ok\n");
    return 0;
}
