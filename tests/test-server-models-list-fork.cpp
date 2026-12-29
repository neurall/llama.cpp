// the list of models of a chat (tools/server/server-models-list-fork.h): short names and what a word means, no model needed
#include "server-models-list-fork.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>

int main() {
    std::vector<listed_model> m;
    for (const char * name : { "OLMoE-1B-7B-0125-Instruct-Q4_K_M", "gemma-4-12b-it-Q4_K_M", "gemma-4-31B-it-UD-Q4_K_XL", "Qwen3.6-35B-A3B-GSQ-hybrid", "Qwen3.6-27B-Q4_K_M", "Qwen3.6-27B-Q8_0", "same", "same", "stable-diffusion-xl-base-1.0-Q8_0", "stable-diffusion-v1-5" }) {
        m.push_back({ "Text", name, "", std::string("/m/") + name + ".gguf", "", 1ull << 30 });
    }
    m.push_back({ "LoRA", "pixel-art-xl", "", "/l/pixel-art-xl.safetensors", "", 1ull << 20 });
    models_name(m);
    const char * want[] = { "olmoe", "gemma-4-12b", "gemma-4-31b", "qwen3.6-35b", "qwen3.6-27b-q4", "qwen3.6-27b-q8", "same", "same-2", "sd-xl", "sd-v1", "pixel" };
    for (size_t i = 0; i < m.size(); i++) { if (m[i].acronym != want[i]) { printf("%s\n", m[i].acronym.c_str()); } assert(m[i].acronym == want[i]); }
    const auto n = [&](const char * word, bool loras = false) { return models_meant(m, word, loras).size(); };
    assert(n("olmo") == 1 && n("OLMoE") == 1 && n("gemma") == 2 && n("gemma-4-31b") == 1 && n("31b") == 1 && n("27b") == 2 && n("same") == 1 && n("so") == 0 && n("pixel") == 0 && n("sd") == 2 && n("sdxl") == 1 && n("stable-diffusion-xl") == 1 && n("") == 0);
    assert(n("pixel", true) == 1 && n("olmo", true) == 0);
    const std::string t = models_table(m);
    assert(t.find("**Text**") == 0 && t.find("| 1.0 GiB | `olmoe` | /m/OLMoE") != std::string::npos && t.find("| 1 MiB | `pixel` |") != std::string::npos);
    assert(model_folders("").empty() && model_folders("/a,/b").size() == 2);
    printf("ok\n");
}
