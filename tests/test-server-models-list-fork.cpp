// the list of models of a chat (tools/server/server-models-list-fork.h): short names and what a word means, no model needed
#include "server-models-list-fork.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <filesystem>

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
    // a file from the web gets a name that no other has and keeps it, its entry and its place are found again
    const auto dir = std::filesystem::temp_directory_path() / "test-server-models-list-fork";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directory(dir);
    const std::string d = dir.string();
    assert(models_new_name(m, "gemma-4-12b-it-Q8_0.gguf", false) == "gemma-4-12b-it-q8" && models_new_name(m, "Muse-9B-00001-of-00002.gguf", false) == "muse" && models_new_name({}, "pixel-art-xl.safetensors", true) == "pixel");
    assert(models_new_name({ { "Text", "muse", "muse" } }, "muse.gguf", false) == "muse-2");
    models_ini_add(d, { "muse", false, { d + "/a.gguf", d + "/v.safetensors" }, { "https://h/1/a.gguf", "https://h/1/v.safetensors" } });
    models_ini_add(d, { "pixel", true, { d + "/p.safetensors" }, { "https://h/p.safetensors" } });
    const auto k = models_ini_read(d);
    assert(k.size() == 2 && k[0].acronym == "muse" && !k[0].lora && k[0].files.size() == 2 && k[0].urls[1] == "https://h/1/v.safetensors" && k[1].lora && k[1].files[0] == d + "/p.safetensors");
    assert(models_place(d, k, "https://h/1/a.gguf", "a.gguf") == d + "/a.gguf" && models_place(d, k, "https://h/2/a.gguf", "a.gguf") == d + "/2-a.gguf" && models_place(d, k, "https://h/b.gguf", "b.gguf") == d + "/b.gguf");
    std::filesystem::remove_all(dir);
    printf("ok\n");
}
