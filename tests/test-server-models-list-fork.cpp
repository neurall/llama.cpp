// the list of models of a chat (tools/server/server-models-list-fork.h): short names and what a word means, no model needed
#include "ca-certs-fork.h"
#include "server-models-list-fork.h"
#include "server-hardware-fork.h"
#include "server-settings-fork.h"
#include "own-folder-fork.h"
#include "hf-cache.h"
#include "common.h"
#include "arg.h"
#include "ggml.h"
#include "gguf.h"
#undef NDEBUG
#include <algorithm>
#include <fstream>
#include <set>
#include <cassert>
#include <cstdio>
#include <filesystem>

// another short name for a model: in its list, in [alias], in what needs it, in its speeds; a shipped one in [alias] of the user, where no update reaches it
static void test_rename() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("rename-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir / "models");
    const auto write = [](const fs::path & f, const std::string & t) { std::ofstream(f, std::ios::binary) << t; };
    const auto read  = [](const fs::path & f) { std::ifstream in(f, std::ios::binary); return std::string(std::istreambuf_iterator<char>(in), {}); };
    const std::string shipped = "; brn2 stays in a comment = brn2\n[licence]\nbrn2 = MIT | https://a\n\n[alias]\nrmb=brn2; ups=up2\n\n; Remover, 1 GB, mit\n[brn2]\nalso = bg2 birefnet\nurl = https://h/brn2.gguf\ntype = Pictures without background\n\n[t3]\nurl = https://h/t.gguf\nneeds = dino brn2\ntype = 3D objects\n\n[speed PC]\nbrn2 = 2s\nbrn20 = 3s\n";
    const std::string renamed = "; brn2 stays in a comment = brn2\n[licence]\nbrn2 = MIT | https://a\n\n[alias]\nrmb=cut; ups=up2\n\n; Remover, 1 GB, mit\n[cut]\nalso = bg2 birefnet\nurl = https://h/brn2.gguf\ntype = Pictures without background\n\n[t3]\nurl = https://h/t.gguf\nneeds = dino cut\ntype = 3D objects\n\n[speed PC]\ncut = 2s\nbrn20 = 3s\n";
    assert(models_ini_renamed(shipped, "brn2", "cut") == renamed);
    assert(models_ini_renamed(renamed, "cut", "brn2") == shipped);                                   // and back, letter by letter
    assert(models_ini_renamed("[a1]\r\nmodel = b\r\n", "a1", "b1") == "[b1]\r\nmodel = b\r\n"); // Windows' line ends stay
    const fs::path all = dir / "shipped.ini", own = dir / "models" / "models.ini";
    const std::string mine = "; mine\n[q4]\nmodel = /m/q4.gguf\n";
    write(all, shipped);
    write(own, mine);
    const std::vector<std::string> lists = { own.u8string(), all.u8string() };
    const auto rename = [&](const char * old, const char * now, const char * file = "") { models_alias_use(lists); models_rename(lists, (dir / "models").u8string(), old, now, file); models_alias_use(lists); };
    rename("brn2", "cut", "/m/brn2.gguf"); // a shipped one: a line in the user's [alias], the shipped list stays
    assert(read(all) == shipped && read(own) == mine + "\n[alias]\ncut=brn2\n");
    assert(models_alias("cut") == "brn2" && models_alias("rmb") == "brn2");
    assert((models_own_names(lists) == std::map<std::string, std::string> { { "cut", "brn2" } }));
    rename("cut", "rem");
    assert(read(all) == shipped && read(own) == mine + "\n[alias]\nrem=brn2\n");
    rename("rem", "brn2"); // back
    assert(read(own) == mine + "\n[alias]\n" && models_own_names(lists).empty());
    rename("rmb", "bg");   // a task, in the shipped [alias] and in the user's, where it stays after an update
    assert(read(all).find("[alias]\nbg=brn2; ups=up2\n") != std::string::npos && read(own) == mine + "\n[alias]\nbg=brn2\n");
    write(all, shipped);
    models_alias_use(lists);
    assert(models_alias("bg") == "brn2");
    rename("up2", "big"); // a second one into the same line
    assert(read(own) == mine + "\n[alias]\nbg=brn2\n"); // no list has a heading up2: nothing is written for it
    rename("t3", "obj");
    assert(read(own) == mine + "\n[alias]\nbg=brn2; obj=t3\n");
    write(own, mine + "\n[alias]\n; old lines\nbg = brn2\nobj = t3\n\n[z]\nmodel = /z\n"); // with spaces, one in a line: read as before
    rename("obj", "thing");
    assert(read(own) == mine + "\n[alias]\n; old lines\nbg = brn2\nthing=t3\n\n[z]\nmodel = /z\n" && models_alias("bg") == "brn2" && models_alias("thing") == "t3");
    write(own, mine + "\n[alias]\nbg=brn2\n");
    rename("q4", "qw", "/m/q4.gguf"); // the user's list names it
    rename("x1", "nn", "/m/n.gguf");  // no list names it
    assert(read(own) == "; mine\n[qw]\nmodel = /m/q4.gguf\n\n[alias]\nbg=brn2\n\n[nn]\nmodel = /m/n.gguf\n");
    models_alias_use({});
    fs::remove_all(dir);
}

int main() {
    test_rename();
    // spoken names: no quantization, no dashes
    for (const auto & [file, title] : std::vector<std::pair<std::string, std::string>> {
            { "Qwen4-35B-A3B-UD-IQ4_XS", "Qwen4 q4" }, { "qwen3.6-35b-a3b-q4_k_m", "Qwen3.6 q4" }, { "Ling-3.3-Flash-IQ2_S", "Ling 3.3 q2" },
            { "DeepSeek-V4.1-Flash-Q4_K_M", "DeepSeek V4.1 q4" }, { "MiniMax-M2.5-Q3_K_S", "MiniMax M2.5 q3" }, { "Muse-Glimmer-1.5-30B-INT4-Q4_K", "Glimmer 1.5 q4" },
            { "gemma-4-31B-it-UD-Q4_K_XL", "Gemma 4 q4" }, { "Kokoro-82M-F32", "Kokoro" }, { "Some-Model-2-7B-Q8_0", "Some Model 2 q8" }, { "Lingua-7B", "Lingua" },
            { "Kandinsky3D with colours", "Kandinsky3D with colours" },
            { "GLM-5.3-Flash-GSQ-RCO-3.5bit", "GLM 5.3 q3" }, { "Qwen-Image-2.1-Q6_K", "Qwen Image 2.1 q6" }, { "Wan2_2-TI2V-5B-Turbo-Q8_0", "Wan2.2 q8" }, { "z_image_turbo-Q8_0", "z image q8" } }) {
        assert(models_title(file) == title);
    }
    assert(models_title_of("diffusion_pytorch_model", "/m/FLUX.2-klein-4B/diffusion_pytorch_model.safetensors") == "FLUX.2");
    { // most of its bytes tell the quantization, a known family inside tells the name
        const std::string file = (std::filesystem::temp_directory_path() / "first-try.gguf").u8string();
        ggml_context * ctx = ggml_init({ 1 << 20, nullptr, false });
        ggml_tensor * big = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_K, 256, 64), * small_one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
        ggml_set_name(big, "a"); ggml_set_name(small_one, "b");
        for (const auto & [inside, want] : std::vector<std::pair<std::string, std::string>> { { "Qwen3.6-35B-A3B", "Qwen3.6 q2" }, { "Open_Instruct_Dev", "first q2" } }) {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.name", inside.c_str());
            gguf_add_tensor(g, big); gguf_add_tensor(g, small_one);
            const std::string at = file + inside + ".gguf";
            gguf_write_to_file(g, at.c_str(), false);
            gguf_free(g);
            assert(models_title_of("first-try", at) == want);
            {   // a picture model with names of 76 characters, more than a tensor here holds: read all the same
                std::ifstream in(at, std::ios::binary);
                std::string b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                const size_t i = b.find(std::string("\1\0\0\0\0\0\0\0a", 9));
                assert(i != std::string::npos);
                b.replace(i, 9, std::string("\114\0\0\0\0\0\0\0", 8) + std::string(76, 'n'));
                std::ofstream(at + "-long.gguf", std::ios::binary) << b << std::string(256, '\0');
                assert(models_title_of("first-try", at + "-long.gguf") == want);
                std::filesystem::remove(at + "-long.gguf");
            }
            std::filesystem::remove(at);
        }
        ggml_free(ctx);
    }
    assert(models_title_of("model", "/no/such/model/model.safetensors") == "model");

    std::vector<listed_model> m;
    for (const char * name : { "OLMoE-1B-7B-0125-Instruct-Q4_K_M", "gemma-4-12b-it-Q4_K_M", "gemma-4-31B-it-UD-Q4_K_XL", "Qwen3.6-35B-A3B-GSQ-hybrid", "Qwen3.6-27B-Q4_K_M", "Qwen3.6-27B-Q8_0", "same", "same", "stable-diffusion-xl-base-1.0-Q8_0", "stable-diffusion-v1-5" }) {
        m.push_back({ "Text", name, "", std::string("/m/") + name + ".gguf", "", 1ull << 30 });
    }
    m.push_back({ "LoRA", "pixel-art-xl", "", "/l/pixel-art-xl.safetensors", "", 1ull << 20 });
    models_name(m);
    const char * want[] = { "olq4", "g412", "g431", "q3635", "q36q4", "q36q8", "sm", "sm-2", "s10", "s1", "px" };
    for (size_t i = 0; i < m.size(); i++) { if (m[i].acronym != want[i]) { printf("%s\n", m[i].acronym.c_str()); } assert(m[i].acronym == want[i]); }
    {   // .models: text, pictures, clips, sound, objects; the best known first, one that no list knows last
        const auto dir = std::filesystem::temp_directory_path() / "test-models-order-fork";
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "models.ini") << "[popular]\nalso = qwen4 gemma-4 kokoro\n";
        models_alias_use({ (dir / "models.ini").string() });
        const std::string t = models_table({ { "3D objects", "Idol", "idol", "/i" }, { "Speech", "Kokoro_82M", "kkr", "/k" }, { "Pictures and clips", "wan", "wan", "/w", "", 1, true }, { "Text", "mine", "mn", "/n", "", 1 }, { "Pictures and clips", "flux", "fl2", "/f" },
            { "Text", "Gemma_4-31B", "g4", "/g", "", 2 }, { "Text, reads pictures or sound", "Qwen4-35B", "q4", "/q", "", 9 }, { "Text, reads pictures or sound", "Qwen3-ASR-0.6B", "q3asr", "/a" }, { "Text, no chat", "umt5-xxl", "umt5", "/u", "", 3 }, { "Text, no chat", "a base model", "bs", "/s", "", 3 }, { "Larger pictures and clips", "relay", "up2", "/r" },
            { "3D objects", "GEM-X", "gem", "/j" }, { "3D objects", "SkinTokens", "bone", "/b" } });
        assert(t.find("no chat") == std::string::npos);
        int rigs = 0;
        for (const auto & e : models_known(KNOWN_MODELS_FILE)) { if (e.acronym == "bone") { rigs++; assert(models_shown_at(e.type, e.title + " " + e.urls[0].substr(e.urls[0].rfind('/') + 1)).title == "🦴 Rig"); } if (e.acronym == "umt5") { rigs++; assert(models_shown_at(e.type, e.title + " " + e.urls[0].substr(e.urls[0].rfind('/') + 1)).title == "🔤 Text encoders"); } }
        assert(rigs == 2); // they are not here yet
        size_t at = 0;
        for (const char * next : { "Text**", "| Qwen4 | `q4` | text 🖼", "`g4` | text |", "`mn`", "`bs` | text |", "Pictures**", "`fl2`", "Clips**", "`wan`", "Listening**", "`q3asr`", "Speech**", "`kkr`", "3D**", "`idol`", "Rig**", "`bone`", "Animate**", "`gem`", "Upscalers**", "`up2`", "Text encoders**", "`umt5`" }) {
            const size_t found = t.find(next, at);
            if (found == std::string::npos) { printf("%s\nno %s behind %zu\n", t.c_str(), next, at); }
            assert(found != std::string::npos);
            at = found;
        }
        models_alias_use({});
        std::filesystem::remove_all(dir);
    }
    {   // settings.ini: whole sections, null takes one away, nothing changes when a part does not fit into the file
        settings_sections all = settings_read("; mine\n[model q36]\ntemperature = 0.6\n\n[profile Text my prose]\r\ntop_p=0.9\r\n");
        assert(all.size() == 2 && all["model q36"]["temperature"] == "0.6" && all["profile Text my prose"]["top_p"] == "0.9");
        { // the folders of .models stay, each once, and only those that are there
            settings_sections kept;
            settings_change(kept, common_json::parse("{\"folders\":{\"models\":\"/m,/more\"}}"));
            assert(settings_folders(settings_read(settings_text(kept))) == "/m,/more" && settings_folders({}).empty());
            assert(folders_joined("/m,/more", "/m/,/new") == "/m,/more,/new" && folders_joined("", "/m") == "/m" && folders_joined("/m", "") == "/m");
            assert(folders_there({ "/no/such/folder" }).empty() && folders_there({ "." }) == std::filesystem::absolute(".").lexically_normal().u8string());
        }
        settings_change(all, common_json::parse("{\"model q36\":null,\"global\":{\"on\":1},\"model sd\":{\"sampling_method\":\"euler\",\"steps\":20}}"));
        const settings_sections dl = settings_read("enabledl = 1\n[global]\non = 1\n"); // above all sections, and it stays when the page writes
        assert(settings_downloads_all(dl) && settings_downloads_all(settings_read(settings_text(dl))) && !settings_downloads_all(all) && !settings_downloads_all(settings_read("[global]\nenabledl = 1\n")));
        assert(all.size() == 3 && !all.count("model q36") && settings_read(settings_text(all)) == all && all["global"]["on"] == "1" && all["model sd"]["sampling_method"] == "euler");
        const auto before = all;
        for (const char * bad : { "{\"model a]\":{}}", "{\"other\":{}}", "{\"model a\":{\"k\":\"1\\n[global]\"}}", "{\"model a\":{\"k=\":1}}", "{\"global\":null,\"model a\":3}", "[1]" }) {
            bool threw = false;
            try { settings_change(all, common_json::parse(bad)); } catch (const std::invalid_argument &) { threw = true; }
            assert(threw && all == before);
        }
    }
    {   // the settings of the publishers' pages: every quantization of a model finds them
        models_alias_use({ KNOWN_MODELS_FILE });
        assert(models_profiles("Qwen3.6_35B-A3B-GSQ-hybrid").find("\"code\"") != std::string::npos && models_profiles("nobody-knows-it") == "{}");
        for (const auto & e : models_ini_file(KNOWN_MODELS_FILE)) { if (e.acronym == "profiles") { for (const auto & p : e.needs) { assert(common_json::parse(p).is_object()); } } }
        models_alias_use({});
    }
    {   // a folder full of quantizations: the generation and the quantization show, 5 characters at most, each name once (it was qwnxpsqs41)
        models_known_use({ { "q4", false, {}, { "https://h/qwen4-35b.gguf" }, "Text" } });
        std::vector<listed_model> q;
        for (const char * name : { "qwen4-exps-iq1_s", "qwen4-exps-iq1_m", "qwen4-exps-iq2_xxs", "Qwen3.8-27B-UD-Q4_K_XL", "Qwen3.8-27B-bf16", "gemma-4-31B-it-Q4_K_M", "gemma-4-31B-it-Q4_K_S", "gemma-4-31B-it-Q4_K_L", "GLM-5.3-Flash-Q2_K",
                                   "qwen4-exps-iq1_m", "qwen4-exps-iq1_m" }) { q.push_back({ "Text", name }); }
        models_name(q);
        const char * names[] = { "q4i1", "q4i1m", "q4i2", "q38q4", "q38f", "g4q4", "g4q4s", "g4q4l", "g53", "q4-2", "q4-3" };
        for (size_t i = 0; i < q.size(); i++) { if (q[i].acronym != names[i]) { printf("%s: %s, not %s\n", q[i].name.c_str(), q[i].acronym.c_str(), names[i]); } }
        for (size_t i = 0; i < q.size(); i++) { assert(q[i].acronym == names[i]); }
        models_known_use({});
    }
    const auto n = [&](const char * word, bool loras = false) { return models_meant(m, word, loras).size(); };
    assert(n("olmo") == 1 && n("OLMoE") == 1 && n("gemma") == 2 && n("gemma-4-31b") == 1 && n("31b") == 1 && n("27b") == 2 && n("same") == 1 && n("so") == 0 && n("pixel") == 0 && n("sd") == 2 && n("sdxl") == 1 && n("stable-diffusion-xl") == 1 && n("") == 0);
    assert(n("pixel", true) == 1 && n("olmo", true) == 0);
    const std::string t = models_table(m);
    assert(t.find("**💬 Text**") == 0 && t.find("| 1.0\u00a0GiB | OLMoE q4 | `olq4` | text | /m/OLMoE") != std::string::npos && t.find("| 1\u00a0MiB | pixel | `px` |") != std::string::npos);
    assert(model_folders("").empty() && model_folders("/a,/b").size() == 2);
    // a plain start names no folder: what a chat downloaded is found by its name the next time
        { // every "models" on the way up, the nearest first
            const auto root = std::filesystem::temp_directory_path() / "test-models-up";
            std::filesystem::remove_all(root);
            for (const char * d : { "a/models", "a/b/c", "a/b/models" }) { std::filesystem::create_directories(root / d); }
            const auto up = models_up((root / "a/b/c").u8string());
            assert(up.size() >= 2 && up[0] == (root / "a/b/models").u8string() && up[1] == (root / "a/models").u8string());
            std::filesystem::remove_all(root);
        }
    assert((model_folders_looked("", { "/dl", "/old" }, "/no/such/folder") == std::vector<std::string> { ".", "/dl", "/old" }) && (model_folders_looked("/a", { "/dl" }) == std::vector<std::string> { "/a" }));
    {   // config.ini: a model in a folder of its own; the options above the first section are none
        const std::string file = "test-models-config.ini";
        { std::ofstream f(file); f << "models-dir = /a\ndl = fetch --small\npath = /no\n\n[q4]\npath = /b/q4 , /c\nctx = 1\n[fl2]\n ; path = /x\npath=/b/q4\n"; }
        assert((models_config_folders(file) == std::vector<std::string> { "/b/q4", "/c" }) && models_config_folders("no-such-file.ini").empty());
        assert(models_config_value(file, "dl") == "fetch --small" && models_config_value(file, "ctx").empty() && models_config_value("no-such-file.ini", "dl").empty());
        models_config_use(file);
        assert((model_folders_looked("/a,/c", {}) == std::vector<std::string> { "/a", "/c", "/b/q4" }));
        models_config_use("no-such-file.ini");
        std::filesystem::remove(file);
    }
    {   // downloads and settings lie beside the program: its drive was chosen by the user, the system's own one may be full. What earlier versions loaded is still found
        const auto own = fs_get_program_path().parent_path();
        common_set_env("LLAMA_CACHE", "");
        assert(fs_get_program_folder() == own);
        const auto places = fs_get_download_folders();
        assert(places.size() == 2 && places[0] == own / "models" && places[1] == fs_get_cache_directory() / "models");
        for (const char * var : { "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME" }) { common_set_env(var, ""); }
        assert(std::filesystem::path(hf_cache::get_cache_path()) == own / "models");
        assert(std::filesystem::path(common_get_default_local_path("https://x.y/some-file-nobody-has.gguf?a=b")) == own / "models" / "some-file-nobody-has.gguf");
        common_set_env("LLAMA_CACHE", "/named");
        assert(fs_get_download_folders() == std::vector<std::filesystem::path> { "/named/models" }); // named by the user: there alone
        common_set_env("LLAMA_CACHE", "");
    }
    // https on every Linux: the certificates of this machine, not those of the one that built the program; what the user named stays
    assert(ca_file_fork(nullptr, nullptr, [](const std::string & f) { return f == "/etc/ssl/ca-bundle.pem"; }) == "/etc/ssl/ca-bundle.pem");
    assert(ca_file_fork("/my.pem", nullptr, [](const std::string &) { return true; }).empty() && ca_file_fork(nullptr, "/my", [](const std::string &) { return true; }).empty() &&
           ca_file_fork(nullptr, nullptr, [](const std::string &) { return false; }).empty());
    // a file from the web gets a name that no other has and keeps it, its entry and its place are found again
    const auto dir = std::filesystem::temp_directory_path() / "test-server-models-list-fork";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directory(dir);
    const std::string d = dir.string();
    assert(models_new_name(m, "gemma-4-12b-it-Q8_0.gguf", false) == "g4" && models_new_name(m, "Muse-9B-00001-of-00002.gguf", false) == "ms" && models_new_name({}, "pixel-art-xl.safetensors", true) == "px");
    assert(models_new_name({ { "Text", "muse", "ms" } }, "muse.gguf", false) == "ms-2");
    models_ini_add(d, { "muse", false, { d + "/a.gguf", d + "/v.safetensors" }, { "https://h/1/a.gguf", "https://h/1/v.safetensors" } });
    models_ini_add(d, { "pixel", true, { d + "/p.safetensors" }, { "https://h/p.safetensors" } });
    named_model far_one;
    far_one.acronym = "gpt"; far_one.oai = "https://h/v1"; far_one.token = "sk-a=b,c"; far_one.model = "big";
    models_ini_add(d, far_one);
    assert(models_ini_read(d).back().token == "sk-a=b,c" && models_ini_read(d).back().oai == "https://h/v1" && models_ini_read(d).back().model == "big");
    assert(!models_ini_drop(d, "muse") && models_ini_drop(d, "gpt") && !models_ini_drop(d, "gpt")); // only a remote one
    {   // how fast a model was stands in a table of the same file, all the rest of it stays
#ifdef _WIN32
        const std::string os = ", Windows";
#else
        const std::string os = ", Linux";
#endif
        std::string dmi;
        for (int i = 0; i < 8; i++) { const std::string n = "E:MEMORY_DEVICE_" + std::to_string(i); dmi += n + "_SIZE=34359738368\n" + n + "_LOCATOR=DIMM" + std::to_string(i) + "\n" + n + "_TYPE=DDR4\n" + n + "_SPEED_MTS=3600\n" + n + "_CONFIGURED_SPEED_MTS=3200\n"; }
        assert(memory_line(sticks_of_udev(dmi + "E:MEMORY_DEVICE_8_LOCATOR=DIMM8\n")) == "256 GB 8ch DDR4 3200" && memory_line({}).empty()); // the last place is empty
        assert(memory_line({ { 16, "DDR5", 6000, "DIMM_A1 BANK 0" }, { 16, "DDR5", 6000, "DIMM_A2 BANK 1" }, { 16, "DDR5", 6000, "DIMM_B1 BANK 2" }, { 16, "DDR5", 6000, "DIMM_B2 BANK 3" } }) == "64 GB 2ch DDR5 6000");
        std::vector<unsigned char> table = { 1, 4, 0, 0, 0, 0 }; // a structure without strings, then two sticks
        for (const char c : { 'A', 'B' }) {
            std::vector<unsigned char> one(0x22, 0);
            one[0] = 17; one[1] = 0x22; one[0x0d] = 0x20; one[0x10] = 1; one[0x11] = 2; one[0x12] = 0x23; one[0x20] = 0x00; one[0x21] = 0x19; // 8192 MiB, LPDDR5, 6400
            for (const char * t : { "DIMM 0", "P0 CHANNEL " }) { one.insert(one.end(), t, t + strlen(t)); if (t[0] == 'P') { one.push_back(c); } one.push_back(0); }
            one.push_back(0);
            table.insert(table.end(), one.begin(), one.end());
        }
        assert(memory_line(sticks_of_smbios(table)) == "16 GB 2ch LPDDR5 6400");
        for (size_t n = 0; n < table.size(); n++) { sticks_of_smbios({ table.begin(), table.begin() + n }); } // cut anywhere
        assert(cpu_dies(23, 8) == 4 && cpu_dies(25, 8) == 8 && cpu_dies(25, 1) == 0 && cpu_dies(6, 2) == 0);
        printf("this computer: %s, %d dies\n", memory_line_now().c_str(), cpu_dies_now());
        const std::string hw = models_hardware({ { "NVIDIA GeForce RTX 3090", 1, 23.55, "CUDA0", "", "x16g4" }, { "NVIDIA GeForce RTX 3090", 20, 24.0, "CUDA1", "", "x16g4" } }, "AMD Ryzen Threadripper PRO 3975WX 32-Cores", 4, "256 GB 8ch DDR4 3200", 251.5);
        const std::string bare = models_hardware({}, "", 0, "", 15.3), intel = models_hardware({ { "AMD Radeon RX 7900 XTX", 1, 23.98 } }, "Intel(R) Core(TM) i9-14900K CPU @ 3.2GHz", 0, "", 503.4), laptop = models_hardware({}, "AMD Ryzen 9 8945HS w/ Radeon 780M Graphics", 0, "", 31.2);
        printf("%s\n%s\n%s\n%s\n", hw.c_str(), bare.c_str(), intel.c_str(), laptop.c_str());
        assert(hw == "2x RTX 3090 24 GB 4x16, Ryzen Threadripper PRO 3975WX 4 CCD, 256 GB 8ch DDR4 3200" + os);
        assert(bare == "16 GB RAM" + os && intel == "RX 7900 XTX 24 GB, Core i9-14900K, 512 GB RAM" + os && laptop == "Ryzen 9 8945HS, 32 GB RAM" + os);
        const std::string ini = d + "/models.ini";
        const auto text = [&] { std::ifstream in(ini); return std::string(std::istreambuf_iterator<char>(in), {}); };
        const std::string before = text();
        const size_t n = models_ini_read(d).size();
        models_speed_set(d, hw, "sd", 2.3, 0, 0);
        models_speed_set(d, hw, "q36", 0, 3104.4, 80.2);
        assert(text().compare(0, before.size(), before) == 0 && models_ini_read(d).size() == n && models_ini_read(d)[0].files.size() == 2);
        named_model late;
        late.acronym = "late"; late.files = { d + "/late.gguf" }; late.urls = { "" };
        models_ini_add(d, late); // behind the table
        models_speed_set(d, hw, "sd", 0.42, 0, 0);
        models_speed_set(d, hw, "q36", 0, 0, 91); // a short prompt: what was measured before stays
        auto s = models_speeds(ini, hw);
        assert(s.size() == 2 && s["sd"] == "0.4s" && s["q36"] == "3104 i/s 91 o/s" && models_ini_read(d).back().acronym == "late" && models_ini_read(d).back().files.size() == 1);
        const std::string now = text();
        assert(now.find("[speed " + hw + "]") == now.rfind("[speed " + hw + "]") && now.find("how fast") == now.rfind("how fast"));
        models_speed_set(d, hw, "q36", 0, 0, 0);
        assert(text() == now && models_speed_text("", 0, 0, 0).empty() && models_speed_text("", 0, 0, 7.6) == "8 o/s");
        models_speed_set(d, hw, "sd", 0.42, 0, 0, { { "ssd", 6.04 }, { "ram", 144.3 }, { "pcie1", 26.1 }, { "pcie2", 0 } });
        s = models_speeds(ini, hw);
        assert(s["ssd"] == "6.0 GB/s" && s["ram"] == "144 GB/s" && s["pcie1"] == "26 GB/s" && !s.count("pcie2") && s["sd"] == "0.4s");
        models_speed_set(d, "other, 8 GB RAM", "sd", 31, 0, 0); // a shared file: each computer reads its own
        models_speed_set(d, hw, "sd", 2, 0, 0);
        assert(models_speeds(ini, hw)["sd"] == "2s" && models_speeds(ini, "other, 8 GB RAM")["sd"] == "31s" && models_speeds(ini, "other, 8 GB RAM").size() == 1 && models_speeds(ini, "a third").empty());
        printf("%s", text().c_str());
    }
    {   // names for models that are not here: the shipped list, and what is not whole in one
        std::ofstream(d + "/own.ini") << "[alias]\nrmb = brn1\nx = y\ny = x\nmine = b\n";
        models_alias_use({ d + "/none.ini", d + "/own.ini", KNOWN_MODELS_FILE });
        assert(models_alias("rmb") == "brn1" && models_known_name("mine") == "b" && models_alias("asr") == "tny" && models_alias("asrsk") == "tnysk" && models_alias("fox") == "fox"); // the user's own wins
        assert(models_aliases().count("x") + models_aliases().count("y") < 2);
        models_alias_use({ KNOWN_MODELS_FILE });
        const auto known = models_known(KNOWN_MODELS_FILE);
        const auto has = [&](const char * name, size_t n, const char * type) { return std::any_of(known.begin(), known.end(), [&](const named_model & e) { return e.acronym == name && e.urls.size() == n && e.type.rfind(type, 0) == 0; }); };
        assert(std::all_of(known.begin(), known.end(), [](const named_model & e) { return e.acronym.size() <= 5 || e.acronym == "alias"; })); // quick to type
        assert(has("q36g2", 2, "Text") && has("sd", 1, "Pictures") && has("ltx23", 5, "Clips") && has("up2", 2, "Larger") && has("up4", 2, "Larger") && has("trl2", 9, "3D") && has("brn2", 1, "Pictures without") && has("brn1", 1, "Pictures without") && has("hat", 1, "Larger") && has("svr2", 2, "Larger") && has("supir", 2, "Larger"));
        assert(models_needed(KNOWN_MODELS_FILE, models_alias("getmask")).size() == 1 && !has("samb", 1, "") && !has("alias", 0, "")); // what a command alone uses
        for (const auto & [task, model] : models_aliases()) { assert(!models_needed(KNOWN_MODELS_FILE, model).empty() && !models_needed(KNOWN_MODELS_FILE, model)[0].empty()); }
        for (const auto & e : known) { assert(!e.title.empty() && (e.acronym != "sd" || e.title == "Stable Diffusion 1.5")); } // it is said aloud
        std::set<std::string> names; // each name means one model
        for (const auto & e : known) { assert(names.insert(e.acronym).second); for (const auto & n : e.also) { assert(!n.empty() && n.find(' ') == std::string::npos && names.insert(n).second); } }
        for (const char * second : { "stableaudio", "acestep", "zit", "qtts", "ideo46" }) { assert(names.count(second) == 1); }
        for (const auto & e : known) { for (const auto & url : e.urls) { const auto end = url.substr(url.rfind('.')); assert(url.rfind("https://", 0) == 0 && (end == ".gguf" || end == ".safetensors" || end == ".pth" || end == ".ckpt" || end == ".pt" || end == ".bin")); } }
        for (const auto & e : known) { // no model with its refusals removed is handed out
            for (auto url : e.urls) {
                std::transform(url.begin(), url.end(), url.begin(), [](unsigned char c) { return (char) std::tolower(c); });
                for (const char * word : { "uncensor", "decensor", "ablit", "obliterat", "heretic", "derestrict", "nsfw" }) { assert(url.find(word) == std::string::npos); }
            }
        }
        std::ofstream(d + "/known.ini") << "[a]\nurl = https://h/a.gguf\ntype = Txt\n[b]\ntype = Text\n[c]\nurl = https://h/c.gguf\ntype = Text\n";
        assert(models_known(d + "/known.ini").size() == 1 && models_known(d + "/none.ini").empty());
        std::ofstream(d + "/known.ini") << "[a]\nurl = https://h/a.gguf,https://h/v.gguf\nneeds = b c\ntype = Text\n[b]\nurl = https://h/v.gguf,https://h/b.gguf\nneeds = a\n[c]\nneeds = b\n";
        const auto a = models_known(d + "/known.ini");
        assert(a.size() == 1 && a[0].urls == (std::vector<std::string> { "https://h/a.gguf", "https://h/v.gguf", "https://h/b.gguf" })); // each file once, a circle ends
        assert(models_needed(d + "/known.ini", "c").size() == 3 && models_needed(d + "/known.ini", "x").empty());
    }
    {   // a model that is here under its short name, whatever else begins like it
        models_known_use({ { "wan22", false, {}, { "https://h/wan-t.gguf" }, "Clips" }, { "wan22i", false, {}, { "https://h/wan-i.gguf" }, "Clips" }, { "35b", false, {}, { "https://h/qwen-35b-2bit.gguf" }, "Text" } });
        const std::vector<listed_model> here = { { "Pictures and clips", "wan-i", "wan22i", "/m/wan-i.gguf" }, { "Text", "qwen-35b-ud", "q36", "/m/qwen-35b-ud.gguf" } };
        assert(models_meant(here, "wan22i", false).size() == 1 && models_meant(here, "wan22", false).empty() && models_meant(here, "wan", false).size() == 1);
        assert(models_meant(here, "35b", false).size() == 1); // another file of the same model does
        models_known_use({ { "q36", false, {}, { "https://h/q.gguf" }, "Text", { "qw36", "q36ud4" } } });
        assert(models_known_name("q36ud4") == "q36" && models_known_name("fox") == "fox" && models_meant(here, "qw36", false).size() == 1 && models_meant(here, "qw36", true).empty());
        models_known_use({});
    }
    {   // the decoder of an upscaler is the one for the same size, by what the files say of themselves
        const auto write = [&](const std::string & name, const std::string & header) {
            std::ofstream f(d + "/up/" + name, std::ios::binary);
            const uint64_t n = header.size();
            f.write((const char *) &n, 8);
            f << header;
        };
        std::filesystem::create_directories(d + "/up");
        for (const auto & [scale, channels] : { std::make_pair("2", "192"), std::make_pair("4", "768") }) {
            write(std::string("net") + scale + ".safetensors", std::string(R"({"lq_proj_in.conv1.weight":{"dtype":"F32","shape":[1,)") + channels + R"(,1,1],"data_offsets":[0,0]}})");
            write(std::string("a-decoder") + scale + ".safetensors", std::string(R"({"__metadata__":{"config":"{\"upscale_factor\": )") + scale + R"(}"},"condition_encoder.projection.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,0]}})");
        }
        const auto here = models_find({ d + "/up" });
        assert(here.size() == 2);
        for (const auto & m : here) {
            const std::string scale = m.name.substr(3);
            assert(m.type == "Larger pictures and clips" && m.missing.empty() && m.path == d + "/up/net" + scale + ".safetensors," + d + "/up/a-decoder" + scale + ".safetensors");
        }
        std::filesystem::remove_all(d + "/up");

        // two networks as safetensors, for high and low noise by looser names: one model, and the list beside them names it with files of other folders
        std::filesystem::create_directories(d + "/up");
        const std::string net = R"({"patch_embedding.weight":{"dtype":"F8_E4M3","shape":[1,1,1,1,1],"data_offsets":[0,0]},"text_embedding.0.weight":{"dtype":"F8_E4M3","shape":[1,4096],"data_offsets":[0,0]},"blocks.0.self_attn.q.weight":{"dtype":"F8_E4M3","shape":[1,1],"data_offsets":[0,0]}})";
        write("Wan2.2_i2v_14b_high_fp8.safetensors", net);
        write("Wan2.2_i2v_14b_low_fp8.safetensors", net);
        auto pair = models_find({ d + "/up" });
        assert(pair.size() == 1 && pair[0].name == "Wan2.2_i2v_14b_low_fp8" && !pair[0].missing.empty() && pair[0].clips);
        const std::string files = d + "/up/Wan2.2_i2v_14b_high_fp8.safetensors," + d + "/up/Wan2.2_i2v_14b_low_fp8.safetensors," + d + "/a.gguf";
        { std::ofstream ini(d + "/up/models.ini"); ini << "; Wan 2.2 14B, a pair\n[wan22hl]\nmodel = " << files << "\n"; }
        pair = models_find({ d + "/up" });
        assert(pair.size() == 1 && pair[0].acronym == "wan22hl" && pair[0].missing.empty() && pair[0].path == files);
        std::filesystem::remove_all(d + "/up");

        // HAT is one file; what SUPIR needs too lies in another folder, and the list of known models says which file that is
        std::filesystem::create_directories(d + "/up/other");
        write("hat.safetensors", R"({"layers.0.residual_group.overlap_attn.relative_position_bias_table":{"dtype":"F32","shape":[1,1],"data_offsets":[0,0]}})");
        write("supir.safetensors", R"({"model.control_model.input_hint_block.0.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,0]}})");
        const auto found = [&](const std::string & name) { for (const auto & m : models_find({ d + "/up" })) { if (m.name == name) { return m; } } return listed_model {}; };
        assert(found("hat").missing.empty() && found("hat").path == d + "/up/hat.safetensors" && !found("supir").missing.empty());
        named_model known;
        known.acronym = "spr";
        known.type    = "Larger pictures and clips";
        known.urls    = { "https://h/supir.safetensors", "https://h/xl.safetensors" };
        models_known_use({ known });
        assert(found("supir").missing == "xl.safetensors" && found("supir").acronym != "spr");
        write("other/xl.safetensors", R"({"model.diffusion_model.input_blocks.0.0.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,0]}})");
        assert(found("supir").missing.empty() && found("supir").acronym == "spr" && found("supir").path == d + "/up/supir.safetensors," + d + "/up/other/xl.safetensors");
        models_known_use({});
        std::filesystem::remove_all(d + "/up");
    }
    {   // HY-Motion: its network, CLIP and the text model Qwen3 8B, told from others of its width by its name
        const auto small_file = [&](const std::string & name, const std::string & header) {
            std::filesystem::create_directories(d + "/hym");
            const uint64_t n = header.size();
            std::ofstream f(d + "/hym/" + name, std::ios::binary);
            f.write((const char *) &n, 8);
            f << header;
        };
        small_file("latest.safetensors", R"({"motion_transformer.double_blocks.0.motion_qkv.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,0]}})");
        small_file("clip_l.safetensors", R"({"text_model.embeddings.token_embedding.weight":{"dtype":"F32","shape":[4,768],"data_offsets":[0,0]},"text_model.final_layer_norm.weight":{"dtype":"F32","shape":[768],"data_offsets":[0,0]}})");
        const auto here = models_find({ d + "/hym" });
        assert(here.size() == 1 && here[0].type == "3D objects" && here[0].name == "HY-Motion" && !here[0].missing.empty() && here[0].path == d + "/hym/latest.safetensors," + d + "/hym/clip_l.safetensors");
        std::filesystem::remove_all(d + "/hym");
    }
    {   // a 3D model: eight files in folders of their own, two of them told apart by their name alone, and one of a kind that it does not need
        const auto one = [&](const std::string & name, const std::vector<std::pair<std::string, std::string>> & tensors) {
            std::string header;
            for (const auto & [key, shape] : tensors) { header += (header.empty() ? "{" : ",") + ("\"" + key) + R"(":{"dtype":"F32","shape":[)" + shape + R"(],"data_offsets":[0,0]})"; }
            header += "}";
            std::filesystem::create_directories(std::filesystem::path(d + "/3d/" + name).parent_path());
            std::ofstream f(d + "/3d/" + name, std::ios::binary);
            const uint64_t n = header.size();
            f.write((const char *) &n, 8);
            f << header;
        };
        const auto net = [&](const std::string & name, const std::string & n_in) { one("ckpts/" + name, { { "blocks.0.self_attn.to_qkv.weight", "4,4" }, { "blocks.0.modulation", "4" }, { "input_layer.weight", "4," + n_in } }); };
        one("eye/model.safetensors", { { "embeddings.register_tokens", "1,4,4" }, { "layer.0.layer_scale1.lambda1", "4" } });
        net("ss_flow.safetensors", "8");
        net("shape_512.safetensors", "32");
        net("shape_1024.safetensors", "32");
        net("tex_512.safetensors", "64");
        const auto lacks = models_find({ d + "/3d" });
        assert(lacks.size() == 1 && lacks[0].type == "3D objects" && !lacks[0].missing.empty());
        net("tex_1024.safetensors", "64");
        one("ss_dec/dec.safetensors", { { "middle_block.0.conv1.weight", "4,4,3,3,3" }, { "input_layer.weight", "4,8,3,3,3" }, { "out_layer.2.weight", "1,4,3,3,3" } });
        for (const auto & [name, n_out] : { std::make_pair("ckpts/shape_dec.safetensors", "7"), std::make_pair("ckpts/tex_dec.safetensors", "6") }) {
            one(name, { { "from_latent.weight", "4,32" }, { "blocks.0.0.conv.weight", "4,3,3,3,4" }, { "output_layer.weight", std::string(n_out) + ",4" } });
        }
        const auto here = models_find({ d + "/3d" });
        const std::string c = "," + d + "/3d/ckpts/";
        assert(here.size() == 1 && here[0].missing.empty() && here[0].path == d + "/3d/eye/model.safetensors" + c + "ss_flow.safetensors" + c + "shape_512.safetensors" + c + "shape_1024.safetensors" + c + "tex_1024.safetensors," +
            d + "/3d/ss_dec/dec.safetensors" + c + "shape_dec.safetensors" + c + "tex_dec.safetensors");
        one("cut/model.safetensors", { { "bb.model.patch_embed.proj.weight", "4,3,4,4" }, { "squeeze_module.0.conv_in.weight", "4,4,3,3" } });
        const auto more = models_find({ d + "/3d" });
        assert(more.size() == 2 && more[1].type == "Pictures without background" && more[1].path == d + "/3d/cut/model.safetensors" && more[1].missing.empty() && more[0].missing.empty() && more[0].path == here[0].path + "," + d + "/3d/cut/model.safetensors"); // a background remover belongs to it and may be missing
        one("cut1/model.safetensors", { { "bb.patch_embed.proj.weight", "4,3,4,4" }, { "squeeze_module.0.conv_in.weight", "4,4,3,3" } });
        models_known_use(models_known(KNOWN_MODELS_FILE));
        for (const auto & m : models_find({ d + "/3d" })) { // both files are called model.safetensors
            if (m.type == "Pictures without background") { assert(m.acronym == (m.path == d + "/3d/cut/model.safetensors" ? "brn2" : "brn1")); }
            if (m.type == "3D objects") { assert(m.path == more[0].path && m.acronym == "trl2"); } // with the newer one
        }
        models_known_use({});
        // a second 3D model beside it, whose picture encoder is a larger one of the same kind
        one("idol/net.safetensors", { { "repo_layers.0.freqs_0", "4" }, { "pos_pe", "1,4,3" } });
        one("idol/an-eye.safetensors", { { "embeddings.register_tokens", "1,4,4" }, { "layer.0.layer_scale1.lambda1", "4" }, { "layer.0.mlp.gate_proj.weight", "4,4" } });
        one("idol/points.safetensors", { { "l_embedder.mlp.0.weight", "4,4" }, { "blocks.0.cross_attn.to_q.weight", "4,4" } });
        const auto idol = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "Idol") { return m; } } return listed_model {}; };
        assert(!idol().missing.empty());
        one("idol/splats.safetensors", { { "points_offset_perturbation", "4,3" }, { "blocks.0.self_attn.to_qkv.weight", "4,4" }, { "blocks.0.cross_attn.to_q.weight", "4,4" } });
        one("vae/flux2-vae.safetensors", { { "bn.running_mean", "4" }, { "encoder.conv_in.weight", "4,3,3,3" }, { "decoder.conv_in.weight", "4,4,3,3" }, { "decoder.post_quant_conv.weight", "4,4,1,1" } });
        const std::string i = "," + d + "/3d/idol/";
        assert(idol().missing.empty() && idol().path == d + "/3d/idol/net.safetensors" + i + "an-eye.safetensors" + i + "points.safetensors" + i + "splats.safetensors," + d + "/3d/vae/flux2-vae.safetensors," + d + "/3d/cut/model.safetensors");
        for (const auto & m : models_find({ d + "/3d" })) { if (m.name == more[0].name) { assert(m.path == more[0].path); } } // TRELLIS keeps its own
        // a third one, which takes the decoder of rough shapes from TRELLIS
        one("scene/net.safetensors", { { "refiner.bottleneck_stage.0.conv1.weight", "4,4" }, { "encoder.backbone.pos_embed", "1,4,4" } });
        { bool there = false; for (const auto & m : models_find({ d + "/3d" })) { there |= m.name == "Mundus" && m.missing.empty(); } assert(there); }
        one("bones/net.safetensors", { { "vae.model.cond_quant.weight", "4,4" }, { "transformer.lm_head.weight", "4,4" } });
        { bool there = false; for (const auto & m : models_find({ d + "/3d" })) { there |= m.name == "SkinTokens" && m.missing.empty(); } assert(there); }
        one("hunyuan/net.safetensors", { { "model.blocks.0.attn1.to_q.weight", "4,4" }, { "vae.geo_decoder.query_proj.weight", "4,4" } });
        { bool there = false; for (const auto & m : models_find({ d + "/3d" })) { there |= m.name == "Hunyuan3D" && m.missing.empty() && m.path == d + "/3d/hunyuan/net.safetensors," + d + "/3d/cut/model.safetensors"; } assert(there); }
        { // with colours: three more files, one of them as a program of its publisher saved it
            const auto coloured = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "Hunyuan3D with colours") { return m; } } return listed_model {}; };
            assert(coloured().name.empty());
            one("hunyuan/paint.safetensors", { { "unet_dual.conv_in.weight", "4,4" }, { "unet.learned_text_clip_mr", "4,4" } });
            one("hunyuan/vae.safetensors", { { "encoder.mid_block.attentions.0.query.weight", "4,4" }, { "decoder.conv_in.weight", "512,4,3,3" } });
            assert(!coloured().missing.empty());
            one("hunyuan/giant.safetensors", { { "embeddings.position_embeddings", "1,2,1536" }, { "encoder.layer.0.layer_scale1.lambda1", "1536" } });
            assert(coloured().missing.empty() && coloured().path == d + "/3d/hunyuan/net.safetensors," + d + "/3d/cut/model.safetensors," + d + "/3d/hunyuan/paint.safetensors," + d + "/3d/hunyuan/vae.safetensors," + d + "/3d/hunyuan/giant.safetensors");
        }
        // Kandinsky3D: two networks with the same names and two such decoders, told apart by their widths. It takes the larger eye
        const auto kan = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "Kandinsky3D") { return m; } } return listed_model {}; };
        for (const auto & [name, n] : { std::pair<std::string, std::string> { "fine", "128" }, { "low", "32" } }) {
            assert(kan().missing.empty() == (name == "fine"));
            one("kan/" + name + ".safetensors", { { "dit.flow.blocks.0.cond_cross_kscale", "4,4" }, { "dit.latmean", n } });
            one("kan/" + name + "-decoder.safetensors", { { "vae.occ_decoder.coarse_pos.weight", "4,4" }, { "vae.decoder.input_map.weight", "4," + n } });
        }
        assert(kan().missing.empty() && kan().path.find("/kan/fine.safetensors," + d + "/3d/kan/low.safetensors," + d + "/3d/kan/low-decoder.safetensors," + d + "/3d/kan/fine-decoder.safetensors," + d + "/3d/idol/an-eye.safetensors") != std::string::npos);
        // its colours are an entry of their own, the painter may stand in several files
        const auto coloured = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "Kandinsky3D with colours") { return m; } } return listed_model {}; };
        assert(coloured().name.empty());
        one("kan/looks-vae.safetensors", { { "decoder.conv_in.weight", "1024,16,3,3" }, { "decoder.up_blocks.0.resnets.3.conv1.weight", "4,4,3,3" } });
        assert(!coloured().missing.empty());
        one("kan/looks-1.safetensors", { { "transformer_blocks.0.norm1.linear.weight", "49152,512" } });
        one("kan/looks-2.safetensors", { { "transformer_blocks.9.norm1.linear.weight", "49152,512" } });
        assert(coloured().missing.empty() && kan().path.find("looks") == std::string::npos && coloured().path == kan().path + "," + d + "/3d/kan/looks-1.safetensors," + d + "/3d/kan/looks-2.safetensors," + d + "/3d/kan/looks-vae.safetensors");
        // Grog3D: networks of the same shape as those of TRELLIS, whose eye and decoders it takes
        const auto grog = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "Grog3D") { return m; } } return listed_model {}; };
        for (const auto & [name, n] : { std::pair<std::string, std::string> { "shape", "4,32" }, { "places", "4,8" }, { "looks", "4,64" } }) {
            one("grog/" + name + ".safetensors", { { "point_conditioning.aggregator.input_projection.weight", "4,31" }, { "blocks.0.self_attn.to_qkv.weight", "4,4" }, { "blocks.0.modulation", "4" }, { "input_layer.weight", n } });
        }
        assert(!grog().missing.empty());
        one("grog/vggt.safetensors", { { "aggregator.camera_token", "1,2,1,4" }, { "dense_head.proj_conf.weight", "4,4,1,1" } });
        assert(grog().missing.empty());
        for (const auto & m : models_find({ d + "/3d" })) { if (m.name == more[0].name) { assert(m.path == more[0].path); } } // and TRELLIS keeps its own
        const auto flito = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "FLiTo") { return m; } } return listed_model {}; };
        one("flito/net.safetensors", { { "velocity_estimator_ema.module.pos_mtx", "4,4" } });
        one("flito/coarse.safetensors", { { "voxel_decoder.net.init_query", "4,4" } });
        assert(!flito().missing.empty());
        one("flito/an-eye.safetensors", { { "embeddings.register_tokens", "1,4,4" }, { "encoder.layer.0.layer_scale1.lambda1", "4" } });
        assert(flito().missing.empty() && flito().path.find("/flito/net.safetensors," + d + "/3d/flito/coarse.safetensors," + d + "/3d/flito/an-eye.safetensors,") != std::string::npos && flito().path.find("/3d/cut/model.safetensors") != std::string::npos);
        for (const auto & m : models_find({ d + "/3d" })) { if (m.name == more[0].name) { assert(m.path == more[0].path); } }
        const auto coarse = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "VecShape") { return m; } } return listed_model {}; };
        one("shape/net.safetensors", { { "layers.13.skip_linear.weight", "4,4" }, { "layers.0.cross_attn.query_norm.weight", "4" } });
        one("shape/field.safetensors", { { "field.coordinate_input.weight", "4,4" }, { "transformer.0.packed.weight", "4,4" } });
        assert(!coarse().missing.empty()); // an encoder with registers is not the one it learned with
        one("shape/an-eye.safetensors", { { "embeddings.position_embeddings", "1,4,4" }, { "encoder.layer.0.layer_scale1.lambda1", "1024" } });
        assert(coarse().missing.empty() && coarse().path.find("/shape/net.safetensors," + d + "/3d/shape/field.safetensors," + d + "/3d/shape/an-eye.safetensors,") != std::string::npos);
        // Direct3D goes on from its mesh. Only the names of its files tell its networks apart
        const auto finer = [&] { for (const auto & m : models_find({ d + "/3d" })) { if (m.name == "Direct3D") { return m; } } return listed_model {}; };
        assert(finer().name.empty());
        one("shape/it_1024_bf16.safetensors", { { "decoder.res_blocks.0.compact_proj.weight", "4,4" }, { "decoder.final_layer.linear.weight", "1,4" } });
        assert(finer().missing == "its other parts");
        one("shape/it_512_bf16.safetensors", { { "decoder.res_blocks.0.compact_proj.weight", "4,4" }, { "decoder.final_layer.linear.weight", "1,4" } });
        assert(finer().missing.empty() && finer().path.find("/shape/it_512_bf16.safetensors," + d + "/3d/shape/it_1024_bf16.safetensors," + d + "/3d/idol/an-eye.safetensors") != std::string::npos);
        assert(coarse().missing.empty() && coarse().path.find("it_512") == std::string::npos);
        // saved by hand under any name, each still answers to the name of the shipped list. (Direct3D alone is told by names, so they keep their ends)
        std::filesystem::create_directories(d + "/byhand");
        int n_saved = 0;
        for (const auto & f : std::filesystem::recursive_directory_iterator(d + "/3d")) {
            if (f.is_regular_file()) { std::filesystem::copy_file(f.path(), d + "/byhand/saved-" + std::to_string(n_saved++) + "-" + f.path().filename().string()); }
        }
        models_known_use(models_known(KNOWN_MODELS_FILE));
        std::set<std::string> byhand;
        for (const auto & m : models_find({ d + "/byhand" })) { byhand.insert(m.acronym); }
        for (const char * name : { "trl2", "idol", "flito", "mnd", "bone", "grog", "vecs", "d3d", "hy3d", "hy3dc", "kan3", "kan3c", "brn1", "brn2" }) {
            if (!byhand.count(name)) { fprintf(stderr, "saved by hand, not known as %s\n", name); }
            assert(byhand.count(name));
        }
        models_known_use({});
        std::filesystem::remove_all(d + "/byhand");
        std::filesystem::remove_all(d + "/3d");
    }
    {   // a list of another computer: its paths are put right by the names of the files, those of files that are not here stay
        std::filesystem::create_directories(d + "/moved/deep");
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen3");
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(g, "tokenizer.chat_template", "x");
        assert(gguf_write_to_file(g, (d + "/moved/deep/mine.gguf").c_str(), true));
        gguf_free(g);
        std::ofstream(d + "/moved/models.ini") << "; note\n[mymo]\nmodel = /somewhere/else/mine.gguf\n; url = https://h/mine.gguf\n\n[gone]\nmodel = C:\\far\\gone.gguf\n";
        for (int pass = 0; pass < 2; pass++) { // the second one reads what the first one wrote
            const auto there = models_find({ d + "/moved" });
            assert(there.size() == 1 && there[0].acronym == "mymo" && there[0].path == d + "/moved/deep/mine.gguf");
        }
        const auto now = models_ini_read(d + "/moved");
        assert(now.size() == 2 && now[0].files[0] == d + "/moved/deep/mine.gguf" && now[0].urls.size() == 1 && now[1].files[0] == "C:\\far\\gone.gguf");
        std::filesystem::remove_all(d + "/moved");
    }
    assert(models_moved_file("/x/a.gguf", { "D:\\m\\a.gguf", "D:\\m\\b.gguf" }) == "D:\\m\\a.gguf");
    assert(models_moved_file("/x/a.gguf", { "/m/1/a.gguf", "/m/2/a.gguf" }).empty()); // two of that name: none is taken
    assert(models_moved_file("/x/flux/a.gguf", { "/m/qwen/a.gguf", "/m/flux/a.gguf" }) == "/m/flux/a.gguf");
    assert(models_moved_file("/x/flux/model.safetensors", { "/m/other/model.safetensors" }).empty()); // such a name says nothing alone
    assert(models_moved_file("C:\\x\\flux\\model.safetensors", { "/m/flux/model.safetensors" }) == "/m/flux/model.safetensors");
    {   // the size of a text model counts the largest draft beside it that fits: same vocabulary and width, small beside it. Those of a list stand in its comments
        const auto write = [&](const std::string & name, uint32_t width, int words, bool heads, int64_t n) {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "qwen3");
            gguf_set_val_u32(g, "qwen3.embedding_length", width);
            gguf_set_val_u32(g, "qwen3.block_count", heads ? 1 : 4);
            if (heads) { gguf_set_val_u32(g, "qwen3.nextn_predict_layers", 1); }
            gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
            gguf_set_val_str(g, "tokenizer.chat_template", "x");
            std::vector<const char *> all(words, "w");
            gguf_set_arr_str(g, "tokenizer.ggml.tokens", all.data(), all.size());
            ggml_context * ctx = ggml_init({ 1 << 20, nullptr, false });
            ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            ggml_set_name(x, heads ? "blk.0.nextn.eh_proj.weight" : "token_embd.weight");
            gguf_add_tensor(g, x);
            assert(gguf_write_to_file(g, (d + "/drafts/" + name).c_str(), false));
            gguf_free(g);
            ggml_free(ctx);
        };
        std::filesystem::create_directories(d + "/drafts");
        write("big.gguf", 64, 8, false, 100000);
        const auto draft = [&] { for (const auto & m : models_find({ d + "/drafts" })) { if (m.name == "big") { return m.draft; } } return 1ull; };
        assert(draft() == 0);
        write("mtp-other.gguf", 32, 8, true, 20000); // the width of another model
        assert(draft() == 0);
        write("mtp-big.gguf", 64, 8, true, 10000);
        assert(draft() == std::filesystem::file_size(d + "/drafts/mtp-big.gguf"));
        std::filesystem::remove_all(d + "/drafts");
        size_t sized = 0;
        for (const auto & e : models_ini_file(KNOWN_MODELS_FILE)) { sized += e.size > 100000000; if (e.acronym == "qi21") { assert(e.urls.size() == 3 && e.size == 13300000000ull); } }
        assert(sized > 70);
        for (const auto & [model, encoder] : { std::pair<const char *, const char *> { "wan22", "umt5" }, { "w22i", "umt5" }, { "w22t", "umt5" }, { "fl2", "qw34" }, { "zi", "qw34" }, { "fl3", "qv34" }, { "kr2", "qv34" }, { "idg", "qv38" }, { "qi21", "qv38" } }) {
            const auto urls = models_needed(KNOWN_MODELS_FILE, model), own = models_needed(KNOWN_MODELS_FILE, encoder); // each brings the text encoder that it needs, which has one entry and one folder
            assert(own.size() == 1 && std::count(urls.begin(), urls.end(), own[0]) == 1);
            for (const auto & e : models_ini_file(KNOWN_MODELS_FILE)) { assert(e.acronym == encoder || std::count(e.urls.begin(), e.urls.end(), own[0]) == 0); }
        }
        for (const auto & e : models_ini_file(KNOWN_MODELS_FILE)) { assert(e.cpu == (e.acronym == "kkr" || e.acronym == "omni")); }
    }
    {   // music: its network with its sound decoder and its own text model, not the larger language model beside them
        const auto write = [&](const std::string & name, const char * arch, uint32_t width, const char * tensor) {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", arch);
            if (width) { gguf_set_val_u32(g, "qwen3.embedding_length", width); gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2"); }
            ggml_context * ctx = ggml_init({ 4096, nullptr, false });
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 2, 2);
            ggml_set_name(x, tensor);
            gguf_add_tensor(g, x);
            assert(gguf_write_to_file(g, (d + "/music/" + name).c_str(), false));
            gguf_free(g);
            ggml_free(ctx);
        };
        std::filesystem::create_directories(d + "/music");
        write("net.gguf", "acestep-dit", 0, "decoder.proj_in.1.weight"); write("sound.gguf", "acestep-vae", 0, "decoder.conv1.weight_v");
        write("a-language-model.gguf", "qwen3", 2560, "token_embd.weight");
        const auto music = [&] { for (const auto & m : models_find({ d + "/music" })) { if (m.type == "Music") { return m; } } return listed_model {}; };
        assert(music().missing == "its text encoder");
        write("text.gguf", "qwen3", 1024, "token_embd.weight");
        for (const auto & m : models_find({ d + "/music" })) { assert(m.type != "Text"); } // one for embeddings has no template for a chat: no chat is sent to it
        assert(music().missing.empty() && music().path.find("sound.gguf") != std::string::npos && music().path.find("text.gguf") != std::string::npos && music().path.find("language") == std::string::npos);
        // another model that reads the same text model takes it from here, a network of that name is none
        const auto there = models_find({ d + "/music" });
        assert(models_text_here(there, "text.gguf") == d + "/music/text.gguf" && models_text_here(there, "a-language-model.gguf") == d + "/music/a-language-model.gguf");
        assert(models_text_here(there, "net.gguf").empty() && models_text_here(there, "ext.gguf").empty());
        std::filesystem::create_directories(d + "/music/deep");
        for (const char * name : { "Wan2.1_VAE.safetensors", "model.safetensors" }) { std::ofstream(d + "/music/deep/" + name) << "x"; }
        assert(models_file_here({ d + "/none", d + "/music" }, "Wan2.1_VAE.safetensors") == d + "/music/deep/Wan2.1_VAE.safetensors"); // no model uses it yet
        assert(models_file_here({ d + "/music" }, "model.safetensors").empty() && models_file_here({ d + "/music" }, "VAE.safetensors").empty());
        assert(models_text_here(there, "net.gguf", true) == d + "/music/net.gguf"); // named by the shipped list
        // MOSS-TTS: its backbone is a text model like any other, the file of its codec beside it makes speech of it
        std::filesystem::remove_all(d + "/music");
        std::filesystem::create_directories(d + "/music");
        write("moss-tts-v1.5-q8_0.extras.gguf", "moss_tts_delay", 0, "moss.audio_embed.0.weight");
        write("moss-tts-v1.5-q4_k_m.gguf", "qwen3", 4096, "token_embd.weight"); write("another-model-q8_0.gguf", "qwen3", 4096, "token_embd.weight");
        const auto speech = models_find({ d + "/music" });
        assert(speech.size() == 2 && speech[0].type != speech[1].type);
        for (const auto & m : speech) { assert((m.type == "Speech") == (m.path == d + "/music/moss-tts-v1.5-q4_k_m.gguf," + d + "/music/moss-tts-v1.5-q8_0.extras.gguf")); }
        std::filesystem::remove_all(d + "/music");
    }
    {   // all in one folder: a network takes the text model whose rows it reads, not the first one that lies there
        std::filesystem::create_directories(d + "/flat");
        const auto write = [&](const std::string & name, const char * arch, uint32_t width, const char * tensor, int64_t n, const char * flag) {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", arch);
            if (flag) { gguf_set_val_bool(g, flag, true); }
            if (width) { gguf_set_val_u32(g, (std::string(arch) + ".embedding_length").c_str(), width); gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2"); }
            ggml_context * ctx = ggml_init({ 1 << 18, nullptr, false });
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 2);
            ggml_set_name(x, tensor);
            gguf_add_tensor(g, x);
            assert(gguf_write_to_file(g, (d + "/flat/" + name).c_str(), false));
            gguf_free(g);
            ggml_free(ctx);
        };
        const auto clip = [&] { for (const auto & m : models_find({ d + "/flat" })) { if (m.name.find("Wan") == 0) { return m; } } return listed_model {}; };
        write("mmproj-Wan2.2.gguf", "clip", 0, "v.gen.dit.text_embedding.0.weight", 4096, "clip.has_gen_image_encoder");
        write("Qwen3-4B.gguf", "qwen3", 2560, "token_embd.weight", 2, nullptr);
        write("Qwen3-8B.gguf", "qwen3", 4096, "token_embd.weight", 2, nullptr); // the width is right, the kind is not
        assert(clip().missing == "its text encoder" && clip().path == d + "/flat/mmproj-Wan2.2.gguf");
        write("umt5.gguf", "t5encoder", 4096, "token_embd.weight", 2, nullptr);
        assert(clip().missing.empty() && clip().path == d + "/flat/mmproj-Wan2.2.gguf," + d + "/flat/umt5.gguf");
        std::filesystem::remove_all(d + "/flat");
    }
    {   // MiniMax H3 makes clips, its picture model has the same layers but a table of times and no sound
        std::filesystem::create_directories(d + "/h3");
        const auto type_of = [&](const std::string & name, std::initializer_list<const char *> tensors) -> std::string {
            gguf_context * g = gguf_init_empty();
            ggml_context * ctx = ggml_init({ 4096, nullptr, false });
            for (const char * t : tensors) {
                ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
                ggml_set_name(x, t);
                gguf_add_tensor(g, x);
            }
            assert(gguf_write_to_file(g, (d + "/h3/" + name).c_str(), false));
            gguf_free(g);
            ggml_free(ctx);
            for (const auto & m : models_find({ d + "/h3" })) { if (m.path.find(name) != std::string::npos) { return m.clips ? "Clips" : "Pictures"; } }
            return "";
        };
        assert(type_of("clip-net.gguf", { "video_patch_proj.weight", "audio_patch_proj.weight", "adaln_t_table" }) == "Clips");
        assert(type_of("picture-net.gguf", { "adaln_t_table", "video_patch_proj.weight" }) == "Pictures");
        std::filesystem::remove_all(d + "/h3");
    }
    {   // a voice: the width its sound file tells is the one of the voice encoder, not of the model it belongs to
        std::filesystem::create_directories(d + "/voice");
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "llama");
        gguf_set_val_u32(g, "llama.embedding_length", 1024);
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        assert(gguf_write_to_file(g, (d + "/voice/chatty-Q8_0.gguf").c_str(), false));
        gguf_free(g);
        g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "clip");
        gguf_set_val_bool(g, "clip.has_audio_encoder", true);
        gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
        gguf_set_val_u32(g, "clip.audio.projection_dim", 80);
        assert(gguf_write_to_file(g, (d + "/voice/mmproj-chatty-F16.gguf").c_str(), false));
        gguf_free(g);
        const auto here = models_find({ d + "/voice" });
        assert(here.size() == 1 && here[0].type == "Speech" && here[0].path == d + "/voice/chatty-Q8_0.gguf," + d + "/voice/mmproj-chatty-F16.gguf");
        gguf_set_val_str(g = gguf_init_empty(), "general.architecture", "clip");
        gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
        gguf_set_val_str(g, "clip.gen.audio.projector_type", "yue2_gen");
        assert(gguf_write_to_file(g, (d + "/voice/mmproj-chatty-F16.gguf").c_str(), false));
        gguf_free(g);
        std::filesystem::last_write_time(d + "/voice/mmproj-chatty-F16.gguf", std::filesystem::file_time_type::clock::now() + std::chrono::seconds(5));
        assert(models_find({ d + "/voice" })[0].type == "Music"); // it sings
        std::filesystem::remove_all(d + "/voice");
    }
    const auto k = models_ini_read(d);
    assert(k.size() == 3 && k[0].acronym == "muse" && !k[0].lora && k[0].files.size() == 2 && k[0].urls[1] == "https://h/1/v.safetensors" && k[1].lora && k[1].files[0] == d + "/p.safetensors");
    assert(models_place(d, k, "https://h/1/a.gguf", "a.gguf") == d + "/a.gguf" && models_place(d, k, "https://h/2/a.gguf", "a.gguf") == d + "/2-a.gguf" && models_place(d, k, "https://h/b.gguf", "b.gguf") == d + "/b.gguf");
    { // licences: the longest key counts, a strict one asks
        const auto table = models_licences(KNOWN_MODELS_FILE);
        const std::string hf = "https://huggingface.co/";
        const auto line = [&](const std::string & file) { return licences_line(licences_of(table, { file })); };
        assert(line(hf + "Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/x.gguf") == "Apache 2.0" && line("/m/q/Qwen3.8-Flash-Next-IQ3_S.gguf") == "Qwen Community 1.0");
        assert(line("/m/image/minimax-h3/minimax_h3_video_vae_fp16.safetensors") == "Not allowed in the EU, the UK, South Korea and the USA: MiniMax H3 Community");
        assert(licences_of(table, { "C:\\m\\minimax-h3-image\\vae\\a.safetensors" }).at(0).name == "MiniMax H3 Image Community" && line("/supir/a/b/c/other.gguf").empty());
        assert(licences_of(table, { "/m/hy/Hy4.1-flash-GSQ.gguf", "/m/hy/Hy4.1-flash-GSQ-2.gguf" }).size() == 1);
        for (const auto & l : table) { assert(!l.name.empty() && l.url.rfind("https://", 0) == 0); }
        for (const auto & e : models_known(KNOWN_MODELS_FILE)) { // no model of the shipped list is without one
            // nor one that makes pictures, clips or songs without what the chat page shows of it before it is downloaded. YuE 2 sings word by word and has no steps
            if (e.type == "Pictures and clips" || e.type == "Clips" || e.type.rfind("Larger", 0) == 0 || (e.type == "Music" && e.acronym != "yu2")) {
                const char * has = e.type.rfind("Larger", 0) == 0 ? "\"scales\":[" : "\"steps\":";
                if (e.usual.empty() || e.usual.front() != '{' || e.usual.back() != '}' || e.usual.find(has) == std::string::npos) { printf("no usual settings: %s\n", e.acronym.c_str()); assert(false); }
            }
            for (const auto & url : e.urls) { if (line(url).empty()) { printf("no licence: %s %s\n", e.acronym.c_str(), url.c_str()); assert(false); } }
        }
        assert(licence_repo(hf + "a/b/resolve/main/c.gguf") == "a/b" && licence_repo("https://h/a/b/resolve/main/c").empty());
        const auto tags = [](const char * licence, const char * name, const char * link) { return licence_of_tags("a/b", licence, name, link); };
        assert(licence_free(tags("apache-2.0", "", "")) && licence_free(tags("mit", "", "")) && tags("cc-by-nc-4.0", "", "").limit == "Not for commercial use" && tags("other", "own-one", "LICENSE").url == hf + "a/b");
        for (const char * licence : { "", "other", "openrail", "gemma", "cc-by-nc-4.0", "cc-by-sa-4.0", "llama3" }) { assert(!licence_free(tags(licence, "", "")) && !licence_free(tags(licence, "MIT", ""))); } // it may call itself anything
        for (const auto & [name, free] : std::map<std::string, bool> { { "q36g2", true }, { "zi", true }, { "tny", true }, { "tnysk", true }, { "sd", false }, { "h3", false }, { "h3i", false }, { "trl2", false }, { "brn2", false }, { "ltx25", false } }) { // those of the shipped list
            const auto urls = models_needed(KNOWN_MODELS_FILE, name);
            if (urls.empty() || free != std::all_of(urls.begin(), urls.end(), [&](const std::string & u) { const auto l = licences_of(table, { u }); return !l.empty() && licence_free(l[0]); })) { printf("licence of %s\n", name.c_str()); assert(false); }
        }
        for (const char * licence : { "bsd-3-clause", "isc", "unlicense", "cc0-1.0", "cc-by-4.0" }) { assert(licence_free(tags(licence, "", "")) && !tags(licence, "", "").url.empty()); }
        for (const auto & e : models_ini_file(KNOWN_MODELS_FILE)) { // the line of each model says what the table says of its files
            if (!e.urls.empty() && e.licence != licences_named(licences_of(table, e.urls))) { printf("[%s]\nlicence = %s\n", e.acronym.c_str(), licences_named(licences_of(table, e.urls)).c_str()); assert(false); }
        }
        { // a voice whose file holds a template for a chat speaks all the same; a model that talks and hears does not
            const auto known = models_ini_file(KNOWN_MODELS_FILE);
            assert(models_speak({ "audio" }, "/m/any.gguf", known) && models_speak({ "text", "audio" }, "/m/drama-3-Q4_K_M.gguf,/m/b.gguf", known));
            assert(!models_speak({ "text", "audio" }, "/m/any.gguf", known) && !models_speak({ "text" }, "/m/drama-3-Q4_K_M.gguf", known));
        }
        // a copy that calls itself free stays barred by its name or by what it was made of
        const auto copy = [&](const std::string & file, const std::vector<std::string> & bases) { return licence_of_copy(table, tags("apache-2.0", "", ""), hf + file, bases); };
        for (const char * file : { "x/Hunyuan3D-2.1-fast/resolve/main/a.gguf", "x/hunyuan_video_15/resolve/main/a.gguf", "x/fast/resolve/main/minimax_h3_q4.gguf" }) { assert(copy(file, {}).limit.find("the EU") != std::string::npos); }
        assert(copy("x/fast-clips/resolve/main/a.gguf", { "a/b", "MiniMaxAI/MiniMax-H3" }).name == "MiniMax H3 Community" && licence_free(copy("x/fast-clips/resolve/main/a.gguf", { "Qwen/Qwen3-8B" })));
        const model_licence own { "", "Own", "https://l", "Research only" };
        const auto text = licence_held_text("x", { { own, "https://h/u/a.bin", "/m/a.bin" }, { { "", "B", "https://b", "" }, "https://h/c", "/m/c" }, { own, "https://h/v/a.bin", "/m/2-a.bin" } });
        assert(licence_held_text("x", { { own, hf + "a/b/resolve/main/c.gguf", "/m/c" } }).find("- [c](" + hf + "a/b/resolve/main/c.gguf) from [a/b](https://huggingface.co/a/b)\n") != std::string::npos);
        assert(text.find("can't autodownload `x` due to the nature of its licence.\n") == 0);
        assert(text.find("\nLicence: [Own](https://l). Research only\n- [a.bin](https://h/u/a.bin)\n- [2-a.bin](https://h/v/a.bin)\n\nLicence: [B](https://b)\n- [c](https://h/c)\n") != std::string::npos);
    }
    // projectors as they lie on a real disk
    const auto fits = [](const char * text, long long width, const char * folder, const char * name, const char * of, long long w = 0) { return eyes_points({ text, "/m/x", width, "" }, { name, folder, w ? w : width, of }); };
    assert(fits("Qwen3.8-27B-IQ4_NL", 5120, "/p/q27", "mmproj-BF16", "Qwen3.8 27B") == 4 && fits("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS", 2048, "/p/qwen4", "mmproj-BF16", "Qwen4-35B-A3B") == 4);
    assert(fits("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS", 2048, "/p/qwen36", "mmproj-BF16", "Qwen3.6 35B A3B") == 0 && fits("Kimi-K3.1-Pro-IQ1_S", 7168, "/p/k31", "mmproj-BF16", "Base") == 1);
    assert(fits("gemma-4-31B-it-UD-Q4_K_XL", 5376, "/p/gemma31", "mmproj-BF16", "Gemma 4 31B It") == 4 && fits("Qwen3.8-27B-IQ4_NL", 5120, "/p/ds", "mmproj-DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash") == 0);
    assert(fits("GLM-5.4-GSQ-RCO-IQ2_XXS", 6144, "/p/glm", "GLM-5.3-Flash-mmproj-BF16", "Glm53Flash", 4096) == 0 && fits("OLMoE-1B-7B", 2048, "/p/qwen36", "mmproj-BF16", "Qwen3.6 35B A3B") == 0);
    const auto cards = cards_of("Available devices:\n  CUDA0: NVIDIA GeForce RTX 3090 (24118 MiB, 12059 MiB free) at 0000:41:00.0 x16g4\n  CUDA1: X (1024 MiB, 512 MiB free)\n  Vulkan0: NVIDIA GeForce RTX 3090 (24576 MiB, 23853 MiB free)\n");
    assert(cards.size() == 2 && cards[0].name == "NVIDIA GeForce RTX 3090" && cards[0].device == "CUDA0" && cards[0].bus == "0000:41:00.0" && link_name(cards[0].slot, 0) == "PCIe 4.0 x16, 31.5 GB/s" && link_name("", 12) == "12.0 GB/s measured" && cards[1].free == 0.5 && cards[1].all == 1.0);
    std::filesystem::remove_all(dir);
    printf("ok\n");
}
