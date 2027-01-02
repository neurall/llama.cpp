#include "server-models-list-fork.h"

#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "log.h"
#include "mtmd-parts.h"
#include "server-hear-fork.h"
#include "mtmd.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <mutex>
#include <regex>
#include <atomic>
#include <set>
#include <cstring>

namespace fs = std::filesystem;

static const std::vector<std::string> TYPES = { "Text", "Text, reads pictures or sound", "Speech", "Pictures and clips", "LoRA", "Larger pictures and clips", "Music", "Text, no chat", "3D objects", "Pictures without background", "Listening" }; // Text, no chat: no template for a chat, a base model or one for embeddings

static std::vector<named_model> g_known; // set once, before the first chat
// changes while chats read it, when a model gets another name: a new table takes the place of the old one, which stays for who still reads it.
// shortcut: the old one is never freed, a few KB a rename, a lock around every reader if names ever change by themselves
static std::atomic<const std::map<std::string, std::string> *> g_alias { new std::map<std::string, std::string>() };
static std::vector<std::pair<std::string, std::string>> g_profiles; // part of a name, its settings as JSON
static std::vector<std::string> g_popular; // parts of names, the best known first

void models_known_use(std::vector<named_model> known) { g_known = std::move(known); }

bool models_on_cpu(const std::string & files) {
    const auto name_of = [](const std::string & path) { return path.substr(path.find_last_of("/\\") + 1); };
    for (const auto & f : string_split<std::string>(files, ',')) {
        for (const auto & k : g_known) { if (k.cpu && !k.urls.empty() && name_of(k.urls[0]) == name_of(f)) { return true; } }
    }
    return false;
}

void models_alias_use(const std::vector<std::string> & files) {
    std::map<std::string, std::string> alias;
    decltype(g_popular) popular;
    decltype(g_profiles) profiles;
    for (const auto & file : files) {
        for (const auto & e : models_ini_file(file)) {
            for (size_t i = 0; e.acronym == "alias" && i < e.also.size(); i++) { alias.insert({ e.also[i], e.needs[i] }); } // the first file wins
            for (size_t i = 0; e.acronym == "profiles" && i < e.also.size(); i++) { profiles.push_back({ e.also[i], e.needs[i] }); }
            if (e.acronym == "popular" && popular.empty()) { popular = e.also; }
        }
    }
    for (auto it = alias.begin(); it != alias.end();) { it = alias.count(it->second) ? alias.erase(it) : std::next(it); } // one step, no circles
    g_alias = new std::map<std::string, std::string>(std::move(alias));
    if (popular != g_popular)   { g_popular = std::move(popular); } // a rename leaves them as they are: no chat reads them while they are written
    if (profiles != g_profiles) { g_profiles = std::move(profiles); }
}

const std::map<std::string, std::string> & models_aliases() { return *g_alias.load(); }

std::string models_alias(const std::string & word) {
    const auto & alias = models_aliases();
    const auto it = alias.find(word);
    return it == alias.end() ? word : it->second;
}

std::string models_known_name(const std::string & said) {
    const std::string word = models_alias(said);
    for (const auto & k : g_known) { if (std::find(k.also.begin(), k.also.end(), word) != k.also.end()) { return k.acronym; } }
    return word;
}

static std::string lower(std::string s) {
    for (char & c : s) { c = (char) std::tolower((unsigned char) c); }
    return s;
}

static bool holds(const std::string & text, const char * word) {
    return text.find(word) != std::string::npos;
}

std::vector<std::string> model_folders(const std::string & list) {
    std::error_code ec;
    if (list.empty() || fs::is_directory(fs::u8path(list), ec)) {
        return list.empty() ? std::vector<std::string>() : std::vector<std::string> { list };
    }
    std::vector<std::string> res;
    for (const auto & folder : string_split<std::string>(list, ',')) {
        if (!folder.empty()) { res.push_back(folder); }
    }
    return res;
}

std::string folders_joined(const std::string & a, const std::string & b) {
    if (a.empty() || b.empty()) { return a + b; }
    std::string res = a;
    const auto same = [](const std::string & f) { const auto p = fs::u8path(f).lexically_normal(); return (p.has_filename() ? p : p.parent_path()).generic_u8string(); };
    auto has = model_folders(a);
    for (const auto & f : model_folders(b)) {
        if (std::none_of(has.begin(), has.end(), [&](const std::string & h) { return same(h) == same(f); })) { res += "," + f; has.push_back(f); }
    }
    return res;
}

std::string folders_there(const std::vector<std::string> & named) {
    std::string res;
    std::error_code ec;
    for (const auto & f : named) {
        if (fs::is_directory(fs::u8path(f), ec)) { res = folders_joined(res, fs::absolute(fs::u8path(f), ec).lexically_normal().u8string()); }
    }
    return res;
}

std::vector<std::string> models_up(const std::string & from) {
    std::vector<std::string> res;
    std::error_code ec;
    for (auto at = fs::absolute(fs::u8path(from), ec).lexically_normal(); !ec && !at.empty(); at = at.parent_path()) {
        std::error_code not_there;
        if (fs::is_directory(at / "models", not_there)) { res.push_back((at / "models").u8string()); }
        if (at == at.parent_path()) { break; }
    }
    return res;
}

static std::vector<std::string> g_config_folders;

std::vector<std::string> models_config_folders(const std::string & file) {
    std::vector<std::string> res;
    std::ifstream f(fs::u8path(file));
    bool model = false;
    for (std::string line; std::getline(f, line);) {
        line = string_strip(line);
        if (!line.empty() && line[0] == '[') { model = line != "[*]" && line != "[default]"; continue; }
        const size_t eq = line.find('=');
        if (!model || eq == std::string::npos || string_strip(line.substr(0, eq)) != "path") { continue; }
        for (const auto & given : model_folders(string_strip(line.substr(eq + 1)))) {
            const std::string path = string_strip(given);
            std::error_code ec;
            const std::string folder = fs::is_regular_file(fs::u8path(path), ec) ? fs::u8path(path).parent_path().u8string() : path;
            if (std::find(res.begin(), res.end(), folder) == res.end()) { res.push_back(folder); }
        }
    }
    return res;
}

std::string models_config_value(const std::string & file, const std::string & key) {
    std::ifstream f(fs::u8path(file));
    for (std::string line; std::getline(f, line);) {
        line = string_strip(line);
        if (!line.empty() && line[0] == '[' && line != "[*]" && line != "[default]") { break; }
        const size_t eq = line.find('=');
        if (eq != std::string::npos && string_strip(line.substr(0, eq)) == key) { return string_strip(line.substr(eq + 1)); }
    }
    return "";
}

void models_config_use(const std::string & file) { g_config_folders = models_config_folders(file); }

std::vector<std::string> model_folders_looked(const std::string & list, const std::vector<std::string> & downloads, const std::string & from) {
    auto res = model_folders(list);
    if (res.empty()) {
        res = models_up(from);
        res.insert(res.begin(), ".");
        res.insert(res.end(), downloads.begin(), downloads.end());
    }
    for (const auto & folder : g_config_folders) { if (std::find(res.begin(), res.end(), folder) == res.end()) { res.push_back(folder); } }
    return res;
}

// what one file is
struct file_facts {
    unsigned long long size = 0;
    fs::file_time_type time {};
    mtmd_file_kind kind = MTMD_FILE_UNKNOWN;
    bool chats = false, sees = false, hears = false, speaks = false, makes_pictures = false, makes_clips = false, makes_music = false;
    bool own_text = false; // a network with a text encoder that no text model runs
    bool listens = false; // writes down speech by itself: server-hear-fork.h
    bool whole = false; // a network that has its text encoder and VAE in the same file
    bool beside = false; // of MOSS-TTS: codes and codec, a text model beside it is its backbone
    int scale = 0;      // of an upscaler's network or decoder: so many times larger
    long long width = 0; // of a text model's rows, of what a projector gives
    long long reads = 0; // of the rows that a picture network takes, one or several of its text model side by side; 0 = not known
    bool t5 = false;     // a text model of that kind, or a network that needs one
    std::string of; // the model a projector says it belongs to
};

// a text model that this network can take its text from
static bool writes_for(const file_facts & net, const file_facts & text) {
    if (text.kind != MTMD_FILE_TEXT || !text.width || !net.reads) { return true; } // shortcut: nothing to compare, the load says what does not fit
    return net.t5 == text.t5 && net.reads % text.width == 0 && net.reads / text.width <= 16;
}

static file_facts read_facts(const std::string & path) {
    file_facts res;
    res.kind = mtmd_file_kind_of(path);
    if (lower(path).find("tinyasr") != std::string::npos && hear_reads_fork(path)) { // the name first: a look into every file would take long
        res.kind    = MTMD_FILE_UNKNOWN;
        res.listens = true;
        return res;
    }
    if (res.kind == MTMD_FILE_UPSCALER || res.kind == MTMD_FILE_VAE) { res.scale = mtmd_upscaler_scale(path); }
    if (res.kind == MTMD_FILE_UPSCALER) { res.whole = mtmd_upscaler_alone(path); }
    if (res.kind == MTMD_FILE_TEXT_TO_ROWS || res.kind == MTMD_FILE_SOUND) { // Breeze TTS 2: text in, codes out, and the codec that is a file of its own
        gguf_context_ptr gguf(path.size() > 5 && lower(path.substr(path.size() - 5)) == ".gguf" ? gguf_init_from_file_long_names(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }) : nullptr);
        const int64_t arch = gguf ? gguf_find_key(gguf.get(), "general.architecture") : -1;
        const std::string of = arch >= 0 ? gguf_get_val_str(gguf.get(), arch) : "";
        res.speaks = of == "breeze-tts-2" || of == "qwen3tts_tokenizer" || of == "higgs-tts" || of == "voxtral_tts" || of == "omnivoice-lm" || of == "omnivoice-tokenizer";
        res.whole  = of == "higgs-tts" || of == "voxtral_tts"; // its codec is in the file
        res.beside = of == "moss_tts_delay";
        res.of     = of.rfind("omnivoice", 0) == 0 ? "omnivoice" : "breeze"; // a codec of the one is none for the other
    }
    if (res.kind != MTMD_FILE_TEXT && res.kind != MTMD_FILE_PACKED && res.kind != MTMD_FILE_NETWORK) {
        return res;
    }
    std::map<std::string, int64_t> rows; // of a network: its tensors by name, with the length of their rows
    const bool plain = res.kind == MTMD_FILE_NETWORK && lower(path).size() > 12 && lower(path).substr(path.size() - 12) == ".safetensors";
    if (plain) { rows = mtmd_safetensors_rows(path); }
    ggml_context * shapes = nullptr;
    gguf_context_ptr gguf(plain ? nullptr : gguf_init_from_file_long_names(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ res.kind == MTMD_FILE_TEXT ? nullptr : &shapes }));
    const ggml_context_ptr meta(shapes);
    for (ggml_tensor * t = shapes ? ggml_get_first_tensor(shapes) : nullptr; t; t = ggml_get_next_tensor(shapes, t)) { rows[t->name] = t->ne[0]; }
    for (const auto & [name, n_row] : rows) {
        for (const char * of : { "text_embedding.0.weight", "txt_in.weight", "txt_in.text_norm.weight", "cap_embedder.1.weight", "llm_cond_proj.weight" }) {
            const size_t n = std::strlen(of);
            if (name.size() >= n && name.compare(name.size() - n, n, of) == 0) { res.reads = n_row; res.t5 = of == std::string("text_embedding.0.weight"); } // Wan
        }
    }
    const auto keys = [&](const char * key) { return gguf_find_key(gguf.get(), key) >= 0; };
    if ((!gguf && !plain) || (gguf && gguf_get_n_tensors(gguf.get()) == 0 && keys("tokenizer.ggml.tokens") && !keys("split.count"))) { // the second: a vocabulary alone, llama.cpp's sources have many
        res.kind = MTMD_FILE_UNKNOWN;
        return res;
    }
    if (res.kind == MTMD_FILE_NETWORK) {
        bool table = false, sound = false; // MiniMax H3 image has a table of times and no sound
        for (auto it = rows.begin(); it != rows.end() && !res.whole; ++it) {
            const std::string & name = it->first;
            table = table || holds(name, "adaln_t_table");
            sound = sound || holds(name, "audio_patch_proj.weight");
            res.whole = holds(name, "first_stage_model.");
            res.makes_music = res.makes_music || name == "decoder.proj_in.1.weight" || name == "dit.memory_tokens"; // ACE-Step, Stable Audio
            res.own_text = res.own_text || name == "dit.memory_tokens";
            for (const char * of : { "patch_embedding.weight", "patchify_proj.weight", "video_patch_proj.weight" }) { res.makes_clips = res.makes_clips || (holds(name, of) && !holds(name, "audio_")); } // Wan, LTX, MiniMax H3
        }
        res.makes_clips = res.makes_clips && (!table || sound);
        return res;
    }
    const auto number = [&](const std::string & key) -> long long {
        const int64_t i = gguf_find_key(gguf.get(), key.c_str());
        return i >= 0 && gguf_get_kv_type(gguf.get(), i) == GGUF_TYPE_UINT32 ? gguf_get_val_u32(gguf.get(), i) : 0;
    };
    const auto flag = [&](const char * key) {
        const int64_t i = gguf_find_key(gguf.get(), key);
        return i >= 0 && gguf_get_kv_type(gguf.get(), i) == GGUF_TYPE_BOOL && gguf_get_val_bool(gguf.get(), i);
    };
    if (res.kind == MTMD_FILE_PACKED) {
        res.sees   = flag("clip.has_vision_encoder");
        res.hears  = flag("clip.has_audio_encoder");
        res.speaks = gguf_find_key(gguf.get(), "clip.has_gen_audio_encoder") >= 0;
        res.makes_pictures = gguf_find_key(gguf.get(), "clip.has_gen_image_encoder") >= 0;
        const auto text = [&](const char * key) -> std::string {
            const int64_t i = gguf_find_key(gguf.get(), key);
            return i >= 0 && gguf_get_kv_type(gguf.get(), i) == GGUF_TYPE_STRING ? gguf_get_val_str(gguf.get(), i) : "";
        };
        res.of = text("general.base_model.0.name");
        if (res.of.empty()) { res.of = text("general.name"); }
        const std::string net = text("clip.gen.image.projector_type");
        const std::string voice = text("clip.gen.audio.projector_type").empty() ? text("clip.projector_type") : text("clip.gen.audio.projector_type");
        res.makes_music = voice == "yue2_gen" || voice == "minimax_music3_gen";
        res.makes_clips = net == "wan" || net == "ltx" || net == "minimax_h3" || net == "magi_2";
        res.width  = std::max({ number("clip.vision.projection_dim"), number("clip.audio.projection_dim"), number("clip.projection_dim") });
        return res;
    }
    const int64_t arch = gguf_find_key(gguf.get(), "general.architecture");
    if (arch < 0 || gguf_find_key(gguf.get(), "tokenizer.ggml.model") < 0) {
        res.kind = MTMD_FILE_UNKNOWN; // a draft without words of its own, a part of a model
        return res;
    }
    res.width = number(std::string(gguf_get_val_str(gguf.get(), arch)) + ".embedding_length");
    res.chats = gguf_find_key(gguf.get(), "tokenizer.chat_template") >= 0;
    res.t5    = std::string(gguf_get_val_str(gguf.get(), arch)).find("t5") == 0;
    return res;
}

static file_facts facts_of(const fs::path & path, unsigned long long size, fs::file_time_type time) {
    static std::mutex mutex;
    static std::map<std::string, file_facts> kept;
    const std::string key = path.u8string();
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = kept.find(key);
    if (it != kept.end() && it->second.size == size && it->second.time == time) {
        return it->second;
    }
    file_facts res;
    try {
        res = read_facts(key);
    } catch (const std::exception &) {
        // not a file of a model
    }
    res.size = size;
    res.time = time;
    kept[key] = res;
    return res;
}

struct found_file {
    std::string path, folder, name;
    file_facts facts;
    unsigned long long size; // with its shards
};

int eyes_points(const model_side & text, const model_side & eyes) {
    const auto plain = [](const std::string & name) {
        std::string s = lower(name);
        s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return !std::isalnum(c); }), s.end());
        return s;
    };
    const auto word = [&](const std::string & name) {
        const std::string s = lower(name).rfind("mmproj", 0) == 0 ? name.substr(std::min<size_t>(name.size(), 7)) : name;
        return plain(s.substr(0, s.find_first_of("-_ ")));
    };
    const auto within = [](const std::string & s, const std::string & w) { // qwen36 is not of qwen3, gemma31 is of gemma
        for (size_t at = 0; !w.empty() && (at = s.find(w, at)) != std::string::npos; at++) {
            const size_t end = at + w.size();
            if (!std::isdigit((unsigned char) w.back()) || end == s.size() || !std::isdigit((unsigned char) s[end])) { return true; }
        }
        return false;
    };
    if (eyes.width && eyes.width != text.width) { return 0; }
    const std::string name = plain(text.name), of = plain(eyes.of), dir = eyes.folder.substr(eyes.folder.find_last_of("/\\") + 1);
    const bool digit = std::any_of(of.begin(), of.end(), [](unsigned char c) { return std::isdigit(c); }); // "Base", "Huggingface" say nothing
    if (digit && of.size() > 3 && name.rfind(of, 0) == 0) { return 4; }
    const bool beside = eyes.folder == text.folder;
    const bool alike = word(eyes.name) == word(text.name) || within(lower(eyes.folder), word(text.name)) || (dir.size() > 2 && within(name, plain(dir))); // the folder k31 is of kimi-k3.1
    return beside && alike ? 3 : beside && eyes.width ? 2 : alike && eyes.width ? 1 : 0;
}

// the projector for a text model
static const found_file * eyes_of(const found_file & text, const std::vector<found_file> & files) {
    const found_file * best = nullptr;
    int points = 0;
    for (const auto & f : files) {
        if (f.facts.kind != MTMD_FILE_PACKED || f.facts.makes_pictures) { continue; }
        // the width a file that speaks tells can be the one of its voice encoder: then only the name counts
        const long long width = f.facts.speaks && f.facts.width != text.facts.width ? 0 : f.facts.width;
        const int p = eyes_points({ text.name, text.folder, text.facts.width, "" }, { f.name, f.folder, width, f.facts.of });
        if (p > points || (p && p == points && f.size < best->size)) {
            best = &f;
            points = p;
        }
    }
    return best;
}

// what makes speech of a text model that is the backbone of MOSS-TTS: moss-tts-v1.5-q8_0.extras.gguf beside moss-tts-v1.5-q8_0.gguf or another size of it
static const found_file * codec_beside(const found_file & text, const std::vector<found_file> & files) {
    const std::string name = lower(text.name), model = name.substr(0, name.rfind('-'));
    for (const auto & f : files) {
        if (f.facts.beside && f.folder == text.folder && lower(f.name).rfind(model, 0) == 0) { return &f; }
    }
    return nullptr;
}

unsigned long long models_file_size(const std::string & path) {
    static const std::regex first("(.*-)00001(-of-([0-9]{5})\\.gguf)");
    unsigned long long res = 0;
    std::smatch m;
    const int n = std::regex_match(path, m, first) ? std::stoi(m[3]) : 1;
    for (int i = 1; i <= n; i++) {
        std::error_code ec;
        const auto size = fs::file_size(fs::u8path(n == 1 ? path : m[1].str() + string_format("%05d", i) + m[2].str()), ec);
        res += ec ? 0 : size;
    }
    return res;
}

std::string models_text_here(const std::vector<listed_model> & there, const std::string & file, bool listed) {
    for (const auto & m : there) {
        for (const auto & path : string_split<std::string>(m.path, ',')) {
            std::error_code ec;
            if (path.substr(path.find_last_of("/\\") + 1) == file && fs::is_regular_file(fs::u8path(path), ec) && ((listed && fs::u8path(file).extension() == ".gguf") || mtmd_file_kind_of(path) == MTMD_FILE_TEXT)) { return path; }
        }
    }
    return "";
}

std::string models_file_here(const std::vector<std::string> & folders, const std::string & file) {
    static const std::regex of_many("(model|pytorch_model|diffusion_pytorch_model|mmproj)([-._].*)?", std::regex::icase);
    if (std::regex_match(file, of_many)) { return ""; }
    for (const auto & folder : folders) {
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(fs::u8path(folder), fs::directory_options::skip_permission_denied, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            std::error_code one;
            if (it->path().filename().u8string() == file && it->is_regular_file(one) && it->file_size(one) > 0) { return it->path().u8string(); }
        }
    }
    return "";
}

bool common_draft_for_fork(const std::string & model, const std::string & draft); // common.cpp
static void ini_files_set(const std::string & folder, const named_model & entry);

std::vector<listed_model> models_find(const std::vector<std::string> & folders) {
    static const std::regex shard("(.*)-([0-9]{5})-of-[0-9]{5}");
    std::vector<found_file> files;
    std::map<std::string, unsigned long long> shards;
    std::vector<found_file> drafts;
    std::set<std::string> seen;
    for (const auto & folder : folders) {
        std::error_code ec;
        const auto opts = fs::directory_options::skip_permission_denied;
        for (auto it = fs::recursive_directory_iterator(fs::u8path(folder), opts, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            std::error_code e;
            const fs::path & p = it->path();
            const std::string end = lower(p.extension().u8string());
            if ((end != ".gguf" && end != ".safetensors" && end != ".pth" && end != ".ckpt" && end != ".pt" && end != ".bin") || !it->is_regular_file(e)) { continue; }
            const std::string real = fs::weakly_canonical(p, e).u8string();
            if (!seen.insert(real).second) { continue; }
            found_file f;
            f.path   = p.u8string();
            f.folder = p.parent_path().u8string();
            f.name   = p.stem().u8string();
            f.size   = it->file_size(e);
            std::smatch m;
            if (std::regex_match(f.name, m, shard)) {
                shards[f.folder + "/" + m[1].str()] += f.size;
                if (m[2] != "00001") { continue; }
                f.name = m[1];
            }
            const std::string name = lower(f.name);
            if (holds(name, "imatrix") || holds(name, "draft") || holds(name, "dflash") || holds(name, "dspark") || holds(name, "eagle") || name.rfind("mtp", 0) == 0) { if (end == ".gguf" && !holds(name, "imatrix")) { drafts.push_back(std::move(f)); } continue; }
            f.facts  = facts_of(p, f.size, it->last_write_time(e));
            files.push_back(std::move(f));
        }
    }
    for (auto & f : files) {
        const auto all = shards.find(f.folder + "/" + f.name);
        if (all != shards.end()) { f.size = all->second; }
    }

    std::vector<listed_model> res;
    std::set<std::string> parts; // text models that belong to a picture model
    std::vector<std::string> here;
    for (const auto & f : files) { here.push_back(f.path); }
    std::map<std::string, const found_file *> high; // of a pair, by the path of the network for low noise
    for (const auto & f : files) {
        if (std::string other; f.facts.kind == MTMD_FILE_NETWORK && mtmd_noise_of(f.path, /*lora=*/ false, here, other) == 1 && std::find(here.begin(), here.end(), other) != here.end()) { high[other] = &f; }
    }
    for (const auto & f : files) {
        if (f.facts.kind != MTMD_FILE_NETWORK && !(f.facts.kind == MTMD_FILE_PACKED && f.facts.makes_pictures)) { continue; }
        if (std::any_of(high.begin(), high.end(), [&](const auto & h) { return h.second == &f; })) { continue; } // the high noise levels: found by the name of the other file
        listed_model m { TYPES[f.facts.makes_music ? 6 : 3], f.name, "", f.path, "", f.size, f.facts.makes_clips };
        if (high.count(f.path)) { m.size += high[f.path]->size; }
        if (lower(m.name).rfind("mmproj-", 0) == 0) { m.name = m.name.substr(7); }
        if (!f.facts.whole) {
            const bool packed = f.facts.kind == MTMD_FILE_PACKED; // it has its VAE
            bool text = false, vae = packed;
            std::string list = f.path;
            for (const auto & x : files) { // beside it or below
                if (x.path == f.path || (x.folder != f.folder && x.folder.rfind(f.folder + "/", 0) != 0 && x.folder.rfind(f.folder + "\\", 0) != 0)) { continue; }
                const bool writes = x.facts.kind == MTMD_FILE_TEXT || x.facts.kind == MTMD_FILE_TEXT_TO_ROWS || x.facts.kind == MTMD_FILE_OWN_TEXT;
                if ((writes && (text || !writes_for(f.facts, x.facts))) || (!writes && packed)) { continue; }
                if (f.facts.makes_music && (writes ? (f.facts.own_text ? x.facts.kind != MTMD_FILE_OWN_TEXT : x.facts.width != 1024) : x.facts.kind != MTMD_FILE_SOUND && !(f.facts.own_text && x.facts.kind == MTMD_FILE_TO_ROWS))) { continue; } // the language model that plans songs lies there too
                if (!writes && x.facts.kind != MTMD_FILE_VAE && x.facts.kind != MTMD_FILE_TO_ROWS && x.facts.kind != MTMD_FILE_SOUND) { continue; }
                text = text || writes;
                vae  = vae  || x.facts.kind == MTMD_FILE_VAE || (f.facts.makes_music && x.facts.kind == MTMD_FILE_SOUND);
                list += "," + x.path;
                m.size += x.size;
                if (writes) { parts.insert(x.path); }
                if (const found_file * eyes = writes ? eyes_of(x, files) : nullptr; eyes && eyes->folder == x.folder) { // the text encoder sees the picture to change
                    list += "," + eyes->path;
                    m.size += eyes->size;
                }
            }
            m.path = list;
            m.missing = text && vae ? "" : text ? "its VAE" : vae ? "its text encoder" : "its text encoder and VAE";
        }
        res.push_back(std::move(m));
    }
    // a 3D model is many files, in folders of their own as they are published: the first of each part
    static const std::vector<std::string> object_parts = { "eye", "flow_places", "flow_shape_low", "flow_shape", "flow_looks", "voxels_structure", "voxels_shape", "voxels_looks", "cutter" };
    std::map<std::string, const found_file *> object;
    for (const auto & f : files) {
        if (f.facts.kind == MTMD_FILE_OBJECT) { object.insert({ mtmd_object_part(f.path), &f }); }
        if (f.facts.kind == MTMD_FILE_VAE && mtmd_object_part(f.path) == "hy_vae") { // as with Stable Diffusion: the one that came with the colours of Hunyuan3D goes first
            auto & vae = object["hy_vae"];
            if (!vae || f.folder.find("unyuan3") != std::string::npos) { vae = &f; }
        }
    }
    if (object.count("flow_shape")) {
        listed_model m { TYPES[8], "TRELLIS.2" };
        for (const auto & part : object_parts) {
            const auto it = object.find(part == "cutter" && !object.count(part) ? "cutter_1" : part);
            if (it == object.end() && part == "cutter") { continue; } // the background is cut off by its colour then
            if (it == object.end()) { m.missing = "its other parts"; continue; }
            m.path += (m.path.empty() ? "" : ",") + it->second->path;
            m.size += it->second->size;
        }
        res.push_back(std::move(m));
    }
    if (const auto net = object.find("flow_idol"); net != object.end()) {
        listed_model m { TYPES[8], "Idol", "", net->second->path, "", net->second->size };
        auto take = [&](const found_file * f) { if (f) { m.path += "," + f->path; m.size += f->size; } else { m.missing = "its other parts"; } };
        for (const char * part : { "eye_large", "idol_points", "idol_splats" }) { const auto it = object.find(part); take(it == object.end() ? nullptr : it->second); }
        const found_file * vae = nullptr; // the one of FLUX.2: beside it, or by its name
        for (const auto & f : files) {
            if (f.facts.kind != MTMD_FILE_VAE) { continue; }
            if (f.folder == net->second->folder) { vae = &f; break; }
            if (!vae && f.name.find("flux2-vae") != std::string::npos) { vae = &f; }
        }
        take(vae);
        if (const auto it = object.find(object.count("cutter") ? "cutter" : "cutter_1"); it != object.end()) { take(it->second); }
        res.push_back(std::move(m));
    }
    if (const auto net = object.find("flito"); net != object.end()) {
        listed_model m { TYPES[8], "FLiTo", "", net->second->path, "", net->second->size };
        for (const char * part : { "flito_coarse", "eye_2", "voxels_structure", object.count("cutter") ? "cutter" : "cutter_1" }) {
            const auto it = object.find(part);
            if (it != object.end()) { m.path += "," + it->second->path; m.size += it->second->size; }
            else if (part != std::string("cutter_1")) { m.missing = "its other parts"; }
        }
        res.push_back(std::move(m));
    }
    if (const auto net = object.find("kan_flow"); net != object.end()) {
        listed_model m { TYPES[8], "Kandinsky3D", "", net->second->path, "", net->second->size };
        for (const char * part : { "kan_flow_low", "kan_mesh_low", "kan_mesh", "eye_large", object.count("cutter") ? "cutter" : "cutter_1" }) {
            const auto it = object.find(part);
            if (it != object.end()) { m.path += "," + it->second->path; m.size += it->second->size; }
            else if (part != std::string("cutter_1")) { m.missing = "its other parts"; }
        }
        res.push_back(m);
        if (const auto vae = object.find("kan_vae"); vae != object.end()) { // the same with colours: the painter stands in one file or in several
            m.name = "Kandinsky3D with colours";
            size_t n = 0;
            for (auto it = object.lower_bound("kan_paint."); it != object.end() && it->first.rfind("kan_paint.", 0) == 0; ++it, ++n) { m.path += "," + it->second->path; m.size += it->second->size; }
            m.path += "," + vae->second->path; m.size += vae->second->size;
            if (n == 0) { m.missing = "its other parts"; }
            res.push_back(std::move(m));
        }
    }
    if (const auto net = object.find("bones"); net != object.end()) { res.push_back({ TYPES[8], "SkinTokens", "", net->second->path, "", net->second->size }); }
    if (const auto net = object.find("body_motion"); net != object.end()) {
        listed_model m { TYPES[8], "GEM-X", "", net->second->path, "", net->second->size };
        for (const char * part : { "body_points", "body_finder" }) {
            const auto it = object.find(part);
            if (it == object.end()) { m.missing = "its other parts"; continue; }
            m.path += "," + it->second->path; m.size += it->second->size;
        }
        res.push_back(std::move(m));
    }
    if (const auto net = object.find("rig_bones"), skin = object.find("rig_skin"); net != object.end()) {
        const bool both = skin != object.end();
        res.push_back({ TYPES[8], "UniRig", "", net->second->path + (both ? "," + skin->second->path : ""), both ? "" : "its other parts", net->second->size + (both ? skin->second->size : 0) });
    }
    if (const auto net = object.find("aam_flow"), points = object.find("aam_mesh"); net != object.end()) {
        const bool both = points != object.end();
        res.push_back({ TYPES[8], "AnimateAnyMesh", "", net->second->path + (both ? "," + points->second->path : ""), both ? "" : "its other parts", net->second->size + (both ? points->second->size : 0) });
    }
    if (const auto net = object.find("told"); net != object.end()) {
        listed_model m { TYPES[8], "HY-Motion", "", net->second->path, "", net->second->size };
        const auto take = [&](const found_file * f) { if (f) { m.path += "," + f->path; m.size += f->size; } else { m.missing = "its other parts"; } };
        const auto clip = object.find("told_clip");
        take(clip == object.end() ? nullptr : clip->second);
        const found_file * text = nullptr; // Qwen3 8B: its name tells it from other models with rows of 4096
        for (const auto & f : files) { if (f.facts.kind == MTMD_FILE_TEXT && f.facts.width == 4096 && lower(f.name).find("qwen3-8b") != std::string::npos && (!text || f.folder == net->second->folder)) { text = &f; } }
        take(text);
        res.push_back(std::move(m));
    }
    if (const auto net = object.find("hunyuan3d"); net != object.end()) {
        listed_model m { TYPES[8], "Hunyuan3D", "", net->second->path, "", net->second->size };
        if (const auto it = object.find(object.count("cutter") ? "cutter" : "cutter_1"); it != object.end()) { m.path += "," + it->second->path; m.size += it->second->size; }
        res.push_back(m);
        if (object.count("hy_paint") > 0) {
            m.name = "Hunyuan3D with colours";
            for (const char * part : { "hy_paint", "hy_vae", "hy_eye" }) {
                const auto it = object.find(part);
                if (it == object.end()) { m.missing = "its other parts"; continue; }
                m.path += "," + it->second->path; m.size += it->second->size;
            }
            res.push_back(std::move(m));
        }
    }
    if (const auto net = object.find("moge"); net != object.end()) { res.push_back({ TYPES[8], "Mundus", "", net->second->path, "", net->second->size }); }
    if (const auto net = object.find("scene_shape"); net != object.end()) {
        listed_model m { TYPES[8], "Grog3D", "", net->second->path, "", net->second->size };
        for (const char * part : { "scene_places", "vggt", "eye", "voxels_structure", "voxels_shape", "scene_looks", "voxels_looks" }) {
            const auto it = object.find(part);
            if (it != object.end()) { m.path += "," + it->second->path; m.size += it->second->size; }
            else { m.missing = "its other parts"; }
        }
        res.push_back(std::move(m));
    }
    if (const auto net = object.find("vec_flow"); net != object.end()) {
        listed_model m { TYPES[8], "VecShape", "", net->second->path, "", net->second->size };
        for (const char * part : { "vec_decoder", "vec_eye", object.count("cutter") ? "cutter" : "cutter_1" }) {
            const auto it = object.find(part);
            if (it != object.end()) { m.path += "," + it->second->path; m.size += it->second->size; }
            else if (part != std::string("cutter_1")) { m.missing = "its other parts"; }
        }
        res.push_back(m);
        if (object.count("fine_512") > 0 || object.count("fine_1024") > 0) { // Direct3D makes its mesh finer
            m.name = "Direct3D";
            for (const char * part : { "fine_512", "fine_1024", "eye_large" }) {
                const auto it = object.find(part);
                if (it != object.end()) { m.path += "," + it->second->path; m.size += it->second->size; }
                else { m.missing = "its other parts"; }
            }
            if (const auto it = object.find("fine_looks"); it != object.end()) { m.path += "," + it->second->path; m.size += it->second->size; } // without it the mesh stays grey
            res.push_back(std::move(m));
        }
    }
    for (const char * part : { "cutter", "cutter_1" }) { // they work by themselves too
        if (const auto it = object.find(part); it != object.end()) { res.push_back({ TYPES[9], part == std::string("cutter") ? "BiRefNet-V2" : "BiRefNet", "", it->second->path, "", it->second->size }); }
    }
    for (const auto & f : files) {
        if (f.facts.listens) {
            res.push_back({ TYPES[10], f.name, "", f.path, "", f.size });
        } else if (f.facts.kind == MTMD_FILE_UPSCALER) {
            listed_model m { TYPES[5], f.name, "", f.path, f.facts.whole ? "" : "its decoder", f.size };
            for (const auto & x : files) {
                if (!f.facts.whole && x.folder == f.folder && x.facts.kind == MTMD_FILE_VAE && x.facts.scale == f.facts.scale) {
                    m.path += "," + x.path;
                    m.size += x.size;
                    m.missing.clear();
                    break;
                }
            }
            for (const auto & k : g_known) { // the list says which other files it needs, SUPIR a whole Stable Diffusion XL: they may lie in another folder
                const auto name_of = [](const std::string & url) { return url.substr(url.find_last_of("/\\") + 1); };
                if (m.missing.empty() || k.urls.empty() || name_of(k.urls[0]) != name_of(f.path)) { continue; }
                std::vector<const found_file *> others;
                for (size_t i = 1; i < k.urls.size(); i++) {
                    const auto it = std::find_if(files.begin(), files.end(), [&](const found_file & x) { return name_of(x.path) == name_of(k.urls[i]); });
                    if (it != files.end()) { others.push_back(&*it); } else { m.missing = name_of(k.urls[i]); }
                }
                if (others.size() + 1 < k.urls.size()) { continue; }
                for (const auto * x : others) { m.path += "," + x->path; m.size += x->size; }
                m.missing.clear();
            }
            res.push_back(std::move(m));
        } else if (f.facts.kind == MTMD_FILE_LORA) {
            res.push_back({ TYPES[4], f.name, "", f.path, "", f.size });
        } else if (f.facts.kind == MTMD_FILE_TEXT_TO_ROWS && f.facts.speaks) {
            listed_model m { TYPES[2], f.name, "", f.path, f.facts.whole ? "" : "its codec", f.size };
            for (const auto & x : files) {
                if (f.facts.whole || x.facts.kind != MTMD_FILE_SOUND || !x.facts.speaks || x.folder != f.folder || x.facts.of != f.facts.of) { continue; }
                m.path += "," + x.path;
                m.size += x.size;
                m.missing.clear();
                break;
            }
            res.push_back(std::move(m));
        } else if (const auto * codec = f.facts.kind == MTMD_FILE_TEXT ? codec_beside(f, files) : nullptr) {
            res.push_back({ TYPES[2], f.name, "", f.path + "," + codec->path, "", f.size + codec->size });
        } else if (f.facts.kind == MTMD_FILE_TEXT && !parts.count(f.path)) {
            const found_file * eyes = eyes_of(f, files);
            listed_model m { eyes ? eyes->facts.speaks && !f.facts.chats ? TYPES[eyes->facts.makes_music ? 6 : 2] : TYPES[1] : TYPES[f.facts.chats ? 0 : 7], f.name, "", f.path, "", f.size };
            if (eyes) {
                m.path += "," + eyes->path;
                m.size += eyes->size;
            }
            for (const auto & d : drafts) { if (d.folder == f.folder && d.size > m.draft && common_draft_for_fork(f.path, d.path)) { m.draft = d.size; } }
            res.push_back(std::move(m));
        }
    }
    std::stable_sort(res.begin(), res.end(), [](const listed_model & a, const listed_model & b) {
        const auto rank = [](const listed_model & m) { return std::find(TYPES.begin(), TYPES.end(), m.type) - TYPES.begin(); };
        return rank(a) != rank(b) ? rank(a) < rank(b) : a.size < b.size;
    });
    for (const auto & folder : folders) {
        for (auto & entry : models_ini_read(folder)) {
            if (bool moved = false; !entry.files.empty()) { // a file that is not where the list says, as in a list of another computer: the one of that name that is here
                for (auto & path : entry.files) {
                    std::error_code ec;
                    if (fs::exists(fs::u8path(path), ec)) { continue; }
                    if (const std::string found = models_moved_file(path, here); !found.empty()) { path = found; moved = true; }
                }
                if (moved) { ini_files_set(folder, entry); }
            }
            const auto pair = std::find_if(high.begin(), high.end(), [&](const auto & h) { return !entry.files.empty() && h.second->path == entry.files[0]; });
            const std::string first = entry.files.empty() ? "" : pair != high.end() ? pair->first : entry.files[0]; // a pair is listed by its network for low noise
            for (auto & m : res) {
                if (!first.empty() && (m.type == TYPES[4]) == entry.lora && m.path.substr(0, m.path.find(',')) == first) {
                    m.acronym = entry.acronym;
                    if (entry.files.size() > 1) {
                        m.path = string_join(entry.files, ",");
                        m.missing.clear();
                    }
                }
            }
        }
    }
    const auto file_of = [](const std::string & path) { return path.substr(path.find_last_of("/\\") + 1); };
    const auto pictures = [](const std::string & type) { return type == TYPES[3] || type == TYPES[6] || type == "Clips"; };
    const auto by_content = [](const std::string & type) { return type == TYPES[8] || type == TYPES[9]; }; // such a file says what it is: saved by hand it can have any name
    for (const auto & k : g_known) { // by its first file: the text encoder of a picture model may be here as a text model
        if (std::any_of(res.begin(), res.end(), [&](const listed_model & m) { return m.acronym == k.acronym; })) { continue; }
        for (auto & m : res) {
            const std::string first = file_of(m.path.substr(0, m.path.find(',')));
            const bool same = by_content(m.type) || by_content(k.type) ? m.type == k.type && (k.title == m.name || k.title.rfind(m.name + " ", 0) == 0) : // Hunyuan3D 2.1
                pictures(m.type) == pictures(k.type) && m.type != TYPES[4] && std::any_of(k.urls.begin(), k.urls.end(), [&](const std::string & u) { return file_of(u) == first; });
            if (m.acronym.empty() && m.missing.empty() && same) {
                m.acronym = k.acronym;
                if (k.type == TYPES[2]) { m.type = k.type; } // a speech model with a template for a chat looks like one that talks
                break;
            }
        }
    }
    models_name(res);
    return res;
}

static std::string trimmed(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// a line of [alias]: rmb=brn2; bgr=brn2, as many as fit, or one with spaces
static std::vector<std::pair<std::string, std::string>> alias_pairs(const std::string & line) {
    std::vector<std::pair<std::string, std::string>> res;
    if (line[0] == ';') { return res; }
    for (const auto & part : string_split<std::string>(line, ';')) {
        const size_t is = part.find('=');
        if (is != std::string::npos && !trimmed(part.substr(is + 1)).empty()) { res.push_back({ trimmed(part.substr(0, is)), trimmed(part.substr(is + 1)) }); }
    }
    return res;
}

static std::vector<named_model> read_ini(const fs::path & file) {
    std::vector<named_model> res;
    std::ifstream in(file);
    std::string above;
    unsigned long long bytes = 0;
    bool speeds = false; // [speed HARDWARE] is no model
    for (std::string line; std::getline(in, line);) {
        line = trimmed(line);
        if (line.empty()) { above.clear(); bytes = 0; }
        if (line[0] == ';' && line.find('=') == std::string::npos) {
            above = trimmed(line.substr(1, line.find(',') - 1));
            std::smatch m;
            bytes = std::regex_search(line, m, std::regex("[ ,]([0-9.]+) (G|M)B\\b")) ? (unsigned long long) (std::stod(m[1]) * (m[2] == "G" ? 1e9 : 1e6)) : 0;
        }
        if (line.size() > 2 && line[0] == '[' && line.back() == ']') {
            if ((speeds = line.rfind("[speed ", 0) == 0)) { continue; }
            res.push_back({ line.substr(1, line.size() - 2) });
            res.back().title = above;
            res.back().size  = bytes;
            continue;
        }
        const size_t is = line.find('=');
        if (is == std::string::npos || res.empty() || speeds) { continue; }
        const std::string key = trimmed(line.substr(0, is));
        const auto values = string_split<std::string>(trimmed(line.substr(is + 1)), ',');
        const std::string value = trimmed(line.substr(is + 1));
        if (res.back().acronym == "alias") {
            for (const auto & [task, model] : alias_pairs(line)) { res.back().also.push_back(task); res.back().needs.push_back(model); }
            continue;
        }
        if (res.back().acronym == "profiles") { // qwen4 = {...}
            if (key[0] != ';' && !value.empty()) { res.back().also.push_back(key); res.back().needs.push_back(value); }
            continue;
        }
        if (key == "; url" || key == "url") { res.back().urls = values; }
        if (key == "type")  { res.back().type = value; }
        if (key == "usual") { res.back().usual = value; }
        if (key == "reads") { res.back().reads = value; }
        if (key == "cpu") { res.back().cpu = value == "1"; }
        if (key == "licence") { res.back().licence = value; }
        if (key == "also" || key == "needs") { // short names have no spaces: both that and a comma stand between them
            std::string names = value;
            std::replace(names.begin(), names.end(), ',', ' ');
            std::istringstream each(names);
            auto & to = key == "also" ? res.back().also : res.back().needs;
            to.clear();
            for (std::string name; each >> name;) { to.push_back(name); }
        }
        if (key == "oai")   { res.back().oai = value; }
        if (key == "token") { res.back().token = value; }
        if (key == "name")  { res.back().model = value; }
        if (key == "model" || key == "lora") {
            res.back().files = values;
            res.back().lora  = key == "lora";
        }
    }
    return res;
}

bool models_speak(const std::vector<std::string> & outputs, const std::string & file, const std::vector<named_model> & known) {
    if (std::find(outputs.begin(), outputs.end(), "audio") == outputs.end()) { return false; }
    const auto name = [](const std::string & path) { return path.substr(path.find_last_of("/\\") + 1); };
    return outputs.size() == 1 || std::any_of(known.begin(), known.end(), [&](const named_model & k) { return k.type == TYPES[2] && !k.urls.empty() && name(k.urls[0]) == name(file.substr(0, file.find(','))); });
}

std::vector<named_model> models_ini_file(const std::string & file) { return read_ini(fs::u8path(file)); }

std::vector<named_model> models_ini_read(const std::string & folder) { return read_ini(fs::u8path(folder) / "models.ini"); }

std::vector<model_licence> models_licences(const std::string & file) {
    std::vector<model_licence> res;
    std::ifstream in(fs::u8path(file));
    bool mine = false;
    for (std::string line; std::getline(in, line);) {
        line = trimmed(line);
        if (line.empty() || line[0] == ';') { continue; }
        if (line[0] == '[') { mine = line == "[licence]"; continue; }
        const size_t is = line.find('=');
        if (!mine || is == std::string::npos) { continue; }
        auto parts = string_split<std::string>(line.substr(is + 1), '|');
        parts.resize(3);
        res.push_back({ trimmed(line.substr(0, is)), trimmed(parts[0]), trimmed(parts[1]), trimmed(parts[2]) });
    }
    return res;
}

std::vector<model_licence> licences_of(const std::vector<model_licence> & table, const std::vector<std::string> & files) {
    const auto plain = [](std::string s) { // FLUX.3-klein and flux.3_klein
        s = lower(s);
        s.erase(std::remove_if(s.begin(), s.end(), [](char c) { return c == '-' || c == '_' || c == ' '; }), s.end());
        return s;
    };
    std::vector<model_licence> res;
    for (const auto & file : files) {
        size_t from = file.size(); // the file and the two folders above it: what lies further up names no model
        for (int i = 0; i < 3 && from != 0 && from != std::string::npos; i++) { from = file.find_last_of("/\\", from - 1); }
        const std::string repo = licence_repo(file), name = plain(repo.empty() ? file.substr(from == std::string::npos ? 0 : from) : file.substr(file.find(repo)));
        const model_licence * best = nullptr;
        for (const auto & l : table) { if (name.find(plain(l.key)) != std::string::npos && (!best || plain(l.key).size() > plain(best->key).size())) { best = &l; } }
        if (best && std::none_of(res.begin(), res.end(), [&](const model_licence & l) { return l.name == best->name; })) { res.push_back(*best); }
    }
    return res;
}

std::string licences_line(const std::vector<model_licence> & licences) {
    std::string res;
    for (const auto & l : licences) { res += (res.empty() ? "" : ", ") + (l.limit.empty() ? "" : l.limit + ": ") + l.name; }
    return res;
}

std::string licence_repo(const std::string & url) {
    static const std::string host = "https://huggingface.co/";
    const size_t end = url.find("/resolve/");
    return url.rfind(host, 0) == 0 && end != std::string::npos ? url.substr(host.size(), end - host.size()) : "";
}

// any use in any country; the most they ask is to name the author. By their tag on huggingface.co
static const std::vector<model_licence> free_licences = {
    { "mit", "MIT", "https://opensource.org/license/mit", "" },
    { "apache-2.0", "Apache 2.0", "https://www.apache.org/licenses/LICENSE-2.0", "" },
    { "bsd", "BSD", "https://opensource.org/license/bsd-3-clause", "" },
    { "bsd-2-clause", "BSD 2-Clause", "https://opensource.org/license/bsd-2-clause", "" },
    { "bsd-3-clause", "BSD 3-Clause", "https://opensource.org/license/bsd-3-clause", "" },
    { "isc", "ISC", "https://opensource.org/license/isc-license-txt", "" },
    { "gpl-3.0", "GPL 3.0", "https://www.gnu.org/licenses/gpl-3.0.html", "" }, // its terms are for who gives the file on, and a download is no giving
    { "unlicense", "Unlicense", "https://unlicense.org", "" },
    { "cc0-1.0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", "" },
    { "cc-by-4.0", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "" },
};

model_licence licence_of_tags(const std::string & repo, const std::string & licence, const std::string & name, const std::string & link) {
    for (const auto & f : free_licences) { if (!licence.empty() && licence == f.key) { return { repo, f.name, f.url, "" }; } }
    return { repo, !name.empty() ? name : !licence.empty() ? licence : "no licence named", link.rfind("https://", 0) == 0 ? link : "https://huggingface.co/" + repo,
             licence.empty() ? "Names no licence" : licence.find("-nc") != std::string::npos ? "Not for commercial use" : "Terms of its own" };
}

model_licence licence_of_copy(const std::vector<model_licence> & table, const model_licence & told, const std::string & url, const std::vector<std::string> & bases) {
    std::vector<std::string> names = { url };
    for (const auto & b : bases) { names.push_back("https://huggingface.co/" + b + "/resolve/main/x"); }
    for (const auto & l : licences_of(table, names)) { if (!l.limit.empty()) { return l; } }
    return told;
}

bool licence_free(const model_licence & l) { return l.limit.empty() && std::any_of(free_licences.begin(), free_licences.end(), [&](const model_licence & f) { return f.name == l.name; }); }

std::string licences_named(const std::vector<model_licence> & licences) {
    std::string res;
    for (const auto & l : licences) { res += (res.empty() ? "" : " ; ") + l.name + " | " + l.url; }
    return res;
}

std::string licence_held_text(const std::string & name, const std::vector<held_file> & files) {
    std::string res = "can't autodownload `" + name + "` due to the nature of its licence.\n";
    std::set<std::string> told;
    for (const auto & first : files) {
        if (!told.insert(first.licence.name).second) { continue; }
        res += "\nLicence: [" + first.licence.name + "](" + first.licence.url + ")" + (first.licence.limit.empty() ? "" : ". " + first.licence.limit) + "\n";
        for (const auto & f : files) {
            if (f.licence.name != first.licence.name) { continue; }
            const std::string repo = licence_repo(f.url); // its page asks for a login when the owner wants one
            res += "- [" + f.path.substr(f.path.find_last_of("/\\") + 1) + "](" + f.url + ")" + (repo.empty() ? "" : " from [" + repo + "](https://huggingface.co/" + repo + ")") + "\n";
        }
    }
    return res;
}

// the addresses of an entry and of all that it needs, each once
static void add_needed(const std::vector<named_model> & all, const std::string & name, std::set<std::string> & seen, std::vector<std::string> & urls) {
    if (!seen.insert(name).second) { return; }
    for (const auto & e : all) {
        if (e.acronym != name) { continue; }
        for (const auto & url : e.urls) { if (std::find(urls.begin(), urls.end(), url) == urls.end()) { urls.push_back(url); } }
        for (const auto & other : e.needs) { add_needed(all, models_alias(other), seen, urls); }
    }
}

std::vector<std::string> models_needed(const std::string & file, const std::string & name) {
    std::set<std::string> seen;
    std::vector<std::string> urls;
    add_needed(read_ini(fs::u8path(file)), name, seen, urls);
    return urls;
}

std::vector<named_model> models_known(const std::string & file) {
    const auto all = read_ini(fs::u8path(file));
    auto res = all;
    for (auto & e : res) {
        std::set<std::string> seen;
        e.urls.clear();
        add_needed(all, e.acronym, seen, e.urls);
    }
    res.erase(std::remove_if(res.begin(), res.end(), [](const named_model & e) { return e.urls.empty() || (e.type != "Clips" && std::find(TYPES.begin(), TYPES.end(), e.type) == TYPES.end()); }), res.end());
    return res;
}

static std::mutex ini_writes; // a download ends while a model reports its speed

static void ini_replace(const fs::path & file, const std::string & text) {
    fs::path next = file;
    next += ".new";
    std::ofstream out(next, std::ios::trunc);
    std::error_code ec;
    if (fs::exists(file, ec)) { fs::permissions(next, fs::status(file, ec).permissions(), ec); } // others' tokens stand in it
    out << text;
    out.close();
    if (!out) { throw std::runtime_error("failed to write " + file.u8string()); }
    fs::rename(next, file);
}

std::string models_moved_file(const std::string & gone, const std::vector<std::string> & here) {
    const auto parts = [](const std::string & p) {
        std::vector<std::string> res(1);
        for (const char c : p) { if (c == '/' || c == '\\') { res.emplace_back(); } else { res.back() += c; } }
        std::reverse(res.begin(), res.end());
        return res;
    };
    const auto want = parts(gone);
    // names that many models have: they count only with the folder that holds them
    const bool common = want[0].rfind("model", 0) == 0 || want[0].rfind("diffusion_pytorch_model", 0) == 0;
    std::string res;
    size_t best = common ? 1 : 0;
    bool one = false;
    for (const auto & path : here) {
        const auto has = parts(path);
        size_t n = 0;
        while (n < has.size() && n < want.size() && has[n] == want[n]) { n++; }
        if (n > best) { best = n; res = path; one = true; } else if (n == best && !res.empty()) { one = false; }
    }
    return one ? res : std::string();
}

// the files of an entry, all others stay. A list that cannot be written is right for this start
static void ini_files_set(const std::string & folder, const named_model & entry) {
    std::lock_guard<std::mutex> lock(ini_writes);
    const fs::path file = fs::u8path(folder) / "models.ini";
    std::string all;
    {
        std::ifstream in(file);
        bool mine = false;
        for (std::string line; std::getline(in, line);) {
            const std::string t = trimmed(line), key = trimmed(t.substr(0, t.find('=')));
            if (t.size() > 2 && t[0] == '[' && t.back() == ']') { mine = t.substr(1, t.size() - 2) == entry.acronym; }
            all += (mine && t.find('=') != std::string::npos && (key == "model" || key == "lora") ? key + " = " + string_join(entry.files, ",") : line) + "\n";
        }
    }
    try { ini_replace(file, all); } catch (const std::exception & e) { LOG_WRN("%s: %s\n", __func__, e.what()); }
}

std::string models_hardware(const std::vector<card_memory> & cards, std::string cpu, int dies, const std::string & memory, double ram) {
    const auto plain = [](std::string s) {
        static const std::regex marks(R"(\((?:R|TM|tm|r)\)|[\[\]=;#]|[^ -~])"), noise(R"(\b(NVIDIA|AMD|Intel|GeForce|Radeon|CPU|Processor|\d+-Cores?)( |$)|@ .*|w/ .*)"), blanks("  +");
        s = std::regex_replace(std::regex_replace(std::regex_replace(s, marks, ""), noise, ""), blanks, " ");
        return trimmed(s);
    };
    std::map<std::string, int> same; // in one order, whichever card comes first
    for (const auto & c : cards) { 
        int width = 0, gen = 0;
        same[plain(c.name) + string_format(" %.0f GB", c.all) + (sscanf(c.slot.c_str(), "x%dg%d", &width, &gen) == 2 ? string_format(" %dx%d", gen, width) : "")]++;
    }
    std::string res;
    for (const auto & [name, n] : same) { res += (n > 1 ? std::to_string(n) + "x " : "") + name + ", "; }
    cpu = plain(cpu);
    if (!cpu.empty()) { res += cpu + (dies > 1 ? string_format(" %d CCD", dies) : "") + ", "; }
    #ifdef _WIN32
    const char * os = ", Windows";
#elif defined(__APPLE__)
    const char * os = ", macOS";
#else
    const char * os = ", Linux";
#endif
    if (!memory.empty()) { return res + memory + os; }
    const double step = std::max(4.0, std::exp2(std::floor(std::log2(std::max(ram, 1.0)))) / 8); // of installed sizes: 62.6 of 64, 251.5 of 256
    return res + string_format("%.0f GB RAM", std::ceil(ram / step) * step) + os;
}

std::map<std::string, std::string> models_speeds(const std::string & file, const std::string & hardware) {
    std::map<std::string, std::string> res;
    std::ifstream in(fs::u8path(file));
    bool mine = false;
    for (std::string line; std::getline(in, line);) {
        line = trimmed(line);
        if (line.empty() || line[0] == ';') { continue; }
        if (line[0] == '[') { mine = line == "[speed " + hardware + "]"; continue; }
        const size_t is = line.find('=');
        if (mine && is != std::string::npos) { res[trimmed(line.substr(0, is))] = trimmed(line.substr(is + 1)); }
    }
    return res;
}

std::string models_speed_text(const std::string & before, double seconds, double read, double written) {
    const auto number = [](double v) { return string_format(v < 1 ? "%.1f" : "%.0f", v); };
    if (seconds > 0) { return number(std::max(seconds, 0.1)) + "s"; }
    std::smatch m;
    const auto part = [&](double now, const char * unit) {
        if (now > 0) { return number(std::max(now, 0.1)) + unit; }
        return std::regex_search(before, m, std::regex(std::string("[0-9.]+") + unit)) ? m.str() : std::string();
    };
    const std::string a = part(read, " i/s"), b = part(written, " o/s");
    return a + (a.empty() || b.empty() ? "" : " ") + b;
}

void models_speed_set(const std::string & folder, const std::string & hardware, const std::string & name, double seconds, double read, double written, const std::map<std::string, double> & gbs) {
    std::lock_guard<std::mutex> lock(ini_writes);
    const fs::path file = fs::u8path(folder) / "models.ini";
    const auto had = models_speeds(file.u8string(), hardware);
    auto all = had;
    if (const std::string now = models_speed_text(all[name], seconds, read, written); !now.empty()) { all[name] = now; }
    if (all[name].empty()) { all.erase(name); }
    for (const auto & [key, v] : gbs) { if (v > 0) { all[key] = string_format(v < 10 ? "%.1f GB/s" : "%.0f GB/s", v); } }
    if (all == had) { return; }
    const std::string own = "[speed " + hardware + "]";
    std::string table = own + "\n", res;
    for (const auto & [key, value] : all) { table += key + " = " + value + "\n"; }
    std::ifstream in(file);
    bool mine = false, there = false;
    for (std::string line; std::getline(in, line);) {
        const std::string t = trimmed(line);
        if (!t.empty() && t[0] == '[') { mine = t == own; }
        if (t == own) { res += table; there = true; continue; }
        if (mine && !t.empty() && t[0] != ';') { continue; } // written anew above, notes stay
        res += line + "\n";
    }
    in.close();
    if (!there) { res += (res.empty() ? "" : "\n") + std::string("; how fast each model was the last time on this computer: seconds for one output, or tokens a second read (i/s) and written (o/s)\n") + table; }
    ini_replace(file, res);
}

void models_ini_add(const std::string & folder, const named_model & entry) {
    std::lock_guard<std::mutex> lock(ini_writes);
    const fs::path file = fs::u8path(folder) / "models.ini";
    std::ofstream out(file, std::ios::app);
    if (!entry.oai.empty()) {
        std::error_code ec;
        if (!entry.token.empty()) { fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write, ec); } // before the token is in it
        out << "\n[" << entry.acronym << "]\noai = " << entry.oai << "\n" << (entry.token.empty() ? "" : "token = " + entry.token + "\n") << "name = " << entry.model << "\n";
    } else out << "\n[" << entry.acronym << "]\n" << (entry.lora ? "lora" : "model") << " = " << string_join(entry.files, ",") << "\n; url = " << string_join(entry.urls, ",") << "\n" << (entry.licence.empty() ? "" : "; licence = " + entry.licence + "\n");
    out.close();
    if (!out) { throw std::runtime_error("failed to write models.ini in " + folder); }
}

bool models_ini_drop(const std::string & folder, const std::string & acronym) {
    std::lock_guard<std::mutex> lock(ini_writes);
    const auto known = models_ini_read(folder);
    if (std::none_of(known.begin(), known.end(), [&](const named_model & k) { return k.acronym == acronym && !k.oai.empty(); })) { return false; }
    const fs::path file = fs::u8path(folder) / "models.ini";
    std::string kept;
    {
        std::ifstream in(file);
        bool drop = false;
        for (std::string line; std::getline(in, line);) {
            const std::string t = trimmed(line);
            if (t.size() > 2 && t[0] == '[' && t.back() == ']') { drop = t.substr(1, t.size() - 2) == acronym; }
            if (!drop) { kept += line + "\n"; }
        }
    }
    ini_replace(file, kept);
    return true;
}

std::string models_ini_renamed(const std::string & text, const std::string & old, const std::string & now) {
    std::istringstream in(text);
    std::string res, section;
    for (std::string line; std::getline(in, line);) {
        const std::string t = trimmed(line);
        const size_t is = t.find('=');
        std::string key = trimmed(t.substr(0, is)), value = is == std::string::npos ? "" : trimmed(t.substr(is + 1));
        const char * end = !line.empty() && line.back() == '\r' ? "\r\n" : "\n";
        if (t.size() > 2 && t[0] == '[' && t.back() == ']') {
            section = t.substr(1, t.size() - 2);
            res += section == old ? "[" + now + "]" + end : line + "\n";
            continue;
        }
        bool changed = false;
        const auto swap = [&](std::string & s) { if (s == old) { s = now; changed = true; } };
        if (!t.empty() && t[0] != ';' && is != std::string::npos && section != "licence" && section != "profiles" && section != "popular") {
            if (section == "alias") {
                std::string all;
                for (auto [task, model] : alias_pairs(t)) {
                    swap(task);
                    swap(model);
                    if (task != model) { all += (all.empty() ? "" : "; ") + task + "=" + model; } // back to the name it had
                }
                if (changed) { res += all.empty() ? "" : all + end; } else { res += line + "\n"; }
                continue;
            }
            if (section.rfind("speed ", 0) == 0) { swap(key); }
            else if (key == "needs") {
                std::string names;
                std::replace(value.begin(), value.end(), ',', ' ');
                std::istringstream each(value);
                for (std::string n; each >> n;) { swap(n); names += (names.empty() ? "" : " ") + n; }
                value = names;
            }
        }
        res += changed ? key + " = " + value + end : line + "\n";
    }
    return res;
}

static std::string ini_text(const std::string & f) { std::ifstream in(fs::u8path(f), std::ios::binary); return std::string(std::istreambuf_iterator<char>(in), {}); }

std::map<std::string, std::string> models_own_names(const std::vector<std::string> & lists) {
    std::map<std::string, std::string> res;
    std::set<std::string> shipped;
    for (auto l = lists.rbegin(); l != lists.rend(); ++l) {
        for (const auto & e : models_ini_file(*l)) {
            for (size_t i = 0; e.acronym == "alias" && i < e.also.size(); i++) { if (l == lists.rbegin()) { shipped.insert(e.also[i]); } else if (!shipped.count(e.also[i])) { res[e.also[i]] = e.needs[i]; } }
        }
    }
    return res;
}

void models_rename(std::vector<std::string> lists, const std::string & folder, const std::string & old, const std::string & now, const std::string & file) {
    std::lock_guard<std::mutex> lock(ini_writes);
    const std::string own = (fs::u8path(folder) / "models.ini").u8string(), shipped = lists.back();
    if (std::find(lists.begin(), lists.end(), own) == lists.end()) { lists.insert(lists.begin(), own); }
    const bool task = models_aliases().count(old) > 0;
    const auto names = [&](const std::string & l) { const auto all = models_ini_file(l); return std::any_of(all.begin(), all.end(), [&](const named_model & e) { return e.acronym == old; }); };
    const bool known = !task && names(shipped); // it keeps its heading, the other name stands in [alias] of the user: no update changes that
    const std::string target = task ? models_alias(old) : known ? old : "";
    const bool entry = task || known || file.empty() || std::any_of(lists.begin(), lists.end(), names);
    std::reverse(lists.begin(), lists.end()); // the shipped one first: when it cannot be written nothing has changed
    for (const auto & l : lists) {
        const std::string before = ini_text(l);
        std::string text = known ? before : models_ini_renamed(before, old, now);
        if (l == own && !target.empty() && target != now) {
            std::istringstream in(text);
            std::string res, section;
            bool there = false, put = false;
            for (std::string row; std::getline(in, row);) {
                const std::string t = trimmed(row);
                if (!t.empty() && t[0] == '[') {
                    if (section == "[alias]" && !there && !put) { res += now + "=" + target + "\n"; put = true; }
                    section = t;
                } else if (section == "[alias]" && !put && !there && !alias_pairs(t).empty()) { // into the first line of them
                    for (const auto & [a, b] : alias_pairs(t)) { there = there || a == now; }
                    if (!there && ("\n" + text).find("\n" + now + "=") == std::string::npos) { row = t + "; " + now + "=" + target; put = true; }
                }
                res += row + "\n";
            }
            if (!there && !put) { res += section == "[alias]" ? now + "=" + target + "\n" : (res.empty() ? "" : "\n") + std::string("[alias]\n") + now + "=" + target + "\n"; }
            text = res;
        }
        if (l == own && !entry) { text += (text.empty() ? "" : "\n") + std::string("[") + now + "]\nmodel = " + file + "\n"; }
        if (text != before) { ini_replace(fs::u8path(l), text); }
    }
}

std::string models_new_name(std::vector<listed_model> there, const std::string & file, bool lora) {
    static const std::regex shard("(.*)-[0-9]{5}-of-[0-9]{5}");
    std::string name = fs::u8path(file).stem().u8string();
    std::smatch m;
    if (std::regex_match(name, m, shard))    { name = m[1].str(); }
    if (lower(name).rfind("mmproj-", 0) == 0) { name = name.substr(7); }
    there.push_back({ TYPES[lora ? 4 : 0], name });
    models_name(there);
    return there.back().acronym;
}

// a name as people write it: sd-xl
static std::string brief(const std::string & name) {
    std::string s = lower(name);
    string_replace_all(s, "stable-diffusion", "sd");
    return s;
}

std::string models_place(const std::string & folder, const std::vector<named_model> & known, const std::string & url, const std::string & file) {
    std::set<std::string> taken;
    for (const auto & k : known) {
        for (size_t i = 0; i < k.files.size(); i++) {
            const std::string from = i < k.urls.size() ? k.urls[i] : "";
            if (from == url) { return k.files[i]; }
            if (!from.empty()) { taken.insert(k.files[i]); }
        }
    }
    std::string res = (fs::u8path(folder) / fs::u8path(file)).u8string();
    for (int n = 2; taken.count(res); n++) { res = (fs::u8path(folder) / fs::u8path(std::to_string(n) + "-" + file)).u8string(); } // in front: the end of a shard's name has a meaning
    return res;
}

// the family that a word of a name begins with, as it is written: qwen3.8 is Qwen. Empty for none
static std::string family_of(const std::string & word) {
    static const char * const families[] = { "Agnes", "Bonsai", "Breeze", "DeepSeek", "ERNIE", "FLUX", "Gemma", "GLM", "Glimmer", "Higgs", "Hunyuan", "Hy", "Inkling", "Kimi", "Kokoro", "Ling",
        "LFM", "Llama", "MiMo", "MiniMax", "Mistral", "MOSS", "NemoChonk", "Nemotron", "OLMoE", "OmniVoice", "oss", "Qwen", "Voxtral", "VoxCPM", "Wan" };
    const std::string low = brief(word);
    for (const std::string f : families) {
        const std::string start = brief(f);
        if (low.rfind(start, 0) == 0 && (low.size() == start.size() || !std::isalpha((unsigned char) low[start.size()]))) { return f; }
    }
    return "";
}

// the name for people and for the voice: family, its number and the quantization, "Qwen4 q4". Of a family that is not here the first word and the first number
std::string models_title(std::string file) {
    static const std::regex quant("(?:^|[-_.])(?:UD-)?[PB]?I?Q([0-9])", std::regex::icase), how("[-_.](UD[-_])?(I?Q[0-9]|BF16|F16|F32|FP8|FP16|NVFP4|GGUF).*$", std::regex::icase),
        number("[A-Za-z]?[0-9]{1,2}(\\.[0-9]+)?");
    if (file.find(' ') != std::string::npos) { return file; } // a title already
    std::smatch q;
    static const std::regex average("[-_]([1-9])(\\.[0-9])?bit", std::regex::icase); // GSQ-RCO-3.5bit
    const std::string bits = std::regex_search(file, q, quant) || std::regex_search(file, q, average) ? " q" + q[1].str() : "";
    // Wan2_2 is Wan2.2
    const std::string bare = std::regex_replace(std::regex_replace(file, how, ""), std::regex("([0-9])_([0-9])(?![0-9])"), "$1.$2");
    std::vector<std::string> words = string_split<std::string>(std::regex_replace(bare, std::regex("_"), "-"), '-');
    if (words.empty()) { return file; }
    size_t at = 0;
    std::string family;
    for (size_t i = 0; family.empty() && i < words.size(); i++) {
        const std::string f = family_of(words[i]);
        if (!f.empty()) { at = i; family = f + words[i].substr(f.size()); } // Qwen3.8, FLUX.2
    }
    if (family.empty()) { family = words[0]; }
    if (std::none_of(family.begin(), family.end(), [](unsigned char c) { return std::isdigit(c); })) {
        size_t i = at + 1; // a word between belongs to the name: Qwen Image 2.1
        while (i < words.size() && i < at + 3 && !std::regex_match(words[i], number)) { i++; }
        if (i < words.size() && i < at + 3) {
            for (size_t k = at + 1; k <= i; k++) { family += " " + words[k]; }
        } else if (family.size() <= 2 && at + 1 < words.size()) {
            family += " " + words[at + 1]; // z image, sd turbo
        }
    }
    return family + bits;
}

std::string models_title_of(const std::string & name, const std::string & path) {
    static std::mutex one;
    static std::map<std::string, std::string> known;
    std::lock_guard<std::mutex> lock(one);
    if (const auto it = known.find(path + "\n" + name); it != known.end()) { return it->second; }
    static const std::regex bits(" q[0-9]$"), nothing("model|diffusion.*|unet|transformer|text.?encoder|vae|tokenizer", std::regex::icase);
    const auto named = [](const std::string & title) { return !family_of(title.substr(0, title.find(' '))).empty(); };
    std::string res = models_title(name), type;
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    const bool is_gguf = path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0;
    if (gguf_context * g = is_gguf && (!named(res) || !std::regex_search(res, bits)) ? gguf_init_from_file_long_names(path.c_str(), params) : nullptr) {
        // what stands inside is often a folder of whoever converted it (Src, Meta, Open_Instruct_Dev): only a family that is known counts
        for (const char * key : { "general.basename", "general.name" }) {
            const int64_t id = gguf_find_key(g, key);
            if (named(res) || id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) { continue; }
            std::string inside = gguf_get_val_str(g, id);
            std::replace(inside.begin(), inside.end(), ' ', '-');
            if (const std::string title = models_title(inside); named(title)) { res = title; }
        }
        std::map<std::string, size_t> sizes; // the type that most of its bytes have
        for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) { sizes[ggml_type_name(gguf_get_tensor_type(g, i))] += gguf_get_tensor_size(g, i); }
        size_t most = 0;
        for (const auto & [t, size] : sizes) { if (size > most) { most = size; type = t; } }
        gguf_free(g);
    }
    if (std::regex_match(res.substr(0, res.find(' ')), nothing)) {
        const std::string folder = fs::u8path(path).parent_path().filename().u8string();
        if (!folder.empty() && !std::regex_match(folder, nothing)) { res = models_title(folder); }
    }
    if (const size_t digit = type.find_first_of("123456789"); !std::regex_search(res, bits) && digit != std::string::npos && type.find("f16") == std::string::npos && type.find("f32") == std::string::npos) {
        res += " q" + type.substr(digit, 1);
    }
    return known[path + "\n" + name] = res;
}

void models_name(std::vector<listed_model> & models) {
    // At most 5 characters and no word of a language, because a message that begins with it is a command: the first consonant and the generation (Qwen3.6: q36), then what
    // tells it from the others here: more consonants, the quantization (q36q4), its size (g431). Two that differ in none of these: q4i1 and q4i1m
    const auto shorts = [](const std::string & name) {
        static const std::regex quant("(?:^|[-_.])(?:ud-)?[pb]?([iqtf])q?([0-9])[0-9]*(?:_([a-z0-9_]+))?(?=$|[-.])"), number("[0-9]+(?:\\.[0-9]+)?");
        std::string s = brief(name), bits, more, letters, generation, size;
        std::smatch m;
        if (std::regex_search(s, m, quant)) { // q4_k_m: q4, then m; iq2_xxs: i2, then x
            bits = m[1] == "f" && m[2] != "8" ? "f" : m[1].str() + m[2].str(); // f16 is f
            more = m[3].str().substr(m[3].str().find_last_of('_') + 1, 1);
            s.erase(m.position(), m.length());
        }
        for (const char c : s) { if (c >= 'a' && c <= 'z' && (letters.empty() || !strchr("aeiouy", c))) { letters += c; } } // OLMoE: olm
        if (letters.empty()) { letters = "x"; }
        for (auto it = std::sregex_iterator(s.begin(), s.end(), number); it != std::sregex_iterator(); ++it) { // 31b, 82m and e4b are sizes, 0125 is a date
            const size_t end = it->position() + it->length();
            std::string n = it->str();
            n.erase(std::remove(n.begin(), n.end(), '.'), n.end());
            const bool is_size = end < s.size() && strchr("bmk", s[end]);
            if (std::string & to = is_size ? size : generation; to.empty() && n.size() <= 3) { to = n; }
        }
        const std::string first = letters.substr(0, !generation.empty() ? 1 : more.empty() || bits.empty() ? 3 : 2) + generation; // without a generation more of the name: olq4
        std::vector<std::string> res;
        const auto add = [&](const std::string & a) { if (a.size() > 1 && a.size() <= 5) { res.push_back(a); } };
        const bool word = generation.empty() && strchr("aeiouy", letters[0]); // as, old: no command may be one
        for (size_t k = generation.empty() ? 2 : 1; !word && k <= (generation.empty() ? 3 : 1); k++) { add(letters.substr(0, k) + generation); }
        for (const auto & b : { bits, size }) { if (!b.empty()) { add(first + b); } }
        for (size_t k = 2; k <= 3 && !generation.empty(); k++) { add(letters.substr(0, k) + generation); }
        if (!bits.empty() && !more.empty()) { add(first + bits + more); }
        if (res.empty()) { res.push_back(letters.substr(0, 1) + "1"); }
        return std::make_tuple(res, first + bits, first + bits + more);
    };
    std::map<std::string, int> used, given;
    for (const auto & k : g_known) { given[k.acronym]++; for (const auto & a : k.also) { given[a]++; } }
    for (const auto & m : models) {
        if (!m.acronym.empty()) { given[m.acronym]++; continue; }
        const auto all = std::get<0>(shorts(m.name));
        for (const auto & b : std::set<std::string>(all.begin(), all.end())) { used[b]++; }
    }
    for (auto & m : models) {
        if (!m.acronym.empty()) { continue; }
        const auto names = shorts(m.name);
        const auto & all = std::get<0>(names);
        const auto & plain = std::get<1>(names), & last = std::get<2>(names); // with the quantization alone: the first of those that only the letter behind it tells apart needs no letter
        for (const bool alone : { true, false }) {
            for (const auto & b : all) {
                if (m.acronym.empty() && !given.count(b) && (alone ? used[b] == 1 && (b == plain || b != last) : b == plain || b == last)) { m.acronym = b; }
            }
        }
        for (int n = 2; m.acronym.empty(); n++) { // the same name in two folders
            const std::string number = "-" + std::to_string(n), b = all[0].substr(0, 5 - std::min<size_t>(4, number.size())) + number;
            if (!given.count(all[0])) { m.acronym = all[0]; } else if (!given.count(b)) { m.acronym = b; }
        }
        given[m.acronym]++;
    }
}

std::vector<listed_model> models_meant(const std::vector<listed_model> & models, const std::string & word, bool loras) {
    const std::string w = lower(word);
    std::vector<listed_model> begins, inside;
    if (w.empty()) { return begins; }
    for (const auto & m : models) { // sd-xl is known as stable-diffusion-xl and as sdxl too
        std::string joined = m.acronym;
        joined.erase(std::remove(joined.begin(), joined.end(), '-'), joined.end());
        if ((m.type == TYPES[4]) == loras && joined == w) { return { m }; }
    }
    if (const std::string first = models_known_name(w); !loras && first != w) { return models_meant(models, first, loras); }
    const auto known = [](const std::string & name) { return std::any_of(g_known.begin(), g_known.end(), [&](const named_model & k) { return k.acronym == name; }); };
    for (const auto & m : models) {
        if ((m.type == TYPES[4]) != loras) { continue; }
        if (!loras && known(w) && known(m.acronym) && m.acronym.rfind(w, 0) == 0) { continue; } // wan22 is not wan22i: it is loaded from the web
        if (m.acronym == w || lower(m.name) == w) { return { m }; }
        std::string joined = brief(m.name);
        const bool begin = joined.rfind(w, 0) == 0;
        joined.erase(std::remove(joined.begin(), joined.end(), '-'), joined.end()); // sdxl
        if (begin || m.acronym.rfind(w, 0) == 0 || lower(m.name).rfind(w, 0) == 0 || joined.rfind(w, 0) == 0) { begins.push_back(m); }
        else if (w.size() > 2 && holds(lower(m.name), w.c_str()))         { inside.push_back(m); }
    }
    return begins.empty() ? inside : begins;
}

static file_facts facts_now(const std::string & path) {
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    return facts_of(p, fs::file_size(p, ec), fs::last_write_time(p, ec));
}

models_given models_group(const std::vector<std::string> & items) {
    models_given res;
    std::vector<std::string> loose;
    bool network = false;
    for (const auto & item : items) {
        if (item.find(',') != std::string::npos) {
            res.models.push_back(item);
            continue;
        }
        const auto facts = facts_now(item);
        if (facts.kind == MTMD_FILE_LORA) { res.loras.push_back(item); continue; }
        if (facts.whole)                  { res.models.push_back(item); continue; }
        network = network || facts.kind == MTMD_FILE_NETWORK || facts.kind == MTMD_FILE_UPSCALER || facts.kind == MTMD_FILE_OBJECT || facts.makes_pictures;
        loose.push_back(item);
    }
    for (const auto & item : loose) {
        const bool begins = network ? item == loose[0] : res.models.empty() || facts_now(item).kind == MTMD_FILE_TEXT;
        if (begins) { res.models.push_back(item); } else { res.models.back() += "," + item; }
    }
    return res;
}

std::string models_blind(const std::string & files) {
    std::string res;
    bool dropped = false;
    for (const auto & file : string_split<std::string>(files, ',')) {
        const auto facts = facts_now(file);
        if (facts.kind == MTMD_FILE_NETWORK || facts.kind == MTMD_FILE_UPSCALER || facts.kind == MTMD_FILE_OBJECT || facts.makes_pictures || facts.whole) { return ""; }
        if (!res.empty() && facts.sees && !facts.chats) { dropped = true; } else { res += (res.empty() ? "" : ",") + file; }
    }
    return dropped ? res : "";
}

std::vector<named_model> models_entries(const std::vector<named_model> & entries, const std::vector<listed_model> & there) {
    std::vector<named_model> res;
    for (const auto & e : entries) {
        named_model rest = e;
        rest.files.clear();
        rest.urls.clear();
        for (size_t i = 0; i < e.files.size(); i++) {
            const bool alone = !e.lora && facts_now(e.files[i]).kind == MTMD_FILE_LORA;
            if (alone && !e.urls[i].empty()) {
                res.push_back({ models_new_name(there, e.files[i], true), true, { e.files[i] }, { e.urls[i] } });
            } else if (!alone) {
                rest.files.push_back(e.files[i]);
                rest.urls.push_back(e.urls[i]);
            }
        }
        if (std::any_of(rest.urls.begin(), rest.urls.end(), [](const std::string & u) { return !u.empty(); })) { res.push_back(rest); }
    }
    return res;
}

std::vector<card_memory> cards_of(const std::string & said) {
    static const std::regex line(R"(^\s+([A-Za-z]+)(\d+): (.*) \((\d+) MiB, (\d+) MiB free\)(?: at (\S+))?(?: (x\d+g\d))?\s*$)");
    std::vector<card_memory> res;
    std::string backend;
    for (const auto & l : string_split<std::string>(said, '\n')) {
        std::smatch m;
        if (!std::regex_match(l, m, line)) { continue; }
        if (backend.empty()) { backend = m[1]; }
        if (m[1] == backend) { res.push_back({ m[3], std::stod(m[5]) / 1024, std::stod(m[4]) / 1024, m[1].str() + m[2].str(), m[6], m[7] }); }
    }
    return res;
}

std::string link_name(const std::string & slot, double gbs) {
    static const double lane[] = { 0, 0.25, 0.5, 0.985, 1.969, 3.938 }; // GB/s one way, by generation
    int width = 0, gen = 0;
    std::string res;
    if (sscanf(slot.c_str(), "x%dg%d", &width, &gen) == 2 && gen >= 1 && gen <= 5) { res = string_format("PCIe %d.0 x%d, %.1f GB/s", gen, width, width * lane[gen]); }
    if (gbs > 0) { res += (res.empty() ? "" : ", ") + string_format("%.1f GB/s measured", gbs); }
    return res.empty() ? "not told" : res;
}

// lower letters and - alone: Qwen3.6_27B is found by qwen3.6-27b
static std::string plainly(const std::string & name) {
    std::string res = lower(name);
    std::replace(res.begin(), res.end(), '_', '-');
    return res;
}

std::string models_profiles(const std::string & name) {
    const std::string plain = plainly(name);
    for (const auto & [part, profiles] : g_profiles) { if (plain.find(part) != std::string::npos) { return profiles; } }
    return "{}";
}

shown_at models_shown_at(const std::string & type, const std::string & name) {
    static const std::vector<std::pair<std::string, std::string>> groups = { { "Text", "💬 Text" }, { "Text, reads pictures or sound", "💬 Text" }, { "Text, no chat", "💬 Text" }, { "Pictures and clips", "🎨 Pictures" }, { "Clips", "🎬 Clips" },
        { "Listening", "🎤 Listening" }, { "Speech", "🔊 Speech" }, { "Music", "🎵 Music" }, { "3D objects", "🧊 3D" }, { "Rig", "🦴 Rig" }, { "Animate", "🏃 Animate" }, { "Larger pictures and clips", "🔍 Upscalers" },
        { "Pictures without background", "🪄 Pictures without background" }, { "Text encoders", "🔤 Text encoders" } };
    const std::string plain = plainly(name);
    const auto known = std::find_if(g_popular.begin(), g_popular.end(), [&](const std::string & p) { return plain.find(p) != std::string::npos; });
    static const std::regex listens("[- ]asr\\b|transcribe|whisper"); // no file says that it only writes down what it hears
    static const std::regex bones("skintokens|grpo-1400|unirig"), moves("gem-x|animateanymesh|hy-motion"), encodes("encoder|\\bu?m?t5"); // 3D models that give a mesh its bones, and those that make it move
    const std::string kind = type == TYPES[1] && std::regex_search(plain, listens) ? "Listening" : type == TYPES[7] && std::regex_search(plain, encodes) ? "Text encoders" : type != TYPES[8] ? type : std::regex_search(plain, bones) ? "Rig" : std::regex_search(plain, moves) ? "Animate" : type;
    const auto it = std::find_if(groups.begin(), groups.end(), [&](const auto & g) { return g.first == kind; });
    return { std::max<size_t>(2, it - groups.begin()), (size_t) (known - g_popular.begin()), it == groups.end() ? type : it->second }; // all kinds of text are one group
}

std::string models_table(std::vector<listed_model> models) {
    const auto at    = [](const listed_model & m) { return models_shown_at(m.clips ? "Clips" : m.type, m.name + " " + m.path.substr(m.path.find_last_of("/\\") + 1)); };
    const auto place = [&](const listed_model & m) { const auto a = at(m); return std::make_tuple(a.group, a.known, m.size); }; // of one family the smaller file first
    std::stable_sort(models.begin(), models.end(), [&](const listed_model & a, const listed_model & b) { return place(a) < place(b); });
    std::string res, type;
    for (const auto & m : models) {
        const std::string of = at(m).title;
        const bool text = m.type == TYPES[0] || m.type == TYPES[1] || m.type == TYPES[7];
        if (of != type) {
            res += (type.empty() ? "**" : "\n**") + of + "**\n\n" + (text ? "| size | model | short name | reads | path |\n|---:|---|---|---|---|\n" : "| size | model | short name | path |\n|---:|---|---|---|\n");
            type = of;
        }
        const double gib = (double) (m.size + m.draft) / (1024.0 * 1024.0 * 1024.0);
        std::string path = m.path.substr(0, m.path.find(','));
        string_replace_all(path, "|", "\\|");
        if (const auto more = std::count(m.path.begin(), m.path.end(), ','); more > 0) { path += " and " + std::to_string(more) + " more"; }
        res += "| " + (gib < 1.0 ? string_format("%.0f\u00a0MiB", gib * 1024.0) : string_format("%.1f\u00a0GiB", gib)) + " | " + models_title_of(m.name, m.path) + " | `" + m.acronym + "` | " + (!text ? "" : m.type == TYPES[1] ? "text 🖼 | " : "text | ") +
            path + (m.missing.empty() ? "" : " (not found beside it: " + m.missing + ")") + " |\n";
    }
    return res;
}
