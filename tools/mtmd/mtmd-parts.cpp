#include "mtmd-parts.h"
#include "torch-file-fork.h"
#include "convrot-fork.h"
#include "nvfp4-fork.h"
#include "mtmd-gen-image.h"

#include "mtmd-impl.h"
#include "models/models.h"
#include "mtmd-stage-card.h"
#include "llama-fork.h"

#include <numeric>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>

static const size_t GRID = 4096; // direct reads need the place of a tensor in its file and in RAM on one grid

// statistics of the latent channels: the network works on (latent - mean) / std
static const std::vector<float> QWEN_IMAGE_MEAN = {
    0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
    1.8873f, -1.7177f, -0.6510f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
    2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
    -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
    -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
    -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
    -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
    0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f,
};
static const std::vector<float> QWEN_IMAGE_STD = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};
static const std::vector<float> WAN_MEAN = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f,
    -0.1382f, 0.0542f, 0.2813f, 0.0891f, 0.1570f, -0.0098f, 0.0375f, -0.1825f,
    -0.2246f, -0.1207f, -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f,
    -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f, -0.2799f, -0.1230f,
    -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.0520f, 0.3748f,
    0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f,
};
static const std::vector<float> WAN_STD = {
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
    0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
    0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
    0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
    0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f,
};
static const std::vector<float> WAN_21_MEAN = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
    0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f,
};
static const std::vector<float> WAN_21_STD = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
};

//
// names
//

static const std::regex NOISE("(high|low)(?=[ _.-]?noise)|14b[ _.-](high|low)(?=[ _.-]|$)", std::regex::icase); // high_noise, A14B-HIGH

static int level_by(const std::string & path, const std::regex & words) {
    int res = 0;
    for (std::sregex_iterator it(path.begin(), path.end(), words), end; it != end; ++it) {
        res = std::tolower((unsigned char) (*it)[(*it)[1].matched ? 1 : 2].str()[0]) == 'h' ? 1 : -1; // the last one: a file name counts more than its folder
    }
    return res;
}

int mtmd_noise_level(const std::string & path) { return level_by(path, NOISE); }

int mtmd_few_steps(const std::string & path) {
    static const std::regex number("(^|[^0-9])([1-8])[ _-]?steps?([^a-z]|$)", std::regex::icase), word("turbo|lightn?ing|(^|[^a-z])lcm([^a-z]|$)", std::regex::icase);
    const std::string name = path.substr(path.find_last_of("/\\") + 1);
    std::smatch m;
    return std::regex_search(name, m, number) ? std::stoi(m[2].str()) : std::regex_search(name, word) ? 4 : 0;
}

bool mtmd_wan_new_noise(const std::string & list) {
    static const std::regex turbo("wan[^,/\\\\]*turbo[^,/\\\\]*(,|$)", std::regex::icase); // in the name of a file, not of its folder
    return std::regex_search(list, turbo);
}

// a model or LoRA that was made for few steps: as many of them, without guidance
static void set_few_steps(gguf_context * g, const std::string & path) {
    const int n = mtmd_few_steps(path);
    if (n == 0) {
        return;
    }
    gguf_set_val_u32(g, "clip.gen.image.sampling.steps",     (uint32_t) n);
    gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 1.0f);
    const std::string type = gguf_get_val_str(g, gguf_find_key(g, "clip.gen.image.projector_type"));
    static const std::regex lightning("lightning", std::regex::icase), lcm("(^|[^a-z])lcm([^a-z]|$)", std::regex::icase);
    const std::string name = path.substr(path.find_last_of("/\\") + 1);
    if (type == "wan") {
        gguf_set_val_str(g, "clip.gen.image.sampling.schedule", "simple");
    } else if (type == "stable_diffusion" && std::regex_search(name, lightning)) {
        gguf_set_val_str(g, "clip.gen.image.sampling.schedule", "sgm_uniform");
    } else if (type == "stable_diffusion" && std::regex_search(name, lcm)) {
        gguf_set_val_str(g, "clip.gen.image.sampling.sampler", "lcm");
    }
}

static std::string other_by(const std::string & path, const std::regex & words) {
    std::string res;
    size_t at = 0;
    for (std::sregex_iterator it(path.begin(), path.end(), words), end; it != end; ++it) {
        const int group = (*it)[1].matched ? 1 : 2;
        const std::string was = (*it)[group].str();
        std::string now = std::tolower((unsigned char) was[0]) == 'h' ? "low" : "high";
        if (was.size() == 1) { now.resize(1); }
        for (size_t i = 0; i < now.size(); i++) { // high, High or HIGH
            now[i] = std::isupper((unsigned char) was[std::min(i, was.size() - 1)]) ? (char) std::toupper((unsigned char) now[i]) : now[i];
        }
        res += path.substr(at, it->position(group) - at) + now;
        at = it->position(group) + it->length(group);
    }
    return res + path.substr(at);
}

std::string mtmd_noise_other(const std::string & path) { return other_by(path, NOISE); }

static std::vector<std::string> split_list(const std::string & list);

int mtmd_noise_of(const std::string & path, bool lora, const std::vector<std::string> & all, std::string & other) {
    other.clear();
    const auto base = [](const std::string & p) { return p.substr(p.find_last_of("/\\") + 1); };
    for (const bool whole : { true, false }) { // the same path, or the same file in another folder, or without its ending
        int said = 0;
        for (const int level : { 1, -1 }) {
            const char * v = llama_moe_get_opt(((lora ? "lora-" : "model-") + std::string(level > 0 ? "high" : "low")).c_str());
            for (const auto & one : split_list(v ? v : "")) {
                if (whole ? path == one : base(path) == base(one) || base(path) == base(one) + ".safetensors" || base(path) == base(one) + ".gguf") { said = said == -level ? 2 : level; }
            }
        }
        if (said == 2) { return 0; } // given for each of the two: for both
        if (said != 0) { return said; }
    }
    if (const int level = mtmd_noise_level(path)) { other = mtmd_noise_other(path); return level; }
    static const std::regex word("(?:^|[ _.-])(high|low)(?=[ _.-]|$)(?![ _.-](res|resolution|quality|poly|key|vram|angle|light|contrast|details?|fantasy|fps|dof|rank|fidelity|definition|saturation|speed|heels?|cut|fashion|waist|rise)([ _.-]|$))", std::regex::icase),
        letter("(?:^|[ _.-])([hl])(?=[ _.-]|$)", std::regex::icase);
    const size_t at = path.find_last_of("/\\") + 1;
    const std::string folder = path.substr(0, at), name = path.substr(at);
    if (const int level = level_by(name, word)) { other = folder + other_by(name, word); return level; }
    const int level = level_by(name, letter); // one letter says it only beside the other one
    const std::string partner = folder + other_by(name, letter);
    if (level == 0 || std::find(all.begin(), all.end(), partner) == all.end()) { return 0; }
    other = partner;
    return level;
}

static const char * const WAN_FIRST = "patch_embedding.weight";

static std::string no_prefix(const std::string & name) {
    static const std::string prefix = "model.diffusion_model.";
    return name.rfind(prefix, 0) == 0 ? name.substr(prefix.size()) : name;
}

// a name of the Wan VAE to the one of Qwen-Image-2.1, which has the same parts
static std::string wan_vae_name(std::string name) {
    static const std::vector<std::pair<std::regex, std::string>> names = {
        { std::regex("^conv1\\."),         "quant_conv." },
        { std::regex("^conv2\\."),         "post_quant_conv." },
        { std::regex("coder\\.conv1\\."),  "coder.conv_in." },
        { std::regex("coder\\.head\\.0\\."), "coder.norm_out." },
        { std::regex("coder\\.head\\.2\\."), "coder.conv_out." },
        { std::regex("\\.middle\\.0\\."),  ".mid_block.resnets.0." },
        { std::regex("\\.middle\\.1\\."),  ".mid_block.attentions.0." },
        { std::regex("\\.middle\\.2\\."),  ".mid_block.resnets.1." },
        { std::regex("\\.downsamples\\.(\\d+)\\.downsamples\\.(\\d+)\\.(resample|time_conv)\\b"), ".down_blocks.$1.downsampler.$3" },
        { std::regex("\\.downsamples\\.(\\d+)\\.downsamples\\.(\\d+)\\."),                        ".down_blocks.$1.resnets.$2." },
        { std::regex("\\.upsamples\\.(\\d+)\\.upsamples\\.(\\d+)\\.(resample|time_conv)\\b"),     ".up_blocks.$1.upsampler.$3" },
        { std::regex("\\.upsamples\\.(\\d+)\\.upsamples\\.(\\d+)\\."),                            ".up_blocks.$1.resnets.$2." },
    };
    static const std::vector<std::pair<std::regex, std::string>> parts = {
        { std::regex("\\.residual\\.0\\."), ".norm1." },
        { std::regex("\\.residual\\.2\\."), ".conv1." },
        { std::regex("\\.residual\\.3\\."), ".norm2." },
        { std::regex("\\.residual\\.6\\."), ".conv2." },
        { std::regex("\\.shortcut\\."),     ".conv_shortcut." },
    };
    for (const auto & [from, to] : names) {
        name = std::regex_replace(name, from, to);
    }
    // the VAE of Wan 2.1 counts the parts of all levels: two blocks and what halves the picture, or three blocks and what doubles it
    static const std::regex flat("\\.(down|up)samples\\.(\\d+)\\.(residual|shortcut|resample|time_conv)\\b");
    std::smatch m;
    if (std::regex_search(name, m, flat)) {
        const std::string dir = m[1], what = m[3];
        const int n = std::stoi(m[2]), per_level = dir == "down" ? 3 : 4;
        const bool sampler = what == "resample" || what == "time_conv";
        name = m.prefix().str() + "." + dir + "_blocks." + std::to_string(n / per_level) + "." +
            (sampler ? dir + "sampler." : "resnets." + std::to_string(n % per_level) + ".") + what + m.suffix().str();
    }
    for (const auto & [from, to] : parts) {
        name = std::regex_replace(name, from, to);
    }
    return name;
}

std::string mtmd_tensor_name(const std::string & full) {
    size_t begin = 0, digits = 2; // up to and with the layer number, which counts as two digits in every layer
    for (size_t at = full.find('.'); at != std::string::npos; at = full.find('.', at + 1)) {
        const size_t end = full.find_first_not_of("0123456789", at + 1);
        if (end != std::string::npos && end > at + 1 && full[end] == '.') {
            begin  = end + 1;
            digits = end - at - 1;
            break;
        }
    }
    const size_t most = GGML_MAX_NAME - 1, n_end = 12, n_sum = 9;
    if (begin + 2 - digits + n_end + n_sum > most) { // no room behind it
        begin  = 0;
        digits = 2;
    }
    const size_t counted = digits < 2 ? 2 : digits, room = most - (begin - digits + counted);
    const std::string rest = full.substr(begin);
    if (rest.size() <= room) {
        return full;
    }
    uint32_t sum = 2166136261u; // FNV-1a
    for (unsigned char c : rest) { sum = (sum ^ c) * 16777619u; }
    char text[16];
    snprintf(text, sizeof(text), "~%08x", sum);
    return full.substr(0, begin) + rest.substr(0, room - n_sum - n_end) + text + rest.substr(rest.size() - n_end);
}

static const char * const LTX_TO_ROWS = "text_embedding_projection.video_aggregate_embed.weight"; // a file of LTX beside its network and its VAE has it, with LTX 2.5 the text model

// a name of LTX without what makes it too long for a tensor
static std::string ltx_name(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> names = {
        { "text_embedding_projection.video_aggregate_embed.",  "to_rows." },
        { "video_embeddings_connector.transformer_1d_blocks.", "connector.blocks." },
        { "video_embeddings_connector.",                       "connector." },
        { "text_embedding_projection.audio_aggregate_embed.",  "sound_to_rows." },
        { "audio_embeddings_connector.transformer_1d_blocks.", "sound_connector.blocks." },
        { "audio_embeddings_connector.",                       "sound_connector." },
        { "av_ca_video_scale_shift_adaln_single.",             "av_ca_video." },
        { "av_ca_audio_scale_shift_adaln_single.",             "av_ca_audio." },
        { ".timestep_embedder.",                               "." },
        { ".res_blocks.",                                      ".resnets." },
        { "per_channel_statistics.mean-of-means",              "latent_mean" },
        { "per_channel_statistics.std-of-means",               "latent_std" },
    };
    for (const auto & [from, to] : names) {
        if (const size_t at = name.find(from); at != std::string::npos) {
            name.replace(at, from.size(), to);
        }
    }
    return name;
}

// the half of LTX that makes the sound of a clip
static bool ltx_sound(const std::string & name) {
    return name.find("audio") != std::string::npos || name.find("a2v_ca") != std::string::npos || name.find("av_ca") != std::string::npos;
}

// its sound decoder in the names of the other one, which has the same kind of networks behind the first part; "": what makes no sound
static std::string ltx_sound_name(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> starts = {
        { "audio_vae.decoder.", "" }, { "audio_vae.per_channel_statistics.mean-of-means", "latent_mean" }, { "audio_vae.per_channel_statistics.std-of-means", "latent_std" },
        { "vocoder.vocoder.", "first." }, { "vocoder.bwe_generator.", "second." }, { "vocoder.mel_stft.mel_basis", "mel_basis" }, { "vocoder.mel_stft.stft_fn.forward_basis", "stft" },
    };
    static const std::vector<std::pair<std::regex, std::string>> parts = {
        { std::regex("\\.conv\\.(weight|bias)$"), ".$1" }, { std::regex("\\.ups\\.([0-9]+)\\."), ".ups.$1.0." }, { std::regex("\\.act_post\\."), ".activation_post." },
        { std::regex("\\.acts1\\.0\\."), ".activations.0." }, { std::regex("\\.acts1\\.1\\."), ".activations.2." }, { std::regex("\\.acts1\\.2\\."), ".activations.4." },
        { std::regex("\\.acts2\\.0\\."), ".activations.1." }, { std::regex("\\.acts2\\.1\\."), ".activations.3." }, { std::regex("\\.acts2\\.2\\."), ".activations.5." },
    };
    for (const auto & [from, to] : starts) {
        if (name.rfind(from, 0) == 0) {
            name = to + name.substr(from.size());
            for (const auto & [what, by] : parts) {
                name = std::regex_replace(name, what, by);
            }
            return name;
        }
    }
    return "";
}

struct safetensors {
    std::string path;
    size_t size = 0, data = 0; // of the file, and where its tensors begin
    nlohmann::json tensors, about; // about: what the file says of itself

    explicit safetensors(const std::string & path) : path(path), size(std::filesystem::file_size(std::filesystem::u8path(path))) {
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        char magic[4] = {};
        if (f.read(magic, 4) && std::memcmp(magic, "PK\3\4", 4) == 0) { // a file of torch
            try { tensors = torch_file::tensors(f, size); } catch (const std::exception & e) { throw std::runtime_error(path + ": " + e.what()); }
            about = nlohmann::json::object();
            return;
        }
        f.clear();
        f.seekg(0);
        uint64_t n_header = 0;
        if (size < 8 || !f.read((char *) &n_header, 8) || n_header > size - 8) {
            throw std::runtime_error(path + " is not a safetensors file");
        }
        std::string header(n_header, 0);
        f.read(&header[0], n_header);
        tensors = nlohmann::json::parse(header, nullptr, false);
        if (!f || !tensors.is_object()) {
            throw std::runtime_error(path + " is not a safetensors file");
        }
        about = tensors.value("__metadata__", nlohmann::json::object());
        tensors.erase("__metadata__");
        data = 8 + n_header;
    }
    // an int8 matrix with a scale for every row: <module>.weight, .weight_scale and .comfy_quant, which says how it was made
    mtmd_parts::made int8_rows(const std::string & key) const {
        const std::string module = key.substr(0, key.rfind('.'));
        const auto place = [&](const std::string & name, const char * dtype, size_t n) {
            const auto & info = tensors.at(module + name);
            const size_t from = info.at("data_offsets")[0].get<size_t>(), to = info.at("data_offsets")[1].get<size_t>();
            if (info.at("dtype") != dtype || to < from || to > size - data || (n > 0 && to - from != n)) {
                throw std::runtime_error(path + ": " + module + name + " does not fit an int8 matrix");
            }
            return std::make_pair(data + from, to - from);
        };
        mtmd_parts::made m;
        m.path  = path;
        m.type  = GGML_TYPE_I8;
        m.shape = tensors.at(key).at("shape").get<std::vector<int64_t>>();
        if (m.shape.size() != 2) {
            throw std::runtime_error(path + ": " + key + " is int8 and no matrix");
        }
        m.from   = place(".weight", "I8", m.shape[0] * m.shape[1]).first;
        m.scales = place(".weight_scale", "F32", m.shape[0] * sizeof(float)).first;
        const auto [from, n] = place(".comfy_quant", "U8", 0);
        std::string text(n, 0);
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        const auto how = f.seekg(from) && f.read(&text[0], n) ? nlohmann::json::parse(text, nullptr, false) : nlohmann::json();
        if (!how.is_object() || how.value("format", "") != "int8_tensorwise") {
            throw std::runtime_error(path + ": " + key + " is int8 of an unknown kind: " + text);
        }
        m.turned = how.value("convrot", false) ? how.value("convrot_groupsize", 256) : 0;
        return m;
    }
    // a matrix in 8 bits, <module>.weight, and .scale_weight (one for all) or .weight_scale (one for a row, or one)
    mtmd_parts::made scaled_matrix(const std::string & key, ggml_type type) const {
        const std::string module = key.substr(0, key.rfind('.'));
        if (type == GGML_TYPE_I8 && tensors.contains(module + ".comfy_quant")) {
            return int8_rows(key);
        }
        mtmd_parts::made m;
        m.path  = path;
        m.type  = type;
        m.shape = tensors.at(key).at("shape").get<std::vector<int64_t>>();
        m.from  = data + tensors.at(key).at("data_offsets")[0].get<size_t>();
        if (m.shape.size() != 2 && type != GGML_TYPE_F8_E4M3) {
            throw std::runtime_error(path + ": " + key + " is in 8 bits and no matrix");
        }
        for (const char * name : { ".scale_weight", ".weight_scale" }) {
            if (!tensors.contains(module + name)) { continue; }
            const auto & info = tensors.at(module + name);
            const std::string dtype = info.at("dtype");
            const size_t from = info.at("data_offsets")[0].get<size_t>(), to = info.at("data_offsets")[1].get<size_t>();
            m.scales      = data + from;
            m.scales_type = dtype == "F16" ? GGML_TYPE_F16 : dtype == "BF16" ? GGML_TYPE_BF16 : GGML_TYPE_F32;
            m.one_scale   = to - from == ggml_type_size(m.scales_type);
            if ((m.scales_type == GGML_TYPE_F32 && dtype != "F32") || to < from || to > size - data || (!m.one_scale && to - from != m.shape[0] * ggml_type_size(m.scales_type))) {
                throw std::runtime_error(path + ": " + module + name + " does not fit its matrix");
            }
        }
        if (type == GGML_TYPE_I8 && m.scales == 0) {
            throw std::runtime_error(path + ": " + key + " is int8 without its scales");
        }
        return m;
    }
    mtmd_parts::made at(const std::string & key) const {
        const auto & info = tensors.at(key);
        const std::string dtype = info.at("dtype");
        if (dtype == "I8") {
            return int8_rows(key);
        }
        if (dtype != "BF16" && dtype != "F16" && dtype != "F32") {
            throw std::runtime_error(path + ": " + key + " has the unexpected type " + dtype);
        }
        mtmd_parts::made m;
        m.path  = path;
        m.from  = data + info.at("data_offsets")[0].get<size_t>();
        m.shape = info.at("shape").get<std::vector<int64_t>>();
        m.type  = dtype == "BF16" ? GGML_TYPE_BF16 : dtype == "F16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
        int64_t n = 1;
        for (int64_t d : m.shape) {
            n *= d;
        }
        if (m.from + n * ggml_type_size(m.type) > size) {
            throw std::runtime_error(path + " ends before " + key);
        }
        return m;
    }
};

//
// what a file is
//

static const char * const SD_FIRST = "input_blocks.0.0.weight"; // a file of Stable Diffusion has it

enum part_kind { PART_TEXT, PART_NETWORK, PART_VAE, PART_PACKED, PART_TO_ROWS, PART_TEXT_TO_ROWS, PART_SOUND, PART_LORA, PART_UPSCALER, PART_OWN_TEXT, PART_OBJECT };

static void open_gguf(const std::string & path, gguf_context_ptr & gguf, ggml_context_ptr & meta) {
    ggml_context * ctx = nullptr;
    gguf.reset(gguf_init_from_file_long_names(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ &ctx }));
    meta.reset(ctx);
    if (!gguf) {
        throw std::runtime_error("failed to load a model from " + path + ". Does this file exist?");
    }
}

// FILE or FILE:STRENGTH; of a LoRA the file may be named without its ending
static std::pair<std::string, float> with_strength(const std::string & entry) {
    auto found = [](std::string & path) {
        for (const char * end : { "", ".safetensors", ".gguf" }) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(std::filesystem::u8path(path + end), ec)) {
                path += end;
                return true;
            }
        }
        return false;
    };
    static const std::regex form("(.*):([-+]?[0-9]*\\.?[0-9]+)");
    std::string path = entry;
    std::smatch m;
    if (found(path) || !std::regex_match(entry, m, form)) {
        return { path, 1.0f };
    }
    path = m[1];
    found(path);
    return { path, std::stof(m[2].str()) };
}

// a tensor of a LoRA: the weight it belongs to and what of it it is
static bool split_lora(const std::string & key, std::string & base, std::string & what) {
    static const std::regex form("(.*?)(?:\\.weight)?\\.((?:lora_|lora\\.)(?:down|up|[AaBb]|mid)(?:\\.default)?(?:\\.weight)?|alpha|dora_scale|diff|diff_b|(?:hada|lokr|oft)_.*)");
    std::smatch m;
    if (!std::regex_match(key, m, form)) {
        return false;
    }
    base = m[1];
    what = m[2];
    if (what.rfind("lora", 0) == 0 && what[5] != 'm') { // lora_down, lora.up, lora_A, lora_b
        what = what[5] == 'd' || what[5] == 'A' || what[5] == 'a' ? "down" : "up";
    }
    return true;
}

static constexpr const char * MAGI_SOUND_FIRST = "decoder.layers.0.weight_v"; // the sound decoder of MAGI 2; a file of its own says how far its latent is from the normal one ("mean", "std")
static constexpr const char * ACE_FIRST = "decoder.proj_in.1.weight", * ACE_SOUND_FIRST = "decoder.conv1.weight_v"; // of ACE-Step 1.5
static constexpr const char * MING_TEXT_FIRST = "proj_directvlm.1.weight";
static constexpr const char * BREEZE_ARCH = "breeze-tts-2", * BREEZE_CODEC_ARCH = "qwen3tts_tokenizer"; // what its two files call themselves
static constexpr const char * HIGGS_ARCH = "higgs-tts"; // backbone, codes and codec in one file
static constexpr const char * OMNI_ARCH = "omnivoice-lm", * OMNI_CODEC_ARCH = "omnivoice-tokenizer"; // backbone with its codes, and the codec of Higgs
static constexpr const char * VOXTRAL_ARCH = "voxtral_tts"; // backbone, codes, codec and voices in one file
static constexpr const char * MOSS_ARCH = "moss_tts_delay"; // codes and codec; its backbone is a file of its own, a plain Qwen3
static constexpr const char * SA_FIRST = "dit.memory_tokens", * SA_TEXT_FIRST = "te.embed.weight", * SA_SOUND_FIRST = "ae.running_std", * SA_REST_FIRST = "te.padding_embedding", * SA_WORDS = "sa3-tokenizer"; // of Stable Audio 3
static constexpr const char * MAGI_FIRST = "pre_adapter.video_embedder.weight";
static constexpr const char * UPSCALER_FIRST = "lq_proj_in.conv1.weight", * KANDINSKY_SR_FIRST = "visual_transformer_blocks.0.xattn_bias_table", * HAT_FIRST = "layers.0.residual_group.overlap_attn.relative_position_bias_table", * SEEDVR2_FIRST = "blocks.0.mlp.vid.proj_in_gate.weight", * SUPIR_FIRST = "model.control_model.input_hint_block.0.weight";

static constexpr const char * TOLD_NETWORK = "motion_transformer."; // of HY-Motion
static constexpr const char * FLITO_NETWORK = "velocity_estimator_ema.module."; // the average of its training, the other copy is not used

static int scale_of(const safetensors & file) {
    if (file.tensors.contains(UPSCALER_FIRST)) {
        return (int) std::lround(std::sqrt(file.tensors.at(UPSCALER_FIRST).at("shape").at(1).get<double>() / 3.0) / 4.0);
    }
    return file.tensors.contains("condition_encoder.projection.weight")
        ? nlohmann::json::parse(file.about.value("config", "{}"), nullptr, false).value("upscale_factor", 0) : 0;
}

// the files of a model that makes 3D objects, by the part of the picture model that each one is. "": it is none of them
static std::string object_part(const safetensors & file) {
    auto size = [&](const char * key, size_t i) { return file.tensors.contains(key) ? file.tensors.at(key).at("shape").at(i).get<int64_t>() : 0; };
    if (file.tensors.contains(TOLD_NETWORK + std::string("double_blocks.0.motion_qkv.weight"))) { return "told"; } // HY-Motion
    if (size("text_model.embeddings.token_embedding.weight", 1) == 768 && file.tensors.contains("text_model.final_layer_norm.weight")) { return "told_clip"; } // CLIP L alone: the models of pictures have it in their file
    if (file.tensors.contains("embeddings.register_tokens") && file.tensors.contains("layer.0.layer_scale1.lambda1")) { return file.tensors.contains("layer.0.mlp.gate_proj.weight") ? "eye_large" : "eye"; }
    if (file.tensors.contains("bb.model.patch_embed.proj.weight") && file.tensors.contains("squeeze_module.0.conv_in.weight")) { return "cutter"; } // BiRefNet-V2
    if (file.tensors.contains("bb.patch_embed.proj.weight") && file.tensors.contains("squeeze_module.0.conv_in.weight")) { return "cutter_1"; } // the first BiRefNet
    if (file.tensors.contains("middle_block.0.conv1.weight") && size("input_layer.weight", 1) == 8 && size("out_layer.2.weight", 0) == 1) { return "voxels_structure"; }
    if (file.tensors.contains("from_latent.weight") && file.tensors.contains("blocks.0.0.conv.weight")) { return size("output_layer.weight", 0) == 7 ? "voxels_shape" : "voxels_looks"; }
    if (file.tensors.contains("repo_layers.0.freqs_0") && file.tensors.contains("pos_pe")) { return "flow_idol"; }
    if (file.tensors.contains("points_offset_perturbation") && file.tensors.contains("blocks.0.self_attn.to_qkv.weight")) { return "idol_splats"; }
    if (file.tensors.contains("l_embedder.mlp.0.weight") && file.tensors.contains("blocks.0.cross_attn.to_q.weight")) { return "idol_points"; }
    if (file.tensors.contains(FLITO_NETWORK + std::string("pos_mtx"))) { return "flito"; }
    if (file.tensors.contains("refiner.bottleneck_stage.0.conv1.weight") && file.tensors.contains("encoder.backbone.pos_embed")) { return "moge"; }
    if (file.tensors.contains("dit.flow.blocks.0.cond_cross_kscale")) { return size("dit.latmean", 0) == 32 ? "kan_flow_low" : "kan_flow"; } // Kandinsky3D
    if (file.tensors.contains("vae.occ_decoder.coarse_pos.weight")) { return size("vae.decoder.input_map.weight", 1) == 32 ? "kan_mesh_low" : "kan_mesh"; }
    for (int i = 0; i < 28; i++) { // its colours: CogView4, in one file or in several
        const std::string key = "transformer_blocks." + std::to_string(i) + ".norm1.linear.weight";
        if (size(key.c_str(), 0) == 12 * 4096 && size(key.c_str(), 1) == 512) { return "kan_paint." + std::to_string(i); }
    }
    if (size("decoder.conv_in.weight", 0) == 1024 && size("decoder.conv_in.weight", 1) == 16 && file.tensors.contains("decoder.up_blocks.0.resnets.3.conv1.weight")) { return "kan_vae"; }
    if (file.tensors.contains("model.transformer.model.decoder.embed_positions.weight") && file.tensors.contains("model.mesh_encoder.encoder.input_proj.weight")) { return "rig_bones"; } // UniRig
    if (file.tensors.contains("model.voxel_skin_embed.weight") && file.tensors.contains("model.skinweight_pred.net.0.weight")) { return "rig_skin"; }
    if (file.tensors.contains("neighbor_layers.0.fn.to_q.weight") && file.tensors.contains("decoder_final_ca.fn.to_q.weight")) { return "aam_mesh"; } // AnimateAnyMesh
    if (file.tensors.contains("backbone.resblocks.0.adaln_text.linear.weight") && file.tensors.contains("clip_token_mlp.weight")) { return "aam_flow"; }
    if (file.tensors.contains("vae.model.cond_quant.weight") && file.tensors.contains("transformer.lm_head.weight")) { return "bones"; }
    if (file.tensors.contains("aggregator.camera_token") && file.tensors.contains("dense_head.proj_conf.weight")) { return "vggt"; }
    if (file.tensors.contains("voxel_decoder.net.init_query")) { return "flito_coarse"; }
    if (file.tensors.contains("embeddings.register_tokens") && file.tensors.contains("encoder.layer.0.layer_scale1.lambda1")) { return "eye_2"; } // DINOv2 with registers
    if (file.tensors.contains("embeddings.position_embeddings") && size("encoder.layer.0.layer_scale1.lambda1", 0) == 1024) { return "vec_eye"; } // DINOv2 without them
    if (file.tensors.contains("embeddings.position_embeddings") && size("encoder.layer.0.layer_scale1.lambda1", 0) == mtmd_graph_hunyuan3d_colours::n_eye_width) { return "hy_eye"; } // the giant one
    if (file.tensors.contains("unet_dual.conv_in.weight") && file.tensors.contains("unet.learned_text_clip_mr")) { return "hy_paint"; } // the colours of Hunyuan3D
    if (file.tensors.contains("encoder.mid_block.attentions.0.query.weight") && size("decoder.conv_in.weight", 1) == 4) { return "hy_vae"; }
    if (file.tensors.contains("layers.13.skip_linear.weight") && file.tensors.contains("layers.0.cross_attn.query_norm.weight")) { return "vec_flow"; }
    if (file.tensors.contains("decoder.res_blocks.0.compact_proj.weight")) { // Direct3D: only the names of the files tell the networks apart
        const std::string name = std::filesystem::u8path(file.path).filename().u8string(), folder = std::filesystem::u8path(file.path).parent_path().filename().u8string();
        if (size("decoder.final_layer.linear.weight", 0) == 3) { return "fine_looks"; }
        for (const char * side : { "1536", "1024", "512" }) { if ((name + folder).find(side) != std::string::npos) { return std::string("fine_") + side; } }
    }
    if (file.tensors.contains("model.blocks.0.attn1.to_q.weight") && file.tensors.contains("vae.geo_decoder.query_proj.weight")) { return "hunyuan3d"; } // 2.1, all in one file
    if (file.tensors.contains("field.coordinate_input.weight") && file.tensors.contains("transformer.0.packed.weight")) { return "vec_decoder"; }
    if (!file.tensors.contains("blocks.0.self_attn.to_qkv.weight") || !file.tensors.contains("blocks.0.modulation")) { return ""; }
    if (file.tensors.contains("point_conditioning.aggregator.input_projection.weight")) { // Grog3D trained those of TRELLIS.2 further
        const int64_t n = size("input_layer.weight", 1);
        return n == 8 ? "scene_places" : n == 32 ? "scene_shape" : n == 64 ? "scene_looks" : "";
    }
    const std::string name = std::filesystem::u8path(file.path).filename().u8string(); // the networks for 512 and for 1024 voxels a side differ in their name alone
    const bool low = name.find("512") != std::string::npos;
    switch (size("input_layer.weight", 1)) {
        case 8:  return "flow_places";
        case 32: return low ? "flow_shape_low" : "flow_shape";
        case 64: return low ? "flow_looks_low" : "flow_looks";
    }
    return "";
}

static std::string arch_of(const gguf_context * gguf) {
    const int64_t key = gguf_find_key(gguf, "general.architecture");
    return key >= 0 ? gguf_get_val_str(gguf, key) : "";
}

static bool is_gguf(const std::string & path);

// the three networks of GEM-X
static std::string body_part(const std::string & arch) { return arch == "gemx_yolox" ? "body_finder" : arch == "gemx_vitpose" ? "body_points" : arch == "gemx" ? "body_motion" : ""; }

static part_kind kind_of(const std::string & entry) {
    const std::string path = with_strength(entry).first;
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    char magic[4] = {};
    if (!f.read(magic, 4)) {
        throw std::runtime_error("failed to read " + path);
    }
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        f.close();
        const safetensors file(path);
        std::string base, what;
        for (const auto & [key, info] : file.tensors.items()) {
            if (split_lora(key, base, what) && what != "alpha") {
                return PART_LORA;
            }
        }
        if (file.tensors.contains(UPSCALER_FIRST) || file.tensors.contains(KANDINSKY_SR_FIRST) || file.tensors.contains(HAT_FIRST) || file.tensors.contains(SEEDVR2_FIRST) || file.tensors.contains(SUPIR_FIRST)) {
            return PART_UPSCALER;
        }
        if (const std::string part = object_part(file); !part.empty() && part != "hy_vae") { // that one is the decoder of Stable Diffusion too
            return PART_OBJECT;
        }
        if (file.tensors.contains(MAGI_FIRST) || file.tensors.contains(WAN_FIRST) || file.tensors.contains(std::string("model.diffusion_model.") + WAN_FIRST) || file.tensors.contains(std::string("model.diffusion_model.") + SD_FIRST)) {
            return PART_NETWORK;
        }
        if (file.tensors.contains(MAGI_SOUND_FIRST) || (file.tensors.size() == 2 && file.tensors.contains("mean") && file.tensors.contains("std"))) {
            return PART_SOUND;
        }
        return file.tensors.contains(LTX_TO_ROWS) ? file.tensors.contains("model.embed_tokens.weight") ? PART_TEXT_TO_ROWS : PART_TO_ROWS : file.tensors.contains("decoder.conv_pre.weight") || file.tensors.contains("vocoder.vocoder.conv_pre.weight") ? PART_SOUND : PART_VAE;
    }
    f.close();
    gguf_context_ptr gguf(gguf_init_from_file_long_names(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
    if (!gguf) {
        throw std::runtime_error("failed to load a model from " + path);
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); i++) {
        const std::string name = no_prefix(gguf_get_tensor_name(gguf.get(), i));
        std::string base, what;
        if (split_lora(name, base, what) && what != "alpha") {
            return PART_LORA;
        }
        if (name == "patch_embedding.weight" || name == "img_in.weight" || name == "emb_in.image.weight" || name == "txtfusion.projector.weight" || name == "embed_image_indicator.weight" || name == "cap_pad_token" || name == "cap_embedder.1.weight" || name == "video_head_modulation.weight" || name == "patchify_proj.weight" || name == "video_patch_proj.weight" || name == ACE_FIRST || name == SA_FIRST || name == SD_FIRST) {
            return PART_NETWORK;
        }
        if (name == MING_TEXT_FIRST || name == SA_TEXT_FIRST) {
            return PART_OWN_TEXT;
        }
        if (name == ACE_SOUND_FIRST || name == SA_SOUND_FIRST) {
            return PART_SOUND;
        }
        if (name == SA_REST_FIRST) {
            return PART_TO_ROWS;
        }
    }
    const std::string arch = arch_of(gguf.get());
    if (!body_part(arch).empty()) { return PART_OBJECT; }
    return arch == "clip" ? PART_PACKED : arch == SA_WORDS ? PART_TO_ROWS : arch == BREEZE_ARCH || arch == HIGGS_ARCH || arch == VOXTRAL_ARCH || arch == OMNI_ARCH ? PART_TEXT_TO_ROWS : arch == BREEZE_CODEC_ARCH || arch == OMNI_CODEC_ARCH || arch == MOSS_ARCH ? PART_SOUND : PART_TEXT;
}

mtmd_file_kind mtmd_file_kind_of(const std::string & path) {
    static_assert((int) PART_TEXT == MTMD_FILE_TEXT && (int) PART_LORA == MTMD_FILE_LORA && (int) PART_UPSCALER == MTMD_FILE_UPSCALER && (int) PART_OBJECT == MTMD_FILE_OBJECT, "the same order");
    return (mtmd_file_kind) kind_of(path);
}

std::map<std::string, int64_t> mtmd_safetensors_rows(const std::string & path) {
    std::map<std::string, int64_t> res;
    const safetensors file(path);
    for (const auto & [name, info] : file.tensors.items()) {
        const auto shape = info.value("shape", std::vector<int64_t>());
        res[name] = shape.empty() ? 1 : shape.back();
    }
    return res;
}

int mtmd_upscaler_scale(const std::string & path) { return scale_of(safetensors(path)); }

bool mtmd_upscaler_alone(const std::string & path) { return safetensors(path).tensors.contains(HAT_FIRST); }

static std::vector<std::string> split_list(const std::string & list) {
    std::error_code ec;
    if (std::filesystem::exists(std::filesystem::u8path(list), ec)) {
        return { list }; // a name may have a comma
    }
    std::vector<std::string> res;
    std::stringstream in(list);
    for (std::string path; std::getline(in, path, ',');) {
        static const std::regex later("-(?!00001-)\\d{5}-of-\\d{5}\\.safetensors$"); // found through the first file of the model
        static const std::regex figure("[/\\\\](?:(?:v_template|j_template|kintree|faces|skinIndice|skinWeights)\\.bin)$"); // of HY-Motion: read from beside its network
        if (!path.empty() && !std::regex_search(path, later) && !std::regex_search(path, figure)) {
            res.push_back(path);
        }
    }
    return res;
}

mtmd_models_given mtmd_models_sort(const std::string & list) {
    mtmd_models_given res;
    for (const auto & path : split_list(list)) {
        const part_kind kind = kind_of(path);
        if (kind != PART_TEXT) {
            res.media   += (res.media.empty() ? "" : ",") + path;
            res.n_media += kind != PART_LORA;
            res.own_text = res.own_text || kind == PART_OWN_TEXT;
        }
        if (kind != PART_TEXT && kind != PART_TEXT_TO_ROWS) {
            continue;
        }
        if (res.text.empty()) {
            res.text = path;
        } else {
            throw std::runtime_error("two text models: " + res.text + " and " + path);
        }
    }
    return res;
}

bool mtmd_models_upscale(const std::string & list) {
    const auto paths = split_list(list);
    return std::any_of(paths.begin(), paths.end(), [](const std::string & path) {
        try { return kind_of(path) == PART_UPSCALER; } catch (const std::exception &) { return false; } // the load says what is wrong
    });
}

std::string mtmd_object_part(const std::string & path) {
    try {
        if (is_gguf(path)) {
            gguf_context_ptr gguf(gguf_init_from_file_long_names(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
            return gguf ? body_part(arch_of(gguf.get())) : "";
        }
        return object_part(safetensors(path));
    } catch (const std::exception &) { return ""; }
}

bool mtmd_models_bones(const std::string & list) {
    const auto paths = split_list(list);
    return std::any_of(paths.begin(), paths.end(), [](const std::string & path) { const std::string part = mtmd_object_part(path); return part == "bones" || part.rfind("rig_", 0) == 0 || part.rfind("aam_", 0) == 0; });
}

bool mtmd_models_motion(const std::string & list) {
    const auto paths = split_list(list);
    return std::any_of(paths.begin(), paths.end(), [](const std::string & path) { return mtmd_object_part(path).rfind("body_", 0) == 0; });
}

bool mtmd_models_told(const std::string & list) {
    const auto paths = split_list(list);
    return std::any_of(paths.begin(), paths.end(), [](const std::string & path) { return mtmd_object_part(path) == "told"; });
}

bool mtmd_models_object(const std::string & list) {
    const auto paths = split_list(list);
    return std::any_of(paths.begin(), paths.end(), [](const std::string & path) {
        try { return kind_of(path) == PART_OBJECT; } catch (const std::exception &) { return false; } // the load says what is wrong
    });
}

mtmd_makes mtmd_models_make(const std::string & list) {
    bool speaks = false, chats = false;
    try {
        for (const auto & path : split_list(list)) {
            const part_kind kind = kind_of(path);
            gguf_context_ptr gguf(gguf_init_from_file_long_names(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
            const std::string arch = gguf ? arch_of(gguf.get()) : "";
            if (arch == BREEZE_ARCH || arch == BREEZE_CODEC_ARCH || arch == HIGGS_ARCH || arch == VOXTRAL_ARCH || arch == OMNI_ARCH || arch == OMNI_CODEC_ARCH) {
                speaks = true;
                continue;
            }
            if (arch == MOSS_ARCH) { return MTMD_MAKES_SPEECH; }
            if (kind != PART_TEXT && kind != PART_PACKED) {
                return MTMD_MAKES_PICTURES;
            }
            if (gguf_find_key(gguf.get(), "clip.has_gen_image_encoder") >= 0) {
                return MTMD_MAKES_PICTURES;
            }
            speaks = speaks || gguf_find_key(gguf.get(), "clip.has_gen_audio_encoder") >= 0;
            chats  = chats  || gguf_find_key(gguf.get(), "tokenizer.chat_template") >= 0;
        }
    } catch (const std::exception &) {
        return MTMD_MAKES_TEXT; // the load says what is wrong
    }
    return speaks && !chats ? MTMD_MAKES_SPEECH : MTMD_MAKES_TEXT;
}

//
// the converted tensors
//

size_t mtmd_parts::made::size() const {
    size_t n = path.empty() ? values.size() : 1;
    for (int64_t d : shape) {
        n *= d;
    }
    return ggml_row_size(to, n / (how == FRAME ? shape[2] : 1)) * (1 + more.size());
}

std::vector<float> mtmd_parts::made::row_scales(std::ifstream & f) const {
    std::vector<float> scale(shape[0], 1.0f);
    if (scales > 0) {
        const int64_t n_scales = one_scale ? 1 : shape[0];
        std::vector<uint8_t> of(ggml_row_size(scales_type, n_scales));
        if (!f.seekg(scales) || !f.read((char *) of.data(), of.size())) {
            throw std::runtime_error("failed to read " + path);
        }
        if (scales_type == GGML_TYPE_F32) { std::memcpy(scale.data(), of.data(), of.size()); } else { ggml_get_type_traits(scales_type)->to_float(of.data(), scale.data(), n_scales); }
        if (one_scale) { scale.assign(shape[0], scale[0]); }
    }
    return scale;
}

static void values_of_f8(float * value) {
    uint8_t all[256];
    for (int i = 0; i < 256; i++) { all[i] = (uint8_t) i; }
    ggml_get_type_traits(GGML_TYPE_F8_E4M3)->to_float(all, value, 256);
}

bool mtmd_parts::made::by_rows() const {
    return more.empty() && !path.empty() && how == FLAT && (type == GGML_TYPE_I8 || type == GGML_TYPE_F8_E4M3) && to == GGML_TYPE_Q8_0 && shape.size() == 2 && shape[1] % ggml_blck_size(to) == 0;
}

void mtmd_parts::made::rows(const std::function<void(const uint8_t * data, size_t at, size_t n)> & take) const {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    const auto scale = row_scales(f);
    float value[256];
    values_of_f8(value);
    const int64_t n_row = shape[1], n_once = std::max<int64_t>(1, (1 << 20) / n_row); // 1 MiB of the file
    const size_t  n_out = ggml_row_size(to, n_row);
    std::vector<uint8_t> raw(n_once * n_row), out(n_once * n_out);
    std::vector<float> data(n_row);
    if (!f.seekg(from)) { throw std::runtime_error("failed to read " + path); }
    for (int64_t first = 0; first < shape[0]; first += n_once) {
        const int64_t n = std::min(n_once, shape[0] - first);
        if (!f.read((char *) raw.data(), n * n_row)) { throw std::runtime_error("failed to read " + path); }
        for (int64_t i = 0; i < n; i++) {
            const uint8_t * in = raw.data() + i * n_row;
            const float s = scale[first + i];
            if (type == GGML_TYPE_I8) { convrot_row((const int8_t *) in, s, n_row, turned, data.data()); } else { for (int64_t k = 0; k < n_row; k++) { data[k] = value[in[k]] * s; } }
            ggml_quantize_chunk(to, data.data(), out.data() + i * n_out, 0, 1, n_row, nullptr);
        }
        take(out.data(), first * n_out, n * n_out);
    }
}

std::vector<uint8_t> mtmd_parts::made::bytes() const {
    if (by_rows()) {
        std::vector<uint8_t> res(size());
        rows([&](const uint8_t * data, size_t at, size_t n) { std::memcpy(res.data() + at, data, n); });
        return res;
    }
    if (!more.empty()) {
        std::vector<uint8_t> res;
        res.reserve(size());
        for (size_t i = 0; i <= more.size(); i++) {
            made one = i == 0 ? *this : more[i - 1];
            one.more.clear();
            one.to = to;
            const auto part = one.bytes();
            res.insert(res.end(), part.begin(), part.end());
        }
        return res;
    }
    if (how == NVFP4) {
        const int64_t n = shape[1] * shape[2]; // of an expert
        std::vector<uint8_t> values(shape[0] * n / 2), scale(shape[0] * n / 16), res(size());
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        if (!f.seekg(from) || !f.read((char *) values.data(), values.size()) || !f.seekg(scales) || !f.read((char *) scale.data(), scale.size())) {
            throw std::runtime_error("failed to read " + path);
        }
        std::atomic<int64_t> next { 0 };
        std::vector<std::future<void>> workers;
        for (int64_t i = 0; i < std::min<int64_t>(shape[0], 8); i++) { // an expert layer is gigabytes: the drive shall be what takes the time
            workers.push_back(std::async(std::launch::async, [&] {
                for (int64_t e; (e = next++) < shape[0];) {
                    nvfp4_to_blocks(values.data() + e * n / 2, scale.data() + e * n / 16, shape[1], shape[2], res.data() + e * (n / 64 * 36));
                }
            }));
        }
        for (auto & w : workers) { w.get(); }
        return res;
    }
    std::vector<float> data = values;
    if (!path.empty()) {
        int64_t n = 1;
        for (int64_t d : shape) {
            n *= d;
        }
        std::vector<uint8_t> raw(ggml_row_size(type, n));
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        if (!f.seekg(from) || !f.read((char *) raw.data(), raw.size())) {
            throw std::runtime_error("failed to read " + path);
        }
        if (how == FRAME) { // that part alone, still in the type of the file
            const size_t n_t = shape[2], size = shape[3] * shape[4] * ggml_type_size(type);
            for (int64_t i = 0; i < shape[0] * shape[1]; i++) {
                std::memmove(raw.data() + i * size, raw.data() + (i * n_t + frame) * size, size); // never behind where it is read
            }
            n /= n_t;
        }
        data.resize(n);
        std::vector<float> scale;
        if (type == GGML_TYPE_I8 || type == GGML_TYPE_F8_E4M3) {
            scale = row_scales(f);
        }
        switch (type) {
            case GGML_TYPE_I8: {
                for (int64_t i = 0; i < shape[0]; i++) {
                    convrot_row((const int8_t *) raw.data() + i * shape[1], scale[i], shape[1], turned, data.data() + i * shape[1]);
                }
                break;
            }
            case GGML_TYPE_F8_E4M3: {
                float value[256];
                values_of_f8(value);
                const int64_t n_row = n / shape[0];
                for (int64_t i = 0; i < n; i++) { data[i] = value[raw[i]] * scale[i / n_row]; }
                break;
            }
            case GGML_TYPE_F32:  std::memcpy(data.data(), raw.data(), n * sizeof(float)); break;
            case GGML_TYPE_F16:  ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), data.data(), n); break;
            case GGML_TYPE_BF16: ggml_bf16_to_fp32_row((const ggml_bf16_t *) raw.data(), data.data(), n); break;
            default:
                if (!ggml_get_type_traits(type)->to_float) {
                    throw std::runtime_error(path + ": a tensor of type " + ggml_type_name(type) + " cannot be converted");
                }
                ggml_get_type_traits(type)->to_float(raw.data(), data.data(), n);
        }
    }
    if (how == PATCHES) { // a matrix over the values of a token, in the order that the model gives them out: row, column, channel
        std::vector<float> res;
        res.reserve(data.size());
        const int64_t n_in = shape[1], h = shape[2], w = shape[3];
        for (int64_t o = 0; o < shape[0]; o++) {
            for (int64_t i = 0; i < h * w; i++) {
                for (int64_t c = 0; c < n_in; c++) {
                    res.push_back(data[(o * n_in + c) * h * w + i]);
                }
            }
        }
        data = std::move(res);
    }
    if (how == AROUND) {
        const std::vector<float> was = std::move(data);
        data.resize(was.size());
        const int64_t n_in = shape[1], n = (int64_t) data.size() / (shape[0] * n_in);
        for (int64_t o = 0; o < shape[0]; o++) {
            for (int64_t c = 0; c < n_in; c++) {
                for (int64_t i = 0; i < n; i++) { data[(o * n + i) * n_in + c] = was[(o * n_in + c) * n + i]; }
            }
        }
    }
    if (how == NORMED) { // the direction of each part and its length are stored apart
        const size_t n = data.size() / shape[0];
        std::vector<uint8_t> raw(ggml_row_size(type, shape[0]));
        std::vector<float> length(shape[0]);
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        if (!f.seekg(scales) || !f.read((char *) raw.data(), raw.size())) {
            throw std::runtime_error("failed to read " + path);
        }
        if (type == GGML_TYPE_F32) { std::memcpy(length.data(), raw.data(), raw.size()); } else { ggml_get_type_traits(type)->to_float(raw.data(), length.data(), shape[0]); }
        for (int64_t o = 0; o < shape[0]; o++) {
            double sum = 0.0;
            for (size_t i = 0; i < n; i++) { sum += (double) data[o * n + i] * data[o * n + i]; }
            const float scale = sum > 0.0 ? (float) (length[o] / std::sqrt(sum)) : 0.0f;
            for (size_t i = 0; i < n; i++) { data[o * n + i] *= scale; }
        }
    }
    std::vector<uint8_t> res(ggml_row_size(to, data.size()));
    if (to == GGML_TYPE_F32) {
        std::memcpy(res.data(), data.data(), res.size());
        return res;
    }
    if (to == GGML_TYPE_Q8_0) {
        ggml_quantize_chunk(to, data.data(), res.data(), 0, 1, (int64_t) data.size(), nullptr);
        return res;
    }
    ggml_fp32_to_fp16_row(data.data(), (ggml_fp16_t *) res.data(), data.size());
    if (std::any_of(data.begin(), data.end(), [](float v) { return !(std::fabs(v) < 65520.0f); })) {
        throw std::runtime_error(path + ": a value does not fit F16");
    }
    return res;
}

// A LoRA changes most weights by less than a level of their type, and the weights lie exactly on levels: rounded to the nearest one, Wan 14B in Q4_K kept
// 0 % of a LoRA. So a value goes up or down by chance, as often as it is near to each: no single weight has the exact value, their sums have it.
static float chance(uint32_t i) { // 0 to 1, the same in every run
    i = (i ^ i >> 16) * 0x85ebca6bu;
    i = (i ^ i >> 13) * 0xc2b2ae35u;
    return (float) ((i ^ i >> 16) >> 8) * (1.0f / (1 << 24));
}

// the levels of a block of a type: value = step * level + base, for each group of n_group values
struct levels {
    int n_block = 0, n_group = 0, lo = 0, hi = 0;
    float step[16], base[16];
};

static float half_at(const uint8_t * p) {
    ggml_fp16_t h;
    std::memcpy(&h, p, sizeof(h));
    return ggml_fp16_to_fp32(h);
}

static levels levels_of(ggml_type type, const uint8_t * block) {
    levels res;
    if (type == GGML_TYPE_Q8_0) {
        res.n_block = res.n_group = 32, res.lo = -127, res.hi = 127, res.step[0] = half_at(block), res.base[0] = 0.0f;
    } else if (type == GGML_TYPE_Q6_K) {
        res.n_block = 256, res.n_group = 16, res.lo = -32, res.hi = 31;
        for (int j = 0; j < 16; j++) {
            res.step[j] = half_at(block + 208) * (int8_t) block[192 + j], res.base[j] = 0.0f;
        }
    } else if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        res.n_block = 256, res.n_group = 32, res.hi = type == GGML_TYPE_Q4_K ? 15 : 31;
        const uint8_t * s = block + 4;
        for (int j = 0; j < 8; j++) {
            res.step[j] =  half_at(block)     * (j < 4 ? s[j] & 63     : (s[j + 4] & 15) | (s[j - 4] >> 6) << 4);
            res.base[j] = -half_at(block + 2) * (j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | (s[j] >> 6) << 4);
        }
    }
    return res;
}

static void write_levels(ggml_type type, uint8_t * block, const int * level) {
    if (type == GGML_TYPE_Q8_0) {
        for (int i = 0; i < 32; i++) {
            block[2 + i] = (uint8_t) (int8_t) level[i];
        }
    } else if (type == GGML_TYPE_Q6_K) {
        for (int i = 0; i < 256; i++) {
            const int part = i / 128, row = i % 128 / 32, col = i % 32, v = level[i] + 32;
            uint8_t & low = block[64 * part + 32 * (row % 2) + col], & high = block[128 + 32 * part + col];
            low  = row < 2  ? v & 15 : low | (v & 15) << 4;
            high = row == 0 ? v >> 4 : high | (v >> 4) << 2 * row;
        }
    } else {
        const int at = type == GGML_TYPE_Q4_K ? 16 : 48; // Q5_K has the fifth bits before the others
        if (type == GGML_TYPE_Q5_K) {
            std::memset(block + 16, 0, 32);
        }
        for (int i = 0; i < 256; i++) {
            const int half = i / 32, col = i % 32;
            uint8_t & low = block[at + 32 * (half / 2) + col];
            low = half % 2 == 0 ? level[i] & 15 : low | (level[i] & 15) << 4;
            if (type == GGML_TYPE_Q5_K) {
                block[16 + col] |= (level[i] >> 4) << half;
            }
        }
    }
}

// the block keeps its scales: the search for new ones took 83 s for the 28 billion values of Wan 14B. It gets new ones when its values are outside of them
static void pack_by_chance(ggml_type type, const float * w, uint8_t * block, uint32_t first) {
    int level[256];
    for (const bool new_scales : { false, true }) {
        if (new_scales) {
            ggml_quantize_chunk(type, w, block, 0, 1, ggml_blck_size(type), nullptr);
        }
        const levels all = levels_of(type, block);
        float outside = 0.0f, rounding = 0.0f; // squares of what the ends of the levels cut off, and of what rounding to the nearest level loses
        for (int g = 0; g < all.n_block / all.n_group; g++) {
            const float step = all.step[g];
            for (int i = g * all.n_group; i < (g + 1) * all.n_group; i++) {
                const float at = step == 0.0f ? 0.0f : (w[i] - all.base[g]) / step, in = std::min(std::max(at, (float) all.lo), (float) all.hi);
                const float cut = step == 0.0f ? w[i] - all.base[g] : (at - in) * step;
                level[i] = std::min((int) std::floor(in + chance(first + i)), all.hi);
                outside += cut * cut;
            }
            rounding += all.n_group * step * step / 12.0f;
        }
        if (outside <= rounding) {
            break;
        }
    }
    write_levels(type, block, level);
}

void mtmd_parts::mixed::add_to(std::vector<uint8_t> & data) const {
    const int64_t n = n_row * n_rows;
    std::vector<float> w(n);
    if (type == GGML_TYPE_F32) {
        std::memcpy(w.data(), data.data(), data.size());
    } else {
        ggml_get_type_traits(type)->to_float(data.data(), w.data(), n);
    }
    auto values = [](const made & m) {
        const auto bytes = m.bytes();
        std::vector<float> v(bytes.size() / sizeof(float));
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return v;
    };
    for (const auto & m : of) {
        const auto down = values(m.down), up = values(m.up);
        const int64_t rank = m.down.shape[0];
        for (int64_t o = 0; o < n_rows; o++) {
            for (int64_t r = 0; r < rank; r++) {
                const float f = m.strength * up[o * rank + r], * d = down.data() + r * n_row;
                float * to = w.data() + o * n_row;
                for (int64_t i = 0; i < n_row; i++) {
                    to[i] += f * d[i];
                }
            }
        }
    }
    const levels all = levels_of(type, data.data());
    if (all.n_block) {
        for (int64_t i = 0; i < n / all.n_block; i++) {
            pack_by_chance(type, w.data() + i * all.n_block, data.data() + i * ggml_type_size(type), (uint32_t) (i * all.n_block));
        }
        return;
    }
    if (type == GGML_TYPE_BF16) {
        for (int64_t i = 0; i < n; i++) {
            uint32_t bits;
            std::memcpy(&bits, &w[i], sizeof(bits));
            const uint16_t v = (uint16_t) ((bits + (uint32_t) (chance((uint32_t) i) * 65536.0f)) >> 16);
            std::memcpy(data.data() + 2 * i, &v, sizeof(v));
        }
        return;
    }
    if (ggml_is_quantized(type)) { // shortcut: add the levels of a type when a model with LoRAs uses it
        static std::atomic<bool> said { false };
        if (!said.exchange(true)) {
            LOG_WRN("%s: a LoRA goes into weights of type %s rounded to the nearest level: a weak one may be lost. --moe lora-bits=8 keeps it, with more memory\n", __func__, ggml_type_name(type));
        }
    }
    ggml_quantize_chunk(type, w.data(), data.data(), 0, n_rows, n_row, nullptr);
}

std::vector<mtmd_parts::piece> mtmd_parts::pieces() const {
    std::map<size_t, size_t> used; // offset, size
    for (ggml_tensor * t = ggml_get_first_tensor(meta.get()); t; t = ggml_get_next_tensor(meta.get(), t)) {
        size_t & n = used[offsets.at(t->name)];
        n = std::max(n, ggml_nbytes(t));
    }
    std::vector<piece> res;
    size_t i_file = 0, was_file = 0;
    bool was_made = true;
    for (const auto & [at, n] : used) {
        while (i_file + 1 < files.size() && files[i_file + 1].at <= at) { i_file++; }
        const bool is_made = converted.count(at) > 0;
        if (!is_made && !was_made && i_file == was_file && at <= res.back().at + res.back().size + (1 << 20)) { // one read, a small gap goes along
            res.back().size = std::max(res.back().size, at + n - res.back().at);
        } else {
            const size_t end = res.empty() ? 0 : res.back().to + res.back().size;
            res.push_back({ at, n, end + (at + GRID - end % GRID) % GRID });
        }
        was_made = is_made;
        was_file = i_file;
    }
    return res;
}

void mtmd_parts::read(const std::vector<std::pair<ggml_tensor *, size_t>> & tensors, ggml_backend_dev_t dev) const {
    std::vector<std::vector<std::pair<ggml_tensor *, size_t>>> of_file(files.size());
    std::vector<std::pair<ggml_tensor *, const made *>> to_convert;
    for (const auto & [t, offset] : tensors) {
        if (const auto it = converted.find(offset); it != converted.end()) {
            to_convert.emplace_back(t, &it->second);
            continue;
        }
        size_t i = files.size() - 1;
        while (files[i].at > offset) {
            i--;
        }
        of_file[i].emplace_back(t, offset - files[i].at);
    }
    // on all cores, beside the reads
    std::atomic<size_t> next { 0 };
    std::vector<std::future<void>> workers;
    size_t largest = 1;
    for (const auto & [t, m] : to_convert) { if (!m->by_rows()) { largest = std::max(largest, ggml_nbytes(t)); } }
    const size_t n_at_once = std::max<size_t>(1, ((size_t) 4 << 30) / (2 * largest)); // each one lies in memory twice while it is converted
    for (size_t i = 0; i < std::min({ to_convert.size(), n_at_once, (size_t) std::max(1u, std::thread::hardware_concurrency() / 2) }); i++) {
        workers.push_back(std::async(std::launch::async, [&] {
            for (size_t k; (k = next++) < to_convert.size();) {
                if (ggml_tensor * t = to_convert[k].first; to_convert[k].second->by_rows()) {
                    GGML_ASSERT(to_convert[k].second->size() == ggml_nbytes(t));
                    to_convert[k].second->rows([&](const uint8_t * data, size_t at, size_t n) { ggml_backend_tensor_set(t, data, at, n); });
                    continue;
                }
                const auto data = to_convert[k].second->bytes();
                GGML_ASSERT(data.size() == ggml_nbytes(to_convert[k].first));
                ggml_backend_tensor_set(to_convert[k].first, data.data(), 0, data.size());
            }
        }));
    }
    for (size_t i = 0; i < files.size(); i++) {
        if (!of_file[i].empty()) {
            mtmd_read_from_drive(files[i].path, std::move(of_file[i]), dev);
        }
    }
    for (auto & w : workers) {
        w.get(); // throws what a conversion threw
    }

    struct place { ggml_tensor * t; size_t at; const mixed * m; };
    std::vector<place> to_mix;
    for (const auto & [t, offset] : tensors) { // a tensor may be a whole file
        for (auto it = mixes.lower_bound(offset); it != mixes.end() && it->first < offset + ggml_nbytes(t); ++it) {
            to_mix.push_back({ t, it->first - offset, &it->second });
        }
    }
    if (to_mix.empty()) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    next = 0;
    workers.clear();
    for (size_t i = 0; i < std::min<size_t>(to_mix.size(), std::max(1u, std::thread::hardware_concurrency() / 2)); i++) {
        workers.push_back(std::async(std::launch::async, [&] {
            for (size_t k; (k = next++) < to_mix.size();) {
                const auto & [t, at, m] = to_mix[k];
                std::vector<uint8_t> data(ggml_row_size(m->type, m->n_row) * m->n_rows);
                ggml_backend_tensor_get(t, data.data(), at, data.size());
                m->add_to(data);
                ggml_backend_tensor_set(t, data.data(), at, data.size());
            }
        }));
    }
    for (auto & w : workers) {
        w.get();
    }
    LOG_INF("%s: LoRAs mixed into %zu weights in %.2f s\n", __func__, to_mix.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

//
// the model
//

static size_t file_size(const std::string & path) {
    return std::filesystem::file_size(std::filesystem::u8path(path));
}

static bool is_gguf(const std::string & path) {
    char magic[4] = {};
    return std::ifstream(std::filesystem::u8path(path), std::ios::binary).read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0;
}

struct network {
    network() = default; // none: MAGI 2 comes as safetensors
    std::string path;
    gguf_context_ptr gguf;
    ggml_context_ptr meta;
    std::map<std::string, const ggml_tensor *> tensors;
    std::map<std::string, size_t> offsets; // in the file
    std::map<std::string, mtmd_parts::made> scaled; // the matrices in 8 bits with scales beside them

    explicit network(const std::string & path) : path(path) {
        if (!is_gguf(path)) {
            open_safetensors();
            return;
        }
        open_gguf(path, gguf, meta);
        int64_t i = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(meta.get()); t; t = ggml_get_next_tensor(meta.get(), t), i++) {
            const std::string name = no_prefix(gguf_get_tensor_name(gguf.get(), i));
            tensors[name] = t;
            offsets[name] = gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), i);
        }
    }
    // Stable Diffusion 1.5 as its authors and most of its children publish it: the same names as in a GGUF, beside what only training needs. Wan: with or without the prefix
    void open_safetensors() {
        const safetensors file(path);
        meta.reset(ggml_init({ ggml_tensor_overhead() * (file.tensors.size() + 1), nullptr, true }));
        const bool bare = file.tensors.contains(WAN_FIRST), wan = bare || file.tensors.contains(std::string("model.diffusion_model.") + WAN_FIRST);
        const auto ends = [](const std::string & s, const std::string & end) { return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0; };
        for (const auto & [key, info] : file.tensors.items()) {
            if (wan && (ends(key, "scaled_fp8") || ends(key, ".scale_weight") || ends(key, ".scale_input") || ends(key, ".weight_scale") || ends(key, ".comfy_quant"))) {
                continue; // read with their matrix; scale_input is for a product in 8 bits
            }
            const bool own = bare || key.rfind("model.diffusion_model.", 0) == 0 || key.rfind("first_stage_model.", 0) == 0 || key.rfind("cond_stage_model.transformer.", 0) == 0;
            if (!own || key.find("position_ids") != std::string::npos) {
                continue;
            }
            const std::string dtype = info.at("dtype");
            const ggml_type type = dtype == "F32" ? GGML_TYPE_F32 : dtype == "F16" ? GGML_TYPE_F16 : dtype == "BF16" ? GGML_TYPE_BF16 :
                wan && dtype == "F8_E4M3" ? GGML_TYPE_F8_E4M3 : wan && dtype == "I8" ? GGML_TYPE_I8 : GGML_TYPE_COUNT;
            auto ne = info.at("shape").get<std::vector<int64_t>>();
            if (wan && ne.size() == 5 && ne[2] == 1) { ne.erase(ne.begin() + 2); } // the patches are one frame long
            std::reverse(ne.begin(), ne.end());
            if (type == GGML_TYPE_COUNT || ne.empty() || ne.size() > 4) {
                throw std::runtime_error(path + ": " + key + " is " + dtype + " with " + std::to_string(ne.size()) + " sizes, which cannot be read");
            }
            ggml_tensor * t = ggml_new_tensor(meta.get(), type, (int) ne.size(), ne.data());
            const size_t from = info.at("data_offsets")[0].get<size_t>(), to = info.at("data_offsets")[1].get<size_t>();
            if (to < from || to > file.size - file.data || to - from != ggml_nbytes(t)) {
                throw std::runtime_error(path + ": " + key + " does not fit its place in the file");
            }
            tensors[no_prefix(key)] = t;
            offsets[no_prefix(key)] = file.data + from;
            if (type == GGML_TYPE_F8_E4M3 || type == GGML_TYPE_I8) { scaled[no_prefix(key)] = file.scaled_matrix(key, type); }
        }
    }
    int64_t size_of(const std::string & name, int dim) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error(path + " has no tensor " + name);
        }
        return it->second->ne[dim];
    }
    std::vector<float> values_of(const std::string & name) const { // an F32 tensor
        std::vector<float> res(size_of(name, 0));
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        if (tensors.at(name)->type != GGML_TYPE_F32 || !f.seekg((std::streamoff) offsets.at(name)) || !f.read((char *) res.data(), (std::streamsize) (res.size() * sizeof(float)))) {
            throw std::runtime_error("failed to read " + name + " of " + path);
        }
        return res;
    }
    int blocks(const std::string & prefix) const {
        int res = 0;
        for (const auto & [name, t] : tensors) {
            if (name.rfind(prefix, 0) == 0) {
                res = std::max(res, 1 + std::atoi(name.c_str() + prefix.size()));
            }
        }
        return res;
    }
};

// the network for low noise levels first, the one for high ones may follow
static std::vector<network> open_networks(std::vector<std::string> paths) {
    if (paths.size() == 1 && mtmd_noise_level(paths[0]) != 0) {
        std::string other = mtmd_noise_other(paths[0]);
        if (!std::filesystem::exists(std::filesystem::u8path(other))) { // both in one folder that has the word too
            const size_t name = paths[0].find_last_of("/\\") + 1;
            other = paths[0].substr(0, name) + mtmd_noise_other(paths[0].substr(name));
        }
        if (!std::filesystem::exists(std::filesystem::u8path(other))) {
            throw std::runtime_error(paths[0] + " is one of two networks, the other one is missing: " + other);
        }
        LOG_INF("%s: the network for the other noise levels: %s\n", __func__, other.c_str());
        paths.push_back(other);
    }
    if (paths.empty() || paths.size() > 2) {
        throw std::runtime_error(std::to_string(paths.size()) + " picture or video networks, a model has one, or two for high and low noise");
    }
    if (paths.size() == 2) {
        std::string other;
        int level[2];
        for (int i = 0; i < 2; i++) { level[i] = mtmd_noise_of(paths[i], false, paths, other); }
        for (int i = 0; i < 2; i++) { level[i] = level[i] != 0 ? level[i] : -level[1 - i]; } // what one is says what the other one is
        if (level[0] * level[1] != -1) {
            throw std::runtime_error("of two networks one is for high and one for low noise, which their names do not say (high, low). -mh FILE -ml FILE does: " + paths[0] + ", " + paths[1]);
        }
        if (level[0] > 0) {
            std::swap(paths[0], paths[1]);
        }
    }
    std::vector<network> res;
    for (const auto & path : paths) {
        res.emplace_back(path);
    }
    if (res.size() == 2 && (res[0].tensors.size() != res[1].tensors.size() || !std::all_of(res[0].tensors.begin(), res[0].tensors.end(), [&](const auto & t) {
            const auto it = res[1].tensors.find(t.first);
            return it != res[1].tensors.end() && ggml_are_same_shape(t.second, it->second);
        }))) {
        throw std::runtime_error(paths[1] + " is not the second network of " + paths[0]);
    }
    return res;
}

// Stable Diffusion comes as one file with its network, its VAE and its text encoders. It has no settings, its weights show which model it is
// supir: the control network of SUPIR and the encoder for poor pictures, on top of XL
static mtmd_parts open_stable_diffusion(const std::string & path, const safetensors * supir = nullptr) {
    const network net(path);
    mtmd_parts res;
    res.size  = file_size(path);
    res.files = { { path, 0, res.size } };
    res.size  = GGML_PAD(res.size, GRID);
    const int64_t n_embd_text = net.size_of("input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", 0); // 768, 1024 or, for XL, 2048
    std::string name_of = path.substr(path.find_last_of("/\\") + 1);
    std::transform(name_of.begin(), name_of.end(), name_of.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    auto named = [&](const char * word) { return name_of.find(word) != std::string::npos; };
    const bool turbo = named("turbo");
    if (net.size_of(SD_FIRST, 2) != 4 || (n_embd_text != 768 && n_embd_text != 1024 && n_embd_text != 2048)) {
        throw std::runtime_error(path + ": of the Stable Diffusion models 1.5, 2.1 and XL are supported, without a picture as input");
    }

    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", n_embd_text == 768 ? "Stable Diffusion 1.5" : n_embd_text == 1024 ? "Stable Diffusion 2.1" : "Stable Diffusion XL");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "stable_diffusion");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) net.size_of(SD_FIRST, 3));
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) (4 * net.size_of(SD_FIRST, 3)));
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          (uint32_t) net.blocks("input_blocks."));
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", 8);
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) n_embd_text);
    gguf_set_val_f32 (g, "clip.gen.image.sampling.cfg_scale",   7.0f); // both are others for a model of few steps: set_few_steps
    gguf_set_val_u32 (g, "clip.gen.image.sampling.steps",       20);
    // only the name tells: the 2.1 for 768 pixels gives a velocity, "base" is the one for 512 pixels, and both have the same tensors
    const bool velocity = n_embd_text == 1024 && !named("base") && !turbo;
    gguf_set_val_u32 (g, "clip.gen.image.sampling.size",         n_embd_text == 2048 && !turbo ? 1024 : velocity ? 768 : 512);
    gguf_set_val_bool(g, "clip.gen.image.sampling.v_prediction", velocity);

    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (net.tensors.size() + 2 + (supir ? supir->tensors.size() + 2 : 0)), nullptr, true }));
    auto add = [&](const std::string & full, ggml_type type, const std::vector<int64_t> & ne, size_t offset) {
        const std::string name = mtmd_tensor_name(full);
        if (name != full) { res.full[name] = full; }
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = offset;
        return ggml_nbytes(t);
    };
    auto convert = [&](const std::string & name, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        const size_t n = add(name, m.to, ne, res.size);
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + n, 64);
    };
    auto replaced = [](std::string s, const std::string & from, const std::string & to) {
        const size_t at = s.find(from);
        return at == std::string::npos ? s : s.replace(at, from.size(), to);
    };
    const std::vector<std::pair<std::string, std::string>> groups = {
        { "first_stage_model.post_quant_conv.", "v.gen.vae.decoder.post_quant_conv." }, { "first_stage_model.quant_conv.", "v.gen.vae.encoder.quant_conv." }, { "first_stage_model.", "v.gen.vae." },
        { "cond_stage_model.1.", "v.gen.text.1." }, { "cond_stage_model.", "v.gen.text.0." }, { "", "v.gen.dit." },
    };
    for (const auto & [key, t] : net.tensors) {
        if (key == "alphas_cumprod" || key.find("position_ids") != std::string::npos) {
            continue; // both are the same in all models
        }
        std::string name;
        for (const auto & [from, to] : groups) {
            if (key.rfind(from, 0) == 0) {
                name = to + key.substr(from.size());
                break;
            }
        }
        name = replaced(replaced(name, "transformer.text_model.", ""), ".transformer_blocks.", ".t.");
        std::vector<int64_t> ne(t->ne, t->ne + ggml_n_dims(t));
        if (name.find(".proj_in.weight") != std::string::npos || (name.find(".proj_out.weight") != std::string::npos && name.rfind("v.gen.dit.", 0) == 0)) {
            ne = { t->ne[ggml_n_dims(t) - 2], t->ne[ggml_n_dims(t) - 1] }; // a convolution of single cells is a matrix, the first models have it as such
        }
        const size_t from = net.offsets.at(key);
        mtmd_parts::made m;
        m.path  = path;
        m.from  = from;
        m.type  = t->type;
        m.shape = { ggml_nelements(t) };
        const bool vector = ne.size() == 1;
        if (vector ? t->type != GGML_TYPE_F32 : t->type == GGML_TYPE_BF16 || (ne.size() == 4 && t->type != GGML_TYPE_F16)) {
            m.to = vector ? GGML_TYPE_F32 : GGML_TYPE_F16;
            convert(name, ne, std::move(m));
        } else {
            add(name, t->type, ne, from);
        }
    }
    if (res.offsets.count("v.gen.vae.decoder.conv_in.weight") == 0 || res.offsets.count("v.gen.text.0.embeddings.token_embedding.weight") == 0) {
        throw std::runtime_error(path + " is the network alone: a file of Stable Diffusion with its text encoder and VAE is needed");
    }
    for (const auto & [name, value] : { std::pair<const char *, float>("latent_mean", 0.0f), { "latent_std", 1.0f / (n_embd_text == 2048 ? 0.13025f : 0.18215f) } }) {
        mtmd_parts::made m;
        m.values = std::vector<float>(4, value);
        convert(std::string("v.gen.vae.") + name, { 4 }, std::move(m));
    }
    if (!supir) { return res; }
    if (n_embd_text != 2048) { throw std::runtime_error(path + " is not Stable Diffusion XL, which SUPIR needs"); }
    gguf_set_val_str(g, "general.name", "SUPIR");
    static const std::vector<std::pair<std::string, std::string>> tops = {
        { "model.control_model.input_hint_block.", "v.gen.dit.control.hint." }, { "model.control_model.", "v.gen.dit.control." }, { "model.diffusion_model.project_modules.", "v.gen.dit.join." },
        { "first_stage_model.denoise_encoder.", "v.gen.vae.encoder.noisy." },
    };
    for (const auto & [key, info] : supir->tensors.items()) {
        const auto top = std::find_if(tops.begin(), tops.end(), [&k = key](const auto & t) { return k.rfind(t.first, 0) == 0; });
        if (top == tops.end() || key == "model.control_model.mask_LQ") { continue; } // that one is of its training
        mtmd_parts::made m = supir->at(key);
        m.to = m.shape.size() > 1 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        const std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
        convert(replaced(top->second + key.substr(top->first.size()), ".transformer_blocks.", ".t."), ne, std::move(m));
    }
    for (const char * end : { "weight", "bias" }) { // both encoders share it
        const ggml_tensor * t = net.tensors.at(std::string("first_stage_model.quant_conv.") + end);
        mtmd_parts::made m;
        m.path  = path;
        m.from  = net.offsets.at(std::string("first_stage_model.quant_conv.") + end);
        m.type  = t->type;
        m.shape = { ggml_nelements(t) };
        m.to    = ggml_n_dims(t) > 1 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        convert(std::string("v.gen.vae.encoder.noisy.quant_conv.") + end, std::vector<int64_t>(t->ne, t->ne + (m.to == GGML_TYPE_F16 ? 4 : 1)), std::move(m));
    }
    return res;
}

static std::string flat(std::string name) {
    std::replace(name.begin(), name.end(), '.', '_');
    return name;
}

// the names that the weight of a LoRA may have in our list, flat. Networks have two sets of names in use, the one of their authors and the one of diffusers
static std::vector<std::string> lora_names(const std::string & base) {
    static const std::vector<std::pair<std::string, std::string>> prefixes = {
        { "lora_unet_", "" }, { "lora_transformer_", "" }, { "base_model_model_", "" }, { "model_diffusion_model_", "" }, { "diffusion_model_", "" }, { "unet_", "" },
        { "lora_te1_text_model_", "te0_" }, { "lora_te2_text_model_", "te1_" }, { "lora_te_text_model_", "te0_" }, { "text_encoder_2_text_model_", "te1_" }, { "text_encoder_text_model_", "te0_" },
    };
    std::string name = flat(base.rfind("transformer.", 0) == 0 ? base.substr(12) : base); // the networks have "transformer_blocks" of their own
    for (const auto & [from, to] : prefixes) {
        if (name.rfind(from, 0) == 0) {
            name = to + name.substr(from.size());
        }
    }
    std::vector<std::string> res = { name };
    // Wan
    std::string wan = name;
    for (const auto & [from, to] : std::vector<std::pair<const char *, const char *>> { { "_attn1_", "_self_attn_" }, { "_attn2_", "_cross_attn_" }, { "_attn_to_out_0", "_attn_o" }, { "_attn_to_", "_attn_" }, { "_ffn_net_0_proj", "_ffn_0" }, { "_ffn_net_2", "_ffn_2" } }) {
        wan = std::regex_replace(wan, std::regex(from), to);
    }
    res.push_back(wan);
    // Stable Diffusion
    static const std::regex block("(down|up)_blocks_(\\d+)_(attentions|resnets|downsamplers|upsamplers)_(\\d+)_(.*)"), mid("mid_block_(attentions|resnets)_(\\d+)_(.*)");
    std::smatch m;
    std::string sd;
    if (std::regex_match(name, m, block)) {
        const bool down = m[1] == "down";
        const int  i = std::stoi(m[2]), j = std::stoi(m[4]);
        const std::string kind = m[3], rest = m[5];
        if (kind == "downsamplers") {
            sd = "input_blocks_" + std::to_string(3 * i + 3) + "_0_op";
        } else if (kind == "upsamplers") { // behind the attention of its block, where there is one
            sd = "output_blocks_" + std::to_string(3 * i + 2) + "_1_conv";
            res.push_back("output_blocks_" + std::to_string(3 * i + 2) + "_2_conv");
        } else {
            sd = (down ? "input_blocks_" + std::to_string(1 + 3 * i + j) : "output_blocks_" + std::to_string(3 * i + j)) + (kind == "attentions" ? "_1_" : "_0_") + rest;
        }
    } else if (std::regex_match(name, m, mid)) {
        sd = "middle_block_" + std::to_string(m[1] == "attentions" ? 1 : 2 * std::stoi(m[2])) + "_" + m[3].str();
    } else {
        sd = name == "conv_in" ? "input_blocks_0_0" : name == "conv_out" ? "out_2" : name == "time_embedding_linear_1" ? "time_embed_0" : name == "time_embedding_linear_2" ? "time_embed_2" : "";
    }
    for (const auto & [from, to] : std::vector<std::pair<const char *, const char *>> { { "_0_conv1$", "_0_in_layers_2" }, { "_0_conv2$", "_0_out_layers_3" }, { "_time_emb_proj$", "_emb_layers_1" }, { "_conv_shortcut$", "_skip_connection" },
            { "^middle_block_2_conv1$", "middle_block_2_in_layers_2" }, { "^middle_block_2_conv2$", "middle_block_2_out_layers_3" } }) {
        sd = std::regex_replace(sd, std::regex(from), to);
    }
    if (!sd.empty()) {
        res.push_back(sd);
    }
    return res;
}

static void mix_in(mtmd_parts & parts, const std::string & path, float strength, int noise) { // noise: 1 or -1, of two networks it is for the one of high or low noise, 0: for both
    const bool two = parts.offsets.lower_bound("v.gen.dit_high.") != parts.offsets.end() && parts.offsets.lower_bound("v.gen.dit_high.")->first.rfind("v.gen.dit_high.", 0) == 0;
    const int  level = two ? noise : 0;
    std::map<std::string, std::vector<std::string>> ours; // flat name, the tensors
    for (const auto & [here, offset] : parts.offsets) {
        const auto longer = parts.full.find(here);
        const std::string & name = longer == parts.full.end() ? here : longer->second;
        for (const auto & [prefix, flat_prefix] : std::vector<std::pair<std::string, std::string>> { { "v.gen.dit.", "" }, { "v.gen.dit_high.", "" }, { "v.gen.text.0.", "te0_" }, { "v.gen.text.1.", "te1_" } }) {
            if (name.rfind(prefix, 0) == 0 && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0 && (level == 0 || (level > 0) == (prefix == "v.gen.dit_high."))) {
                std::string rest = name.substr(prefix.size(), name.size() - prefix.size() - 7);
                if (const size_t at = rest.find(".t."); at != std::string::npos) {
                    rest.replace(at, 3, ".transformer_blocks."); // as open_stable_diffusion made it shorter
                }
                ours[flat_prefix + flat(rest)].push_back(here);
            }
        }
    }

    std::map<std::string, mtmd_parts::made> tensors; // of the LoRA
    float alpha_of_all = 0.0f;
    if (path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) {
        const network file(path);
        for (const auto & [key, t] : file.tensors) {
            auto & m = tensors[key];
            m.path = path;
            m.from = file.offsets.at(key);
            m.type = t->type;
            m.shape.assign(t->ne, t->ne + std::max(2, ggml_n_dims(t))); // of a LoRA of rank 1 too
            std::reverse(m.shape.begin(), m.shape.end());
        }
        const int64_t k = gguf_find_key(file.gguf.get(), "adapter.lora.alpha");
        alpha_of_all = k >= 0 ? gguf_get_val_f32(file.gguf.get(), k) : 0.0f;
    } else {
        const safetensors file(path);
        for (const auto & [key, info] : file.tensors.items()) {
            tensors[key] = file.at(key);
        }
    }
    std::map<std::string, std::map<std::string, std::string>> weights; // of the LoRA: its parts and their keys
    std::string base, what;
    for (const auto & [key, m] : tensors) {
        if (!split_lora(key, base, what) || (what != "down" && what != "up" && what != "alpha")) {
            throw std::runtime_error(path + ": only LoRAs of two matrices for a weight are supported, not " + key);
        }
        weights[base][what] = key;
    }
    size_t n_found = 0;
    std::string unknown;
    for (const auto & [name, keys] : weights) {
        std::map<std::string, std::vector<std::string>>::const_iterator to = ours.end();
        for (const auto & n : lora_names(name)) {
            to = to == ours.end() ? ours.find(n) : to;
        }
        if (to == ours.end()) {
            unknown = unknown.empty() ? name : unknown;
            continue;
        }
        if (!keys.count("down") || !keys.count("up")) {
            throw std::runtime_error(path + ": a matrix is missing for " + name);
        }
        mtmd_parts::mix m = { tensors.at(keys.at("down")), tensors.at(keys.at("up")), strength };
        m.down.to = m.up.to = GGML_TYPE_F32;
        const int64_t rank = m.down.shape.at(0), n_down = (int64_t) (m.down.size() / sizeof(float)), n_up = (int64_t) (m.up.size() / sizeof(float));
        if (alpha_of_all != 0.0f) {
            m.strength *= alpha_of_all / rank;
        }
        if (keys.count("alpha")) {
            auto a = tensors.at(keys.at("alpha"));
            a.to = GGML_TYPE_F32;
            float alpha;
            std::memcpy(&alpha, a.bytes().data(), sizeof(alpha));
            m.strength *= alpha / rank;
        }
        for (const auto & tensor : to->second) {
            const ggml_tensor * t = ggml_get_tensor(parts.meta.get(), tensor.c_str());
            const int64_t n_rows = t->ne[ggml_n_dims(t) - 1], n_row = ggml_nelements(t) / n_rows;
            const size_t offset = parts.offsets.at(tensor);
            const auto made = parts.converted.find(offset);
            if (n_down != rank * n_row || n_up != rank * n_rows || (made != parts.converted.end() && made->second.how != mtmd_parts::made::FLAT)) {
                throw std::runtime_error(path + " is for another model: " + name + " does not fit " + tensor);
            }
            auto & all = parts.mixes[offset];
            all.type   = t->type;
            all.n_row  = n_row;
            all.n_rows = n_rows;
            all.of.push_back(m);
        }
        n_found++;
    }
    if (n_found == 0) {
        throw std::runtime_error(path + " is for another model: it has no weight of this one, the first is " + unknown);
    }
    LOG_INF("%s: %s with strength %g: %zu weights%s\n", __func__, path.c_str(), strength, n_found, !two ? "" : level == 0 ? " of both networks: its name does not say high or low" : level > 0 ? " of the network for high noise" : " of the network for low noise");
    if (n_found < weights.size()) {
        LOG_WRN("%s: %s: %zu weights are not in this model and have no effect, the first is %s\n", __func__, path.c_str(), weights.size() - n_found, unknown.c_str());
    }
}

// --moe lora-bits=8 (or 16): the weights that a LoRA changes are not packed again as small as they were, they stay in 8 (16) bits. More memory and slower
// steps, for a LoRA that is too weak in the packed ones. They are read as converted tensors are, and mixed after it
static void unpack_mixed(mtmd_parts & parts) {
    const char * o = llama_moe_get_opt("lora-bits");
    const int bits = o ? std::atoi(o) : 0;
    if (bits == 0 || parts.mixes.empty()) {
        return;
    }
    if (bits != 8 && bits != 16) {
        throw std::runtime_error("lora-bits is 8 or 16, not " + std::string(o));
    }
    size_t n = 0, before = 0, after = 0;
    for (auto & [name, offset] : parts.offsets) {
        const auto it = parts.mixes.find(offset);
        ggml_tensor * t = ggml_get_tensor(parts.meta.get(), name.c_str());
        if (it == parts.mixes.end() || !ggml_is_quantized(t->type) || parts.converted.count(offset)) {
            continue;
        }
        const ggml_type to = bits == 8 && t->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        if (ggml_row_size(to, t->ne[0]) <= ggml_row_size(t->type, t->ne[0])) {
            continue;
        }
        auto file = parts.files.rbegin();
        while (file->at > offset) {
            ++file;
        }
        mtmd_parts::made m;
        m.path  = file->path;
        m.from  = offset - file->at;
        m.type  = t->type;
        m.to    = to;
        m.shape = { ggml_nelements(t) };
        before += ggml_nbytes(t);
        gguf_set_tensor_type(parts.gguf.get(), name.c_str(), to);
        t->type  = to;
        t->nb[0] = ggml_type_size(to);
        t->nb[1] = ggml_row_size(to, t->ne[0]);
        for (int d = 2; d < GGML_MAX_DIMS; d++) {
            t->nb[d] = t->nb[d - 1] * t->ne[d - 1];
        }
        const size_t at = GGML_PAD(parts.size, 64);
        after += ggml_nbytes(t);
        parts.size = at + ggml_nbytes(t);
        parts.converted[at] = std::move(m);
        auto mix = std::move(it->second);
        mix.type = to;
        parts.mixes.erase(it);
        parts.mixes[at] = std::move(mix);
        offset = at;
        n++;
    }
    LOG_INF("%s: %zu weights with a LoRA stay in %d bits: %.1f MiB, packed they are %.1f MiB\n", __func__, n, bits, after / 1048576.0, before / 1048576.0);
}

static mtmd_parts open_model(const std::vector<std::string> & paths, const std::string & list);

// the file that lets the text encoder see pictures (the mmproj of its text model): a picture model that edits needs it
static bool only_sees(const std::string & path) {
    gguf_context_ptr gguf;
    ggml_context_ptr meta;
    open_gguf(path, gguf, meta);
    return gguf_find_key(gguf.get(), "clip.has_vision_encoder") >= 0 && gguf_find_key(gguf.get(), "clip.has_gen_image_encoder") < 0;
}

static void add_vision(mtmd_parts & parts, const std::string & path) {
    gguf_context_ptr gguf;
    ggml_context_ptr meta;
    open_gguf(path, gguf, meta);
    if (gguf_find_key(parts.gguf.get(), "clip.has_vision_encoder") >= 0) {
        throw std::runtime_error(path + ": the model can see pictures already");
    }
    // the settings: its projector is not the one of the whole file any more
    if (const int64_t k = gguf_find_key(gguf.get(), "clip.projector_type"); k >= 0) {
        const std::string type = gguf_get_val_str(gguf.get(), k);
        gguf_remove_key(gguf.get(), "clip.projector_type");
        gguf_set_val_str(gguf.get(), "clip.vision.projector_type", type.c_str());
    }
    std::vector<std::string> general;
    for (int64_t i = 0; i < gguf_get_n_kv(gguf.get()); i++) {
        if (const std::string key = gguf_get_key(gguf.get(), i); key.rfind("clip.", 0) != 0) {
            general.push_back(key);
        }
    }
    for (const auto & key : general) {
        gguf_remove_key(gguf.get(), key.c_str());
    }
    gguf_set_kv(parts.gguf.get(), gguf.get());

    const size_t at = GGML_PAD(parts.size, GRID), size = file_size(path);
    ggml_context_ptr all(ggml_init({ ggml_tensor_overhead() * (size_t) (gguf_get_n_tensors(parts.gguf.get()) + gguf_get_n_tensors(gguf.get()) + 1), nullptr, true }));
    for (ggml_tensor * t = ggml_get_first_tensor(parts.meta.get()); t; t = ggml_get_next_tensor(parts.meta.get(), t)) {
        ggml_set_name(ggml_dup_tensor(all.get(), t), t->name);
    }
    int64_t i = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(meta.get()); t; t = ggml_get_next_tensor(meta.get(), t), i++) {
        if (parts.offsets.count(t->name)) {
            throw std::runtime_error(path + ": the model has a tensor " + t->name + " already");
        }
        ggml_tensor * x = ggml_dup_tensor(all.get(), t);
        ggml_set_name(x, t->name);
        gguf_add_tensor(parts.gguf.get(), x);
        parts.offsets[t->name] = at + gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), i);
    }
    parts.meta = std::move(all);
    parts.files.push_back({ path, at, size });
    parts.size = at + size;
}

// MiniMax H3: the file of its picture VAE has no statistics of the latent, the one of its clip VAE has these, rounded
static const std::vector<float> h3_latent_mean = {
        0.858090341f, -0.960659146f, 1.066164017f, -0.509032547f, -0.272758186f, -1.367541432f, -0.255325496f, -0.269075543f,
        -0.537684083f, -0.046409730f, 0.665737033f, 0.196901277f, -0.546060801f, -0.403534204f, -0.236830249f, 0.259284526f,
        -0.301339447f, 0.211341992f, -1.120684862f, 0.358193338f, -0.042251438f, 0.260482997f, 0.228640929f, 0.705603182f,
};
static const std::vector<float> h3_latent_std = {
        1.222377419f, 1.276726365f, 1.683177471f, 1.754945517f, 1.563621640f, 2.194143534f, 0.965313792f, 1.056988597f,
        0.841948926f, 0.772995293f, 1.895593762f, 0.946841836f, 0.799680948f, 0.449889004f, 0.719739974f, 0.693629324f,
        2.961095095f, 2.769419909f, 3.049618483f, 2.108805418f, 3.276226282f, 3.162735701f, 2.281681299f, 2.612784386f,
};

// Ideogram 4.6 makes its pictures in the latent of FLUX.2 with statistics of its own, which stand in no file
static const std::vector<float> ideogram_latent_mean = {
        0.01984364f, 0.02583857f, 0.01924137f, 0.02578168f, 0.10149707f, 0.10190072f, 0.07652984f, 0.07993659f,
        0.29689495f, 0.28402294f, 0.29956080f, 0.28642181f, 0.27188619f, 0.26952152f, 0.26280570f, 0.26038408f,
        -0.21445648f, -0.21634675f, -0.22011674f, -0.22459419f, -0.15979549f, -0.17938656f, -0.12715361f, -0.14820155f,
        0.05021099f, 0.04358909f, 0.04879879f, 0.04059549f, -0.15083604f, -0.15007621f, -0.14075719f, -0.14043529f,
        -0.15360136f, -0.15485020f, -0.15935895f, -0.16111187f, -0.20131799f, -0.18971131f, -0.21235840f, -0.20203050f,
        0.01922352f, 0.02710861f, 0.01974813f, 0.02602069f, 0.06226260f, 0.05609494f, 0.05523547f, 0.04852717f,
        0.10140969f, 0.10697846f, 0.10011992f, 0.10432153f, -0.06739428f, -0.06854968f, -0.06428964f, -0.06309942f,
        0.37582610f, 0.38167698f, 0.37781868f, 0.38402443f, -0.23371200f, -0.24269937f, -0.21491644f, -0.22397003f,
        0.35164491f, 0.35705471f, 0.34254215f, 0.34814481f, -0.02590912f, -0.03063305f, -0.03153528f, -0.03774432f,
        -0.02719350f, -0.02946109f, -0.03100820f, -0.03381438f, -0.10833897f, -0.11244286f, -0.10761415f, -0.11245691f,
        -0.14768480f, -0.14336038f, -0.14730405f, -0.14128767f, -0.01130957f, -0.01362137f, -0.02475182f, -0.02853208f,
        -0.22983720f, -0.21863696f, -0.22855880f, -0.21752016f, 0.23526423f, 0.23228983f, 0.25150810f, 0.24872463f,
        -0.10893522f, -0.11739769f, -0.10445128f, -0.11399775f, 0.11957631f, 0.11693044f, 0.12446000f, 0.12226870f,
        0.04047799f, 0.02563311f, 0.07062869f, 0.05620835f, 0.31345890f, 0.31356594f, 0.30880162f, 0.30917800f,
        -0.17225064f, -0.17420591f, -0.18016875f, -0.18065738f, -0.18646109f, -0.19006285f, -0.18869164f, -0.19401479f,
        -0.34691978f, -0.34905377f, -0.34533499f, -0.34495114f, -0.03571246f, -0.04025005f, -0.01291770f, -0.01760592f
}, ideogram_latent_std = {
        1.63933691f, 1.63487607f, 1.64710857f, 1.65339716f, 1.70204478f, 1.69513249f, 1.68163503f, 1.67540638f,
        1.73642566f, 1.72933756f, 1.74000294f, 1.73298504f, 1.90004803f, 1.91310663f, 1.92784786f, 1.94067348f,
        1.66753160f, 1.67035057f, 1.67411194f, 1.67893609f, 1.69059584f, 1.72286863f, 1.67395548f, 1.70635117f,
        1.56853198f, 1.56719251f, 1.57406532f, 1.57309060f, 1.62314944f, 1.61934825f, 1.62199356f, 1.61928553f,
        1.89106626f, 1.88628859f, 1.87618195f, 1.87148809f, 1.58086668f, 1.56911539f, 1.55843750f, 1.56244866f,
        1.60822129f, 1.59455129f, 1.57438785f, 1.56697152f, 1.60962993f, 1.60829869f, 1.61711053f, 1.61584394f,
        1.63322129f, 1.62470611f, 1.63094305f, 1.62759496f, 1.56074359f, 1.56052853f, 1.55644029f, 1.55480378f,
        1.73419528f, 1.73677003f, 1.73124302f, 1.73484107f, 1.79192650f, 1.77563606f, 1.80666627f, 1.79055143f,
        1.64040632f, 1.63732541f, 1.64636210f, 1.64688773f, 1.66802808f, 1.66370527f, 1.65932006f, 1.66121492f,
        1.60390303f, 1.59508952f, 1.60816188f, 1.60135887f, 1.75480492f, 1.75153949f, 1.75682671f, 1.75254572f,
        1.63187587f, 1.63029275f, 1.64695873f, 1.64798332f, 1.64334594f, 1.64517667f, 1.63121722f, 1.62989921f,
        1.61722884f, 1.61659342f, 1.61380832f, 1.61381592f, 1.60146046f, 1.59722044f, 1.60478651f, 1.60792883f,
        1.63459219f, 1.64103121f, 1.63396035f, 1.63939668f, 1.55291476f, 1.54085310f, 1.53505068f, 1.53075757f,
        1.68771497f, 1.68610394f, 1.65534289f, 1.65371318f, 1.68415657f, 1.67772755f, 1.67132281f, 1.66801185f,
        1.78966054f, 1.78998563f, 1.80317197f, 1.80029087f, 1.66631641f, 1.66621713f, 1.67673140f, 1.67591476f,
        1.65626686f, 1.65458955f, 1.65700938f, 1.65655173f, 1.65976433f, 1.66041308f, 1.68426259f, 1.68533454f
};

void mtmd_model_size_default(const std::string & kind, bool one_frame, int own, int & width, int & height, int & n_frames) {
    const bool magi = kind == "magi_2", h3 = kind == "minimax_h3", ltx = kind == "ltx", wan = kind == "wan";
    width    = own > 0 ? own : one_frame ? 2048 : magi ? 896 : h3 ? 864 : ltx ? 768 : wan ? 832 : 1024;
    height   = own > 0 ? own : one_frame ? 2048 : ltx || magi ? 512 : h3 || wan ? 480 : 1024;
    n_frames = one_frame ? 1 : magi ? 61 : h3 ? 56 : ltx ? 121 : wan ? 33 : 1;
}

double mtmd_model_fps(bool magi, const ggml_tensor * wan_patches) {
    return magi ? mtmd_graph_magi::fps : wan_patches && wan_patches->ne[0] != 48 * 2 * 2 ? 16.0 : 24.0; // 48 values of a latent: Wan 2.2 5B, the only Wan for 24
}

mtmd_model_defaults mtmd_models_defaults(const std::string & list) {
    mtmd_model_defaults res;
    if (mtmd_models_object(list)) { res.makes = "object"; return res; }
    const mtmd_parts parts = mtmd_parts_open(list);
    const gguf_context * g = parts.gguf.get();
    auto find = [&](const char * name, gguf_type type) { const int64_t i = gguf_find_key(g, (std::string("clip.gen.image.") + name).c_str()); return i >= 0 && gguf_get_kv_type(g, i) == type ? i : -1; };
    auto text = [&](const char * name) { const int64_t i = find(name, GGUF_TYPE_STRING); return i < 0 ? std::string() : std::string(gguf_get_val_str(g, i)); };
    auto real = [&](const char * name) { const int64_t i = find(name, GGUF_TYPE_FLOAT32); return i < 0 ? 0.0f : gguf_get_val_f32(g, i); };
    auto whole = [&](const char * name) { const int64_t i = find(name, GGUF_TYPE_UINT32); return i < 0 ? 0 : (int) gguf_get_val_u32(g, i); };
    const std::string kind = text("projector_type");
    if (mtmd_models_upscale(list)) {
        res.makes = "larger";
        if (kind == "stable_diffusion") { res.scales = { 2, 4 }; return res; } // SUPIR
        for (const auto & path : split_list(list)) {
            const safetensors file(path);
            if (kind == "kandinsky_sr" || kind == "seedvr2") { res.scales = { 2, 4 }; }
            else if (kind == "hat" && file.tensors.contains(HAT_FIRST)) { res.scales = { file.tensors.contains("upsample.2.weight") ? 4 : 2 }; }
            else if (const int n = scale_of(file); n > 1) { res.scales = { n }; }
        }
        return res;
    }
    if (kind.empty()) { return res; } // it speaks or sings word by word and has no steps
    const bool song = kind == "ace_step" || kind == "stable_audio_3";
    mtmd_model_size_default(kind, kind == "minimax_h3" && ggml_get_tensor(parts.meta.get(), "v.gen.dit.adaln_t_table"), whole("sampling.size"), res.width, res.height, res.n_frames);
    res.makes      = song ? "song" : res.n_frames > 1 ? "clip" : "picture";
    if (song) { res.width = res.height = 0; }
    if (res.n_frames > 1) { res.fps = mtmd_model_fps(kind == "magi_2", kind == "wan" ? ggml_get_tensor(parts.meta.get(), "v.gen.dit.patch_embedding.weight") : nullptr); }
    res.n_steps    = whole("sampling.steps");
    if (res.n_steps == 0) { res.n_steps = 20; }
    res.cfg_scale  = real("sampling.cfg_scale");
    if (res.cfg_scale <= 0.0f) { res.cfg_scale = 6.0f; }
    res.flow_shift = real("sampling.flow_shift");
    res.sampler    = text("sampling.sampler");
    if (res.sampler.empty()) { res.sampler = "euler"; }
    res.schedule   = text("sampling.schedule");
    // as mtmd_gen_image picks it. Empty: a list of levels in the file or a curve of the model's family, neither has a name
    if (res.schedule.empty() && (kind == "stable_diffusion" || res.n_frames > 1) && gguf_find_key(g, KEY_GEN_IMAGE_SIGMAS) < 0) { res.schedule = "discrete"; }
    return res;
}

mtmd_parts mtmd_parts_open(const std::string & list) {
    std::vector<std::string> model, loras, eyes;
    const auto entries = split_list(list);
    for (const auto & entry : entries) {
        const part_kind kind = entries.size() > 1 ? kind_of(entry) : PART_PACKED;
        (kind == PART_LORA ? loras : entries.size() > 1 && kind == PART_PACKED && only_sees(entry) ? eyes : model).push_back(entry);
    }
    if (eyes.size() > 1 || model.empty()) {
        throw std::runtime_error("a picture or video model is its network and its VAE (safetensors), or one file with both: " + list);
    }
    mtmd_parts res = open_model(model, list);
    if (!eyes.empty()) {
        add_vision(res, eyes[0]);
    }
    // Wan and Stable Diffusion have the same tensors for many steps and for few, only the name tells
    const int64_t type = gguf_find_key(res.gguf.get(), "clip.gen.image.projector_type");
    const std::string family = type < 0 ? "" : gguf_get_val_str(res.gguf.get(), type);
    for (const auto & path : model) {
        // a file that tells its steps itself counts more than its name, but none of those published for other programs does
        if (family == "stable_diffusion" || (family == "wan" && gguf_find_key(res.gguf.get(), "clip.gen.image.sampling.steps") < 0)) { set_few_steps(res.gguf.get(), path); }
    }
    std::vector<std::string> names;
    for (const auto & l : loras) { names.push_back(with_strength(l).first); }
    for (size_t i = 0; i < loras.size(); i++) {
        const auto [path, strength] = with_strength(loras[i]);
        std::string other;
        const int noise = mtmd_noise_of(path, true, names, other);
        mix_in(res, path, strength, noise);
        set_few_steps(res.gguf.get(), path);
        // for two networks one of two files is enough, as with the networks
        const bool two = gguf_find_key(res.gguf.get(), "clip.gen.image.sampling.boundary") >= 0;
        if (two && !other.empty() && std::filesystem::exists(std::filesystem::u8path(other)) && std::find(names.begin(), names.end(), other) == names.end()) {
            mix_in(res, other, strength, -noise);
        }
    }
    unpack_mixed(res);
    return res;
}

// RelayVSR: its network and its decoder, both safetensors
static mtmd_parts open_upscaler(const safetensors & net, const safetensors & vae) {
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    auto shape = [](const safetensors & file, const std::string & key) {
        if (!file.tensors.contains(key)) {
            throw std::runtime_error(file.path + " is no part of an upscaler that this program knows: it has no " + key);
        }
        return file.tensors.at(key).at("shape").get<std::vector<int64_t>>();
    };
    int n_layer = 0;
    while (net.tensors.contains("blocks." + std::to_string(n_layer) + ".self_attn.q.weight")) { n_layer++; }
    const auto text = shape(net, "positive_conditioning"), ffn = shape(net, "blocks.0.ffn.0.weight");
    const int64_t n_embd = shape(net, "patch_embedding.bias")[0], scale = scale_of(net);
    const int64_t of_vae = scale_of(vae) == 0 ? scale : scale_of(vae); // not told
    if ((scale != 2 && scale != 4) || shape(vae, "residual_projection.weight")[0] != 768 || shape(vae, "condition_encoder.projection.weight").at(1) != 48) {
        throw std::runtime_error(net.path + " and " + vae.path + ": of the upscalers only RelayVSR for 2 and 4 times is supported");
    }
    if (of_vae != scale) {
        throw std::runtime_error(net.path + " makes pictures " + std::to_string(scale) + " times larger, " + vae.path + " " + std::to_string(of_vae) + " times: both files have to be for the same size");
    }
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", ("RelayVSR " + std::to_string(scale) + "x").c_str());
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "relay_vsr");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) n_embd);
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) ffn[0]);
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          (uint32_t) n_layer);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) (n_embd / 128));
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) text.at(1));

    res.files = { { net.path, 0, file_size(net.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (net.tensors.size() + vae.tensors.size()), nullptr, true }));
    for (const auto * file : { &net, &vae }) {
        for (const auto & [key, info] : file->tensors.items()) {
            auto ends = [&](const std::string & end) { return key.size() >= end.size() && key.compare(key.size() - end.size(), end.size(), end) == 0; };
            if (ends(".weight_scale") || ends(".comfy_quant") || key.rfind("condition_rgb_projection.", 0) == 0) {
                continue; // read with its matrix, or used in training only
            }
            mtmd_parts::made m = file->at(key);
            std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
            if (key == "patch_embedding.weight") {
                const auto s = m.shape; // [n_embd, 48, 1, 2, 2]
                m.how   = mtmd_parts::made::PATCHES;
                m.shape = { s.at(0), s.at(1), s.at(3), s.at(4) };
                ne      = { s[1] * s[3] * s[4], s[0] };
            }
            while (ne.size() > 1 && ne.back() == 1) {
                ne.pop_back();
            }
            // the matrices for a few rows and what is added keep full precision
            m.to = m.type == GGML_TYPE_I8 ? GGML_TYPE_Q8_0 : ends(".weight") && ne.size() > 1 ? GGML_TYPE_F16 : GGML_TYPE_F32;
            const std::string full = (file == &net ? "v.gen.dit." : "v.gen.vae.decoder.") + key, name = mtmd_tensor_name(full);
            if (name != full) { res.full[name] = full; }
            ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
            ggml_set_name(t, name.c_str());
            gguf_add_tensor(g, t);
            res.offsets[name] = res.size;
            res.converted[res.size] = std::move(m);
            res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
        }
    }
    return res;
}

// Kandinsky ImageSR 2.0: its network and the VAE of FLUX.1, both safetensors
static mtmd_parts open_kandinsky_sr(const safetensors & net, const safetensors & vae) {
    const std::string first = "visual_transformer_blocks.0.", table = first + "visual_modulation_table";
    const auto config = nlohmann::json::parse(net.about.value("config", net.about.value("kandinsky-imagesr.transformer_config", "{}")), nullptr, false); // of the 2.7B and of the 4B file
    const auto levels = config.is_object() ? config.value("baked_timesteps", std::vector<float>()) : std::vector<float>();
    auto shape = [](const safetensors & file, const std::string & key) {
        return file.tensors.contains(key) ? file.tensors.at(key).at("shape").get<std::vector<int64_t>>() : std::vector<int64_t>();
    };
    const auto q = shape(net, first + "self_attention.to_query.weight"), ffn = shape(net, first + "feed_forward.in_layer.weight"), tables = shape(net, table);
    if (q.size() != 2 || ffn.size() != 2 || q[0] % 128 != 0 || levels.empty() || tables != std::vector<int64_t>{ (int64_t) levels.size(), 6 * q[1] }) {
        throw std::runtime_error(net.path + ": of Kandinsky ImageSR only files with a table for each noise level are supported"); // shortcut: the first release computes them
    }
    if (shape(vae, "decoder.conv_in.weight") != std::vector<int64_t>{ 512, 16, 3, 3 } || !vae.tensors.contains("encoder.conv_in.weight")) {
        throw std::runtime_error(vae.path + " is not the VAE of FLUX.1, which Kandinsky ImageSR needs");
    }
    int n_layer = 0;
    while (net.tensors.contains("visual_transformer_blocks." + std::to_string(n_layer) + ".xattn_bias_table")) { n_layer++; }

    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "Kandinsky ImageSR 2.0");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "kandinsky_sr");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) q[1]);
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) ffn[0]);
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          (uint32_t) n_layer);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) (q[0] / 128));
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) q[1]);
    gguf_set_arr_data(g, KEY_GEN_IMAGE_SIGMAS, GGUF_TYPE_FLOAT32, levels.data(), levels.size());

    res.files = { { net.path, 0, file_size(net.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (net.tensors.size() + vae.tensors.size() + 2), nullptr, true }));
    auto convert = [&](const std::string & name, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = res.size;
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
    };
    for (const auto * file : { &net, &vae }) {
        for (const auto & [key, info] : file->tensors.items()) {
            const std::string blocks = "visual_transformer_blocks.";
            auto ends = [&](const std::string & end) { return key.size() > end.size() && key.compare(key.size() - end.size(), end.size(), end) == 0; };
            if (ends(".weight_scale") || ends(".comfy_quant")) {
                continue; // read with its matrix
            }
            const std::string name = file == &vae ? "v.gen.vae." + key : "v.gen.dit." + (key.rfind(blocks, 0) == 0 ? "blocks." + key.substr(blocks.size()) : key);
            mtmd_parts::made m = file->at(key);
            m.to = m.type == GGML_TYPE_I8 ? GGML_TYPE_Q8_0 : m.shape.size() > 1 && ends(".weight") ? GGML_TYPE_F16 : GGML_TYPE_F32;
            const std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
            convert(name, ne, std::move(m));
        }
    }
    // it was trained on the latent of that VAE times 0.3611 alone, without what FLUX.1 takes off before
    for (const auto & [name, value] : { std::make_pair("v.gen.vae.latent_mean", 0.0f), std::make_pair("v.gen.vae.latent_std", 1.0f / 0.3611f) }) {
        mtmd_parts::made m;
        m.values.assign(16, value);
        convert(name, { 16 }, std::move(m));
    }
    return res;
}

// the weights of a VAE by the names of diffusers, as its graph knows them
static std::string vae_name(std::string name) {
    static const std::vector<std::pair<std::regex, std::string>> names = {
        { std::regex("down_blocks\\.(\\d+)\\.resnets\\.(\\d+)"), "down.$1.block.$2" }, { std::regex("down_blocks\\.(\\d+)\\.downsamplers\\.0"), "down.$1.downsample" },
        { std::regex("up_blocks\\.0"), "up.3" }, { std::regex("up_blocks\\.1"), "up.2" }, { std::regex("up_blocks\\.2"), "up.1" }, { std::regex("up_blocks\\.3"), "up.0" },
        { std::regex("(up\\.\\d)\\.resnets\\."), "$1.block." }, { std::regex("upsamplers\\.0\\.upscale_conv"), "upsample.spread" }, { std::regex("upsamplers\\.0"), "upsample" },
        { std::regex("mid_block\\.resnets\\.0"), "mid.block_1" }, { std::regex("mid_block\\.resnets\\.1"), "mid.block_2" }, { std::regex("mid_block\\.attentions\\.0"), "mid.attn_1" },
        { std::regex("attn_1\\.group_norm"), "attn_1.norm" }, { std::regex("attn_1\\.to_out\\.0"), "attn_1.proj_out" }, { std::regex("attn_1\\.to_"), "attn_1." },
        { std::regex("attn_1\\.query"), "attn_1.q" }, { std::regex("attn_1\\.key"), "attn_1.k" }, { std::regex("attn_1\\.value"), "attn_1.v" }, { std::regex("attn_1\\.proj_attn"), "attn_1.proj_out" }, // older names
        { std::regex("^quant_conv"), "encoder.quant_conv" }, { std::regex("^post_quant_conv"), "decoder.post_quant_conv" },
        { std::regex("conv_shortcut"), "nin_shortcut" }, { std::regex("conv_norm_out"), "norm_out" },
    };
    for (const auto & [from, to] : names) { name = std::regex_replace(name, from, to); }
    return name;
}

// SeedVR2: its VAE is that of FLUX.1 with kernels over time, and gets those names
static mtmd_parts open_seedvr2(const safetensors & net, const safetensors & vae) {
    auto shape = [](const safetensors & file, const std::string & key) { return file.tensors.contains(key) ? file.tensors.at(key).at("shape").get<std::vector<int64_t>>() : std::vector<int64_t>(); };
    const auto in = shape(net, "vid_in.proj.weight"), ffn = shape(net, SEEDVR2_FIRST);
    if (in != std::vector<int64_t>{ 2560, mtmd_graph_seedvr2::n_values } || ffn.size() != 2 || shape(net, "positive_conditioning").size() != 2) {
        throw std::runtime_error(net.path + ": of SeedVR2 only the 3B model with its text in the file is supported"); // shortcut: the 7B one has other layers
    }
    if (shape(vae, "decoder.conv_in.weight") != std::vector<int64_t>{ 512, 16, 3, 3, 3 } || shape(vae, "decoder.up_blocks.0.upsamplers.0.upscale_conv.weight").size() != 5) {
        throw std::runtime_error(vae.path + " is not the VAE of SeedVR2");
    }
    int n_layer = 0;
    while (net.tensors.contains("blocks." + std::to_string(n_layer) + ".attn.rope.rope.freqs")) { n_layer++; }

    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "SeedVR2");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "seedvr2");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) in[0]);
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) ffn[0]);
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          (uint32_t) n_layer);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) (in[0] / mtmd_graph_seedvr2::d_head));
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) in[0]);
    res.files = { { net.path, 0, file_size(net.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (net.tensors.size() + 3 * vae.tensors.size() + 2), nullptr, true }));
    auto convert = [&](const std::string & name, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = res.size;
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
    };
    for (const auto & [key, info] : net.tensors.items()) {
        if (key == "negative_conditioning" || key.find(".rope.") != std::string::npos) { continue; } // one step without guidance; the angles are computed
        mtmd_parts::made m = net.at(key);
        m.to = m.shape.size() > 1 && key != "positive_conditioning" ? GGML_TYPE_F16 : GGML_TYPE_F32;
        const std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
        convert(mtmd_tensor_name("v.gen.dit." + key), ne, std::move(m));
    }
    for (const auto & [key, info] : vae.tensors.items()) {
        const std::string name = vae_name("v.gen.vae." + key);
        mtmd_parts::made m = vae.at(key);
        const auto s = m.shape;
        if (s.size() == 1) {
            convert(name, s, std::move(m));
            continue;
        }
        m.to = GGML_TYPE_F16;
        if (s.size() == 2) { // the attention of its middle: kernels of one cell
            convert(name, { 1, 1, s[1], s[0] }, std::move(m));
            continue;
        }
        m.how = mtmd_parts::made::FRAME;
        for (int64_t i = 0; i < s[2]; i++) {
            m.frame = i;
            convert(name + (s[2] == 1 ? "" : "." + std::to_string(i)), { s[4], s[3], s[1], s[0] }, m);
        }
    }
    for (const auto & [name, value] : { std::make_pair("v.gen.vae.latent_mean", 0.0f), std::make_pair("v.gen.vae.latent_std", 1.0f / 0.9152f) }) {
        mtmd_parts::made m;
        m.values.assign(16, value);
        convert(name, { 16 }, std::move(m));
    }
    return res;
}

// HAT: one file, of torch or safetensors
static mtmd_parts open_hat(const safetensors & net) {
    auto shape = [&](const std::string & key) { return net.tensors.contains(key) ? net.tensors.at(key).at("shape").get<std::vector<int64_t>>() : std::vector<int64_t>(); };
    const auto first = shape("conv_first.weight"), table = shape("layers.0.residual_group.blocks.0.attn.relative_position_bias_table"), up = shape("upsample.0.weight");
    static constexpr int64_t across = 2 * mtmd_graph_hat::window - 1;
    if (first.size() != 4 || first[1] != 3 || table.size() != 2 || table[0] != across * across || up.size() != 4 || up[0] != 4 * up[1]) {
        throw std::runtime_error(net.path + ": of HAT only the models for 2 and 4 times with windows of 16 pixels are supported");
    }
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "HAT");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "hat");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) first[0]);
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) (2 * first[0]));
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          6);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) table[1]);
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) first[0]);
    res.files = { { net.path, 0, file_size(net.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (net.tensors.size() + 1), nullptr, true }));
    auto convert = [&](const std::string & name, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = res.size;
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
    };
    for (const auto & [key, info] : net.tensors.items()) {
        if (info.at("dtype") == "I64") { continue; } // places that are computed
        mtmd_parts::made m = net.at(key);
        m.to = GGML_TYPE_F32; // the whole network has 21 million values
        const std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
        convert(mtmd_tensor_name("v.gen.dit." + key), ne, std::move(m));
    }
    mtmd_parts::made mean;
    mean.values = { 0.4488f, 0.4371f, 0.4040f };
    convert("v.gen.dit.mean", { 3 }, std::move(mean));
    return res;
}

// Breeze TTS 2: its text encoder, its depth decoder and its tables from the file that holds its backbone too, and the codec of Qwen3-TTS from a file of its own
static mtmd_parts open_breeze(const network & net, const network & codec) {
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    auto from_key = [&](const char * key) {
        const int64_t i = gguf_find_key(net.gguf.get(), key);
        if (i < 0) { throw std::runtime_error(net.path + " has no setting " + key); }
        return gguf_get_val_u32(net.gguf.get(), i);
    };
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "Breeze TTS 2");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str (g, "clip.gen.audio.projector_type", "breeze_gen");
    gguf_set_val_f32 (g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);
    for (const auto & [to, from] : { std::make_pair("projection_dim", "breeze.bb.d_model"), { "embedding_length", "breeze.dd.d_model" }, { "feed_forward_length", "breeze.dd.ff_dim" },
            { "block_count", "breeze.dd.n_layers" }, { "attention.head_count", "breeze.dd.n_heads" }, { "attention.head_count_kv", "breeze.dd.n_kv_heads" } }) {
        gguf_set_val_u32(g, (std::string("clip.gen.audio.") + to).c_str(), from_key(from));
    }

    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (net.tensors.size() + codec.tensors.size()), nullptr, true }));
    res.files = { { net.path, 0, file_size(net.path) } };
    const size_t second = GGML_PAD(res.files[0].size, GRID);
    res.files.push_back({ codec.path, second, file_size(codec.path) });
    res.size = GGML_PAD(second + res.files[1].size, GRID);
    auto add = [&](const std::string & name, ggml_type type, const std::vector<int64_t> & ne, size_t offset) {
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = offset;
        return ggml_nbytes(t);
    };
    auto sizes = [](const ggml_tensor * t) { return std::vector<int64_t>(t->ne, t->ne + ggml_n_dims(t)); };
    // tensors of one shape as one, in F16 as most of them are stored, or one tensor in another type
    auto convert = [&](const std::string & name, const network & file, const std::vector<std::string> & keys, ggml_type to) {
        auto read = [&](const std::string & key) {
            mtmd_parts::made m;
            m.path  = file.path;
            m.from  = file.offsets.at(key);
            m.type  = file.tensors.at(key)->type;
            m.shape = { ggml_nelements(file.tensors.at(key)) };
            m.to    = to;
            return m;
        };
        file.size_of(keys[0], 0); // says what is missing
        auto ne = sizes(file.tensors.at(keys[0]));
        auto m  = read(keys[0]);
        for (size_t i = 1; i < keys.size(); i++) { file.size_of(keys[i], 0); m.more.push_back(read(keys[i])); }
        if (keys.size() > 1) { ne.push_back((int64_t) keys.size()); }
        const size_t n = add(name, to, ne, res.size);
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + n, 64);
    };

    static const std::vector<std::pair<std::string, std::string>> of_layer = {
        { "attn_pre_norm", "ln1" }, { "attn_norm", "ln1" }, { "ffn_pre_norm", "ln2" }, { "ffn_norm", "ln2" }, { "attn_output", "attn_out" },
        { "attn_post_norm", "attn_post_norm" }, { "ffn_post_norm", "ffn_post_norm" }, { "attn_q_norm", "attn_q_norm" }, { "attn_k_norm", "attn_k_norm" },
    };
    for (const auto & [key, t] : net.tensors) {
        const bool is_text = key.rfind("te.blk.", 0) == 0;
        std::string name;
        if (is_text || key.rfind("depth.blk.", 0) == 0) {
            name = is_text ? "a.gen.text." + key.substr(3) : "a.gen.code." + key.substr(6);
            for (const auto & [from, to] : of_layer) {
                if (const size_t at = name.find("." + from + ".weight"); at != std::string::npos) { name = name.substr(0, at + 1) + to + ".weight"; break; }
            }
        } else {
            static const std::map<std::string, std::string> rest = {
                { "te.token_embd.weight", "a.gen.text.token_embd.weight" }, { "te.output_norm.weight", "a.gen.text.output_norm.weight" }, { "te_proj.weight", "a.gen.text.proj.weight" },
                { "depth.projection.weight", "a.gen.code.proj_in.weight" }, { "depth.output_norm.weight", "a.gen.code.output_norm.weight" },
                { "backbone.audio_embd.weight", "a.gen.code.embd.weight" }, { "backbone.codebook0_head.weight", "a.gen.code.out_head.weight" },
            };
            const auto it = rest.find(key);
            if (it == rest.end()) { continue; } // the backbone, which libllama reads
            name = it->second;
        }
        add(name, t->type, sizes(t), net.offsets.at(key));
    }
    std::vector<std::string> heads, books;
    for (int i = 0; i < net.blocks("depth.cb_head."); i++) { heads.push_back("depth.cb_head." + std::to_string(i) + ".weight"); }
    for (int i = 0; i < codec.blocks("codec.dec.rvq_rest."); i++) { books.push_back("codec.dec.rvq_rest." + std::to_string(i) + ".codebook"); }
    if (heads.empty() || heads.size() != books.size()) {
        throw std::runtime_error(codec.path + " is not the codec of " + net.path);
    }
    convert("a.gen.code.head.weight", net, heads, GGML_TYPE_F16);
    convert("a.gen.wav.quant.rest.codebook.weight", codec, books, GGML_TYPE_F16);

    // the decoder of the codec; its encoder, which reads a voice to copy, stays in the file
    static const std::vector<std::pair<std::string, std::string>> of_codec = { // the first match counts
        { "rvq_first.codebook", "quant.first.codebook.weight" }, { "rvq_first.out_proj", "quant.first.out_proj" }, { "rvq_rest.out_proj", "quant.rest.out_proj" },
        { "xfmr.in_proj", "tfm.in_proj" }, { "xfmr.out_proj", "tfm.out_proj" }, { "xfmr.norm", "tfm.output_norm" }, { "xfmr.blk.", "tfm.blk." },
        { "out_conv", "dac.post_conv" }, { "out_snake", "dac.post_snake" }, { "in_conv", "dac.entry" }, { "pre_conv", "pre_conv" }, { "up.", "up.blk." }, { "blk.", "dac.blk." },
    };
    static const std::vector<std::pair<std::string, std::string>> of_block = {
        { ".attn_norm", ".ln1" }, { ".ffn_norm", ".ln2" }, { ".attn_ls", ".ls1" }, { ".ffn_ls", ".ls2" }, { ".attn_o_", ".attn_out_" }, { ".tconv", ".conv" }, { ".cnx.dw_", ".dwconv_" }, { ".cnx.", "." },
    };
    const std::string begin = "codec.dec.";
    for (const auto & [key, t] : codec.tensors) {
        if (key.rfind(begin, 0) != 0 || key.rfind(begin + "rvq_rest.", 0) == 0) {
            if (key != begin + "rvq_rest.out_proj_w") { continue; }
        }
        std::string name = key.substr(begin.size());
        for (const auto & [from, to] : of_codec) { if (name.rfind(from, 0) == 0) { name = to + name.substr(from.size()); break; } }
        for (const auto & [from, to] : of_block) { if (const size_t at = name.find(from); at != std::string::npos) { name.replace(at, from.size(), to); break; } }
        static const std::vector<std::pair<std::string, std::string>> ends = { { "snake_a", "snake.alpha" }, { "snake_b", "snake.beta" }, { "act1_a", "act1.alpha" }, { "act1_b", "act1.beta" },
            { "act2_a", "act2.alpha" }, { "act2_b", "act2.beta" }, { "_w", ".weight" }, { "_b", ".bias" } };
        for (const auto & [from, to] : ends) { if (name.size() > from.size() && name.compare(name.size() - from.size(), from.size(), from) == 0) { name = name.substr(0, name.size() - from.size()) + to; break; } }
        name = "a.gen.wav." + name;
        auto ne = sizes(t);
        if (name.find("out_proj.weight") != std::string::npos && ne.size() == 3 && ne[0] == 1) { ne.erase(ne.begin()); } // a convolution over one frame is a matrix
        const bool turns = name.find(".conv.weight") != std::string::npos && name.find("pre_conv") == std::string::npos; // transposed convolutions are read in F32
        const bool alpha = name.find(".alpha") != std::string::npos, beta = name.find(".beta") != std::string::npos;
        if (alpha || beta) { // the file has their logarithms, the graph multiplies by e^alpha and 1 / e^beta
            if (t->type != GGML_TYPE_F32) { throw std::runtime_error(codec.path + ": " + key + " is not F32"); }
            mtmd_parts::made m;
            m.values.resize(ggml_nelements(t));
            m.shape = { ggml_nelements(t) };
            std::ifstream f(std::filesystem::u8path(codec.path), std::ios::binary);
            if (!f.seekg(codec.offsets.at(key)) || !f.read((char *) m.values.data(), m.values.size() * sizeof(float))) { throw std::runtime_error("failed to read " + codec.path); }
            for (float & v : m.values) { v = alpha ? std::exp(v) : 1.0f / (std::exp(v) + 1e-9f); }
            const size_t n = add(name, GGML_TYPE_F32, ne, res.size);
            res.converted[res.size] = std::move(m);
            res.size = GGML_PAD(res.size + n, 64);
        } else if (turns && t->type != GGML_TYPE_F32) {
            convert(name, codec, { key }, GGML_TYPE_F32);
        } else {
            add(name, t->type, ne, second + codec.offsets.at(key));
        }
    }
    return res;
}

// the codec of OmniVoice by the names that the file of Higgs has for the same tensors
static network omni_codec(network net) {
    static const std::pair<const char *, const char *> names[] = {
        { "acoustic_decoder.", "ac_dec." }, { "acoustic_encoder.", "ac_enc." }, { "quantizer.quantizers.", "quant." }, { "encoder_semantic.", "enc_sem." }, { "semantic_model.encoder.layers.", "sem.enc." },
        { "semantic_model.feature_extractor.conv_layers.", "sem.fe.cv." }, { "semantic_model.feature_projection.", "sem.fp." }, { "semantic_model.encoder.pos_conv_embed.", "sem.encoder.pce." },
        { "semantic_model.encoder.", "sem.encoder." }, { ".conv_blocks.", ".blk." }, { ".res_units.", ".ru." }, { ".attention.q_proj.", ".attn_q." }, { ".attention.k_proj.", ".attn_k." }, { ".attention.v_proj.", ".attn_v." },
        { ".attention.out_proj.", ".attn_out." }, { ".feed_forward.intermediate_dense.", ".ffn1." }, { ".feed_forward.output_dense.", ".ffn2." }, { ".final_layer_norm.", ".fin_ln." }, { ".layer_norm.", ".ln." },
    };
    auto tensors = std::move(net.tensors);
    auto offsets = std::move(net.offsets);
    net.tensors.clear();
    net.offsets.clear();
    for (const auto & [key, t] : tensors) {
        std::string name = key;
        for (const auto & [from, to] : names) { if (const size_t at = name.find(from); at != std::string::npos && (from[0] == '.' || at == 0)) { name.replace(at, std::strlen(from), to); } }
        net.tensors["codec." + name] = t;
        net.offsets["codec." + name] = offsets.at(key);
    }
    return net;
}

// Higgs Audio v3 TTS: the tables of its codes, and the codec, which is the one of Reverb; the backbone of the same file goes to libllama
// OmniVoice: the same with the codec in a file of its own, its names already turned into those of Higgs (omni_codec)
static mtmd_parts open_higgs(const network & net, const network & sound) {
    const bool omni = net.tensors.count("fused_embed.weight") == 0;
    const char * const embed = omni ? "audio_embeddings.weight" : "fused_embed.weight", * const head = omni ? "audio_heads.weight" : "fused_head.weight";
    auto file_of = [&](const std::string & key) -> const network & { return key.rfind("codec.", 0) == 0 ? sound : net; };
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    const int64_t n_embd = net.size_of(embed, 0), n_cb = mtmd_graph_reverb_gen::n_codebooks, n_codes = omni ? mtmd_graph_reverb_gen::n_codes : mtmd_graph_reverb_gen::n_codes_higgs;
    if (net.size_of(embed, 1) != n_cb * n_codes || net.size_of(head, 1) != n_cb * n_codes) {
        throw std::runtime_error(net.path + ": unexpected number of codes");
    }
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", omni ? "OmniVoice" : "Higgs Audio v3 TTS");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str (g, "clip.gen.audio.projector_type", "reverb_gen");
    gguf_set_val_f32 (g, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_bool(g, "clip.has_audio_encoder", true); // it reads the voice that is copied
    gguf_set_val_str (g, "clip.audio.projector_type", "reverb_spkenc");
    gguf_set_val_f32 (g, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
    const int64_t n_sem = sound.size_of("codec.sem.encoder.ln.weight", 0);
    for (const auto & [key, value] : { std::make_pair("projection_dim", n_embd), { "num_mel_bins", (int64_t) 1 }, { "block_count", (int64_t) sound.blocks("codec.sem.enc.") }, { "embedding_length", n_sem },
            { "feed_forward_length", sound.size_of("codec.sem.enc.0.ffn1.weight", 1) }, { "attention.head_count", n_sem / 64 } }) {
        gguf_set_val_u32(g, (std::string("clip.audio.") + key).c_str(), (uint32_t) value);
    }
    for (const auto & [key, value] : { std::make_pair("projection_dim", n_embd), { "embedding_length", n_embd }, { "feed_forward_length", n_embd }, { "block_count", (int64_t) 0 }, { "attention.head_count", (int64_t) 1 } }) {
        gguf_set_val_u32(g, (std::string("clip.gen.audio.") + key).c_str(), (uint32_t) value);
    }

    res.meta.reset(ggml_init({ ggml_tensor_overhead() * ((net.tensors.size() + sound.tensors.size()) * 2), nullptr, true })); // a snake is two
    res.files = { { net.path, 0, file_size(net.path) } };
    res.size  = GGML_PAD(res.files[0].size, GRID);
    const size_t second = omni ? res.size : 0;
    if (omni) {
        res.files.push_back({ sound.path, second, file_size(sound.path) });
        res.size = GGML_PAD(second + res.files[1].size, GRID);
    }
    auto add = [&](const std::string & name, ggml_type type, const std::vector<int64_t> & ne, size_t offset) {
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = offset;
        return ggml_nbytes(t);
    };
    auto keep = [&](const std::string & name, const std::string & key, std::vector<int64_t> ne = {}) {
        const network & in = file_of(key);
        in.size_of(key, 0); // says what is missing
        const ggml_tensor * t = in.tensors.at(key);
        add(name, t->type, ne.empty() ? std::vector<int64_t>(t->ne, t->ne + ggml_n_dims(t)) : ne, in.offsets.at(key) + (&in == &net ? 0 : second));
    };
    auto computed = [&](const std::string & name, const std::vector<int64_t> & ne, std::vector<float> values) {
        mtmd_parts::made m;
        m.values = std::move(values);
        m.shape  = { (int64_t) m.values.size() };
        const size_t n = add(name, GGML_TYPE_F32, ne, res.size);
        GGML_ASSERT(n == m.values.size() * sizeof(float));
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + n, 64);
    };
    auto read = [&](const std::string & key) {
        const network & in = file_of(key);
        in.size_of(key, 0);
        const ggml_tensor * t = in.tensors.at(key);
        std::ifstream f(std::filesystem::u8path(in.path), std::ios::binary);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        if (!f.seekg(in.offsets.at(key)) || !f.read((char *) raw.data(), raw.size())) { throw std::runtime_error("failed to read " + in.path); }
        std::vector<float> res(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(res.data(), raw.data(), raw.size());
        } else if (const auto to_float = ggml_get_type_traits(t->type)->to_float) {
            to_float(raw.data(), res.data(), (int64_t) res.size());
        } else {
            throw std::runtime_error(in.path + ": " + key + " is of a type that cannot be read");
        }
        return res;
    };
    auto product = [](const std::vector<float> & w, const std::vector<float> & x, int64_t n_in) { // w: inputs x outputs, of each row of x
        const int64_t n_out = (int64_t) w.size() / n_in, n_rows = (int64_t) x.size() / n_in;
        std::vector<float> y(n_out * n_rows);
        for (int64_t r = 0; r < n_rows; r++) {
            for (int64_t o = 0; o < n_out; o++) {
                const float * a = w.data() + o * n_in, * b = x.data() + r * n_in;
                float lanes[16] = {}, sum = 0.0f; // one running sum is added up number by number, sixteen go at once: 2.5 s less at each opening
                int64_t i = 0;
                for (; i + 16 <= n_in; i += 16) { for (int k = 0; k < 16; k++) { lanes[k] += a[i + k] * b[i + k]; } }
                for (; i < n_in; i++) { sum += a[i] * b[i]; }
                for (const float v : lanes) { sum += v; }
                y[r * n_out + o] = sum;
            }
        }
        return y;
    };

    keep("a.gen.code.embd.weight", embed, { n_embd, n_codes, n_cb });
    keep("a.gen.code.head.weight", head,  { n_embd, n_codes, n_cb });

    // code -> its entry -> project_out -> fc2, folded into one table and one bias
    const auto fc2 = read("codec.fc2.weight");
    const int64_t n_wide = sound.size_of("codec.fc2.weight", 0), n_latent = sound.size_of("codec.fc2.weight", 1);
    std::vector<float> table, offset(n_wide, 0.0f);
    for (int64_t c = 0; c < n_cb; c++) {
        const std::string q = "codec.quant." + std::to_string(c) + ".";
        const auto book = read(q + "codebook.embed"), out = read(q + "project_out.weight"), bias = read(q + "project_out.bias");
        const auto wide = product(out, book, sound.size_of(q + "codebook.embed", 0));
        const auto rows = product(fc2, wide, n_wide);
        table.insert(table.end(), rows.begin(), rows.end());
        for (int64_t i = 0; i < n_wide; i++) { offset[i] += bias[i]; }
        // for the encoder: the entry, and what it takes off the rest
        const std::string vq = "a.rvq." + std::to_string(c);
        auto takes = wide;
        for (size_t i = 0; i < takes.size(); i++) { takes[i] += bias[i % n_wide]; }
        computed(vq + ".codebook", { sound.size_of(q + "codebook.embed", 0), sound.size_of(q + "codebook.embed", 1) }, book);
        computed(vq + ".out",      { n_wide, sound.size_of(q + "codebook.embed", 1) }, takes);
        keep(vq + ".in.weight", q + "project_in.weight");
        keep(vq + ".in.bias",   q + "project_in.bias");
    }
    auto base = product(fc2, offset, n_wide);
    const auto fc2_b = read("codec.fc2.bias");
    for (int64_t i = 0; i < n_latent; i++) { base[i] += fc2_b[i]; }
    computed("a.gen.rvq.weight", { n_latent, (int64_t) table.size() / n_latent }, table);
    computed("a.gen.rvq.bias",   { n_latent }, base);

    auto snake = [&](const std::string & name, const std::string & key) { // x + sin(alpha x)^2 / alpha
        auto a = read(key + ".alpha");
        computed(name + ".alpha", { (int64_t) a.size() }, a);
        for (float & v : a) { v = 1.0f / v; }
        computed(name + ".beta", { (int64_t) a.size() }, a);
    };
    auto conv = [&](const std::string & name, const std::string & key) {
        const ggml_tensor * t = (sound.size_of(key + ".weight", 0), sound.tensors.at(key + ".weight"));
        keep(name + ".weight", key + ".weight", { t->ne[0], t->ne[1], t->ne[2] });
        keep(name + ".bias",   key + ".bias");
    };
    conv("a.gen.vae.conv_in", "codec.ac_dec.conv1");
    for (int b = 0; b < sound.blocks("codec.ac_dec.block."); b++) {
        const std::string from = "codec.ac_dec.block." + std::to_string(b), to = "a.gen.vae.blk." + std::to_string(b);
        snake(to + ".snake", from + ".snake1");
        if (omni) { // kernel, outputs, inputs, as we want it
            keep(to + ".up.weight", from + ".conv_t1.weight");
        } else {
        const int64_t n_in = sound.size_of(from + ".conv_t1.weight", 0), n_rest = sound.size_of(from + ".conv_t1.weight", 1), n_out = sound.size_of(from + ".conv_t1.bias", 0);
        const auto w = read(from + ".conv_t1.weight"); // inputs first there, last here
        std::vector<float> turned(w.size());
        for (int64_t r = 0; r < n_rest; r++) { for (int64_t i = 0; i < n_in; i++) { turned[i * n_rest + r] = w[r * n_in + i]; } }
        computed(to + ".up.weight", { n_rest / n_out, n_out, n_in }, turned);
        }
        keep(to + ".up.bias", from + ".conv_t1.bias");
        for (int r = 0; r < 3; r++) {
            const std::string f = from + ".res_unit" + std::to_string(r + 1), t = to + ".res." + std::to_string(r);
            snake(t + ".snake1", f + ".snake1");
            conv (t + ".conv1",  f + ".conv1");
            snake(t + ".snake2", f + ".snake2");
            conv (t + ".conv2",  f + ".conv2");
        }
    }
    snake("a.gen.vae.post_snake", "codec.ac_dec.snake1");
    conv ("a.gen.vae.conv_out",   "codec.ac_dec.conv2");

    // the encoder runs a convolution as one product for each place of its kernel: that is its slowest dimension
    auto taps = [&](const std::string & name, const std::string & key) {
        const ggml_tensor * t = (sound.size_of(key + ".weight", 0), sound.tensors.at(key + ".weight"));
        const int64_t K = t->ne[0], n_in = t->ne[1], n_out = t->ne[2];
        const auto w = read(key + ".weight");
        std::vector<float> turned(w.size());
        for (int64_t o = 0; o < n_out; o++) { for (int64_t i = 0; i < n_in; i++) { for (int64_t k = 0; k < K; k++) { turned[(k * n_out + o) * n_in + i] = w[(o * n_in + i) * K + k]; } } }
        computed(name + ".weight", { n_in, n_out, K }, turned);
        if (sound.tensors.count(key + ".bias") > 0) { keep(name + ".bias", key + ".bias"); }
    };
    auto both = [&](const std::string & name, const std::string & key) {
        keep(name + ".weight", key + ".weight");
        keep(name + ".bias",   key + ".bias");
    };
    taps("a.vae.enc.conv_in", "codec.ac_enc.conv1");
    for (int b = 0; b < sound.blocks("codec.ac_enc.block."); b++) {
        const std::string from = "codec.ac_enc.block." + std::to_string(b), to = "a.vae.enc.blk." + std::to_string(b);
        for (int r = 0; r < 3; r++) {
            const std::string f = from + ".res_unit" + std::to_string(r + 1), t = to + ".res." + std::to_string(r);
            snake(t + ".snake1", f + ".snake1");
            taps (t + ".conv1",  f + ".conv1");
            snake(t + ".snake2", f + ".snake2");
            taps (t + ".conv2",  f + ".conv2");
        }
        snake(to + ".snake", from + ".snake1");
        taps (to + ".down",  from + ".conv1");
    }
    snake("a.vae.enc.post_snake", "codec.ac_enc.snake1");
    taps ("a.vae.enc.conv_out",   "codec.ac_enc.conv2");

    for (int i = 0; i < sound.blocks("codec.sem.fe.cv."); i++) { taps("a.hub.fe." + std::to_string(i), "codec.sem.fe.cv." + std::to_string(i) + ".conv"); }
    both("a.hub.fe.0.norm", "codec.sem.fe.cv.0.ln");
    both("a.hub.fp.norm",   "codec.sem.fp.ln");
    both("a.hub.fp.proj",   "codec.sem.fp.projection");
    both("a.hub.norm",      "codec.sem.encoder.ln");
    if (omni) {
        const std::string key = "codec.sem.encoder.pce.conv.weight"; // a convolution in groups: places, inputs of a group, outputs
        const int64_t K = sound.size_of(key, 0), n_in = sound.size_of(key, 1), n_out = sound.size_of(key, 2);
        if (n_out % n_in != 0) { throw std::runtime_error(sound.path + ": unexpected layout of " + key); }
        const auto w = read(key);
        std::vector<float> turned(w.size());
        for (int64_t o = 0; o < n_out; o++) { for (int64_t i = 0; i < n_in; i++) { for (int64_t k = 0; k < K; k++) { turned[(k * n_out + o) * n_in + i] = w[(o * n_in + i) * K + k]; } } }
        computed("a.hub.pos_conv.weight", { n_in, n_in, n_out / n_in, K }, turned);
        keep("a.hub.pos_conv.bias", "codec.sem.encoder.pce.conv.bias");
    } else {
        // a convolution in groups, stored as a length for each place of its kernel and a direction
        const std::string key = "codec.sem.encoder.pce.conv.";
        const auto length = read(key + "pm.weight.orig0"), way = read(key + "pm.weight.orig1");
        const int64_t K = sound.size_of(key + "pm.weight.orig1", 0), n_in = sound.size_of(key + "pm.weight.orig1", 1), n_out = sound.size_of(key + "pm.weight.orig1", 2);
        if ((int64_t) length.size() != K || n_out % n_in != 0) { throw std::runtime_error(sound.path + ": unexpected layout of " + key); }
        std::vector<double> norm(K, 0.0);
        for (size_t i = 0; i < way.size(); i++) { norm[i % K] += (double) way[i] * way[i]; }
        std::vector<float> w(way.size());
        for (int64_t o = 0; o < n_out; o++) { for (int64_t i = 0; i < n_in; i++) { for (int64_t k = 0; k < K; k++) {
            w[(k * n_out + o) * n_in + i] = (float) (way[(o * n_in + i) * K + k] * length[k] / std::sqrt(norm[k]));
        } } }
        computed("a.hub.pos_conv.weight", { n_in, n_in, n_out / n_in, K }, w);
        keep("a.hub.pos_conv.bias", key + "bias");
    }
    for (int i = 0; i < sound.blocks("codec.sem.enc."); i++) {
        const std::string from = "codec.sem.enc." + std::to_string(i), to = "a.blk." + std::to_string(i);
        for (const auto & [t, f] : { std::make_pair(".attn_q", ".attn_q"), { ".attn_k", ".attn_k" }, { ".attn_v", ".attn_v" }, { ".attn_out", ".attn_out" }, { ".ln1", ".ln" },
                { ".ffn_up", ".ffn1" }, { ".ffn_down", ".ffn2" }, { ".ln2", ".fin_ln" } }) { both(to + t, from + f); }
    }
    taps("a.sem.conv_in", "codec.enc_sem.conv");
    for (int b = 0; b < sound.blocks("codec.enc_sem.blk."); b++) {
        const std::string from = "codec.enc_sem.blk." + std::to_string(b), to = "a.sem.blk." + std::to_string(b);
        for (int r = 0; r < sound.blocks(from + ".ru."); r++) {
            for (const char * c : { ".conv1", ".conv2" }) { taps(to + ".res." + std::to_string(r) + c, from + ".ru." + std::to_string(r) + c); }
        }
        taps(to + ".conv", from + ".conv");
    }
    both("a.fc", "codec.fc");
    {
        // 24 kHz -> 16 kHz: 2 values for 3, a sinc under a Hann window over 6 zero crossings, as torchaudio does it
        constexpr double pi = 3.14159265358979323846;
        const double base = 2 * 0.99;
        const int width = (int) std::ceil(6 * 3 / base), K = 2 * width + 3;
        std::vector<float> w;
        for (int k = 0; k < K; k++) {
            for (int o = 0; o < 2; o++) {
                const double t = std::clamp((-o / 2.0 + (k - width) / 3.0) * base, -6.0, 6.0), c = std::cos(t * pi / 12);
                w.push_back((float) ((t == 0.0 ? 1.0 : std::sin(t * pi) / (t * pi)) * c * c * base / 3));
            }
        }
        computed("a.hub.resample.weight", { 1, 2, K }, w);
    }
    return res;
}

// ACE-Step 1.5: its network and its sound decoder, both GGUF
static mtmd_parts open_music(const network & net, const network & sound) {
    const int64_t turbo = gguf_find_key(net.gguf.get(), "acestep.is_turbo"), window = gguf_find_key(net.gguf.get(), "acestep.sliding_window");
    if (turbo < 0 || !gguf_get_val_bool(net.gguf.get(), turbo) || window < 0 || gguf_get_val_u32(net.gguf.get(), window) != mtmd_graph_ace::window) {
        throw std::runtime_error(net.path + ": of the ACE-Step models only 1.5 turbo is supported"); // shortcut: the others need guidance and 50 steps
    }
    if (sound.tensors.count(ACE_SOUND_FIRST) == 0) {
        throw std::runtime_error(sound.path + " is not the sound decoder of ACE-Step 1.5");
    }
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    const int64_t n_embd = net.size_of(ACE_FIRST, 2);
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "ACE-Step 1.5");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "ace_step");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) n_embd);
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) net.size_of("decoder.layers.0.mlp.gate_proj.weight", 1));
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          (uint32_t) net.blocks("decoder.layers."));
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) (net.size_of("decoder.layers.0.self_attn.q_proj.weight", 1) / net.size_of("decoder.layers.0.self_attn.q_norm.weight", 0)));
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) (2 * net.size_of("encoder.text_projector.weight", 0))); // what goes into the text model and what comes out
    gguf_set_val_f32 (g, "clip.gen.image.sampling.cfg_scale", 1.0f);
    static constexpr float shift = 3.0f; // the one that the model learned
    std::vector<float> levels;
    for (int i = 0; i < 8; i++) {
        const float t = 1.0f - i / 8.0f;
        levels.push_back(shift * t / (1.0f + (shift - 1.0f) * t));
    }
    gguf_set_val_u32 (g, "clip.gen.image.sampling.steps", (uint32_t) levels.size());
    gguf_set_val_f32 (g, "clip.gen.image.sampling.flow_shift", shift);
    gguf_set_arr_data(g, KEY_GEN_IMAGE_SIGMAS, GGUF_TYPE_FLOAT32, levels.data(), levels.size());

    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (net.tensors.size() + sound.tensors.size() + 2), nullptr, true }));
    auto add = [&](const std::string & full, ggml_type type, const std::vector<int64_t> & ne, size_t offset) {
        const std::string name = mtmd_tensor_name(full);
        if (name != full) { res.full[name] = full; }
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = offset;
        return ggml_nbytes(t);
    };
    res.files = { { net.path, 0, file_size(net.path) } };
    res.size  = GGML_PAD(res.files[0].size, GRID);
    auto convert = [&](const std::string & name, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        const size_t n = add(name, m.to, ne, res.size);
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + n, 64);
    };
    auto from_file = [](const network & file, const std::string & key, std::vector<int64_t> shape) {
        mtmd_parts::made m;
        m.path  = file.path;
        m.from  = file.offsets.at(key);
        m.type  = file.tensors.at(key)->type;
        m.shape = std::move(shape);
        return m;
    };
    for (const auto & [key, t] : net.tensors) {
        const bool is_text = key.rfind("encoder.", 0) == 0, is_silence = key == "silence_latent";
        if (!is_text && !is_silence && key.rfind("decoder.", 0) != 0) {
            continue; // shortcut: music from texts alone; the rest turns a given sound or the codes of a language model into what the network reads
        }
        const std::string name = is_text ? "v.gen.text." + key : is_silence ? "v.gen.dit.silence" : "v.gen.dit." + key.substr(8);
        const std::vector<int64_t> ne(t->ne, t->ne + ggml_n_dims(t));
        if (is_silence) {
            convert("v.gen.text.silence", { t->ne[0] }, from_file(net, key, { t->ne[0] })); // its first frame
        }
        if (ne.size() == 3) { // both convolutions over two frames are matrices over a row
            auto m = from_file(net, key, { ne[2], ne[1], 1, ne[0] });
            m.how = mtmd_parts::made::PATCHES;
            convert(name, { ne[0] * ne[1], ne[2] }, std::move(m));
        } else if (t->type != GGML_TYPE_F32 && !ggml_is_quantized(t->type)) {
            auto m = from_file(net, key, { ggml_nelements(t) });
            const bool is_matrix = ne.size() == 2 && name.compare(name.size() - 7, 7, ".weight") == 0;
            m.to = is_matrix ? GGML_TYPE_F16 : GGML_TYPE_F32;
            convert(name, ne, std::move(m));
        } else {
            add(name, t->type, ne, net.offsets.at(key));
        }
    }
    for (const auto & [key, t] : sound.tensors) {
        if (key.rfind("decoder.", 0) != 0) {
            continue; // its encoder is for a given sound
        }
        auto ends = [&](const std::string & end) { return key.size() > end.size() && key.compare(key.size() - end.size(), end.size(), end) == 0; };
        if (ends("_g")) {
            continue; // read with the _v
        }
        if (ends("_v")) {
            const std::string name = key.substr(0, key.size() - 2);
            auto m = from_file(sound, key, { t->ne[2], t->ne[1], t->ne[0] });
            if (sound.size_of(name + "_g", 2) != t->ne[2] || sound.tensors.at(name + "_g")->type != t->type) {
                throw std::runtime_error(sound.path + ": the lengths of " + key + " do not fit");
            }
            m.how    = mtmd_parts::made::NORMED;
            m.scales = sound.offsets.at(name + "_g");
            convert("v.gen.sound." + name, { t->ne[0], t->ne[1], t->ne[2] }, std::move(m));
            continue;
        }
        auto m = from_file(sound, key, { ggml_nelements(t) });
        if (ends(".alpha") || ends(".beta")) {
            const auto bytes = m.bytes();
            std::vector<float> v(bytes.size() / sizeof(float));
            std::memcpy(v.data(), bytes.data(), bytes.size());
            for (float & x : v) { x = ends(".alpha") ? std::exp(x) : 1.0f / (std::exp(x) + 1e-9f); }
            m = {};
            m.values = std::move(v);
        }
        convert("v.gen.sound." + key, { ggml_nelements(t) }, std::move(m));
    }
    return res;
}

// Stable Audio 3: its network, its text encoder, what stands between them, the tokenizer and the sound decoder, all GGUF
static mtmd_parts open_stable_audio(const std::vector<std::string> & paths, const std::string & list) {
    mtmd_parts res;
    std::vector<network> files;
    int n_of[4] = {}; // of each kind
    for (const auto & path : paths) {
        files.emplace_back(path);
        const auto & has = files.back().tensors;
        if (has.empty()) {
            res.tokenizer_file = path;
            files.pop_back();
            continue;
        }
        int i = 0;
        for (const char * first : { SA_FIRST, SA_TEXT_FIRST, SA_REST_FIRST, SA_SOUND_FIRST }) { n_of[i++] += (int) has.count(first); }
    }
    if (paths.size() != 5 || res.tokenizer_file.empty() || std::any_of(n_of, n_of + 4, [](int n) { return n != 1; })) {
        throw std::runtime_error("Stable Audio 3 is its network, its text encoder, its conditioner, its tokenizer and its sound decoder, five GGUF files: " + list);
    }
    const network & net = *std::find_if(files.begin(), files.end(), [](const network & n) { return n.tensors.count(SA_FIRST) > 0; });
    const network & sound = *std::find_if(files.begin(), files.end(), [](const network & n) { return n.tensors.count(SA_SOUND_FIRST) > 0; });
    auto number = [](const network & n, const char * key) { const int64_t i = gguf_find_key(n.gguf.get(), key); return i < 0 ? 0u : gguf_get_val_u32(n.gguf.get(), i); };
    if (number(net, "dit.differential") != 1 || number(sound, "sa3.ae.chunk") != 0 || gguf_find_key(net.gguf.get(), "dit.training_base") >= 0) {
        throw std::runtime_error(net.path + ": of the Stable Audio 3 models only medium is supported"); // shortcut: the small ones have single attentions and another decoder, the base ones need guidance
    }
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    const auto levels = mtmd_graph_stable_audio::levels(8);
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "Stable Audio 3");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "stable_audio_3");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) net.size_of(SA_FIRST, 0));
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) net.size_of("dit.0.ff.out.weight", 0));
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          (uint32_t) net.blocks("dit."));
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) (net.size_of(SA_FIRST, 0) / net.size_of("dit.0.self.q_norm.gamma", 0)));
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) net.size_of("dit.cond_embed.0.weight", 0));
    gguf_set_val_f32 (g, "clip.gen.image.sampling.cfg_scale", 1.0f);
    gguf_set_val_str (g, "clip.gen.image.sampling.sampler", "lcm"); // each step goes to the end and back with new noise, as the model was made for
    gguf_set_val_u32 (g, "clip.gen.image.sampling.steps", (uint32_t) levels.size());
    gguf_set_val_f32 (g, "clip.gen.image.sampling.flow_shift", 8.0f); // for another number of steps: near to its own levels
    gguf_set_arr_data(g, KEY_GEN_IMAGE_SIGMAS, GGUF_TYPE_FLOAT32, levels.data(), levels.size());

    size_t n_tensors = 0;
    for (const auto & n : files) { n_tensors += n.tensors.size(); }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * n_tensors, nullptr, true }));
    for (const auto & n : files) {
        res.files.push_back({ n.path, res.size, file_size(n.path) });
        res.size = GGML_PAD(res.size + res.files.back().size, GRID);
        for (const auto & [key, t] : n.tensors) {
            auto begins = [&](const std::string & with) { return key.rfind(with, 0) == 0; };
            const bool of_given = begins("ae.enc.") || begins("ae.out_proj.") || key == "ae.bias" || key == "ae.scaling_factor" || (begins("dit.") && key.find(".local.0.weight") != std::string::npos); // shortcut: sounds from text alone
            if (of_given || key.find(".rope.") != std::string::npos) { continue; }
            const std::string name = "v.gen." + (begins("te.secs.") ? "dit." + key.substr(3) : begins("te.") ? "text." + key.substr(3) : begins("ae.") ? "sound." + key.substr(3) : key);
            ggml_tensor * copy = ggml_new_tensor(res.meta.get(), t->type, ggml_n_dims(t), t->ne);
            ggml_set_name(copy, name.c_str());
            gguf_add_tensor(g, copy);
            res.offsets[name] = res.files.back().at + n.offsets.at(key);
        }
    }
    return res;
}

// MAGI 2 comes in many safetensors files: the first one brings the others
static std::vector<std::string> magi_files(const std::string & first) {
    const std::string mark = "-00001-of-";
    const size_t at = first.rfind(mark);
    if (at == std::string::npos) { return { first }; }
    const int n = std::atoi(first.c_str() + at + mark.size());
    std::vector<std::string> res;
    for (int i = 1; i <= n; i++) {
        char number[16];
        std::snprintf(number, sizeof(number), "-%05d-of-", i);
        res.push_back(first.substr(0, at) + number + first.substr(at + mark.size()));
        if (!std::filesystem::exists(std::filesystem::u8path(res.back()))) {
            throw std::runtime_error("MAGI 2 is " + std::to_string(n) + " files, this one is missing: " + res.back());
        }
    }
    return res;
}

// Its matrices as the graph multiplies with them. The first and the last layers have one for each kind of rows, behind each other in the file (X.0, X.1, X.2), and every head of the experts has
// its own ones: a card gets them in pieces of some hundred megabytes. NVFP4 matrices have one more scale, for all of a matrix, which stays beside them (X.scale)
static void add_magi(const std::vector<safetensors> & files, const std::vector<size_t> & places, int n_layer, const std::function<void(const std::string &, ggml_type, const std::vector<int64_t> &, size_t)> & add,
        const std::function<void(const std::string &, const std::vector<int64_t> &, mtmd_parts::made)> & convert) {
    static constexpr int64_t n_heads = 16;
    for (size_t i_file = 0; i_file < files.size(); i_file++) {
        const safetensors & file = files[i_file];
        for (const auto & [key, info] : file.tensors.items()) {
            auto ends = [&](const std::string & end) { return key.size() >= end.size() && key.compare(key.size() - end.size(), end.size(), end) == 0; };
            if (ends(".comfy_quant") || ends(".weight_scale") || ends(".weight_scale_2") || (key.rfind("block.layers.", 0) == 0 && std::atoi(key.c_str() + 13) >= n_layer)) { continue; }
            const std::string dtype = info.at("dtype"), base = ends(".weight") ? key.substr(0, key.size() - 7) : key;
            auto shape = info.at("shape").get<std::vector<int64_t>>();
            const bool    packed  = dtype == "U8", of_head = key.find(".moe_mlp.") != std::string::npos;
            if (packed ? shape.size() < 2 || !file.tensors.contains(base + ".weight_scale") || !file.tensors.contains(base + ".weight_scale_2") : dtype != "F32") {
                throw std::runtime_error(file.path + ": " + key + " is no number of MAGI 2 in NVFP4");
            }
            const int il = key.rfind("block.layers.", 0) == 0 ? std::atoi(key.c_str() + 13) : -1;
            const std::string module = il < 0 ? "" : key.substr(key.find('.', 13) + 1);
            const bool dense = !of_head && il >= 0 && !file.tensors.contains("block.layers." + std::to_string(il) + ".mlp.moe_mlp.router.weight");
            const bool kinds = ends(".weight") && (dense || module == "mlp.pre_norm.weight" || module.rfind("mlp.modality_", 0) == 0);
            const int64_t n = of_head ? n_heads : kinds ? 3 : 1;
            if (shape[0] % n != 0) { throw std::runtime_error(file.path + ": " + key + " has an unknown shape"); }
            shape[0] /= n;
            auto place = [&](const std::string & of) { return file.data + file.tensors.at(of).at("data_offsets")[0].get<size_t>(); };
            for (int64_t i = 0; i < n; i++) {
                std::string name = "v.gen.dit." + base; // of a head: moe_mlp.<head>.
                if (of_head)    { name.insert(name.find(".moe_mlp.") + 9, std::to_string(i) + "."); }
                else if (kinds) { name += "." + std::to_string(i); }
                std::vector<int64_t> ne(shape.rbegin(), shape.rend());
                int64_t n_values = 1;
                for (int64_t d : ne) { n_values *= d; }
                if (!packed) {
                    add(name + (ends(".weight") ? ".weight" : ""), GGML_TYPE_F32, ne, places[i_file] + place(key) + i * n_values * sizeof(float));
                    continue;
                }
                ne[0] *= 2; // two values a byte
                mtmd_parts::made m;
                m.path   = file.path;
                m.how    = mtmd_parts::made::NVFP4;
                m.to     = GGML_TYPE_NVFP4;
                m.from   = place(key) + i * n_values;
                m.scales = place(base + ".weight_scale") + i * n_values / 8;
                m.shape  = { shape.size() == 3 ? shape[0] : 1, shape[shape.size() - 2], ne[0] };
                convert(name + ".weight", ne, std::move(m));
                const int64_t n_scales = shape.size() == 3 ? shape[0] : 1;
                add(name + ".scale", GGML_TYPE_F32, { n_scales }, places[i_file] + place(base + ".weight_scale_2") + (shape.size() == 3 ? i * n_scales : 0) * sizeof(float));
            }
        }
    }
}

// The sound decoder of MAGI 2 is that of ACE-Step with two layers of attention in front of it: its names there
static std::string magi_sound_name(const std::string & key) {
    static const std::regex form("decoder\\.layers\\.(\\d+)\\.(?:layers\\.(\\d+)\\.)?(?:layers\\.(\\d+)\\.)?(alpha|beta|bias|weight_g|weight_v)");
    static const char * const of_block[] = { "snake1", "conv_t1" }, * const of_unit[] = { "snake1", "conv1", "snake2", "conv2" };
    std::smatch m;
    if (!std::regex_match(key, m, form)) { return key; }
    const int i = std::stoi(m[1]), j = m[2].matched ? std::stoi(m[2]) : -1, k = m[3].matched ? std::stoi(m[3]) : -1;
    if (i > 7 || j > 4 || k > 3 || (j >= 0) != (i >= 1 && i <= 5) || (k >= 0) != (j >= 2)) { throw std::runtime_error("unknown part of a sound decoder: " + key); }
    const std::string name = j < 0 ? i == 0 ? "conv1" : i == 6 ? "snake1" : "conv2" : "block." + std::to_string(i - 1) + "." + (j < 2 ? of_block[j] : "res_unit" + std::to_string(j - 1) + "." + of_unit[k]);
    return "decoder." + name + "." + m[4].str();
}

static void add_magi_sound(const std::vector<std::string> & paths, const std::function<void(const std::string &, const std::vector<int64_t> &, mtmd_parts::made)> & convert) {
    int n_decoders = 0;
    for (const auto & path : paths) {
        const safetensors file(path);
        const bool decoder = file.tensors.contains(MAGI_SOUND_FIRST);
        n_decoders += decoder;
        for (const auto & [key, info] : file.tensors.items()) {
            if (decoder && key.rfind("decoder.", 0) != 0 && (key.rfind("transformers.layers.", 0) != 0 || key.find("norm.beta") != std::string::npos)) {
                continue; // its encoder is for a given sound, and these are zeros
            }
            const std::string name = decoder ? magi_sound_name(key) : key;
            auto ends = [&](const std::string & end) { return name.size() > end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0; };
            if (ends("_g")) { continue; } // read with the _v
            auto m = file.at(key);
            const auto shape = info.at("shape").get<std::vector<int64_t>>();
            std::vector<int64_t> ne(shape.rbegin(), shape.rend());
            m.to = GGML_TYPE_F32;
            if (ends("_v")) {
                const auto lengths = file.at(key.substr(0, key.size() - 1) + "g");
                if (lengths.type != m.type || shape.size() != 3 || file.tensors.at(key.substr(0, key.size() - 1) + "g").at("shape")[0] != shape[0]) {
                    throw std::runtime_error(path + ": the lengths of " + key + " do not fit");
                }
                m.how    = mtmd_parts::made::NORMED;
                m.shape  = shape;
                m.scales = lengths.from;
                convert("v.gen.sound." + name.substr(0, name.size() - 2), ne, std::move(m));
                continue;
            }
            if (ends(".alpha") || ends(".beta")) {
                const auto bytes = m.bytes();
                std::vector<float> v(bytes.size() / sizeof(float));
                std::memcpy(v.data(), bytes.data(), bytes.size());
                for (float & x : v) { x = ends(".alpha") ? std::exp(x) : 1.0f / (std::exp(x) + 1e-9f); }
                m = {};
                m.values = std::move(v);
            }
            convert("v.gen.sound." + name, ne, std::move(m));
        }
    }
    if (paths.size() != 2 || n_decoders != 1) {
        throw std::runtime_error("the sound of MAGI 2 needs two files, its decoder and the numbers of its latent (audio_latent_stats.safetensors)");
    }
}

// Idol: what its files hold in another form than its graphs read it. false: the tensor stays as it is
static bool idol_made(const safetensors & file, const std::string & part, std::string & key, mtmd_parts::made & m) {
    auto values = [&](const std::string & of) {
        const auto bytes = file.at(of).bytes();
        std::vector<float> v(bytes.size() / sizeof(float));
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return v;
    };
    auto becomes = [&](std::vector<float> v, std::vector<int64_t> shape) { m = {}; m.values = std::move(v); m.shape = std::move(shape); return true; };
    const std::string first = "freqs_0";
    if (part == "flow_idol" && key == "pos_pe") { // of each row of the latent its place in space
        key = "row_waves";
        auto v = mtmd_graph_idol::row_waves(values("pos_pe"));
        const int64_t n = (int64_t) v.size() / mtmd_graph_idol::n_width;
        return becomes(std::move(v), { n, mtmd_graph_idol::n_width });
    }
    if (part == "flow_idol" && key.size() > first.size() && key.compare(key.size() - first.size(), first.size(), first) == 0) {
        const std::string top = key.substr(0, key.size() - first.size());
        std::vector<float> all; // a row for each speed, it reads one of the three directions
        for (int axis = 0; axis < 3; axis++) {
            for (float f : values(top + "freqs_" + std::to_string(axis))) { for (int i = 0; i < 3; i++) { all.push_back(i == axis ? f * (float) M_PI : 0.0f); } }
        }
        key = top + "speeds";
        const int64_t n = (int64_t) all.size() / 3;
        return becomes(std::move(all), { n, 3 });
    }
    if (part == "idol_splats" && key == "out_proj.bias") { // constants that are added to what the last layer gives
        auto v = values(key);
        const auto places = values("points_offset_perturbation"), reach = values("base_offset_scale");
        static constexpr size_t n = mtmd_graph_idol::n_each;
        if (v.size() != n * mtmd_graph_idol::n_values_each || places.size() != 3 * n || reach.size() != 1) { throw std::runtime_error(file.path + ": its Gaussians have an unknown form"); }
        for (size_t i = 0; i < 3 * n; i++) { v[i] += places[i]; }
        for (size_t i = 0; i < n; i++) { v[14 * n + i] += reach[0]; }
        const int64_t n_all = (int64_t) v.size();
        return becomes(std::move(v), { n_all });
    }
    return false;
}

// the parts of FLiTo lie in files with the state of its training, "": a weight that making Gaussians does not need
static std::string flito_name(const std::string & part, const std::string & key) {
    if (key.find("freq") != std::string::npos || key == "embeddings.mask_token" || key == FLITO_NETWORK + std::string("cond_embedder.y_embedding")) { return ""; }
    if (part == "eye_2") { return "flito_eye." + key; }
    static const std::vector<std::array<std::string, 3>> parts = { { "flito", FLITO_NETWORK, "flito_flow." }, { "flito", "patch_encoder.", "flito_eye." }, { "flito", "pretrained_tokenizer.gs_decoder.", "flito_splats." }, { "flito_coarse", "voxel_decoder.", "flito_coarse." } };
    for (const auto & [of, from, to] : parts) { if (of == part && key.rfind(from, 0) == 0) { return to + key.substr(from.size()); } }
    return "";
}

// Hunyuan3D by the names of VecShape, whose layers are the same. "": not needed for a mesh. An expert keeps its number: "experts.N."
static std::string hunyuan3d_name(std::string key) {
    static const std::string eye = "conditioner.main_image_encoder.model.";
    if (key.rfind(eye, 0) == 0) { return key == eye + "embeddings.mask_token" ? "" : "vec_eye." + key.substr(eye.size()); }
    static const std::vector<std::array<std::string, 3>> names = {
        { "vec_flow", "model.blocks.", "layers." }, { "vec_flow", "model.final_layer.norm_final.", "output_norm." }, { "vec_flow", "model.final_layer.linear.", "out_proj." }, { "vec_flow", "model.", "" },
        { "vec_flow", ".attn1.to_q.", ".self_attn.query." }, { "vec_flow", ".attn1.to_k.", ".self_attn.key." }, { "vec_flow", ".attn1.to_v.", ".self_attn.value." },
        { "vec_flow", ".attn2.to_q.", ".cross_attn.query." }, { "vec_flow", ".attn2.to_k.", ".cross_attn.key." }, { "vec_flow", ".attn2.to_v.", ".cross_attn.value." },
        { "vec_flow", ".attn1.", ".self_attn." }, { "vec_flow", ".attn2.", ".cross_attn." }, { "vec_flow", ".q_norm.", ".query_norm." }, { "vec_flow", ".k_norm.", ".key_norm." }, { "vec_flow", ".out_proj.", ".output." },
        { "vec_flow", ".norm1.", ".norm0." }, { "vec_flow", ".norm2.", ".norm1." }, { "vec_flow", ".norm3.", ".norm2." }, { "vec_flow", ".mlp.fc1.", ".ff.0." }, { "vec_flow", ".mlp.fc2.", ".ff.2." },
        { "vec_flow", ".moe.shared_experts.net.0.proj.", ".ff.0." }, { "vec_flow", ".moe.shared_experts.net.2.", ".ff.2." }, { "vec_flow", ".moe.", "." }, { "vec_flow", ".net.0.proj.", ".0." }, { "vec_flow", ".net.2.", ".2." },
        { "vec_decoder", "post_kl.", "x_embedder." }, { "vec_decoder", "transformer.resblocks.", "transformer." }, { "vec_decoder", "geo_decoder.query_proj.", "field.coordinate_input." }, { "vec_decoder", "geo_decoder.ln_post.", "field.outlayer.0." },
        { "vec_decoder", "geo_decoder.output_proj.", "field.distance." }, { "vec_decoder", "geo_decoder.cross_attn_decoder.ln_1.", "field.coordinate_norm." }, { "vec_decoder", "geo_decoder.cross_attn_decoder.ln_2.", "field.norm0." },
        { "vec_decoder", "geo_decoder.cross_attn_decoder.ln_3.", "field.norm1." }, { "vec_decoder", "geo_decoder.cross_attn_decoder.", "field." }, { "vec_decoder", ".attn.c_qkv.", ".packed." }, { "vec_decoder", ".attn.attention.", ".attn." },
        { "vec_decoder", ".attn.q_norm.", ".query_norm." }, { "vec_decoder", ".attn.k_norm.", ".key_norm." }, { "vec_decoder", ".attn.c_q.", ".query." }, { "vec_decoder", ".attn.c_kv.", ".key_value." }, { "vec_decoder", ".attn.c_proj.", ".output." },
        { "vec_decoder", ".ln_1.", ".attention_norm." }, { "vec_decoder", ".ln_2.", ".ff_norm." }, { "vec_decoder", ".mlp.c_fc.", ".ff.0." }, { "vec_decoder", ".mlp.c_proj.", ".ff.2." } };
    const std::string part = key.rfind("model.", 0) == 0 ? "vec_flow" : "vec_decoder";
    if (part == "vec_decoder") {
        key.erase(0, std::min(key.size(), key.find('.') + 1)); // "vae."
        if (key.rfind("encoder.", 0) == 0 || key.rfind("pre_kl.", 0) == 0) { return ""; } // from a mesh to its latent
    }
    if (key.find(".cond_proj.") != std::string::npos) { return ""; } // for a version that needs no second pass
    for (const auto & [of, from, to] : names) {
        const size_t at = of == part ? key.find(from) : std::string::npos;
        if (at == std::string::npos || (from[0] != '.' && at != 0)) { continue; }
        key.replace(at, from.size(), to);
    }
    return part + "." + key;
}

// TRELLIS.2: the picture encoder, four networks and three decoders. Idol: two picture encoders, a network and two decoders. All safetensors.
// FLiTo: its network with a decoder, a second decoder, DINOv2 and the decoder of rough shapes from TRELLIS
static mtmd_parts open_object(const std::vector<std::string> & paths) {
    std::map<std::string, safetensors> files;
    for (const auto & path : paths) {
        safetensors file(path);
        std::string part = object_part(file);
        if (part.empty() && file.tensors.contains("bn.running_mean") && file.tensors.contains("encoder.conv_in.weight")) { part = "vae"; } // of FLUX.2, not of an object model alone
        if (part.empty() || !files.emplace(part, std::move(file)).second) {
            throw std::runtime_error(path + (part.empty() ? " is no part of a 3D model" : ": there are two files for the same part of a 3D model"));
        }
    }
    files.erase("flow_looks_low"); // shortcut: colours at 1024 voxels a side alone
    files.erase("fine_1536");
    std::string missing;
    const bool fine = files.count("fine_512") > 0 || files.count("fine_1024") > 0;
    const bool idol = files.count("flow_idol") > 0, flito = files.count("flito") > 0, vec = files.count("vec_flow") > 0, scene = files.count("vggt") > 0, lattice = files.count("kan_flow") > 0 || files.count("kan_flow_low") > 0;
    for (const auto & [part, about] : lattice ? std::map<std::string, std::string>{ { "eye_large", "DINOv3 ViT-H+" }, { "kan_flow_low", "coarse_transformer" }, { "kan_flow", "transformer" }, { "kan_mesh_low", "coarse_vae" }, { "kan_mesh", "vae" } } : scene ? std::map<std::string, std::string>{ { "scene_places", "ss_flow" }, { "scene_shape", "geo_flow" }, { "eye", "DINOv3 ViT-L" }, { "voxels_structure", "ss_dec_conv3d_16l8 of TRELLIS.2" }, { "voxels_shape", "shape_dec of TRELLIS.2" } } : fine ? std::map<std::string, std::string>{ { "fine_512", "shape_transformers_512" }, { "fine_1024", "shape_transformers_1024" }, { "eye_large", "DINOv3 ViT-H+" }, { "vec_flow", "VecShape's network" }, { "vec_eye", "DINOv2 ViT-L" }, { "vec_decoder", "VecShape's decoder" } } :
            vec ? std::map<std::string, std::string>{ { "vec_eye", "DINOv2 ViT-L" }, { "vec_decoder", "vae_decoder" } } : flito ? std::map<std::string, std::string>{ { "flito_coarse", "lito_new_ft_voxel" }, { "eye_2", "DINOv2 ViT-L with registers" }, { "voxels_structure", "ss_dec_conv3d_16l8 of TRELLIS" } } : idol ? std::map<std::string, std::string>{ { "eye_large", "DINOv3 ViT-H+" }, { "vae", "the VAE of FLUX.2" }, { "idol_points", "decoder" }, { "idol_splats", "decoder_gs" } } :
            std::map<std::string, std::string>{ { "eye", "DINOv3 ViT-L" }, { "flow_places", "ss_flow_img_dit" }, { "flow_shape_low", "slat_flow_img2shape at 512" },
            { "flow_shape", "slat_flow_img2shape at 1024" }, { "flow_looks", "slat_flow_imgshape2tex at 1024" }, { "voxels_structure", "ss_dec_conv3d_16l8" }, { "voxels_shape", "shape_dec" }, { "voxels_looks", "tex_dec" } }) {
        if (files.count(part) == 0) { missing += (missing.empty() ? "" : ", ") + about; }
    }
    const auto paint = files.lower_bound("kan_paint."); // the colours of Kandinsky3D are optional
    const bool paints = paint != files.end() && paint->first.rfind("kan_paint.", 0) == 0;
    if (lattice && paints != (files.count("kan_vae") > 0)) { missing += (missing.empty() ? "" : ", ") + std::string(paints ? "the vae of Kandinsky3D-tex" : "the transformer of Kandinsky3D-tex"); }
    if (files.count("cutter") > 0) { files.erase("cutter_1"); }
    const bool world = files.count("moge") > 0, bones = files.count("bones") > 0, hunyuan = files.count("hunyuan3d") > 0; // the one file of a model that makes scenes, or bones for a mesh, or a mesh
    const bool alone = files.size() == 1 && files.begin()->first.rfind("cutter", 0) == 0; // BiRefNet by itself: pictures without their background
    if (!missing.empty() && !alone && !world && !bones && !hunyuan) { throw std::runtime_error((lattice ? "Kandinsky3D is at least five" : scene ? "Grog3D is at least six" : fine ? "Direct3D is at least six" : vec ? "VecShape is at least three" : flito ? "FLiTo is at least four" : idol ? "Idol is at least five" : "TRELLIS.2 is at least eight") + std::string(" files, these are missing: ") + missing); }
    if (const size_t n = files.count("hy_paint") + files.count("hy_vae") + files.count("hy_eye"); hunyuan && n > 0 && n < 3) {
        throw std::runtime_error("the colours of Hunyuan3D are three more files, missing: " + std::string(files.count("hy_paint") == 0 ? "the unet" : files.count("hy_vae") == 0 ? "the vae" : "DINOv2 giant"));
    }
    const auto & widest = (alone ? files.begin()->second : files.at(lattice ? "kan_flow" : bones ? "bones" : scene ? "scene_shape" : world ? "moge" : hunyuan ? "hunyuan3d" : vec ? "vec_flow" : flito ? "flito" : idol ? "flow_idol" : "flow_shape")).tensors;
    const std::string block = lattice ? "dit.flow.blocks.0." : bones ? "mesh_encoder.encoder.self_attn.resblocks.0." : world ? "encoder.backbone.blocks.0." : hunyuan ? "model.blocks.0." : vec ? "layers.0." : flito ? FLITO_NETWORK + std::string("shared_blocks.0.") : "blocks.0.";
    const bool first_one = files.count("cutter_1") > 0;
    const auto q   = widest.at(alone ? first_one ? "bb.layers.3.blocks.0.attn.qkv.weight" : "bb.model.blocks.0.attn.qkv.weight" : block + (lattice ? "obj_in.weight" : bones ? "attn.c_qkv.weight" : world ? "attn.qkv.weight" : hunyuan ? "attn1.to_q.weight" : vec ? "self_attn.query.weight" : flito ? "attn.linear_qkv.weight" : idol ? "attn.qkv.weight" : "self_attn.to_qkv.weight")).at("shape").get<std::vector<int64_t>>();
    const auto ffn = widest.at(alone ? first_one ? "bb.layers.3.blocks.0.mlp.fc1.weight" : "bb.model.blocks.0.mlp.fc1.weight"  : block + (lattice ? "obj_in.weight" : bones ? "mlp.c_fc.weight" : world ? "mlp.fc1.weight" : hunyuan ? "mlp.fc1.weight" : vec ? "ff.0.weight" : flito ? "mlp.w1.weight" : "mlp.mlp.0.weight")).at("shape").get<std::vector<int64_t>>();

    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", alone ? first_one ? "BiRefNet" : "BiRefNet-V2" : lattice ? "Kandinsky3D" : bones ? "SkinTokens" : scene ? "Grog3D" : world ? "Mundus" : fine ? "Direct3D" : hunyuan ? "Hunyuan3D" : vec ? "VecShape" : flito ? "FLiTo" : idol ? "Idol" : "TRELLIS.2");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "trellis_2");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) q.at(1));
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) ffn.at(0));
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          alone || idol || world ? 24 : 30);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) (q.at(1) / (lattice ? 144 : alone ? first_one ? 32 : 64 : idol || flito || world || bones ? 64 : 128)));
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) q.at(1));

    const auto & first = files.begin()->second;
    res.files = { { first.path, 0, file_size(first.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    size_t n_tensors = 0;
    for (const auto & [part, file] : files) { n_tensors += file.tensors.size(); }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * (n_tensors + 2), nullptr, true }));
    auto add = [&](const std::string & full, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        const std::string name = mtmd_tensor_name(full);
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = res.size;
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
    };
    for (const auto & [part, file] : files) {
        for (const auto & [key, info] : file.tensors.items()) {
            if (key == "embeddings.mask_token" || (mtmd_eye_without_norm(part, lattice) && key.rfind("norm.", 0) == 0)) { continue; } // it reads whole pictures, and another norm stands behind its last layer
            if (part == "vae" && key.rfind("encoder.", 0) != 0 && key != "bn.running_mean" && key != "bn.running_var") { continue; }
            if (part == "flow_idol" && (key.find(".freqs_1") != std::string::npos || key.find(".freqs_2") != std::string::npos)) { continue; } // read with the first
            if (part == "idol_splats" && (key == "points_offset_perturbation" || key == "base_offset_scale")) { continue; }
            if (part == "cutter" && (key.find("_spvns.") != std::string::npos || key.find("gdt_convs_pred") != std::string::npos)) { continue; } // of its training
            if (part == "cutter_1" && (info.at("dtype") == "I64" || key.find("_spvn_") != std::string::npos || key.find("gdt_convs_pred") != std::string::npos)) { continue; }
            if (part == "bones" && (key.rfind("vae.model.encoder.", 0) == 0 || key.rfind("vae.model.quant.", 0) == 0 || key.rfind("vae.model.FSQ.project_in.", 0) == 0)) { continue; } // they made the words it learned from
            if (part.rfind("kan_mesh", 0) == 0 && (key.rfind("vae.encoder.", 0) == 0 || key.rfind("vae.field.out_grad.", 0) == 0)) { continue; } // of its training
            if (part == "moge" && (key.rfind("encoder.image_", 0) == 0 || key == "encoder.backbone.mask_token")) { continue; }
            if (part == "vggt" && (key.find("rope_embed.") != std::string::npos || key.find("mask_token") != std::string::npos)) { continue; }
            if (key == "rope_phases") { continue; }
            const bool of_flito = part == "eye_2" || part.rfind("flito", 0) == 0;
            const bool of_hunyuan = part == "hunyuan3d";
            const std::string there = of_flito ? flito_name(part, key) : of_hunyuan ? hunyuan3d_name(key) : "";
            if ((of_flito || of_hunyuan) && there.empty()) { continue; }
            mtmd_parts::made m = file.at(key);
            std::string as = key;
            for (size_t i; part == "bones" && (i = as.find("_orig_mod.")) != std::string::npos; ) { as.erase(i, 10); } // of a compiled network
            idol_made(file, part, as, m);
            std::string of = part == "eye_large" ? "eye" : part == "scene_places" ? "flow_places" : part == "scene_shape" ? "flow_shape_low" : part == "scene_looks" ? "flow_looks" : part;
            if (part.rfind("kan_", 0) == 0) {
                for (const char * top : { "dit.flow.", "dit.", "vae." }) { if (key.rfind(top, 0) == 0) { as = key.substr(std::strlen(top)); break; } }
                if (as == "latmean" || as == "latstd") { of = part == "kan_flow" ? "kan_mesh" : "kan_mesh_low"; } // the decoder turns the latent back
                if (part == "kan_vae") { of = "vae"; as = vae_name(key); }
                if (part.rfind("kan_paint.", 0) == 0) { of = "kan_paint"; }
            }
            if (part == "hy_vae") {
                of = "vae"; as = vae_name(key);
                if (m.shape.size() == 2) { m.shape.insert(m.shape.end(), { 1, 1 }); } // its attention has matrices where the graph has kernels of one cell
            }
            if (key == "unet.learned_text_clip_ref") { as = "unet_dual.learned_text_clip_ref"; } // the network that reads the picture needs it
            if (part == "hy_eye" && key == "embeddings.position_embeddings") {
                m.to = GGML_TYPE_F32;
                const auto bytes = m.bytes();
                std::vector<float> table(bytes.size() / sizeof(float));
                std::memcpy(table.data(), bytes.data(), bytes.size());
                static constexpr int n_side = mtmd_graph_hunyuan3d_colours::n_eye_side / mtmd_graph_hunyuan3d_colours::n_eye_patch;
                m = {};
                m.values = mtmd_graph_hunyuan3d_colours::eye_places(table, n_side);
                m.shape  = { mtmd_graph_hunyuan3d_colours::n_seen, mtmd_graph_hunyuan3d_colours::n_eye_width };
            }
            if (part == "vae" && key == "bn.running_mean") { as = "latent_mean"; }
            if (part == "vae" && key == "bn.running_var") {
                const auto bytes = m.bytes();
                std::vector<float> std(bytes.size() / sizeof(float));
                std::memcpy(std.data(), bytes.data(), bytes.size());
                for (float & v : std) { v = std::sqrt(v + 1e-4f); }
                as = "latent_std";
                const auto shape = m.shape;
                m = {};
                m.values = std::move(std);
                m.shape  = shape;
            }
            const std::string end = ".weight";
            const bool bent = part == "cutter_1" && key.find("regular_conv") != std::string::npos;
            const bool kernel = m.shape.size() == 4 && (part == "vae" || part == "kan_vae" || part == "hy_vae" || part == "hy_paint" || (part == "vggt" && key.rfind("dense_head.", 0) == 0) || (part == "moge" && key.rfind("encoder.", 0) != 0) || (part == "cutter" ? m.shape[3] > 1 && key.find("patch_embed") == std::string::npos : part == "cutter_1" && !bent)); // a convolution reads it as it is
            const bool matrix = m.shape.size() > 1 && key.size() > end.size() && key.compare(key.size() - end.size(), end.size(), end) == 0;
            m.to = matrix ? GGML_TYPE_F16 : GGML_TYPE_F32;
            std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
            if (matrix && !kernel) { // all other kernels become matrices over what a voxel or a patch reads
                if (bent || (part == "voxels_structure" && m.shape.size() == 5)) { m.how = mtmd_parts::made::AROUND; }
                int64_t n_in = 1;
                for (size_t i = 1; i < m.shape.size(); i++) { n_in *= m.shape[i]; }
                ne = { n_in, m.shape[0] };
            }
            if (const size_t at = there.find(".experts."); of_hunyuan && at != std::string::npos) { // the experts of a layer become one tensor, the last side counts them
                if (there.compare(at + 9, 2, "0.") != 0) { continue; }
                const size_t number = key.find(".experts.0.") + 9;
                for (std::string next; file.tensors.contains(next = std::string(key).replace(number, 1, std::to_string(m.more.size() + 1))); ) { m.more.push_back(file.at(next)); }
                ne.push_back((int64_t) m.more.size() + 1);
                add("v.gen." + std::string(there).erase(at + 9, 2), ne, std::move(m));
                continue;
            }
            add("v.gen." + (of_flito || of_hunyuan ? there : of + "." + as), ne, std::move(m));
        }
    }
    if (const bool hunyuan_paints = files.count("hy_vae") > 0; hunyuan_paints || files.count("kan_vae") > 0) { // the latent of Kandinsky3D is used as it comes, 2 x 2 cells of 16 channels for each row
        const int64_t n = hunyuan_paints ? mtmd_graph_hunyuan3d_colours::n_values : mtmd_graph_kandinsky3d_colours::n_values / 2;
        for (const auto & [name, value] : { std::make_pair("v.gen.vae.latent_mean", 0.0f), std::make_pair("v.gen.vae.latent_std", hunyuan_paints ? 1.0f / 0.18215f : 1.0f) }) {
            mtmd_parts::made m;
            m.values.assign(n, value);
            m.shape = { n };
            add(name, { n }, std::move(m));
        }
    }
    return res;
}

// GEM-X: the finder of people, their points and their motion, all GGUF
static mtmd_parts open_body(const std::vector<std::string> & paths, const std::string & list) {
    std::map<std::string, network> files;
    for (const auto & path : paths) {
        const std::string part = mtmd_object_part(path);
        if (part.rfind("body_", 0) != 0 || !files.emplace(part, network(path)).second) { throw std::runtime_error("GEM-X is its finder of people (yolox), their points (vitpose) and their motion (gem-x), each once: " + list); }
    }
    if (files.size() != 3) { throw std::runtime_error("GEM-X is three files, its finder of people (yolox), their points (vitpose) and their motion (gem-x): " + list); }
    const auto & motion = files.at("body_motion");
    const auto shape_of = [&](const char * name) -> const ggml_tensor & {
        const auto it = motion.tensors.find(name);
        if (it == motion.tensors.end()) { throw std::runtime_error(motion.path + " has no " + name); }
        return *it->second;
    };

    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "GEM-X");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "trellis_2");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) shape_of("block.0.mlp.0.weight").ne[0]);
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) shape_of("block.0.mlp.0.weight").ne[1]);
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          12);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) shape_of("block.0.mlp.0.weight").ne[0] / 64);
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) shape_of("block.0.mlp.0.weight").ne[0]);

    res.files = { { motion.path, 0, file_size(motion.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    size_t n_tensors = 4;
    for (const auto & [part, file] : files) { n_tensors += file.tensors.size(); }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * n_tensors, nullptr, true }));
    auto add = [&](const std::string & full, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        const std::string name = mtmd_tensor_name(full);
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = res.size;
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
    };
    auto table = [&](const std::string & name, std::vector<float> values) {
        mtmd_parts::made m;
        m.shape  = { (int64_t) values.size() };
        m.values = std::move(values);
        add(name, std::vector<int64_t>(m.shape), std::move(m));
    };
    for (const auto & [part, file] : files) {
        for (const auto & [key, t] : file.tensors) {
            const std::vector<int64_t> ne(t->ne, t->ne + ggml_n_dims(t));
            mtmd_parts::made m;
            m.shape.assign(ne.rbegin(), ne.rend());
            if (t->type == GGML_TYPE_I32) { // numbers of rows, all below 2^24
                std::vector<int32_t> whole(ggml_nelements(t));
                std::ifstream f(std::filesystem::u8path(file.path), std::ios::binary);
                f.seekg((std::streamoff) file.offsets.at(key));
                if (!f.read((char *) whole.data(), (std::streamsize) (whole.size() * sizeof(int32_t)))) { throw std::runtime_error("failed to read " + file.path); }
                m.values.assign(whole.begin(), whole.end());
            } else {
                m.path = file.path;
                m.from = file.offsets.at(key);
                m.type = t->type;
                const std::string end = ".weight";
                m.to = ne.size() > 1 && key.size() > end.size() && key.compare(key.size() - end.size(), end.size(), end) == 0 ? GGML_TYPE_F16 : GGML_TYPE_F32;
            }
            add("v.gen." + part + "." + key, ne, std::move(m));
        }
    }
    // what its publisher keeps as text beside the tensors
    const auto text = [](const network & file, const char * key) -> std::string {
        const int64_t i = gguf_find_key(file.gguf.get(), key);
        if (i < 0 || gguf_get_kv_type(file.gguf.get(), i) != GGUF_TYPE_STRING) { throw std::runtime_error(file.path + " has no " + key); }
        return gguf_get_val_str(file.gguf.get(), i);
    };
    const auto & finder = files.at("body_finder");
    std::vector<float> steps, last;
    std::stringstream all(text(finder, "gemx.yolox.graph")), ends(text(finder, "gemx.yolox.raw_outputs"));
    for (std::string step; std::getline(all, step, ';');) { // C,0,1: what is done, with which results
        std::vector<float> row;
        std::stringstream in(step);
        for (std::string x; std::getline(in, x, ',');) { row.push_back(row.empty() ? (float) x.at(0) : (float) std::stoi(x)); }
        if (row.empty() || row.size() > 5) { throw std::runtime_error(finder.path + ": a step of its network cannot be read: " + step); }
        row.resize(5, -2.0f);
        steps.insert(steps.end(), row.begin(), row.end());
    }
    for (std::string x; std::getline(ends, x, ',');) { last.push_back((float) std::stoi(x)); }
    table("v.gen.body_finder.steps", std::move(steps));
    table("v.gen.body_finder.last", std::move(last));
    const int64_t names = gguf_find_key(motion.gguf.get(), "gemx.soma_joint_names");
    if (names < 0 || gguf_get_kv_type(motion.gguf.get(), names) != GGUF_TYPE_ARRAY || gguf_get_arr_type(motion.gguf.get(), names) != GGUF_TYPE_STRING) { throw std::runtime_error(motion.path + " does not name its joints"); }
    std::vector<float> letters;
    for (size_t i = 0; i < gguf_get_arr_n(motion.gguf.get(), names); i++) { for (const char * c = gguf_get_arr_str(motion.gguf.get(), names, i); ; c++) { letters.push_back((float) (unsigned char) (*c ? *c : '\n')); if (!*c) { break; } } }
    table("v.gen.body_motion.names", std::move(letters));
    return res;
}

// MOSS-TTS: the tables of its codes, the text embeddings a frame can have, which are the backbone's, and the decoder of its codec.
// The encoder, which reads a voice to copy, stays in the file
// AnimateAnyMesh: what reads and moves the points, and its network, which has the text encoder CLIP L with it
static mtmd_parts open_aam(const std::vector<std::string> & paths, const std::string & list) {
    std::map<std::string, safetensors> files;
    for (const auto & path : paths) {
        const std::string part = mtmd_object_part(path);
        if (part.rfind("aam_", 0) != 0 || !files.emplace(part, safetensors(path)).second) { throw std::runtime_error("AnimateAnyMesh is two files, dvae_f.pth and rf_epoch_f.pth: " + list); }
    }
    if (files.size() != 2) { throw std::runtime_error("AnimateAnyMesh is two files, dvae_f.pth and rf_epoch_f.pth: " + list); }
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    const safetensors & net = files.at("aam_flow");
    const auto q = net.tensors.at("backbone.resblocks.0.mlp.c_fc.weight").at("shape").get<std::vector<int64_t>>();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "AnimateAnyMesh");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "trellis_2");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) q.at(1));
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) q.at(0));
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          12);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", 8);
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) q.at(1));
    gguf_set_val_f32 (g, "clip.gen.image.sampling.cfg_scale",   3.0f);
    res.files = { { net.path, 0, file_size(net.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    size_t n_tensors = 0;
    for (const auto & [part, file] : files) { n_tensors += file.tensors.size(); }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * n_tensors, nullptr, true }));
    for (const auto & [part, file] : files) {
        for (const auto & [key, info] : file.tensors.items()) {
            static const std::regex unread("^(traj_embed\\.|logvar_fc_xt\\.|mean_fc_xt\\.|enc_blocks\\.\\d+\\.(0\\.(norm_v2|attn\\.to_(v2|out2))|1\\.(norm2|ffn\\.ffn2))\\.)"); // what it makes of a motion that is given
            if (info.at("dtype") == "I64" || std::regex_search(key, unread)) { continue; }
            static const std::string clip = "clip_text_model.text_model.";
            mtmd_parts::made m = file.at(key);
            m.to = m.shape.size() > 1 && key != "point_embed.basis" ? GGML_TYPE_F16 : GGML_TYPE_F32;
            const std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
            const std::string name = mtmd_tensor_name(key.rfind(clip, 0) == 0 ? "v.gen.text.0." + key.substr(clip.size()) : "v.gen." + part + "." + key);
            ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
            ggml_set_name(t, name.c_str());
            gguf_add_tensor(g, t);
            res.offsets[name] = res.size;
            res.converted[res.size] = std::move(m);
            res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
        }
    }
    return res;
}

// UniRig: what writes the bones and what makes the skin
static mtmd_parts open_rig(const std::vector<std::string> & paths, const std::string & list) {
    std::map<std::string, safetensors> files;
    for (const auto & path : paths) {
        const std::string part = mtmd_object_part(path);
        if (part.rfind("rig_", 0) != 0 || !files.emplace(part, safetensors(path)).second) { throw std::runtime_error("UniRig is two files, skeleton and skin: " + list); }
    }
    if (files.size() != 2) { throw std::runtime_error("UniRig is two files, skeleton and skin: " + list); }
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    const auto q = files.at("rig_bones").tensors.at("model.transformer.model.decoder.embed_tokens.weight").at("shape").get<std::vector<int64_t>>();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "UniRig");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "trellis_2");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) q.at(1));
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) q.at(1) * 4);
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          24);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) q.at(1) / 64);
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) q.at(1));
    const auto & first = files.begin()->second;
    res.files = { { first.path, 0, file_size(first.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    size_t n_tensors = 0;
    for (const auto & [part, file] : files) { n_tensors += file.tensors.size(); }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * n_tensors, nullptr, true }));
    for (const auto & [part, file] : files) {
        for (const auto & [key, info] : file.tensors.items()) {
            if (key.rfind("model.", 0) != 0 || info.at("dtype") == "I64") { continue; }
            mtmd_parts::made m = file.at(key);
            m.to = m.shape.size() > 1 ? GGML_TYPE_F16 : GGML_TYPE_F32;
            std::vector<int64_t> ne = m.shape;
            if (ne.size() > 1) { // a kernel over space becomes a matrix over what a point reads
                int64_t n_in = 1;
                for (size_t i = 1; i < ne.size(); i++) { n_in *= ne[i]; }
                ne = { n_in, m.shape[0] };
            }
            const std::string name = mtmd_tensor_name("v.gen." + part + "." + key.substr(6));
            ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
            ggml_set_name(t, name.c_str());
            gguf_add_tensor(g, t);
            res.offsets[name] = res.size;
            res.converted[res.size] = std::move(m);
            res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
        }
    }
    return res;
}

// HY-Motion: its network, the text encoder CLIP L, and the wooden figure that lies as plain numbers in files beside the network, as it is published
static mtmd_parts open_told(const std::vector<std::string> & paths, const std::string & list) {
    std::map<std::string, safetensors> files;
    for (const auto & path : paths) {
        const std::string part = mtmd_object_part(path);
        if (part.rfind("told", 0) != 0 || !files.emplace(part, safetensors(path)).second) { throw std::runtime_error("HY-Motion is its network (latest.ckpt), clip_l.safetensors and Qwen3 8B, each once: " + list); }
    }
    if (files.size() != 2) { throw std::runtime_error("HY-Motion is its network (latest.ckpt), clip_l.safetensors and Qwen3 8B: " + list); }
    namespace fs = std::filesystem;
    const safetensors & net = files.at("told");
    fs::path figure = fs::u8path(net.path).parent_path();
    for (const auto & folder : { figure, figure / "dump_wooden", figure.parent_path() / "dump_wooden" }) { if (fs::exists(folder / "v_template.bin")) { figure = folder; break; } }

    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    const auto q = net.tensors.at(TOLD_NETWORK + std::string("double_blocks.0.motion_mlp.fc1.weight")).at("shape").get<std::vector<int64_t>>();
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "HY-Motion");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_str (g, "clip.gen.image.projector_type", "trellis_2");
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32 (g, "clip.gen.image.embedding_length",     (uint32_t) q.at(1));
    gguf_set_val_u32 (g, "clip.gen.image.feed_forward_length",  (uint32_t) q.at(0));
    gguf_set_val_u32 (g, "clip.gen.image.block_count",          27);
    gguf_set_val_u32 (g, "clip.gen.image.attention.head_count", (uint32_t) q.at(1) / 64);
    gguf_set_val_u32 (g, "clip.gen.image.projection_dim",       (uint32_t) net.tensors.at("null_ctxt_input").at("shape").back().get<int64_t>());
    gguf_set_val_f32 (g, "clip.gen.image.sampling.cfg_scale",   5.0f);

    res.files = { { net.path, 0, file_size(net.path) } }; // the loader opens the first file, though every tensor is converted
    res.size  = GGML_PAD(res.files[0].size, GRID);
    size_t n_tensors = 8;
    for (const auto & [part, file] : files) { n_tensors += file.tensors.size(); }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * n_tensors, nullptr, true }));
    auto add = [&](const std::string & full, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        const std::string name = mtmd_tensor_name(full);
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), m.to, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = res.size;
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + ggml_nbytes(t), 64);
    };
    for (const auto & [part, file] : files) {
        for (const auto & [key, info] : file.tensors.items()) {
            const std::string top = part == "told" ? TOLD_NETWORK : "text_model.";
            if (key.rfind("special_game_", 0) == 0 || info.at("dtype") == "I64" || (part == "told_clip" && key.rfind(top, 0) != 0)) { continue; }
            mtmd_parts::made m = file.at(key);
            m.to = m.shape.size() == 2 ? GGML_TYPE_F16 : GGML_TYPE_F32;
            const std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
            add((part == "told" ? "v.gen.told." : "v.gen.text.0.") + (key.rfind(top, 0) == 0 ? key.substr(top.size()) : key), ne, std::move(m));
        }
    }
    const auto read = [&](const char * name) {
        std::ifstream f(figure / name, std::ios::binary);
        std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (data.empty()) { throw std::runtime_error(std::string("HY-Motion needs the wooden figure of its publisher, the folder dump_wooden beside its network: there is no ") + (figure / name).u8string()); }
        return data;
    };
    const auto table = [&](const std::string & name, std::vector<float> values) {
        mtmd_parts::made m;
        m.shape  = { (int64_t) values.size() };
        m.values = std::move(values);
        add("v.gen.told.figure." + name, std::vector<int64_t>(m.shape), std::move(m));
    };
    const auto numbers = [&](const std::string & name, auto one) { // one: of the type in the file
        const std::string data = read((name + ".bin").c_str());
        std::vector<float> values;
        for (size_t at = 0; at + sizeof(one) <= data.size(); at += sizeof(one)) { std::memcpy(&one, data.data() + at, sizeof(one)); values.push_back((float) one); }
        table(name, std::move(values));
    };
    for (const char * name : { "v_template", "j_template", "skinWeights" }) { numbers(name, 0.0f); }
    for (const char * name : { "faces", "skinIndice" })                     { numbers(name, (uint16_t) 0); }
    numbers("kintree", (int32_t) 0);
    return res;
}

static mtmd_parts open_moss(const network & net, const network & backbone) {
    using g = mtmd_graph_moss_gen;
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * out = res.gguf.get();
    const int64_t n_embd = net.size_of("moss.audio_embed.0.weight", 0), slot_end = g::slot_first + g::n_slots;
    const ggml_tensor * words = (backbone.size_of("token_embd.weight", 0), backbone.tensors.at("token_embd.weight"));
    if (words->ne[0] != n_embd || words->ne[1] < slot_end) { throw std::runtime_error(backbone.path + " is not the backbone of " + net.path); }
    const int64_t n_vq = gguf_find_key(net.gguf.get(), "moss.n_vq");
    if (n_vq < 0 || gguf_get_val_u32(net.gguf.get(), n_vq) != (uint32_t) g::n_codebooks || net.tensors.count("moss.codec.dec.6.oproj.weight") == 0) {
        throw std::runtime_error(net.path + ": a MOSS-TTS with other codes or another codec, which cannot be read");
    }
    gguf_set_val_str (out, "general.architecture", "clip");
    gguf_set_val_str (out, "general.type", "mmproj");
    gguf_set_val_str (out, "general.name", "MOSS-TTS");
    gguf_set_val_bool(out, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str (out, "clip.gen.audio.projector_type", "moss_gen");
    gguf_set_val_f32 (out, "clip.gen.audio.attention.layer_norm_epsilon", g::norm_eps);
    for (const auto & [key, value] : { std::make_pair("projection_dim", n_embd), { "embedding_length", n_embd }, { "feed_forward_length", n_embd }, { "block_count", (int64_t) 0 }, { "attention.head_count", (int64_t) 1 } }) {
        gguf_set_val_u32(out, (std::string("clip.gen.audio.") + key).c_str(), (uint32_t) value);
    }

    res.meta.reset(ggml_init({ ggml_tensor_overhead() * net.tensors.size(), nullptr, true }));
    res.files = { { net.path, 0, file_size(net.path) } };
    const size_t second = GGML_PAD(res.files[0].size, GRID);
    res.files.push_back({ backbone.path, second, file_size(backbone.path) });
    res.size = GGML_PAD(second + res.files[1].size, GRID);
    auto add = [&](const std::string & name, ggml_type type, const std::vector<int64_t> & ne, size_t offset) {
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(out, t);
        res.offsets[name] = offset;
        return ggml_nbytes(t);
    };
    auto keep = [&](const std::string & name, const std::string & key) {
        net.size_of(key, 0); // says what is missing
        const ggml_tensor * t = net.tensors.at(key);
        add(name, t->type, std::vector<int64_t>(t->ne, t->ne + ggml_n_dims(t)), net.offsets.at(key));
    };
    auto convert = [&](const std::string & name, const std::vector<std::string> & keys, ggml_type to) { // tensors of one shape as one
        auto read = [&](const std::string & key) {
            net.size_of(key, 0);
            mtmd_parts::made m;
            m.path  = net.path;
            m.from  = net.offsets.at(key);
            m.type  = net.tensors.at(key)->type;
            m.shape = { ggml_nelements(net.tensors.at(key)) };
            m.to    = to;
            return m;
        };
        auto m = read(keys[0]);
        for (size_t i = 1; i < keys.size(); i++) { m.more.push_back(read(keys[i])); }
        const ggml_tensor * t = net.tensors.at(keys[0]);
        std::vector<int64_t> ne(t->ne, t->ne + ggml_n_dims(t));
        if (keys.size() > 1) { ne.push_back((int64_t) keys.size()); }
        const size_t n = add(name, to, ne, res.size);
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + n, 64);
    };
    auto computed = [&](const std::string & name, const std::vector<int64_t> & ne, std::vector<float> values) {
        mtmd_parts::made m;
        m.values = std::move(values);
        m.shape  = { (int64_t) m.values.size() };
        const size_t n = add(name, GGML_TYPE_F32, ne, res.size);
        GGML_ASSERT(n == m.values.size() * sizeof(float));
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + n, 64);
    };
    std::ifstream f(std::filesystem::u8path(net.path), std::ios::binary);
    auto read = [&](const std::string & key) {
        net.size_of(key, 0);
        const ggml_tensor * t = net.tensors.at(key);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        if (!f.seekg(net.offsets.at(key)) || !f.read((char *) raw.data(), raw.size())) { throw std::runtime_error("failed to read " + net.path); }
        std::vector<float> v(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(v.data(), raw.data(), raw.size());
        } else if (const auto to_float = ggml_get_type_traits(t->type)->to_float) {
            to_float(raw.data(), v.data(), (int64_t) v.size());
        } else {
            throw std::runtime_error(net.path + ": " + key + " is of a type that cannot be read");
        }
        return v;
    };

    std::vector<std::string> embds, heads;
    for (int i = 0; i < g::n_codebooks; i++) {
        embds.push_back("moss.audio_embed." + std::to_string(i) + ".weight");
        heads.push_back("moss.audio_head."  + std::to_string(i) + ".weight");
    }
    convert("a.gen.code.embd.weight", embds, GGML_TYPE_F16);
    convert("a.gen.code.head.weight", heads, GGML_TYPE_F16);
    add("a.gen.text.slots", words->type, { n_embd, g::n_slots }, second + backbone.offsets.at("token_embd.weight") + g::slot_first * ggml_row_size(words->type, n_embd));

    // a projection is stored as a length and a direction for each output. Those of the codebooks and the one behind their sum are one: out (sum of in_i x_i + b_i) + b
    const std::string q = "moss.codec.quantizer.";
    auto projection = [&](const std::string & key) {
        const auto length = read(key + "wp0");
        auto w = read(key + "wp1");
        const size_t n_out = length.size(), n_in = w.size() / n_out;
        for (size_t o = 0; o < n_out; o++) {
            double sum = 0.0;
            for (size_t i = 0; i < n_in; i++) { sum += (double) w[o * n_in + i] * w[o * n_in + i]; }
            const float scale = sum > 0.0 ? (float) (length[o] / std::sqrt(sum)) : 0.0f;
            for (size_t i = 0; i < n_in; i++) { w[o * n_in + i] *= scale; }
        }
        return w;
    };
    const auto last = projection(q + "oproj."), last_b = read(q + "oproj.bias");
    const int64_t n_out = (int64_t) last_b.size(), n_mid = (int64_t) last.size() / n_out, n_dim = net.size_of(q + "q.0.codebook.weight", 0), n_in = n_dim * g::n_codebooks;
    std::vector<float> books, all(n_in * n_mid), offset(n_mid, 0.0f);
    for (int c = 0; c < g::n_codebooks; c++) {
        const std::string of = q + "q." + std::to_string(c) + ".";
        const auto book = read(of + "codebook.weight"), w = projection(of + "oproj."), b = read(of + "oproj.bias");
        if ((int64_t) book.size() != n_dim * g::n_book || (int64_t) w.size() != n_dim * n_mid || (int64_t) b.size() != n_mid) { throw std::runtime_error(net.path + ": unexpected sizes of " + of); }
        books.insert(books.end(), book.begin(), book.end());
        for (int64_t m = 0; m < n_mid; m++) {
            std::copy_n(w.begin() + m * n_dim, n_dim, all.begin() + m * n_in + c * n_dim);
            offset[m] += b[m];
        }
    }
    std::vector<float> w(n_in * n_out, 0.0f), b = last_b;
    for (int64_t o = 0; o < n_out; o++) {
        for (int64_t m = 0; m < n_mid; m++) {
            const float x = last[o * n_mid + m];
            for (int64_t i = 0; i < n_in; i++) { w[o * n_in + i] += x * all[m * n_in + i]; }
            b[o] += x * offset[m];
        }
    }
    computed("a.gen.rvq.codebooks", { n_dim, (int64_t) g::n_codebooks * g::n_book }, books);
    computed("a.gen.rvq.weight",    { n_in, n_out }, w);
    computed("a.gen.rvq.bias",      { n_out }, b);

    for (int s = 0; s < g::n_stages; s++) {
        const std::string from = "moss.codec.dec." + std::to_string(2 * s) + ".", to = "a.gen.dec." + std::to_string(s) + ".";
        keep(to + "in.weight", from + "iproj.weight");
        if (net.tensors.count(from + "oproj.weight")) { keep(to + "out.weight", from + "oproj.weight"); }
        for (int il = 0; il < net.blocks(from + "tr.l."); il++) {
            const std::string l = from + "tr.l." + std::to_string(il) + ".", t = to + "blk." + std::to_string(il) + ".";
            for (const auto & [name, key] : { std::make_pair("attn_qkv.weight", "attn.inp.0.weight"), { "attn_out.weight", "attn.outp.0.weight" }, { "ffn_up.weight", "linear1.weight" }, { "ffn_down.weight", "linear2.weight" } }) { keep(t + name, l + key); }
            for (const auto & [name, key] : { std::make_pair("ln1.weight", "norm1.weight"), { "ln1.bias", "norm1.bias" }, { "ln2.weight", "norm2.weight" }, { "ln2.bias", "norm2.bias" }, { "ls1.weight", "layer_scale_1.scale" }, { "ls2.weight", "layer_scale_2.scale" } }) {
                convert(t + name, { l + key }, GGML_TYPE_F32);
            }
        }
    }
    return res;
}

// all but the backbone and the tokenizer, as the file has it
static mtmd_parts open_voxtral(const network & net) {
    mtmd_parts res;
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    const int64_t n_embd = net.size_of("audio_embd.weight", 0);
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", "Voxtral TTS");
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    gguf_set_val_str (g, "clip.gen.audio.projector_type", "voxtral_gen");
    gguf_set_val_str (g, "clip.gen.audio.default_voice", "neutral_female");
    gguf_set_val_f32 (g, "clip.gen.audio.attention.layer_norm_epsilon", mtmd_graph_voxtral_gen::flow_eps);
    for (const auto & [key, value] : { std::make_pair("projection_dim", n_embd), { "embedding_length", n_embd }, { "feed_forward_length", n_embd }, { "block_count", (int64_t) 0 }, { "attention.head_count", (int64_t) 1 } }) {
        gguf_set_val_u32(g, (std::string("clip.gen.audio.") + key).c_str(), (uint32_t) value);
    }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * net.tensors.size(), nullptr, true }));
    res.files = { { net.path, 0, file_size(net.path) } };
    res.size  = GGML_PAD(res.files[0].size, GRID);
    for (const auto & [name, t] : net.tensors) {
        if (name != "audio_embd.weight" && name.rfind("fm.", 0) != 0 && name.rfind("codec.", 0) != 0 && name.rfind("voice.", 0) != 0) { continue; }
        ggml_tensor * own = ggml_new_tensor(res.meta.get(), t->type, ggml_n_dims(t), t->ne);
        ggml_set_name(own, name.c_str());
        gguf_add_tensor(g, own);
        res.offsets[name] = net.offsets.at(name);
    }
    return res;
}

static mtmd_parts open_model(const std::vector<std::string> & paths, const std::string & list) {
    mtmd_parts res;
    if (mtmd_models_motion(list)) { return open_body(paths, list); }
    if (mtmd_models_told(list)) { return open_told(paths, list); }
    if (std::any_of(paths.begin(), paths.end(), [](const std::string & path) { return mtmd_object_part(path).rfind("aam_", 0) == 0; })) { return open_aam(paths, list); }
    if (mtmd_models_bones(list) && mtmd_object_part(paths[0]) != "bones") { return open_rig(paths, list); }
    if (mtmd_models_object(list)) { return open_object(paths); }
    if (mtmd_models_upscale(list)) {
        if (paths.size() == 1) {
            const safetensors net(paths[0]);
            if (net.tensors.contains(HAT_FIRST)) { return open_hat(net); }
        }
        if (paths.size() != 2) {
            throw std::runtime_error("an upscaler has two files, its network and its decoder: -m network.safetensors,decoder.safetensors. SUPIR has its own and Stable Diffusion XL");
        }
        const bool turned = kind_of(paths[0]) != PART_UPSCALER;
        if (const safetensors net(paths[turned]); net.tensors.contains(SUPIR_FIRST)) { return open_stable_diffusion(paths[!turned], &net); }
        const safetensors net(paths[turned]), vae(paths[!turned]);
        return net.tensors.contains(KANDINSKY_SR_FIRST) ? open_kandinsky_sr(net, vae) : net.tensors.contains(SEEDVR2_FIRST) ? open_seedvr2(net, vae) : open_upscaler(net, vae);
    }
    for (size_t i = 0; i < paths.size(); i++) {
        if (kind_of(paths[i]) != PART_TEXT_TO_ROWS || !is_gguf(paths[i])) { continue; }
        if (network net(paths[i]); arch_of(net.gguf.get()) == HIGGS_ARCH) {
            if (paths.size() != 1) { throw std::runtime_error("Higgs Audio v3 TTS is one file: " + list); }
            return open_higgs(net, net);
        } else if (arch_of(net.gguf.get()) == OMNI_ARCH) {
            network codec;
            if (paths.size() == 2 && is_gguf(paths[1 - i])) { codec = network(paths[1 - i]); }
            if (!codec.gguf || arch_of(codec.gguf.get()) != OMNI_CODEC_ARCH) { throw std::runtime_error("OmniVoice is its model and its codec: -m omnivoice-base.gguf,omnivoice-tokenizer.gguf"); }
            return open_higgs(net, omni_codec(std::move(codec)));
        } else if (arch_of(net.gguf.get()) == VOXTRAL_ARCH) {
            if (paths.size() != 1) { throw std::runtime_error("Voxtral TTS is one file: " + list); }
            return open_voxtral(net);
        }
        if (paths.size() != 2 || kind_of(paths[1 - i]) != PART_SOUND) {
            throw std::runtime_error("Breeze TTS 2 is its model and the codec of Qwen3-TTS, both GGUF: " + list);
        }
        return open_breeze(network(paths[i]), network(paths[1 - i]));
    }
    for (size_t i = 0; i < paths.size(); i++) {
        if (!is_gguf(paths[i]) || kind_of(paths[i]) != PART_SOUND) { continue; }
        const network net(paths[i]);
        if (arch_of(net.gguf.get()) != MOSS_ARCH) { continue; }
        if (paths.size() != 2 || kind_of(paths[1 - i]) != PART_TEXT) {
            throw std::runtime_error("MOSS-TTS is its backbone and its codec, both GGUF: -m moss-tts.gguf,moss-tts.extras.gguf");
        }
        return open_moss(net, network(paths[1 - i]));
    }
    for (size_t i = 0; paths.size() > 1 && i < paths.size(); i++) {
        if (kind_of(paths[i]) != PART_NETWORK || !is_gguf(paths[i])) { continue; }
        network net(paths[i]);
        if (net.tensors.count(SA_FIRST) > 0) { return open_stable_audio(paths, list); }
        if (net.tensors.count(ACE_FIRST) == 0) { continue; }
        if (paths.size() != 2 || kind_of(paths[1 - i]) != PART_SOUND) {
            throw std::runtime_error("ACE-Step is its network, its sound decoder and its text model, all GGUF: " + list);
        }
        return open_music(net, network(paths[1 - i]));
    }
    std::vector<std::string> networks, vaes, packed, to_rows, sounds, own_texts;
    if (paths.size() == 1 && kind_of(paths[0]) == PART_NETWORK) {
        const network net(paths[0]);
        if (net.tensors.count(SD_FIRST) > 0) {
            return open_stable_diffusion(paths[0]);
        }
    }
    for (const auto & path : paths) {
        const part_kind kind = paths.size() == 1 ? PART_PACKED : kind_of(path);
        (kind == PART_NETWORK ? networks : kind == PART_VAE ? vaes : kind == PART_TO_ROWS || kind == PART_TEXT_TO_ROWS ? to_rows : kind == PART_SOUND ? sounds : kind == PART_OWN_TEXT ? own_texts : packed).push_back(path);
    }
    if (packed.size() == 1 && paths.size() == 1) {
        open_gguf(packed[0], res.gguf, res.meta);
        res.size  = file_size(packed[0]);
        res.files = { { packed[0], 0, res.size } };
        for (int64_t i = 0; i < gguf_get_n_tensors(res.gguf.get()); i++) {
            res.offsets[gguf_get_tensor_name(res.gguf.get(), i)] = gguf_get_data_offset(res.gguf.get()) + gguf_get_tensor_offset(res.gguf.get(), i);
        }
        return res;
    }
    if (!packed.empty() || vaes.size() != 1) {
        throw std::runtime_error("a picture or video model is its network and its VAE (safetensors), or one file with both: " + list);
    }
    const bool is_magi = networks.size() == 1 && !is_gguf(networks[0]) && safetensors(networks[0]).tensors.contains(MAGI_FIRST);
    const auto nets = is_magi ? std::vector<network>() : open_networks(networks);
    const network none;
    const network & net = is_magi ? none : nets[0];
    std::vector<safetensors> shards;
    for (const auto & path : is_magi ? magi_files(networks[0]) : std::vector<std::string>()) { shards.emplace_back(path); }
    const bool is_wan  = net.tensors.count("patch_embedding.weight") > 0;
    const bool is_flux3 = net.tensors.count("emb_in.image.weight") > 0;
    const bool is_flux = is_flux3 || net.tensors.count("double_blocks.0.img_attn.qkv.weight") > 0;
    const bool is_krea = net.tensors.count("txtfusion.projector.weight") > 0;
    const bool is_ideogram = net.tensors.count("embed_image_indicator.weight") > 0;
    const bool is_ming = net.tensors.count("cap_embedder.1.weight") > 0 && net.tensors.count("cap_pad_token") == 0; // the layers of Z-Image
    const bool is_z_image = net.tensors.count("cap_pad_token") > 0 || is_ming;
    const bool is_moss_image = net.tensors.count("video_head_modulation.weight") > 0;
    const bool is_flux_vae = is_flux || is_ideogram || is_moss_image;
    const bool is_ltx  = net.tensors.count("patchify_proj.weight") > 0;
    const bool is_h3   = net.tensors.count("video_patch_proj.weight") > 0;
    if (is_ltx != (to_rows.size() == 1)) {
        throw std::runtime_error("LTX is its network, its VAE and its embeddings connectors (2.3) or its text model (2.5), both safetensors: " + list);
    }
    const bool is_wan_vae = is_wan || is_krea || is_ming || is_magi; // Krea 2 makes its pictures in the latent of Wan 2.1, Ming-Image has a VAE of this kind with a fourth color, how solid a pixel is
    if (is_ming != (own_texts.size() == 1)) {
        throw std::runtime_error("Ming-Image is its network, its text encoder (both GGUF) and its VAE: " + list);
    }
    std::vector<network> encoders;
    for (const auto & path : own_texts) { encoders.emplace_back(path); }
    if (is_flux3 && net.tensors.count("ref_time_in.in_layer.weight") == 0) {
        throw std::runtime_error(net.path + ": of the FLUX.3 models only the distilled klein is supported");
    }
    if (is_flux && !is_flux3 && (net.tensors.count("double_stream_modulation_img.lin.weight") == 0 || net.tensors.count("guidance_in.in_layer.weight") > 0)) {
        throw std::runtime_error(net.path + ": of the Flux models only FLUX.2 klein is supported");
    }

    if (is_ideogram && (net.tensors.count("reference_latent_indicator.weight") == 0 || net.tensors.count("layers.0.attention.qkv.weight") == 0)) {
        throw std::runtime_error(net.path + ": of the Ideogram models only 4.6 as a GGUF file is supported");
    }
    if (is_z_image && (net.tensors.count("layers.0.attention.qkv.weight") == 0 || net.tensors.count("x_embedder.weight") == 0)) {
        throw std::runtime_error(net.path + ": of the Z-Image files only those with one matrix for queries, keys and values are supported");
    }
    if (is_moss_image && (net.tensors.count("layers.0.proj.qkv.weight") == 0 || net.tensors.count("video_embedder.weight") == 0)) {
        throw std::runtime_error(net.path + ": of the MOSS-Image files only those with one matrix for queries, keys and values are supported");
    }
    // MiniMax H3 image: the blocks of H3 without sound, a table for the time and six matrices in one at the end
    const bool is_h3_image = is_h3 && net.tensors.count("adaln_t_table") > 0 && net.tensors.count("audio_patch_proj.weight") == 0;
    if (is_h3 && ((net.tensors.count("hyperflow_sigmas") == 0 && !is_h3_image) || net.tensors.count("token_refiner.final_norm.weight") == 0)) {
        throw std::runtime_error(net.path + ": of the MiniMax H3 models only the distilled HyperFlow Flash is supported");
    }

    // the settings that a packed file has
    res.gguf.reset(gguf_init_empty());
    gguf_context * g = res.gguf.get();
    auto set = [&](const char * key, int64_t value) { gguf_set_val_u32(g, key, (uint32_t) value); };
    gguf_set_val_str (g, "general.architecture", "clip");
    gguf_set_val_str (g, "general.type", "mmproj");
    gguf_set_val_str (g, "general.name", is_magi ? "MAGI 2" : is_wan ? "Wan" : is_flux3 ? "FLUX.3 klein" : is_flux ? "FLUX.2 klein" : is_krea ? "Krea 2" : is_ideogram ? "Ideogram 4.6" : is_ming ? "Ming-Image" : is_z_image ? "Z-Image" : is_moss_image ? "MOSS-Image" : is_ltx ? net.tensors.count("keyframes_abs_pos_embedding") > 0 ? "LTX 2.5" : "LTX 2.3" : is_h3 ? "MiniMax H3" : "Qwen-Image-2.1");
    gguf_set_val_bool(g, "clip.has_gen_image_encoder", true);
    gguf_set_val_f32 (g, "clip.gen.image.attention.layer_norm_epsilon", is_krea || is_ideogram || is_z_image || is_h3 ? 1e-5f : 1e-6f);
    gguf_set_val_str (g, "clip.gen.image.projector_type", is_magi ? "magi_2" : is_wan ? "wan" : is_flux ? "flux2" : is_krea ? "krea2" : is_ideogram ? "ideogram4" : is_z_image ? "z_image" : is_moss_image ? "moss_image" : is_ltx ? "ltx" : is_h3 ? "minimax_h3" : "qwen_image_2.1");
    const int64_t n_embd = is_magi ? shards[0].tensors.at(MAGI_FIRST).at("shape")[0].get<int64_t>() / mtmd_graph_magi::n_streams : is_wan ? net.size_of("patch_embedding.bias", 0) : is_ltx ? net.size_of("patchify_proj.weight", 1) : is_h3 ? net.size_of("video_patch_proj.weight", 1) : net.size_of(is_krea ? "first.weight" : is_ideogram ? "input_proj.weight" : is_z_image ? "x_embedder.weight" : is_moss_image ? "video_embedder.weight" : is_flux3 ? "emb_in.image.weight" : "img_in.weight", 1);
    set("clip.gen.image.embedding_length", n_embd);
    int n_layer_magi = 0;
    if (is_magi) {
        for (const auto & file : shards) {
            for (const auto & [key, info] : file.tensors.items()) { n_layer_magi = std::max(n_layer_magi, key.rfind("block.layers.", 0) == 0 ? std::atoi(key.c_str() + 13) + 1 : 0); }
        }
        const char * fewer = getenv("MTMD_MAGI_LAYERS"); // to test a part of the 254 GiB: noise comes out
        if (fewer) { n_layer_magi = std::min(n_layer_magi, std::max(1, std::atoi(fewer))); }
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 1.0f);
        gguf_set_val_f32(g, "clip.gen.image.sampling.flow_shift", mtmd_graph_magi::shift_clip);
        gguf_set_val_str(g, KEY_GEN_IMAGE_SCHEDULE, "sgm_uniform");
        set("clip.gen.image.sampling.steps",       16);
        set("clip.gen.image.feed_forward_length",  n_embd * 16 / 6); // of the first layers
        set("clip.gen.image.block_count",          n_layer_magi);
        set("clip.gen.image.attention.head_count", 64);
        set("clip.gen.image.projection_dim",       shards[0].tensors.at("pre_adapter.text_embedder.weight").at("shape")[1].get<int64_t>());
    } else if (is_wan) {
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 5.0f);
        gguf_set_val_f32(g, "clip.gen.image.sampling.flow_shift", 5.0f);
        set("clip.gen.image.feed_forward_length",  net.size_of("blocks.0.ffn.0.weight", 1));
        set("clip.gen.image.block_count",          net.blocks("blocks."));
        set("clip.gen.image.attention.head_count", n_embd / 128); // the head size of all Wan models, no tensor shows it
        set("clip.gen.image.projection_dim",       net.size_of("text_embedding.0.weight", 0));
    } else if (is_flux3) {
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 1.0f);
        gguf_set_val_f32(g, "clip.gen.image.sampling.flow_shift", 6.93f);
        set("clip.gen.image.sampling.steps",       16);
        set("clip.gen.image.feed_forward_length",  net.size_of("single_blocks.0.mlp_out.weight", 0));
        set("clip.gen.image.block_count",          net.blocks("txt_mode_blocks.") + net.blocks("single_blocks."));
        set("clip.gen.image.attention.head_count", n_embd / net.size_of("single_blocks.0.norm.key_norm.scale", 0));
        set("clip.gen.image.projection_dim",       net.size_of("txt_in.weight", 0));
    } else if (is_flux) {
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 1.0f);
        set("clip.gen.image.sampling.steps",       4); // the distilled model; the base model has the same tensors and needs about 50 steps with guidance 4
        set("clip.gen.image.feed_forward_length",  net.size_of("double_blocks.0.img_mlp.2.weight", 0));
        set("clip.gen.image.block_count",          net.blocks("double_blocks.") + net.blocks("single_blocks."));
        set("clip.gen.image.attention.head_count", n_embd / net.size_of("double_blocks.0.img_attn.norm.key_norm.scale", 0));
        set("clip.gen.image.projection_dim",       net.size_of("txt_in.weight", 0));
    } else if (is_ltx) { // the distilled model
        static const std::vector<float> sigmas = { 1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f };
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 1.0f);
        gguf_set_arr_data(g, KEY_GEN_IMAGE_SIGMAS, GGUF_TYPE_FLOAT32, sigmas.data(), sigmas.size());
        if (net.tensors.count("keyframes_abs_pos_embedding") > 0) {
            gguf_set_val_str(g, KEY_GEN_IMAGE_SAMPLER, "euler_a");
        }
        set("clip.gen.image.sampling.steps",       sigmas.size());
        set("clip.gen.image.feed_forward_length",  net.size_of("transformer_blocks.0.ff.net.2.weight", 0));
        set("clip.gen.image.block_count",          net.blocks("transformer_blocks."));
        set("clip.gen.image.attention.head_count", net.size_of("transformer_blocks.0.attn1.to_gate_logits.weight", 1));
        set("clip.gen.image.projection_dim",       safetensors(to_rows[0]).at(LTX_TO_ROWS).shape.at(1));
    } else if (is_h3) { // the distilled model has its noise levels in its file, with the 0 at the end
        const auto levels = is_h3_image ? std::vector<float>(std::begin(mtmd_gen_image_h3_levels), std::end(mtmd_gen_image_h3_levels)) : net.values_of("hyperflow_sigmas");
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 1.0f);
        gguf_set_arr_data(g, KEY_GEN_IMAGE_SIGMAS, GGUF_TYPE_FLOAT32, levels.data(), levels.size() - 1);
        set("clip.gen.image.sampling.steps",       levels.size() - 1);
        set("clip.gen.image.feed_forward_length",  net.size_of("token_refiner.blocks.0.mlp.fc2.weight", 0));
        set("clip.gen.image.block_count",          net.blocks("blocks."));
        set("clip.gen.image.attention.head_count", net.size_of("token_refiner.blocks.0.attn.out_proj.weight", 0) / net.size_of("token_refiner.blocks.0.attn.q_norm.weight", 0));
        set("clip.gen.image.projection_dim",       net.size_of("condition_proj.weight", 0));
    } else if (is_ideogram) {
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 1.0f);
        gguf_set_val_str(g, KEY_GEN_IMAGE_SCHEDULE, "logit_normal");
        set("clip.gen.image.sampling.steps",       12);
        set("clip.gen.image.feed_forward_length",  net.size_of("layers.0.feed_forward.w1.weight", 1));
        set("clip.gen.image.block_count",          net.blocks("layers."));
        set("clip.gen.image.attention.head_count", n_embd / net.size_of("layers.0.attention.norm_q.weight", 0));
        set("clip.gen.image.projection_dim",       net.size_of("llm_cond_proj.weight", 0));
    } else if (is_z_image) {
        // the base model has the same tensors, only the name of the file tells them apart
        std::string name = net.path.substr(net.path.find_last_of("/\\") + 1);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        const bool turbo = name.find("turbo") != std::string::npos;
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", turbo || is_ming ? 1.0f : 4.0f);
        gguf_set_val_f32(g, "clip.gen.image.sampling.flow_shift", is_ming ? 6.0f : 3.0f);
        gguf_set_val_str(g, KEY_GEN_IMAGE_SCHEDULE, "discrete");
        set("clip.gen.image.sampling.steps",       is_ming ? 11 : turbo ? 8 : 50);
        set("clip.gen.image.feed_forward_length",  net.size_of("layers.0.feed_forward.w1.weight", 1));
        set("clip.gen.image.block_count",          net.blocks("layers."));
        set("clip.gen.image.attention.head_count", n_embd / net.size_of("layers.0.attention.q_norm.weight", 0));
        set("clip.gen.image.projection_dim",       is_ming ? n_embd : net.size_of("cap_embedder.1.weight", 0));
    } else if (is_moss_image) {
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", 3.0f);
        gguf_set_val_f32(g, "clip.gen.image.sampling.flow_shift", 5.0f);
        gguf_set_val_str(g, KEY_GEN_IMAGE_SCHEDULE, "discrete");
        set("clip.gen.image.sampling.steps",       20); // the published 50 take 2.5 times as long
        set("clip.gen.image.feed_forward_length",  net.size_of("layers.0.proj.ffn_down.weight", 0));
        set("clip.gen.image.block_count",          net.blocks("layers."));
        set("clip.gen.image.attention.head_count", n_embd / net.size_of("layers.0.q_norm.weight", 0));
        set("clip.gen.image.projection_dim",       net.size_of("text_embedder.proj.weight", 0));
    } else if (is_krea) {
        // "Raw" and "Turbo" have the same tensors, only the name of the file tells them apart
        std::string name = net.path.substr(net.path.find_last_of("/\\") + 1);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        const bool raw = name.find("raw") != std::string::npos || name.find("base") != std::string::npos;
        gguf_set_val_f32(g, "clip.gen.image.sampling.cfg_scale", raw ? 5.5f : 1.0f);
        set("clip.gen.image.sampling.steps",       raw ? 28 : 8);
        if (!raw) {
            gguf_set_val_f32(g, "clip.gen.image.sampling.flow_shift", std::exp(1.15f)); // the distilled model learned one shift for all sizes
        }
        set("clip.gen.image.feed_forward_length",  net.size_of("blocks.0.mlp.up.weight", 1));
        set("clip.gen.image.block_count",          net.blocks("blocks."));
        set("clip.gen.image.attention.head_count", n_embd / net.size_of("blocks.0.attn.qknorm.qnorm.scale", 0));
        set("clip.gen.image.projection_dim",       net.size_of("txtfusion.projector.weight", 0) * net.size_of("txtmlp.0.scale", 0));
    } else {
        set("clip.gen.image.feed_forward_length",  net.size_of("transformer_blocks.0.img_mlp.out.weight", 0));
        set("clip.gen.image.block_count",          net.blocks("transformer_blocks."));
        set("clip.gen.image.attention.head_count", n_embd / net.size_of("transformer_blocks.0.attn.norm_q.weight", 0));
        set("clip.gen.image.projection_dim",       net.size_of("txt_in.in_layer.weight", 0));
    }
    if (nets.size() == 2) { // the network of picture to video reads more channels than it gives out
        gguf_set_val_f32(g, "clip.gen.image.sampling.boundary", net.size_of("patch_embedding.weight", 2) > 16 ? 0.9f : 0.875f);
    }

    // the VAE's table of contents
    const safetensors vae(vaes[0]);

    size_t n_tensors = 8;
    for (const auto & n : nets) {
        n_tensors += n.tensors.size();
    }
    for (const auto & n : encoders) {
        n_tensors += n.tensors.size();
    }
    for (const auto & [name, info] : vae.tensors.items()) {
        n_tensors += info.at("shape").size() != 5 ? 1 : info.at("shape")[2].get<size_t>();
    }
    for (const auto & path : sounds) {
        n_tensors += safetensors(path).tensors.size();
    }
    for (const auto & file : shards) {
        n_tensors += 16 * file.tensors.size(); // the experts of 16 heads
    }
    res.meta.reset(ggml_init({ ggml_tensor_overhead() * n_tensors, nullptr, true }));
    auto add = [&](const std::string & full, ggml_type type, const std::vector<int64_t> & ne, size_t offset) {
        const std::string name = mtmd_tensor_name(full);
        if (name != full) { res.full[name] = full; }
        ggml_tensor * t = ggml_new_tensor(res.meta.get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        res.offsets[name] = offset;
        return ggml_nbytes(t);
    };
    for (const auto & n : nets) {
        res.files.push_back({ n.path, res.size, file_size(n.path) });
        res.size = GGML_PAD(res.size + res.files.back().size, GRID);
    }
    for (const auto & n : encoders) {
        res.files.push_back({ n.path, res.size, file_size(n.path) });
        res.size = GGML_PAD(res.size + res.files.back().size, GRID);
        for (const auto & [key, t] : n.tensors) {
            if (key == "tokenizer_json") {
                std::string & words = res.tokenizer_json;
                words.resize(ggml_nbytes(t));
                std::ifstream f(std::filesystem::u8path(n.path), std::ios::binary);
                if (!f.seekg((std::streamoff) n.offsets.at(key)) || !f.read(words.data(), (std::streamsize) words.size())) {
                    throw std::runtime_error("failed to read the tokenizer of " + n.path);
                }
            } else if (key.rfind("vision.", 0) != 0 && key.rfind("linear_proj.", 0) != 0) { // shortcut: pictures from text alone, these are for given ones
                add("v.gen.text." + key, t->type, std::vector<int64_t>(t->ne, t->ne + ggml_n_dims(t)), res.files.back().at + n.offsets.at(key));
            }
        }
        if (res.tokenizer_json.empty()) {
            throw std::runtime_error(n.path + " has no tokenizer_json");
        }
    }
    auto convert = [&](const std::string & name, const std::vector<int64_t> & ne, mtmd_parts::made m) {
        const size_t n = add(name, m.to, ne, res.size);
        res.converted[res.size] = std::move(m);
        res.size = GGML_PAD(res.size + n, 64);
    };

    if (is_magi) {
        std::vector<size_t> places;
        for (const auto & file : shards) {
            places.push_back(res.size);
            res.files.push_back({ file.path, res.size, file.size });
            res.size = GGML_PAD(res.size + file.size, GRID);
        }
        add_magi(shards, places, n_layer_magi, add, convert);
        if (!sounds.empty()) { add_magi_sound(sounds, convert); }
    }
    for (size_t i = 0; i < nets.size(); i++) {
        for (const auto & [key, t] : nets[i].tensors) {
            if ((is_ltx && sounds.empty() && ltx_sound(key)) || (is_flux3 && key.find("image_cond") != std::string::npos) || (is_ideogram && key.rfind("ref_latent_proj.", 0) == 0) || (is_moss_image && key == "rope.bands")) {
                continue; // shortcut: FLUX.3 and Ideogram without pictures to edit, which have layers of their own
            }
            const std::string name   = is_ltx ? ltx_name(key) : key;
            const std::string prefix = name.rfind("connector.", 0) == 0 || name.rfind("sound_connector.", 0) == 0 || (is_h3 && (name.rfind("token_refiner.", 0) == 0 || name.rfind("condition_proj.", 0) == 0)) ? "v.gen.text." : i == 0 ? "v.gen.dit." : "v.gen.dit_high.";
            const size_t from = nets[i].offsets.at(key);
            const std::vector<int64_t> ne(t->ne, t->ne + ggml_n_dims(t));
            auto ends = [&](const std::string & end) { return name.size() >= end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0; };
            mtmd_parts::made m;
            m.path  = nets[i].path;
            m.from  = from;
            m.type  = t->type;
            const auto it = nets[i].scaled.find(key);
            if (it != nets[i].scaled.end()) { m = it->second; }
            if (it != nets[i].scaled.end() && m.shape.size() == 2 && !ends("modulation")) { // some files have all in fp8, the small tensors too: those go the way of the others
                m.to = name.rfind("blocks.", 0) == 0 && ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16; // what embeds the time and the text is small
                convert(prefix + name, ne, std::move(m));
            } else if (is_wan && name == WAN_FIRST) {
                m.how   = mtmd_parts::made::PATCHES;
                m.shape = { t->ne[3], t->ne[2], t->ne[1], t->ne[0] };
                convert(prefix + name, { t->ne[0] * t->ne[1] * t->ne[2], t->ne[3] }, std::move(m));
            } else if ((is_wan && t->type != GGML_TYPE_F32 && (ends(".bias") || ends("modulation") || name.find("norm") != std::string::npos)) ||
                       (is_krea && t->type != GGML_TYPE_F32 && (ends(".bias") || ends(".scale") || ends(".lin") || ends("projector.weight"))) ||
                       ((is_h3 || is_ideogram || is_z_image || is_moss_image) && t->type != GGML_TYPE_F32 && (ggml_n_dims(t) == 1 || ends("indicator.weight")))) {
                m.shape = { ggml_nelements(t) };
                convert(prefix + name, ne, std::move(m));
            } else if (t->type == GGML_TYPE_BF16) {
                m.shape = { ggml_nelements(t) };
                m.to    = GGML_TYPE_F16; // every card multiplies with it
                convert(prefix + name, ne, std::move(m));
            } else {
                add(prefix + name, t->type, ne, res.files[i].at + from);
            }
        }
    }

    for (const std::string key : { "video_aggregate_embed.weight", "video_aggregate_embed.bias", "audio_aggregate_embed.weight", "audio_aggregate_embed.bias" }) { // the first matrix that the states of the text model go through
        if (is_ltx && (!sounds.empty() || !ltx_sound(key))) {
            mtmd_parts::made m = safetensors(to_rows[0]).at("text_embedding_projection." + key);
            m.to = m.shape.size() > 1 ? GGML_TYPE_F16 : GGML_TYPE_F32;
            const std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
            convert("v.gen.text." + ltx_name("text_embedding_projection." + key), ne, std::move(m));
        }
    }

    // the VAE as 2D convolutions: one over time is split into a kernel for each frame that it reads
    int64_t n_channels = 0;
    std::vector<float> std_flux;
    for (const auto & [key, info] : vae.tensors.items()) {
        if (is_flux_vae && key == "bn.num_batches_tracked") {
            continue;
        }
        if (is_h3 && (key == "decoder.mask_token" || key.rfind("encoder.", 0) == 0 || key.rfind("quant_conv.", 0) == 0)) {
            continue; // shortcut: clips from text alone, its encoder is for given frames
        }
        if (!is_wan_vae && key.find(".time_conv.") != std::string::npos) {
            continue; // time_conv joins the frames of a video, a single picture never runs it
        }
        const std::string name = is_wan_vae ? wan_vae_name(key) : is_ltx ? ltx_name(key) : key == "latents_mean" ? "latent_mean" : key == "latents_std" ? "latent_std" : key;
        mtmd_parts::made m = vae.at(key);
        int64_t n = 1;
        for (int64_t d : m.shape) {
            n *= d;
        }
        const std::vector<int64_t> s = m.shape;
        if (is_flux_vae && name == "bn.running_mean") { // its file holds the statistics of the latent
            if (is_ideogram) {
                m = {};
                m.values = ideogram_latent_mean;
                convert("v.gen.vae.latent_mean", { n }, std::move(m));
                continue;
            }
            convert("v.gen.vae.latent_mean", { n }, std::move(m));
            continue;
        }
        if (is_flux_vae && name == "bn.running_var") {
            const auto bytes = m.bytes();
            std_flux.resize(n);
            std::memcpy(std_flux.data(), bytes.data(), bytes.size());
            for (float & v : std_flux) {
                v = std::sqrt(v + 1e-4f);
            }
            n_channels = n;
            continue;
        }
        if (name == "post_quant_conv.weight" || (is_z_image && name == "decoder.conv_in.weight")) {
            n_channels = name == "post_quant_conv.weight" ? s[0] : s[1];
        }
        if (is_h3 && s.size() > 1) { // its decoder has matrices, the one of the cells as a kernel of one cell
            m.to = name == "decoder.register_tokens" ? GGML_TYPE_F32 : GGML_TYPE_F16;
            const std::vector<int64_t> ne = s.size() >= 4 ? std::vector<int64_t>{ s[1], s[0] } : std::vector<int64_t>{ s[s.size() - 1], s[s.size() - 2] };
            convert("v.gen.vae." + name, ne, std::move(m));
            continue;
        }
        if (s.size() < 4 || name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0) {
            convert("v.gen.vae." + name, { n }, std::move(m));
            continue;
        }
        m.to = GGML_TYPE_F16;
        if (s.size() == 4) {
            convert("v.gen.vae." + name, { s[3], s[2], s[1], s[0] }, std::move(m));
            continue;
        }
        m.how = mtmd_parts::made::FRAME;
        for (int64_t i = 0; i < s[2]; i++) {
            m.frame = i;
            convert("v.gen.vae." + name + (s[2] == 1 ? "" : "." + std::to_string(i)), { s[4], s[3], s[1], s[0] }, m);
        }
    }
    auto known = [&](const std::string & name, const std::vector<float> & values) {
        if (n_channels != (int64_t) values.size()) {
            throw std::runtime_error(vaes[0] + " is not a VAE that this program knows: " + std::to_string(n_channels) + " channels");
        }
        mtmd_parts::made m;
        m.values = values;
        convert("v.gen.vae." + name, { n_channels }, std::move(m));
    };
    if (is_ming) {
        known("latent_mean", std::vector<float>(16, 0.0f));
        known("latent_std",  std::vector<float>(16, 1.0f / 8.0064f));
        return res;
    }
    if (is_z_image) {
        known("latent_mean", std::vector<float>(16, 0.1159f)); // of the VAE of FLUX.1, whose file does not hold them
        known("latent_std",  std::vector<float>(16, 1.0f / 0.3611f));
        return res;
    }
    if (is_flux_vae) {
        if (std_flux.empty() || res.offsets.count("v.gen.vae.latent_mean") == 0) {
            throw std::runtime_error(vaes[0] + " is not the VAE of FLUX.2: it has no statistics of the latent");
        }
        known("latent_std", is_ideogram ? ideogram_latent_std : std_flux);
        return res;
    }
    if (is_h3 && (is_h3_image != (res.offsets.count("v.gen.vae.latent_mean") == 0))) {
        throw std::runtime_error(vaes[0] + (is_h3_image ? " is the VAE for clips, MiniMax H3 image needs its own" : " is the VAE for pictures, MiniMax H3 needs the one for clips"));
    }
    if (is_h3_image) {
        known("latent_mean", h3_latent_mean);
        known("latent_std",  h3_latent_std);
        return res;
    }
    if (is_ltx || is_h3) { // its file has them too
        if (sounds.size() > 1) {
            throw std::runtime_error("this model has no use for " + sounds.back());
        }
        for (const auto & path : sounds) {
            const safetensors file(path);
            auto values = [&](const std::string & key) {
                auto m = file.at(key);
                m.to = GGML_TYPE_F32;
                const auto bytes = m.bytes();
                std::vector<float> v(bytes.size() / sizeof(float));
                std::memcpy(v.data(), bytes.data(), bytes.size());
                return v;
            };
            auto add = [&](const std::string & name, const std::vector<int64_t> & ne, std::vector<float> v) {
                mtmd_parts::made m;
                m.values = std::move(v);
                convert("v.gen.sound." + name, ne, std::move(m));
            };
            std::vector<float> filter;
            if (is_ltx != file.tensors.contains("vocoder.vocoder.conv_pre.weight")) {
                throw std::runtime_error(path + " is the sound decoder of another model");
            }
            for (const auto & [key, info] : file.tensors.items()) {
                const std::string name = is_ltx ? ltx_sound_name(key) : key.rfind("decoder.", 0) == 0 || key.rfind("dec_in_proj.", 0) == 0 || key.rfind("latents_", 0) == 0 ? key : "";
                if (name.empty()) {
                    continue; // its encoder is for a given sound
                }
                auto ends = [&](const std::string & end) { return key.size() > end.size() && key.compare(key.size() - end.size(), end.size(), end) == 0; };
                if (ends(".filter")) { // one for all, the same up and down
                    const auto v = values(key);
                    if (v.size() != 12 || (!filter.empty() && v != filter)) {
                        throw std::runtime_error(path + ": a sound decoder with more than one filter is not supported");
                    }
                    filter = v;
                    continue;
                }
                auto m = file.at(key);
                std::vector<int64_t> ne(m.shape.rbegin(), m.shape.rend());
                if (ends(".act.alpha") || ends(".act.beta")) {
                    auto v = values(key);
                    for (float & x : v) {
                        x = ends(".alpha") ? std::exp(x) : 1.0f / (std::exp(x) + 1e-9f);
                    }
                    add(name, ne, std::move(v));
                    continue;
                }
                m.to = ne.size() == 4 ? GGML_TYPE_F16 : GGML_TYPE_F32;
                convert("v.gen.sound." + name, ne, std::move(m));
            }
            if (filter.empty()) {
                throw std::runtime_error(path + " is no sound decoder that this program knows");
            }
            add("up",   { 7, 2 }, mtmd_gen_image_h3_up(filter));
            add("down", { 12, 1 }, filter);
            if (is_ltx) {
                add("up3", { 15, 3 }, mtmd_gen_image_hann_up(3));
            }
        }
        return res;
    }
    known("latent_mean", !is_wan_vae ? QWEN_IMAGE_MEAN : n_channels == 16 ? WAN_21_MEAN : WAN_MEAN);
    known("latent_std",  !is_wan_vae ? QWEN_IMAGE_STD  : n_channels == 16 ? WAN_21_STD  : WAN_STD);
    return res;
}
