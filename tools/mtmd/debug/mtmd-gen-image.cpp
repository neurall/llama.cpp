#include "arg.h"
#include "common.h"
#include "ggml-fork-api.h"
#include "log.h"
#include "llama.h"
#include "llama-fork.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-parts.h"
#include "mtmd-stage-card.h"
#include "../../../src/llama-ext.h"

#include "sheredom/subprocess.h"

#include <fstream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

GGML_FORK_API size_t ggml_backend_pool_left_fork(ggml_backend_dev_t dev); // ggml-backend.cpp

// INTERNAL TOOL FOR DEBUGGING PURPOSES ONLY
// writes pictures as PAM (RGBA); a video model writes <out>.0001.pam and so on, and <out> with ffmpeg when that is installed
// vae with --video-frames moves the picture a little from frame to frame

void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams); // common.cpp

static bool write_pam(const char * path, int w, int h, const unsigned char * rgba) {
    FILE * f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }
    std::fprintf(f, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", w, h);
    const bool ok = std::fwrite(rgba, 4, (size_t) w * h, f) == (size_t) w * h;
    return std::fclose(f) == 0 && ok;
}

static bool write_result(const std::string & path, int w, int h, int n_frames, int fps, const unsigned char * rgba,
        const float * sound = nullptr, size_t n_samples = 0, int sample_rate = 0) {
    const std::string rate = std::to_string(fps > 0 ? fps : 24);
    if (n_frames == 1) {
        return write_pam(path.c_str(), w, h, rgba);
    }
    for (int i = 0; i < n_frames; i++) {
        char number[16];
        std::snprintf(number, sizeof(number), ".%04d.pam", i + 1);
        if (!write_pam((path + number).c_str(), w, h, rgba + (size_t) i * w * h * 4)) {
            return false;
        }
    }
    const std::string frames = path + ".%04d.pam";
    const std::string samples = path + ".f32", sampled = std::to_string(sample_rate); // pairs of a left and a right value
    std::vector<const char *> cmd = { "ffmpeg", "-y", "-loglevel", "error", "-framerate", rate.c_str(), "-i", frames.c_str() };
    if (sound) {
        std::ofstream f(samples, std::ios::binary);
        if (!f.write((const char *) sound, (std::streamsize) (2 * n_samples * sizeof(float)))) {
            std::printf("failed to write %s\n", samples.c_str());
            return false;
        }
        cmd.insert(cmd.end(), { "-f", "f32le", "-ar", sampled.c_str(), "-ac", "2", "-i", samples.c_str(), "-c:a", "aac", "-b:a", "192k" });
    }
    cmd.insert(cmd.end(), { "-pix_fmt", "yuv420p", "-crf", "16", path.c_str(), nullptr });
    subprocess_s proc;
    int code = 1;
    if (subprocess_create(cmd.data(), subprocess_option_search_user_path | subprocess_option_inherit_environment | subprocess_option_combined_stdout_stderr, &proc) != 0) {
        std::printf("ffmpeg is not installed, the frames are in %s\n", frames.c_str());
        return true;
    }
    char line[512];
    while (std::fgets(line, sizeof(line), subprocess_stdout(&proc))) {
        std::printf("ffmpeg: %s", line);
    }
    subprocess_join(&proc, &code);
    subprocess_destroy(&proc);
    if (sound && code == 0) {
        std::remove(samples.c_str());
    }
    std::printf("%s: %d frames, %s per second%s%s\n", path.c_str(), n_frames, rate.c_str(), sound ? ", with sound" : "", code == 0 ? "" : ", ffmpeg FAILED");
    return code == 0;
}

struct options {
    bool use_cpu    = false;
    int  width      = 0; // 0 = not given, as for all numbers here
    int  height     = 0;
    int  n_frames   = 0;
    int  n_batch    = 0;
    int  n_requests = 1;
    int  n_steps    = 0;
    int  fps        = 0;
    float cfg_scale  = -1.0f;
    float flow_shift = 0.0f;
    float eta        = -1.0f;
    float strength   = -1.0f;
    uint32_t    seed      = UINT32_MAX;
    bool        std_noise = false;
    std::string sampler, schedule, init_img, pool, models, loras; // loras: a comma before each one
    std::string negative_prompt;
    bool        negative_given = false;
    std::vector<float>       sigmas;
    std::vector<std::string> ref_images;
};

static double parse_number(const std::string & value, double lo, double hi) {
    size_t end = 0;
    double res = 0.0;
    try {
        res = std::stod(value, &end);
    } catch (const std::exception &) {
        end = 0;
    }
    if (value.empty() || end != value.size() || !(res >= lo && res <= hi)) {
        throw std::runtime_error("'" + value + "' is not a number from " + std::to_string(lo) + " to " + std::to_string(hi));
    }
    return res;
}

static int parse_int(const std::string & value, int lo, int hi) {
    const double res = parse_number(value, lo, hi);
    if (res != std::floor(res)) {
        throw std::runtime_error("'" + value + "' is not a whole number");
    }
    return (int) res;
}

struct option {
    const char * short_name;
    const char * name;
    const char * value; // nullptr for a switch without a value
    std::string  help;
    void (*set)(options & o, const std::string & value);
};

static std::string all_names(const char * (*name)(int32_t)) {
    std::string res;
    for (int32_t i = 0; name(i); i++) {
        res += (i ? ", " : "") + std::string(name(i));
    }
    return res;
}

static std::string known_name(const std::string & value, const char * (*name)(int32_t)) {
    for (int32_t i = 0; name(i); i++) {
        if (value == name(i)) {
            return value;
        }
    }
    throw std::runtime_error("unknown name '" + value + "', known are: " + all_names(name));
}

static const std::vector<option> & all_options() {
    static const std::vector<option> res = {
        { "",   "--cpu",             nullptr,   "run the picture model on the CPU",                          [](options & o, const std::string &)   { o.use_cpu = true; } },
        { "-m", "--model",           "A,B,...", "all files of the model in any order: text encoder, network, VAE. Of two networks (high noise, low noise) one is enough, the other one is found by its name", [](options & o, const std::string & v) { o.models = v; } },
        { "",   "--lora",            "A,B,...", "LoRAs (safetensors or GGUF, the ending may be left out), mixed into the weights while these are read; of two files for high and low noise one is enough", [](options & o, const std::string & v) { o.loras += "," + v; } },
        { "-lora-s", "--lora-scaled", "A:S,...", "the same with a strength for each",                          [](options & o, const std::string & v) { o.loras += "," + v; } },
        { "",   "--pool",            "MODEL",   "text model of a chat whose memory pool on the card the picture model shares; the text encoder itself when it is the same file", [](options & o, const std::string & v) { o.pool = v; } },
        { "",   "--moe",             "K=V,...", "options of the memory pool, as of the server",              [](options &, const std::string & v) {
            for (const auto & kv : string_split<std::string>(v, ',')) {
                const size_t eq = kv.find('=');
                if (eq == std::string::npos) { throw std::invalid_argument("--moe takes KEY=VALUE,..."); }
                llama_moe_set_opt(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str());
            }
        } },
        { "-W", "--width",           "N",       "in pixels",                                                 [](options & o, const std::string & v) { o.width = parse_int(v, 1, 16384); } },
        { "-H", "--height",          "N",       "in pixels",                                                 [](options & o, const std::string & v) { o.height = parse_int(v, 1, 16384); } },
        { "",   "--negative-prompt", "TEXT",    "what the result shall not show, read with a guidance scale that is not 1", [](options & o, const std::string & v) { o.negative_prompt = v; o.negative_given = true; } },
        { "",   "--steps",           "N",       "default: from the model file",                              [](options & o, const std::string & v) { o.n_steps = parse_int(v, 1, 1000); } },
        { "-g", "--cfg-scale",       "F",       "guidance scale, 1 = off; default: from the model file",     [](options & o, const std::string & v) { o.cfg_scale = (float) parse_number(v, 0, 1000); } },
        { "",   "--sampling-method", "NAME",    all_names(mtmd_gen_image_sampler_name) + "; default: euler", [](options & o, const std::string & v) { o.sampler = known_name(v, mtmd_gen_image_sampler_name); } },
        { "",   "--scheduler",       "NAME",    all_names(mtmd_gen_image_schedule_name) + "; default: from the model file", [](options & o, const std::string & v) { o.schedule = known_name(v, mtmd_gen_image_schedule_name); } },
        { "",   "--sigmas",          "F,F,...", "own noise levels falling from at most 1, instead of --steps, --scheduler and --flow-shift", [](options & o, const std::string & v) {
            size_t start = 0;
            for (size_t end = 0; end != std::string::npos; start = end + 1) {
                end = v.find(',', start);
                o.sigmas.push_back((float) parse_number(v.substr(start, end == std::string::npos ? end : end - start), 0, 1));
            }
        } },
        { "-S", "--flow-shift",      "F",       "above 1 more steps work on the large structures; default: from the model file", [](options & o, const std::string & v) { o.flow_shift = (float) parse_number(v, 1e-3, 1000); } },
        { "",   "--eta",             "F",       "share of new noise in each step, for the sampling methods that add noise", [](options & o, const std::string & v) { o.eta = (float) parse_number(v, 0, 100); } },
        { "-s", "--seed",            "N",       "default: random",                                           [](options & o, const std::string & v) { o.seed = (uint32_t) parse_number(v, 0, UINT32_MAX - 1.0); } },
        { "",   "--rng",             "NAME",    "cuda, std_default; default: cuda",                          [](options & o, const std::string & v) {
            if (v != "cuda" && v != "std_default") {
                throw std::runtime_error("unknown generator '" + v + "', known are: cuda, std_default");
            }
            o.std_noise = v == "std_default";
        } },
        { "-i", "--init-img",        "FILE",    "picture to start from, for a video its first frame",        [](options & o, const std::string & v) { o.init_img = v; } },
        { "",   "--strength",        "F",       "how far the picture to start from is changed, 0 to 1; default: 0.75", [](options & o, const std::string & v) { o.strength = (float) parse_number(v, 0, 1); } },
        { "-r", "--ref-image",       "FILE",    "picture to edit, can be given several times",               [](options & o, const std::string & v) { o.ref_images.push_back(v); } },
        { "-f", "--video-frames",    "N",       "4 * n + 1 frames of a video, LTX 8 * n + 1, MiniMax H3 17 * n + 5",                 [](options & o, const std::string & v) { o.n_frames = parse_int(v, 1, 100001); } },
        { "",   "--fps",             "N",       "frames per second of a video; default: 24",                 [](options & o, const std::string & v) { o.fps = parse_int(v, 1, 1000); } },
        { "",   "--requests",        "N",       "the whole request so many times in one start, each timed: what a server's later requests take", [](options & o, const std::string & v) { o.n_requests = parse_int(v, 1, 100); } },
        { "-b", "--batch-count",     "N",       "results to make, each with the next seed",                  [](options & o, const std::string & v) { o.n_batch = parse_int(v, 1, 1000); } },
    };
    return res;
}

static void print_usage(const char * program) {
    std::printf("usage: %s -m <files> [options] gen <prompt> <out>\n"
                "       %s [options] gen <mmproj> <text model> <prompt> <out>\n"
                "       %s [options] gen <mmproj> <text model> <prompt> <width> <height> <steps, 0 = default> <seed> <out>\n"
                "       %s [options] vae <mmproj> <picture> <out>\n", program, program, program, program);
    for (const auto & o : all_options()) {
        std::printf("  %-3s %-18s %-8s %s\n", o.short_name, o.name, o.value ? o.value : "", o.help.c_str());
    }
}

// result k of several goes to name-k.ext
static std::string batch_path(const std::string & path, int k, int n) {
    if (n == 1) {
        return path;
    }
    const size_t dot = path.find_last_of("./");
    const size_t end = dot == std::string::npos || path[dot] == '/' ? path.size() : dot;
    return path.substr(0, end) + "-" + std::to_string(k + 1) + path.substr(end);
}

int main(int argc, char ** argv) {
    const auto t_begin = std::chrono::steady_clock::now();
    options o;
    std::vector<std::string> args;
    bool is_vae = false, is_gen = false;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (!args.empty() || arg.empty() || arg[0] != '-') {
                args.push_back(arg); // no options behind the command: a prompt may begin with a minus
                continue;
            }
            const auto & all = all_options();
            const auto it = std::find_if(all.begin(), all.end(), [&](const option & opt) { return arg == opt.name || arg == opt.short_name; });
            if (it == all.end()) {
                throw std::runtime_error("unknown option " + arg);
            }
            if (it->value && i + 1 >= argc) {
                throw std::runtime_error(arg + " needs a value");
            }
            try {
                it->set(o, it->value ? argv[++i] : "");
            } catch (const std::exception & e) {
                throw std::runtime_error(arg + ": " + e.what());
            }
        }
        if (!o.models.empty() && args.size() == 3 && args[0] == "gen") {
            const auto given = mtmd_models_sort(o.models + o.loras);
            if (given.media.empty() || (given.text.empty() && given.n_media > 1)) { // one file may have its own text encoder
                throw std::runtime_error("-m needs a text encoder and a picture or video model: " + o.models);
            }
            args.insert(args.begin() + 1, { given.media, given.text });
        }
        is_vae = args.size() == 4 && args[0] == "vae";
        is_gen = (args.size() == 5 || args.size() == 9) && args[0] == "gen";
        if (!is_vae && !is_gen) {
            print_usage(argv[0]);
            return 1;
        }
        if (is_gen && args.size() == 9) {
            o.width   = parse_int(args[4], 1, 16384);
            o.height  = parse_int(args[5], 1, 16384);
            o.n_steps = args[6] == "0" ? o.n_steps : parse_int(args[6], 1, 1000);
            o.seed    = (uint32_t) parse_number(args[7], 0, UINT32_MAX - 1.0);
        }
    } catch (const std::exception & e) {
        std::printf("%s\n", e.what());
        return 1;
    }
    ggml_backend_load_all();
    // all of the card is one pool, made before anything loads: the text encoder, the network and the decoder take their places in it in turn
    for (const char * key : { "pool-first", "pool-tail" }) {
        if (!llama_moe_get_opt(key)) {
            llama_moe_set_opt(key, "1");
        }
    }

    // the weights of the picture model come into RAM while the text encoder and the pool start
    struct drop_t { ~drop_t() { mtmd_ahead_drop(); } } drop; // a start that failed before the model took them
    if (is_gen && !o.use_cpu) {
        std::error_code ec;
        const size_t ram = llama_get_memory_available(), taken = (size_t(4) << 30) + (args[2].empty() ? 0 : std::filesystem::file_size(std::filesystem::u8path(o.pool.empty() ? args[2] : o.pool), ec));
        if (!ec && ram > taken) { // the margin of the system, and the text encoder in RAM
            mtmd_ahead_start(args[1], ram - taken);
        }
    }

    // as in the server: the first pass of a chat model makes the pool, the picture model is loaded after it
    // without a chat model the text encoder is loaded in the same way, as much of it on the card as fits, and leaves when it has read the prompt
    common_init_result_ptr chat;
    common_params cp;
    bool settled = false; // everything keeps its place on the cards over the requests
    llama_model_ptr vocab; // of the text encoder, the mmproj reads it
    mtmd::context_ptr ctx;
    auto load_mmproj = [&](const llama_model * text_model) {
        mtmd_context_params params = mtmd_context_params_default();
        params.use_gpu   = !o.use_cpu;
        params.n_threads = 16;
        ctx.reset(mtmd_init_from_file(args[1].c_str(), text_model, params));
        if (!ctx || !mtmd_support_gen_image(ctx.get())) {
            std::printf("%s has no picture generation model\n", args[1].c_str());
            return false;
        }
        return true;
    };
    auto make_params = [&]() {
        mtmd_gen_image_params gp = mtmd_gen_image_params_default(ctx.get());
        gp.width      = o.width    > 0 ? o.width    : gp.width;
        gp.height     = o.height   > 0 ? o.height   : gp.height;
        gp.n_frames   = o.n_frames > 0 ? o.n_frames : gp.n_frames;
        gp.n_batch    = o.n_batch  > 0 ? o.n_batch  : gp.n_batch;
        gp.n_steps    = o.n_steps;
        gp.cfg_scale  = o.cfg_scale;
        gp.sampler    = o.sampler.empty()  ? nullptr : o.sampler.c_str();
        gp.schedule   = o.schedule.empty() ? nullptr : o.schedule.c_str();
        gp.flow_shift = o.flow_shift;
        gp.eta        = o.eta;
        gp.strength   = o.strength;
        gp.sigmas     = o.sigmas.empty() ? nullptr : o.sigmas.data();
        gp.n_sigmas   = o.sigmas.size();
        gp.seed       = o.seed;
        gp.noise      = o.std_noise ? MTMD_GEN_IMAGE_NOISE_STD : MTMD_GEN_IMAGE_NOISE_PHILOX;
        return gp;
    };
    const bool own_text = is_gen && args[2].empty(); // Stable Diffusion: the text encoder is in its file
    if (own_text) {
        common_init();
        if (const char * level = std::getenv("LLAMA_ARG_LOG_VERBOSITY")) { // read with the arguments of a text model, which this run has not
            common_log_set_verbosity_thold(std::atoi(level));
        }
        mtmd_helper_log_set(common_log_default_callback, nullptr);
        if (!load_mmproj(nullptr)) {
            return 1;
        }
        if (!mtmd_gen_image_has_text_encoder(ctx.get())) {
            std::printf("%s needs a text encoder: -m text.gguf,%s\n", args[1].c_str(), args[1].c_str());
            return 1;
        }
        if (!o.use_cpu) {
            const mtmd_gen_image_params gp = make_params();
            mtmd_gen_image_prepare(ctx.get(), &gp);
            settled = mtmd_helper_gen_image_settle(ctx.get(), nullptr, 0, &gp);
        }
    } else if (is_gen) {
        std::vector<std::string> cargs = { argv[0], "-m", o.pool.empty() ? args[2] : o.pool, "-c", std::to_string(2048 + 4096 * o.ref_images.size()), "-np", "1" };
        std::vector<char *> cargv;
        for (auto & a : cargs) {
            cargv.push_back(a.data());
        }
        common_init();
        if (!common_params_parse((int) cargv.size(), cargv.data(), cp, LLAMA_EXAMPLE_MTMD)) {
            return 1;
        }
        mtmd_helper_log_set(common_log_default_callback, nullptr);
        size_t room = 0;
        if (o.pool.empty()) {
            llama_moe_set_opt("media-start", "1");
            if (!llama_moe_get_opt("start-probes")) {
                llama_moe_set_opt("start-probes", "0");
            }
            // the encoder reads one prompt: one card is enough, and the timing of both cards for its own split took 11 s of a 36 s picture (2026-12-27).
            // The network's split finds the other card and opens its pool itself
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    cp.devices = { ggml_backend_dev_get(i), nullptr };
                    break;
                }
            }
        }
        llama_model_params vp = llama_model_default_params();
        vp.vocab_only = true;
        vp.devices = cp.devices.empty() ? nullptr : cp.devices.data();
        if (o.pool.empty()) {
            vocab.reset(llama_model_load_from_file(args[2].c_str(), vp));
        }
        if (vocab && !o.use_cpu) {
            // the one-time work belongs to the start, and the cards are free for it only before the encoder comes
            if (!load_mmproj(vocab.get())) {
                return 1;
            }
            const mtmd_gen_image_params gp = make_params();
            mtmd_gen_image_prepare(ctx.get(), &gp);
        }
        if (o.pool.empty() && !cp.devices.empty()) {
            // the vocabulary's load has opened the pool. What the card has beside it is CUDA's: counted as room, 5757 MiB of weights were sent into 5636 (6 GB card, 2026-12-28)
            size_t total = 0;
            ggml_backend_dev_memory(cp.devices[0], &room, &total);
            if (const size_t left = ggml_backend_pool_left_fork(cp.devices[0]); left > 0) {
                if (vocab && !llama_model_has_encoder(vocab.get())) {
                    cp.fit_params_target[0] = room - left; // the fit leaves CUDA its part and no more. An encoder needs its graph for 512 tokens whole: the usual margin
                }
                room = left;
            }
        }
        if (vocab && llama_model_has_encoder(vocab.get())) {
            cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
            cp.embedding    = true;
            cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        }
        if (vocab && llama_model_has_encoder(vocab.get()) && room < llama_model_size(vocab.get())) {
            // it computes once, and the card does that with the weights in RAM too: 1.3 s for all of them, 1.1 s with those that fit on the card, and to find those
            // took 2.7 s (UMT5 XXL, 2 and 4 GB cards, 2026-12-28)
            LOG_INF("%s: the text encoder is larger than the card's pool: its weights stay in RAM\n", __func__);
            cp.n_gpu_layers = 0;
        }
        if (vocab && cp.n_gpu_layers != 0 && room < llama_model_size(vocab.get())) {
            // a card too small for one layer of the encoder beside its graph: the fit says so before anything is loaded
            common_params fit = cp;
            auto mparams = common_model_params_to_llama(fit);
            auto cparams = common_context_params_to_llama(fit);
            common_fit_apply(fit, mparams, cparams);
            if (mparams.n_gpu_layers == 0) {
                LOG_WRN("%s: SLOW: the card has no room for a layer of the text encoder, its weights stay in RAM\n", __func__);
                cp.n_gpu_layers = 0;
            }
        }
        if (o.pool.empty() && vocab && room / 2 >= llama_model_size(vocab.get())) {
            // shortcut: the encoder's graph is taken for smaller than its weights; with less room the fit measures it (0.5 s)
            cp.fit_params = false;
        }
        if (vocab && !o.use_cpu && !llama_moe_get_opt("dense-pool") && room > llama_model_size(vocab.get()) + mtmd_gen_image_bytes(ctx.get())) {
            llama_moe_set_opt("dense-pool", "0"); // its context takes a fixed part of the card's pool and leaves the rest to the picture model: both stay
        }
        chat = common_init_from_params(cp);
        if (!chat || !chat->context()) {
            return 1;
        }
        if (vocab && !o.use_cpu) {
            const mtmd_gen_image_params gp = make_params();
            settled = mtmd_helper_gen_image_settle(ctx.get(), chat->context(), 0, &gp);
        }
    }
    const bool shared = chat && (o.pool.empty() || o.pool == args[2]); // one model for both

    llama_model   * model = shared ? chat->model()   : nullptr;
    llama_context * lctx  = shared ? chat->context() : nullptr;
    if (is_gen && !shared && !own_text) {
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t no_devices[] = { nullptr };
        mp.devices = no_devices; // the pool has the card, an encoder of its own runs on the CPU
        model = llama_model_load_from_file(args[2].c_str(), mp);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 2048 + 4096 * o.ref_images.size(); // a picture takes one token per 32 x 32 pixels
        if (model && llama_model_has_encoder(model)) {
            cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
            cp.embeddings   = true;
            cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        }
        lctx = model ? llama_init_from_model(model, cp) : nullptr;
        if (!lctx) {
            return 1;
        }
    }

    if (!ctx && !load_mmproj(model)) {
        return 1;
    }

    int res = 1;
    if (is_vae) {
        mtmd::bitmap bmp(mtmd_helper_bitmap_init_from_file(ctx.get(), args[2].c_str(), false, mtmd_helper_init_opt_default()).bitmap);
        if (!bmp.ptr) {
            return 1;
        }
        const int w = (int) bmp.nx(), h = (int) bmp.ny();
        const size_t n = (size_t) w * h;
        const int n_frames = std::max(o.n_frames, 1);
        std::vector<unsigned char> inp(n * 4 * n_frames, 255), out(inp.size());
        for (size_t i = 0; i < n * n_frames; i++) {
            const size_t row = i % n / w, x = (i % w + i / n * 4) % w; // 4 pixels to the left with each frame
            std::memcpy(&inp[i * 4], bmp.data() + (row * w + x) * 3, 3);
        }
        res = mtmd_gen_image_roundtrip(ctx.get(), w, h, n_frames, inp.data(), out.data());
        if (res == 0) {
            for (int f = 0; f < n_frames; f++) {
                double err = 0.0;
                for (size_t i = f * n * 4; i < (f + 1) * n * 4; i++) {
                    const double d = i % 4 == 3 ? 0.0 : (double) inp[i] - out[i];
                    err += d * d;
                }
                std::printf("frame %d: PSNR %.2f dB over the colors of %d x %d pixels\n", f + 1, 10.0 * std::log10(255.0 * 255.0 / (err / (n * 3))), w, h);
            }
            res = write_result(args[3], w, h, n_frames, o.fps, out.data()) ? 0 : 1;
        }
    } else {
        const mtmd_gen_image_params gp = make_params();
        if (o.fps > 0 && gp.n_frames == 1) {
            std::printf("warning: --fps has no effect on a picture\n");
        }

        std::vector<mtmd::bitmap> pictures;
        auto load = [&](const std::string & path) {
            pictures.emplace_back(mtmd_helper_bitmap_init_from_file(ctx.get(), path.c_str(), false, mtmd_helper_init_opt_default()).bitmap);
            return pictures.back().ptr.get();
        };
        std::vector<const mtmd_bitmap *> refs;
        for (const auto & path : o.ref_images) {
            refs.push_back(load(path));
        }
        const mtmd_bitmap * init = o.init_img.empty() ? nullptr : load(o.init_img);
        for (const auto & picture : pictures) {
            if (!picture.ptr) {
                return 1;
            }
        }
        void (*leave)(void *) = [](void * data) { ((common_init_result_ptr *) data)->reset(); };
        const mtmd_helper_gen_image_input inp = {
            args[3].c_str(), o.negative_given ? o.negative_prompt.c_str() : nullptr, init, refs.data(), refs.size(), o.pool.empty() && !settled ? leave : nullptr, &chat,
        };
        std::string times;
        const size_t n_result = (size_t) gp.width * gp.height * 4 * gp.n_frames;
        std::vector<unsigned char> out, first;
        const std::chrono::duration<double> start = std::chrono::steady_clock::now() - t_begin;
        res = 0;
        for (int i = 0; res == 0 && i < o.n_requests; i++) {
            // from here on a server does the same for each request
            const auto t_request = std::chrono::steady_clock::now();
            if (shared && !chat) { // it left the card to the picture model
                chat = common_init_from_params(cp);
                if (!chat || !chat->context()) {
                    return 1;
                }
                lctx = chat->context();
            }
            out.assign(n_result * gp.n_batch, 0);
            res = mtmd_helper_gen_image(ctx.get(), lctx, 0, &inp, &gp, out.data());
            for (int k = 0; res == 0 && k < gp.n_batch; k++) {
                size_t n_samples = 0;
                int32_t sample_rate = 0;
                const float * sound = mtmd_gen_image_sound(ctx.get(), k, &n_samples, &sample_rate);
                res = write_result(batch_path(args.back(), k, gp.n_batch), gp.width, gp.height, gp.n_frames, o.fps, out.data() + k * n_result, sound, n_samples, sample_rate) ? 0 : 1;
            }
            char buf[32];
            snprintf(buf, sizeof(buf), " %.2f", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_request).count());
            times += buf;
            if (i == 0) {
                first = out;
            } else if (o.seed != UINT32_MAX && out != first) {
                std::printf("request %d gave another result than the first one\n", i + 1);
            }
        }
        std::printf("start %.2f s, request%s s\n", start.count(), times.c_str());
    }
    ctx.reset();
    if (!shared) {
        llama_free(lctx);
        llama_model_free(model);
    }
    return res;
}
