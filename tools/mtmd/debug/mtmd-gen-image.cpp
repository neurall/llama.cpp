#include "../../server/server-step-fork.h"
#include "../gen-image-run-fork.h"
#include "../upscale-file-fork.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <regex>
#include <stdexcept>

// Pictures and clips of llama-cli (-m with the files of a picture or video model, -p, -o), and llama-mtmd-gen-image, which tests the parts by hand
// writes pictures as PAM (RGBA) or PNG by the name of <out>; a video model writes <out> with ffmpeg, or its frames <out>.0001.pam and so on when that is not installed
// vae with --video-frames moves the picture a little from frame to frame

using options = gen_image_options;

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

// the level of the log in this process and in the text model's arguments
static void set_log_level(const char * level) {
#ifdef _WIN32
    _putenv_s("LLAMA_ARG_LOG_VERBOSITY", level);
#else
    setenv("LLAMA_ARG_LOG_VERBOSITY", level, 1);
#endif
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

static void add_network(options & o, const char * key, const std::string & file) {
    llama_moe_set_opt(key, file.c_str());
    o.models += (o.models.empty() ? "" : ",") + file;
}

static void add_loras(options & o, const char * key, const std::string & list) {
    static const std::regex strength(":[-+]?[0-9]*\\.?[0-9]+$");
    const char * before = llama_moe_get_opt(key);
    std::string all = before ? before : "";
    for (const auto & item : string_split<std::string>(list, ',')) { all += (all.empty() ? "" : ",") + std::regex_replace(item, strength, ""); }
    llama_moe_set_opt(key, all.c_str());
    o.loras += "," + list;
}

static const std::vector<option> & all_options() {
    static const std::vector<option> res = {
        { "-v", "--verbose",         nullptr,   "show the log",                                              [](options &, const std::string &)     { set_log_level("5"); } },
        { "",   "--cpu",             nullptr,   "run the picture model on the CPU",                          [](options & o, const std::string &)   { o.use_cpu = true; } },
        { "-p", "--prompt",          "TEXT",    "what the picture or clip shows",                            [](options & o, const std::string & v) { o.prompt = v; } },
        { "-o", "--output",          "FILE",    "picture (png) or clip (mp4) to write; default: picture-DATE-TIME.png or clip-DATE-TIME.mp4", [](options & o, const std::string & v) { o.out = v; } },
        { "-m", "--model",           "A,B,...", "all files of the model in any order: text encoder, network, VAE. Of two networks (high noise, low noise) one is enough, the other one is found by its name", [](options & o, const std::string & v) {
            o.models = v;
            for (const char * key : { "model-high", "model-low" }) { if (const char * f = llama_moe_get_opt(key); f && *f) { o.models += "," + std::string(f); } } // -mh and -ml may stand in front
        } },
        { "",   "--lora",            "A,B,...", "LoRAs (safetensors or GGUF, the ending may be left out), mixed into the weights while these are read; of two files for high and low noise one is enough. Too weak in a small packed network: --moe lora-bits=8 (or 16) keeps the weights it changes in 8 (16) bits, slower and with more memory", [](options & o, const std::string & v) { o.loras += "," + v; } },
        { "-lora-s", "--lora-scaled", "A:S,...", "the same with a strength for each",                          [](options & o, const std::string & v) { o.loras += "," + v; } },
        { "",   "-mh",               "FILE",    "the network for high noise of a clip model that has two (Wan 2.2 14B), whatever its name says", [](options & o, const std::string & v) { add_network(o, "model-high", v); } },
        { "",   "-ml",               "FILE",    "the one for low noise",                                     [](options & o, const std::string & v) { add_network(o, "model-low", v); } },
        { "",   "-lorah",            "A[:S],...", "LoRAs for the network for high noise alone, whatever their names say; S: strength", [](options & o, const std::string & v) { add_loras(o, "lora-high", v); } },
        { "",   "-loral",            "A[:S],...", "the same for low noise",                                  [](options & o, const std::string & v) { add_loras(o, "lora-low", v); } },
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
        { "-s", "--seed",            "N",       "default: 0, -1 = random",                                           [](options & o, const std::string & v) { o.seed = (uint32_t) parse_number(v, 0, UINT32_MAX - 1.0); } },
        { "",   "--rng",             "NAME",    "cuda, std_default; default: cuda",                          [](options & o, const std::string & v) {
            if (v != "cuda" && v != "std_default") {
                throw std::runtime_error("unknown generator '" + v + "', known are: cuda, std_default");
            }
            o.std_noise = v == "std_default";
        } },
        { "-img", "--image",           "FILE",    "picture for the model: one that edits changes it as the prompt says, the others start from it (a video: its first frame). Can be given several times", [](options & o, const std::string & v) { o.images.push_back(v); } },
        { "",   "--mask",            "M",       "what of the --image is drawn anew, the rest stays exactly: a picture (white = anew), a box left,top,right,bottom in pixels or %, or auto: what an edit changed", [](options & o, const std::string & v) { o.mask = v; } },
        { "-i", "--init-img",        "FILE",    "picture to start from, for a video its first frame. For an upscaler the picture or clip to make larger", [](options & o, const std::string & v) { o.init_img = v; } },
        { "",   "--strength",        "F",       "how far the picture to start from is changed, 0 to 1; default: 0.75", [](options & o, const std::string & v) { o.strength = (float) parse_number(v, 0, 1); } },
        { "-r", "--ref-image",       "FILE",    "picture to edit, can be given several times. Needs the vision file (mmproj) of the text encoder in -m",               [](options & o, const std::string & v) { o.ref_images.push_back(v); } },
        { "-f", "--video-frames",    "N",       "4 * n + 1 frames of a video, LTX 8 * n + 1, MiniMax H3 17 * n + 5",                 [](options & o, const std::string & v) { o.n_frames = parse_int(v, 1, 100001); } },
        { "",   "--seconds",         "N",       "length of a piece of music, up to 600; default: 60. Its prompt is a description, then the lyrics from the first line that begins with [, as in [Verse 1]", [](options & o, const std::string & v) { o.seconds = parse_int(v, 1, 600); } },
        { "",   "--fps",             "N",       "frames per second of a video; default: 24",                 [](options & o, const std::string & v) { o.fps = parse_int(v, 1, 1000); } },
        { "",   "--scale",           "N",       "Kandinsky ImageSR: 2 or 4 times larger, default: 2. How much it draws anew: --strength, default: 0.5", [](options & o, const std::string & v) { o.scale = parse_int(v, 2, 4); } },
        { "",   "--requests",        "N",       "the whole request so many times in one start, each timed: what a server's later requests take", [](options & o, const std::string & v) { o.n_requests = parse_int(v, 1, 100); } },
        { "-b", "--batch-count",     "N",       "results to make, each with the next seed",                  [](options & o, const std::string & v) { o.n_batch = parse_int(v, 1, 1000); } },
    };
    return res;
}

static void print_usage(const char * program) {
    std::printf("usage: %s -m <files> [options] -p <prompt> [-o <out>]\n"
                "       %s [options] gen <mmproj> <text model> <prompt> <out>\n"
                "       %s [options] gen <mmproj> <text model> <prompt> <width> <height> <steps, 0 = default> <seed> <out>\n"
                "       %s [options] vae <mmproj> <picture> <out>\n"
                "       %s -m <network>,<VAE of an upscaler> -i <picture or clip> [-o <out>]\n"
                "       %s -m <files of a 3D model> -i <picture> [-o <out.glb>]\n", program, program, program, program, program, program);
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

int llama_pictures(int argc, char ** argv); // tools/cli/cli.cpp

int llama_pictures(int argc, char ** argv) {
    const auto t_begin = std::chrono::steady_clock::now();
    options o;
    std::vector<std::string> args;
    bool is_vae = false, is_up = false, is_gen = false;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string said = argv[i], full = said == "-seed" ? "--seed" : chat_short_option(said), arg = picture_flag_fields().count(full) || said == "-seed" ? full : said; // -w 512, -gscale 3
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
        if (!o.prompt.empty() && args.empty()) {
            args = { "gen", o.prompt, o.out };
        }
        const std::vector<std::string> given_in = !o.init_img.empty() ? std::vector<std::string>{ o.init_img } : o.images;
        if (!o.models.empty() && args.empty() && given_in.size() == 1) { // a picture and no prompt: an upscaler makes it larger, a 3D model an object of it
            args = { "upscale", o.models, given_in[0], o.out };
        }
        if (!o.models.empty() && args.size() == 3 && args[0] == "gen") {
            const auto given = mtmd_models_sort(o.models + o.loras);
            if (given.media.empty() || (given.text.empty() && !given.own_text && given.n_media > 1)) { // one file may have its own text encoder
                throw std::runtime_error("-m needs a text encoder and a picture or video model: " + o.models);
            }
            args.insert(args.begin() + 1, { given.media, given.text });
        }
        is_vae = args.size() == 4 && args[0] == "vae";
        is_up  = args.size() == 4 && args[0] == "upscale";
        is_gen = (args.size() == 5 || args.size() == 9) && args[0] == "gen";
        if (!is_vae && !is_up && !is_gen) {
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
    if (!std::getenv("LLAMA_ARG_LOG_VERBOSITY")) {
        set_log_level("1"); // errors
    }
    const int  level = std::atoi(std::getenv("LLAMA_ARG_LOG_VERBOSITY"));
    const bool quiet = level < LOG_LEVEL_WARN;
    common_log_set_verbosity_thold(level);
    mtmd_helper_log_set(common_log_default_callback, nullptr);
    llama_log_set(common_log_default_callback, nullptr); // of ggml too
    ggml_backend_load_all();
    gen_image_run run;
    run.o     = o;
    run.media = args[1];
    run.text  = is_gen ? args[2] : "";
    if (is_vae || is_up ? !run.load_mmproj(nullptr) : !run.start()) {
        return 1;
    }
    auto & ctx = run.ctx;

    int res = 1;
    if (is_up) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool object = mtmd_support_gen_object(ctx.get());
        if (object && args[3].empty()) {
            const std::string name = args[2].substr(args[2].find_last_of("/\\") + 1);
            args[3] = name.substr(0, name.size() - upscale_ending(name).size()) + (mtmd_gen_object_cuts_only(ctx.get()) ? "-cut.png" : ".glb");
        }
        const std::string error = object ? object_file(ctx.get(), args[2], args[3], o.seed == UINT32_MAX ? 42 : o.seed, [&](const std::string & part) {
            std::printf("%s, %.1f s\n", part.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
            return true;
        }) : upscale_file(ctx.get(), args[2], [&](bool clip) {
            if (args[3].empty()) {
                const std::string name = args[2].substr(args[2].find_last_of("/\\") + 1), end = upscale_ending(name);
                args[3] = name.substr(0, name.size() - end.size()) + "-" + std::to_string(mtmd_gen_image_upscale_factor(ctx.get())) + "x" + (clip ? ".mp4" : ".png");
            }
            return args[3];
        }, o.seed == UINT32_MAX ? 42 : o.seed, o.scale, o.strength, [&](int n, int all) {
            if (all != 1) { std::printf("%d of %s frames, %.1f s\n", n, all > 0 ? std::to_string(all).c_str() : "?", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); std::fflush(stdout); }
            return true;
        });
        if (error.empty() && object) {
            std::printf("%s\nstart %.2f s, request %.2f s\n", args[3].c_str(), std::chrono::duration<double>(t0 - t_begin).count(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        } else if (error.empty()) {
            std::printf("%s: %d times larger, %.2f s\n", args[3].c_str(), mtmd_gen_image_upscale_factor(ctx.get()), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        } else {
            std::printf("%s\n", error.c_str());
        }
        res = error.empty() ? 0 : 1;
    } else if (is_vae) {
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
        run.place_images();
        const mtmd_gen_image_params gp = run.make_params();
        if (o.fps > 0 && gp.n_frames == 1) {
            std::printf("warning: --fps has no effect on a picture\n");
        }

        if (args.back().empty()) {
            char when[32];
            const std::time_t now = std::time(nullptr);
            std::strftime(when, sizeof(when), "%Y%m%d-%H%M%S", std::localtime(&now));
            args.back() = run.file_kind(gp.n_frames).first + std::string(when) + run.file_kind(gp.n_frames).second;
        }

        std::string times;
        const size_t n_result = (size_t) gp.width * gp.height * 4 * gp.n_frames;
        std::vector<unsigned char> out, first;
        const std::chrono::duration<double> start = std::chrono::steady_clock::now() - t_begin;
        res = 0;
        for (int i = 0; res == 0 && i < o.n_requests; i++) {
            // from here on a server does the same for each request
            const auto t_request = std::chrono::steady_clock::now();
            const std::function<bool(int, int)> say_step = [](int step, int n_steps) {
                std::printf("step %d of %d\n", step + 1, n_steps);
                std::fflush(stdout);
                return true;
            };
            res = run.make(args[3], out, quiet ? say_step : nullptr) ? 0 : 1; // the log has the steps with their times
            for (int k = 0; res == 0 && k < gp.n_batch; k++) {
                size_t n_samples = 0;
                int32_t sample_rate = 0;
                const float * sound = mtmd_gen_image_sound(ctx.get(), k, &n_samples, &sample_rate);
                res = write_result(batch_path(args.back(), k, gp.n_batch), gp.width, gp.height, gp.n_frames, o.fps > 0 ? o.fps : mtmd_gen_video_fps(ctx.get()), out.data() + k * n_result, sound, n_samples, sample_rate, "", false) ? 0 : 1;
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
        if (res == 0) {
            for (int k = 0; k < gp.n_batch; k++) {
                std::printf("%s\n", batch_path(args.back(), k, gp.n_batch).c_str());
            }
        }
        std::printf("start %.2f s, request%s s\n", start.count(), times.c_str());
    }
    return res;
}

#ifndef LLAMA_PART_OF_CLI
int main(int argc, char ** argv) {
    return llama_pictures(argc, argv);
}
#endif
