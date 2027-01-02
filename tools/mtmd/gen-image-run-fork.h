#pragma once

// A picture or video model with its text encoder: loaded once, it answers requests. The picture program and the server use it.

#include "mtmd-picture-mask.h"
#include "arg.h"
#include "common.h"
#include "ggml-fork-api.h"
#include "log.h"
#include "llama.h"
#include "llama-cpp.h"
#include "llama-fork.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-parts.h"
#include "mtmd-stage-card.h"
#include "../../src/llama-ext.h"

#include "subproc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

GGML_FORK_API size_t ggml_backend_pool_left_fork(ggml_backend_dev_t dev); // ggml-backend.cpp
void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams); // common.cpp
void common_dense_cache_fork(const common_params & params); // common.cpp
LLAMA_API bool llama_model_to_ram_fork(const llama_model * model); // src/llama-model.cpp
LLAMA_API bool llama_model_to_card_fork(const llama_model * model);
LLAMA_API size_t llama_pool_rest_fork(bool rest); // src/llama-moecache-fork.cpp
LLAMA_API std::string llama_pool_held_fork();

inline bool write_pam(const char * path, int w, int h, const unsigned char * rgba) {
    FILE * f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }
    std::fprintf(f, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", w, h);
    const bool ok = std::fwrite(rgba, 4, (size_t) w * h, f) == (size_t) w * h;
    return std::fclose(f) == 0 && ok;
}

// shortcut: a PNG without compression, 4 bytes a pixel; with zlib in the tree it could be a third of that
// about: how it was made, for programs that show the "parameters" of a picture
inline bool write_png(const std::string & path, int w, int h, const unsigned char * rgba, const std::string & about = "") {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; i++) {
            t[i] = i;
            for (int k = 0; k < 8; k++) {
                t[i] = t[i] & 1 ? 0xedb88320u ^ t[i] >> 1 : t[i] >> 1;
            }
        }
        return t;
    }();
    std::string file("\x89PNG\r\n\x1a\n", 8);
    auto big = [](uint32_t v) { return std::string { (char) (v >> 24), (char) (v >> 16), (char) (v >> 8), (char) v }; };
    auto chunk = [&](const std::string & name, const std::string & data) {
        uint32_t crc = 0xffffffffu;
        for (const char c : name + data) {
            crc = table[(crc ^ (uint8_t) c) & 255] ^ crc >> 8;
        }
        file += big((uint32_t) data.size()) + name + data + big(~crc);
    };
    chunk("IHDR", big(w) + big(h) + std::string("\x08\x06\0\0\0", 5));
    if (!about.empty()) { chunk("iTXt", std::string("parameters\0\0\0\0\0", 15) + about); } // UTF-8, not compressed
    std::string rows;
    for (int y = 0; y < h; y++) {
        rows += '\0'; // no filter
        rows.append((const char *) rgba + (size_t) y * w * 4, (size_t) w * 4);
    }
    std::string z = "\x78\x01";
    uint32_t a = 1, b = 0;
    for (const char c : rows) {
        a = (a + (uint8_t) c) % 65521;
        b = (b + a) % 65521;
    }
    for (size_t at = 0; at < rows.size(); at += 65535) {
        const size_t n = std::min<size_t>(65535, rows.size() - at);
        z += std::string { (char) (at + n == rows.size()), (char) n, (char) (n >> 8), (char) ~n, (char) (~n >> 8) };
        z.append(rows, at, n);
    }
    chunk("IDAT", z + big(b << 16 | a));
    chunk("IEND", "");
    std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
    f.write(file.data(), (std::streamsize) file.size());
    f.close();
    return f.good();
}

// pairs of a left and a right value, 16 bits each. A sound that is too loud becomes quieter as a whole, none of its waves is cut
// how much larger a start picture of w x h becomes, so that it keeps its shape and has as many pixels as the model makes by itself: a square one is not cut to a wide clip
inline double picture_scale(double w, double h, int usual_w, int usual_h) { return std::sqrt((double) usual_w * usual_h / (w * h)); }

// a model of sounds makes whole seconds, 1.5 of them are cut out of 2
inline size_t sound_samples(size_t n_samples, int rate, float seconds) { return seconds > 0 ? std::min(n_samples, (size_t) std::lround(seconds * rate)) : n_samples; }

inline bool write_wav(const std::string & path, const float * sound, size_t n_samples, int rate) {
    float most = 1.0f;
    for (size_t i = 0; i < 2 * n_samples; i++) { most = std::max(most, std::fabs(sound[i])); }
    std::string data;
    auto put = [&](uint32_t v, int n_bytes) { for (int i = 0; i < n_bytes; i++) { data += (char) (v >> 8 * i & 255); } };
    const uint32_t n = (uint32_t) (4 * n_samples);
    data += "RIFF"; put(36 + n, 4);
    data += "WAVEfmt "; put(16, 4); put(1, 2); put(2, 2); put((uint32_t) rate, 4); put(4 * (uint32_t) rate, 4); put(4, 2); put(16, 2);
    data += "data"; put(n, 4);
    for (size_t i = 0; i < 2 * n_samples; i++) { put((uint32_t) (int32_t) std::lround(sound[i] / most * 32767.0f), 2); }
    std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
    f.write(data.data(), (std::streamsize) data.size());
    f.close();
    return f.good();
}

inline bool write_result(const std::string & path, int w, int h, int n_frames, double fps, const unsigned char * rgba,
        const float * sound = nullptr, size_t n_samples = 0, int sample_rate = 0, const std::string & about = "", bool keep_frames = true) { // the server makes a picture of each frame
    char rate_text[32];
    std::snprintf(rate_text, sizeof(rate_text), "%.6g", fps > 0 ? fps : 24.0);
    const std::string rate = rate_text;
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".wav") == 0) {
        return sound && write_wav(path, sound, n_samples, sample_rate);
    }
    if (n_frames == 1) {
        return path.size() > 4 && path.compare(path.size() - 4, 4, ".png") == 0 ? write_png(path, w, h, rgba, about) : write_pam(path.c_str(), w, h, rgba);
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
    std::vector<std::string> cmd = { "ffmpeg", "-y", "-loglevel", "error", "-framerate", rate, "-i", frames };
    if (sound) {
        std::ofstream f(samples, std::ios::binary);
        if (!f.write((const char *) sound, (std::streamsize) (2 * n_samples * sizeof(float)))) {
            std::printf("failed to write %s\n", samples.c_str());
            return false;
        }
        cmd.insert(cmd.end(), { "-f", "f32le", "-ar", sampled, "-ac", "2", "-i", samples, "-c:a", "aac", "-b:a", "192k" });
    }
    cmd.insert(cmd.end(), { "-pix_fmt", "yuv420p", "-crf", "16", path });
    common_subproc proc;
    if (!proc.create(cmd, subprocess_option_search_user_path | subprocess_option_inherit_environment | subprocess_option_combined_stdout_stderr)) {
        std::printf("ffmpeg is not installed, the frames are in %s\n", frames.c_str());
        return true;
    }
    char line[512];
    while (std::fgets(line, sizeof(line), proc.stdout_file())) {
        std::printf("ffmpeg: %s", line);
    }
    const int code = proc.join();
    if (sound && code == 0) {
        std::remove(samples.c_str());
    }
    for (int i = 1; !keep_frames && code == 0 && i <= n_frames; i++) {
        char number[16];
        std::snprintf(number, sizeof(number), ".%04d.pam", i);
        std::remove((path + number).c_str());
    }
    std::printf("%s: %d frames, %s per second%s%s\n", path.c_str(), n_frames, rate.c_str(), sound ? ", with sound" : "", code == 0 ? "" : ", ffmpeg FAILED");
    return code == 0;
}

// a side of a picture as a model takes it: the nearest multiple of step
inline int picture_side(double side, int step) { return std::max(1, (int) std::lround(side / step)) * step; }

struct gen_image_options {
    bool use_cpu    = false;
    int  width      = 0; // 0 = not given, as for all numbers here
    int  height     = 0;
    int  n_frames   = 0;
    float seconds   = 0; // of music, a sound or a clip
    int  n_batch    = 0;
    int  n_requests = 1; // of the picture program
    int  n_steps    = 0;
    int  fps        = 0;
    int  scale      = 0; // of an upscaler that can do several
    float cfg_scale  = -1.0f;
    float flow_shift = 0.0f;
    float eta        = -1.0f;
    float strength   = -1.0f;
    uint32_t    seed      = 0; // UINT32_MAX (-1): a random one
    bool        std_noise = false;
    std::string prompt, out; // of the program
    std::string sampler, schedule, init_img, end_img, pool, models, loras; // loras: a comma before each one
    std::string negative_prompt;
    bool        negative_given = false;
    std::vector<float>       sigmas;
    std::vector<std::string> ref_images;
    std::string mask; // what of the picture is drawn anew: a file, white = anew, a box "left,top,right,bottom", or "auto": what an edit changed
    std::vector<std::string> images; // --image: the model decides what they are to it (place_images)
    size_t ref_room = 0; // of a server: input pictures of 2048 x 2048 that the text context has room for
};

struct gen_image_run {
    gen_image_options o;
    std::string media, text; // files of the model, and of its text encoder (empty: it is in those of the model)

    struct drop_t { ~drop_t() { mtmd_ahead_drop(); } } drop; // a start that failed before the model took the weights read ahead
    common_init_result_ptr chat;
    common_params cp;
    bool beside = false; // the text model keeps its place on the card over the requests
    bool away   = false; // its weights wait in RAM
    llama_context_ptr own; // of the text model without a chat
    llama_model_ptr vocab; // of the text encoder, the mmproj reads it
    mtmd::context_ptr ctx;
    bool shared = false; // the text model is that of chat
    llama_model   * model = nullptr;
    llama_context * lctx  = nullptr;

    // the text model is on the card with a context, wherever it was
    bool text_on_card() {
        if (!o.pool.empty() || (chat && !away && own)) { return true; }
        own.reset();
        if (!chat) {
            chat = common_init_from_params(cp, /* model_only */ true);
            if (!chat || !chat->model()) { return false; }
        } else if (away && !llama_model_to_card_fork(chat->model())) {
            LOG_ERR("%s: the card has no room for the text encoder any more\n", __func__);
            return false;
        }
        away = false;
        llama_context_params p = common_context_params_to_llama(cp);
        for (own.reset(llama_init_from_model(chat->model(), p)); !own && p.n_ubatch > 128; own.reset(llama_init_from_model(chat->model(), p))) {
            p.n_ubatch = p.n_ubatch / 2 / 32 * 32; // a small card: the same prompt in more passes
            if (p.embeddings) { p.n_batch = p.n_ubatch; }
        }
        model = chat->model();
        lctx  = own.get();
        return own != nullptr;
    }

    // the picture model needs the card: the text model stays loaded, in RAM. Only when RAM is short too it goes
    void text_to_ram() {
        own.reset();
        lctx = nullptr;
        away = llama_model_to_ram_fork(chat->model());
        if (!away) {
            chat.reset();
            model = nullptr;
        }
    }

    bool rests = false;
    // the model waits: its memory on the card goes to the others, all but what the program itself needs. Bytes
    size_t rest() {
        if (rests) { return 0; }
        rests = true;
        mtmd_gen_rest(ctx.get());
        if (chat && !away) { text_to_ram(); }
        return llama_pool_rest_fork(true);
    }
    void wake() {
        if (std::exchange(rests, false)) { llama_pool_rest_fork(false); }
    }

    gen_image_run() = default;
    gen_image_run(const gen_image_run &) = delete;
    ~gen_image_run() {
        ctx.reset();
        if (!shared) {
            llama_free(lctx);
            llama_model_free(model);
        }
    }

    bool load_mmproj(const llama_model * text_model) {
        mtmd_context_params params = mtmd_context_params_default();
        params.use_gpu   = !o.use_cpu;
        params.n_threads = 16;
        ctx.reset(mtmd_init_from_file(media.c_str(), text_model, params));
        if (!ctx || !mtmd_support_gen_image(ctx.get())) {
            std::printf("%s has no picture generation model\n", media.c_str());
            return false;
        }
        return true;
    }

    // how the name of a result begins and ends
    std::pair<const char *, const char *> file_kind(int n_frames) const {
        return mtmd_support_gen_music(ctx.get()) ? std::pair<const char *, const char *>{ "sound-", ".wav" } : n_frames > 1 ? std::pair<const char *, const char *>{ "clip-", ".mp4" } : std::pair<const char *, const char *>{ "picture-", ".png" };
    }

    // changes a picture as the prompt says. The others take one to start from (mtmd_helper_gen_image)
    bool edits() const {
        if (mtmd_gen_image_takes_refs(ctx.get())) { return o.strength < 0; } // with a strength it starts from the picture
        return !mtmd_support_gen_video(ctx.get()) && mtmd_gen_image_reads_layers(ctx.get()) == 0 && !mtmd_gen_image_has_text_encoder(ctx.get()) && mtmd_support_vision(ctx.get());
    }

    std::string warning; // for who asked, beside what was made

    // --image means the same for every model: one that edits changes them, one whose clips have a given last frame goes from the first to the last one, the others start from the first one. Before make_params: an edited picture keeps its size,
    // one with a mask too
    void place_images() {
        if (!o.images.empty() && !edits()) {
            if (o.images.size() > 1 && o.end_img.empty() && mtmd_gen_video_takes_end(ctx.get())) { o.end_img = o.images.back(); }
            const size_t n_used = o.end_img.empty() ? 1 : 2;
            if (o.images.size() > n_used) {
                warning = "this model uses only " + std::string(n_used == 1 ? "the first" : "the first and the last") + " of the " + std::to_string(o.images.size()) + " pictures";
                LOG_WRN("%s\n", warning.c_str());
            }
            o.images.resize(1);
        }
        const std::string first = !o.images.empty() ? o.images[0] : !o.ref_images.empty() ? o.ref_images[0] : o.init_img;
        if (!o.mask.empty() && first.empty())                       { throw std::invalid_argument("a mask needs the picture that it belongs to"); }
        if (!o.mask.empty() && mtmd_support_gen_video(ctx.get()))   { throw std::invalid_argument("a mask is for pictures, this model makes clips"); }
        if (o.mask == "auto" && !edits())                           { throw std::invalid_argument("--mask auto needs a model that edits pictures: it keeps what the edit did not change"); }
        if (edits()) {
            o.ref_images.insert(o.ref_images.begin(), o.images.begin(), o.images.end());
        } else if (!o.images.empty() && o.init_img.empty()) {
            o.init_img = o.images[0];
        }
        if (!first.empty() && (!o.images.empty() || !o.mask.empty()) && o.width <= 0 && o.height <= 0) {
            const mtmd::bitmap picture(mtmd_helper_bitmap_init_from_file(ctx.get(), first.c_str(), false, mtmd_helper_init_opt_default()).bitmap);
            if (!picture.ptr) { throw std::runtime_error("the picture " + first + " cannot be read"); }
            const auto usual = mtmd_gen_image_params_default(ctx.get()); // a model that does not edit makes good pictures of about its own size alone
            const double w = mtmd_bitmap_get_nx(picture.ptr.get()), h = mtmd_bitmap_get_ny(picture.ptr.get());
            const double own = picture_scale(w, h, usual.width, usual.height), scale = edits() ? std::min(1.0, 2048 / std::max(w, h)) : o.mask.empty() ? own : std::min(1.0, own);
            const int step = mtmd_gen_image_size_multiple(ctx.get());
            o.width  = picture_side(w * scale, step);
            o.height = picture_side(h * scale, step);
        }
        if (!o.mask.empty() && o.init_img.empty() && o.mask != "auto") { o.init_img = first; }
        if (!o.mask.empty() && o.strength < 0) { o.strength = 1.0f; } // nothing of what was there shows through
        if (!o.images.empty()) { LOG_INF("%s %s\n", edits() ? "changes" : "starts from", o.images[0].c_str()); }
        o.images.clear();
    }

    picture_mask mask; // of the last picture, for a program that shows it

    mtmd_gen_image_params make_params() const {
        mtmd_gen_image_params gp = mtmd_gen_image_params_default(ctx.get());
        const int step = mtmd_gen_image_size_multiple(ctx.get());
        gp.width      = o.width    > 0 ? picture_side(o.width,  step) : gp.width;
        gp.height     = o.height   > 0 ? picture_side(o.height, step) : gp.height;
        if ((o.width > 0 && gp.width != o.width) || (o.height > 0 && gp.height != o.height)) { LOG_WRN("size %d x %d: this model takes multiples of %d, so it becomes %d x %d\n", o.width, o.height, step, gp.width, gp.height); }
        gp.n_frames   = o.n_frames > 0 ? o.n_frames : o.seconds > 0 && mtmd_support_gen_video(ctx.get()) ? mtmd_gen_video_frames(ctx.get(), o.seconds, o.fps > 0 ? o.fps : mtmd_gen_video_fps(ctx.get())) : gp.n_frames;
        if (mtmd_support_gen_music(ctx.get())) {
            gp = mtmd_gen_image_params_default(ctx.get()); // sizes and frames of pictures mean nothing to it
            gp.n_frames = o.seconds > 0 ? mtmd_gen_music_frames((int) std::ceil(o.seconds)) : gp.n_frames;
        }
        if (mtmd_gen_object_told(ctx.get())) {
            gp = mtmd_gen_image_params_default(ctx.get());
            gp.n_frames = o.n_frames > 0 ? o.n_frames : o.seconds > 0 ? (int) std::lround(o.seconds * 30) : gp.n_frames;
        }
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
    }

    bool start() {
        // all of the card is one pool, made before anything loads: the text encoder, the network and the decoder take their places in it in turn
        for (const char * key : { "pool-first", "pool-tail" }) {
            if (!llama_moe_get_opt(key)) {
                llama_moe_set_opt(key, "1");
            }
        }

        // the weights of the picture model come into RAM while the text encoder and the pool start
            if (!o.use_cpu) {
            std::error_code ec;
            const size_t n_text = text.empty() ? 0 : std::filesystem::file_size(std::filesystem::u8path(o.pool.empty() ? text : o.pool), ec);
            const size_t ram = llama_get_memory_available(), taken = (size_t(4) << 30) + n_text;
            if (!ec && ram > taken) { // the margin of the system, and the text encoder in RAM
                mtmd_ahead_start(media, ram - taken, n_text);
            }
        }

        // as in the server: the first pass of a chat model makes the pool, the picture model is loaded after it
        // without a chat model the text encoder is loaded in the same way, as much of it on the card as fits, and leaves when it has read the prompt
        const bool own_text = text.empty(); // Stable Diffusion: the text encoder is in its file
        if (own_text) {
            common_init();
            if (const char * level = std::getenv("LLAMA_ARG_LOG_VERBOSITY")) { // read with the arguments of a text model, which this run has not
                common_log_set_verbosity_thold(std::atoi(level));
            }
            mtmd_helper_log_set(common_log_default_callback, nullptr);
            if (!load_mmproj(nullptr)) {
                return false;
            }
            if (mtmd_gen_image_upscale_factor(ctx.get()) > 1 || mtmd_support_gen_object(ctx.get())) { // they read a picture alone
                return true;
            }
            if (!mtmd_gen_image_has_text_encoder(ctx.get())) {
                std::printf("%s needs a text encoder: -m text.gguf,%s\n", media.c_str(), media.c_str());
                return false;
            }
            if (!o.use_cpu) {
                const mtmd_gen_image_params gp = make_params();
                mtmd_gen_image_prepare(ctx.get(), &gp);
                mtmd_helper_gen_image_settle(ctx.get(), nullptr, 0, &gp);
            }
        } else {
            std::vector<std::string> cargs = { "llama", "-m", o.pool.empty() ? text : o.pool, "-c", std::to_string(2048 + 4096 * (o.ref_images.size() + o.images.size())), "-np", "1" };
            std::vector<char *> cargv;
            for (auto & a : cargs) {
                cargv.push_back(a.data());
            }
            common_init();
            if (!common_params_parse((int) cargv.size(), cargv.data(), cp, LLAMA_EXAMPLE_MTMD)) {
                return false;
            }
            mtmd_helper_log_set(common_log_default_callback, nullptr);
            size_t room = 0;
            if (o.pool.empty()) {
                llama_moe_set_opt("media-start", "1");
                if (!llama_moe_get_opt("start-probes")) {
                    llama_moe_set_opt("start-probes", "0");
                }
                // the encoder reads one prompt: one card is enough, and the timing of both cards for its own split took 11 s of a 36 s picture.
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
                common_dense_cache_fork(cp); // with the converted weights of an earlier start the size below is the one on the card: 11.9 GiB, not the file's 22.2 (LTX 2.5)
                vocab.reset(llama_model_load_from_file(text.c_str(), vp));
            }
            if (vocab && !o.use_cpu) {
                // the one-time work belongs to the start, and the cards are free for it only before the encoder comes
                if (!load_mmproj(vocab.get())) {
                    return false;
                }
                const mtmd_gen_image_params gp = make_params();
                mtmd_gen_image_prepare(ctx.get(), &gp);
                if (edits()) { cp.n_ctx += 4096 * o.ref_room; }
            }
            if (o.pool.empty() && !cp.devices.empty()) {
                // the vocabulary's load has opened the pool. What the card has beside it is CUDA's: counted as room, 5757 MiB of weights were sent into 5636 (6 GB card)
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
                // took 2.7 s (UMT5 XXL, 2 and 4 GB cards)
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
            if (o.pool.empty()) {
                if (!text_on_card()) { return false; }
            } else {
                chat = common_init_from_params(cp);
                if (!chat || !chat->context()) { return false; }
            }
            const char * way = llama_moe_get_opt("media-text"); // ram: it leaves in each request, turns: never when the stages can run beside it. Else the same as turns
            if (vocab && !o.use_cpu && !(way && !strcmp(way, "ram"))) {
                const mtmd_gen_image_params gp = make_params();
                beside = mtmd_helper_gen_image_settle(ctx.get(), lctx, 0, &gp) || mtmd_gen_image_takes_turns(ctx.get());
            }
            if (vocab) {
                LOG_INF("%s: DECISION media_text: the text encoder %s\n", __func__, beside ? "stays on the card" : "waits in RAM while the picture model computes");
            }
        }
        shared = chat && (o.pool.empty() || o.pool == text); // one model for both

        if (!own) {
            model = shared ? chat->model()   : nullptr;
            lctx  = shared ? chat->context() : nullptr;
        }
        if (!shared && !own_text) {
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t no_devices[] = { nullptr };
            mp.devices = no_devices; // the pool has the card, an encoder of its own runs on the CPU
            model = llama_model_load_from_file(text.c_str(), mp);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 2048 + 4096 * (o.ref_images.size() + o.images.size()); // a picture takes one token per 32 x 32 pixels
            if (model && llama_model_has_encoder(model)) {
                cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
                cp.embeddings   = true;
                cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
            }
            lctx = model ? llama_init_from_model(model, cp) : nullptr;
            if (!lctx) {
                return false;
            }
        }

        if (!ctx && !load_mmproj(model)) {
            return false;
        }
        return true;
    }

    // a figure that moves as the prompt says, path: the .glb
    bool tell(const std::string & prompt, const std::string & path, const std::function<bool(int, int)> & step) {
        mtmd_gen_image_params gp = make_params();
        gp.step_callback = [](int32_t i, int32_t n, void * data) { return (*(const std::function<bool(int, int)> *) data)(i, n); };
        gp.step_callback_user_data = (void *) &step;
        void (*leave)(void *) = [](void * data) { ((gen_image_run *) data)->text_to_ram(); };
        if (shared && !text_on_card()) { return false; }
        mtmd_helper_gen_image_input inp = {};
        inp.prompt            = prompt.c_str();
        inp.encoded           = own && !beside ? leave : nullptr;
        inp.encoded_user_data = this;
        return mtmd_helper_gen_object_tell(ctx.get(), lctx, 0, &inp, &gp, path.c_str()) == 0;
    }

    // out: the pictures or frames, one after the other, 4 bytes a pixel
    // step: of how many, false ends it
    bool make(const std::string & prompt, std::vector<unsigned char> & out, const std::function<bool(int, int)> & step = nullptr) {
        mtmd_gen_image_params gp = make_params();
        if (step) {
            gp.step_callback = [](int32_t i, int32_t n, void * data) { return (*(const std::function<bool(int, int)> *) data)(i, n); };
            gp.step_callback_user_data = (void *) &step;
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
        const mtmd_bitmap * last = o.end_img.empty() ? nullptr : load(o.end_img);
        for (const auto & picture : pictures) {
            if (!picture.ptr) {
                return false;
            }
        }
        mtmd::bitmap original; // of the size of the result
        mask.clear();
        const bool changed = o.mask == "auto";
        if (!o.mask.empty()) {
            original.ptr.reset(mtmd_gen_image_fit(changed ? refs.at(0) : init, gp.width, gp.height, true));
            mask = picture_mask_box(o.mask, gp.width, gp.height);
            if (!changed && mask.empty()) {
                const mtmd::bitmap file(mtmd_helper_bitmap_init_from_file(ctx.get(), o.mask.c_str(), false, mtmd_helper_init_opt_default()).bitmap);
                if (!file.ptr) { throw std::invalid_argument("the mask " + o.mask + " is no picture and no box left,top,right,bottom in the picture"); }
                const mtmd::bitmap fit(mtmd_gen_image_fit(file.ptr.get(), gp.width, gp.height, true));
                if (!fit.ptr) { throw std::invalid_argument("the mask " + o.mask + " cannot be used"); }
                const unsigned char * d = mtmd_bitmap_get_data(fit.ptr.get());
                for (size_t i = 0; i < (size_t) gp.width * gp.height; i++) { mask.push_back(d[i * 3] + d[i * 3 + 1] + d[i * 3 + 2] > 3 * 127 ? 255 : 0); }
            }
            if (!original.ptr) { return false; }
            if (!changed && std::none_of(mask.begin(), mask.end(), [](uint8_t v) { return v != 0; })) { throw std::invalid_argument("the mask is black: white is what is drawn anew"); }
        }
        void (*leave)(void *) = [](void * data) { ((gen_image_run *) data)->text_to_ram(); };
        if (shared && !text_on_card()) { return false; }
        const mtmd_helper_gen_image_input inp = {
            prompt.c_str(), o.negative_given ? o.negative_prompt.c_str() : nullptr, init, refs.data(), refs.size(), own && !beside ? leave : nullptr, this, mask.empty() ? nullptr : mask.data(), last,
        };
        out.assign((size_t) gp.width * gp.height * 4 * gp.n_frames * gp.n_batch, 0);
        if (mtmd_helper_gen_image(ctx.get(), lctx, 0, &inp, &gp, out.data()) != 0) { return false; }
        for (int b = 0; original.ptr && b < gp.n_batch; b++) {
            unsigned char * rgba = &out[(size_t) b * gp.width * gp.height * 4];
            if (changed) { mask = picture_mask_changed(rgba, mtmd_bitmap_get_data(original.ptr.get()), gp.width, gp.height); }
            if (mask.empty()) { LOG_WRN("the edit changed all of the picture or nothing: it stays as the model made it\n"); continue; }
            picture_mask_apply(rgba, mtmd_bitmap_get_data(original.ptr.get()), mask, gp.width, gp.height, 16);
        }
        return true;
    }
};
