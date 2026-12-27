#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include "sheredom/subprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// INTERNAL TOOL FOR DEBUGGING PURPOSES ONLY
// writes pictures as PAM (RGBA); -c runs the picture model on the CPU, -n takes the noise of the C++ library, each -i gives a picture to edit
// a video model writes <out>.0001.pam and so on, and <out> with ffmpeg when that is installed; -i gives its first frame
// -f frames, -r frames per second, -g guidance scale, -s schedule, -S flow shift; steps 0 = the default of the model
// vae with -f moves the picture a little from frame to frame

static bool write_pam(const char * path, int w, int h, const unsigned char * rgba) {
    FILE * f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }
    std::fprintf(f, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", w, h);
    const bool ok = std::fwrite(rgba, 4, (size_t) w * h, f) == (size_t) w * h;
    return std::fclose(f) == 0 && ok;
}

static bool write_result(const std::string & path, int w, int h, int n_frames, const char * fps, const std::vector<unsigned char> & rgba) {
    if (n_frames == 1) {
        return write_pam(path.c_str(), w, h, rgba.data());
    }
    for (int i = 0; i < n_frames; i++) {
        char number[16];
        std::snprintf(number, sizeof(number), ".%04d.pam", i + 1);
        if (!write_pam((path + number).c_str(), w, h, rgba.data() + (size_t) i * w * h * 4)) {
            return false;
        }
    }
    const std::string frames = path + ".%04d.pam";
    const char * cmd[] = { "ffmpeg", "-y", "-loglevel", "error", "-framerate", fps, "-i", frames.c_str(), "-pix_fmt", "yuv420p", "-crf", "16", path.c_str(), nullptr };
    subprocess_s proc;
    int code = 1;
    if (subprocess_create(cmd, subprocess_option_search_user_path | subprocess_option_inherit_environment | subprocess_option_combined_stdout_stderr, &proc) != 0) {
        std::printf("ffmpeg is not installed, the frames are in %s\n", frames.c_str());
        return true;
    }
    char line[512];
    while (std::fgets(line, sizeof(line), subprocess_stdout(&proc))) {
        std::printf("ffmpeg: %s", line);
    }
    subprocess_join(&proc, &code);
    subprocess_destroy(&proc);
    std::printf("%s: %d frames, %s per second%s\n", path.c_str(), n_frames, fps, code == 0 ? "" : ", ffmpeg FAILED");
    return code == 0;
}

int main(int argc, char ** argv) {
    bool use_cpu   = false;
    bool std_noise = false;
    std::vector<std::string> inputs;
    int          n_frames   = 0;
    const char * fps        = "24";
    float        cfg_scale  = 0.0f;
    const char * schedule   = nullptr;
    float        flow_shift = 0.0f;
    int  i_arg     = 1;
    for (; i_arg < argc && argv[i_arg][0] == '-'; i_arg++) {
        use_cpu   |= std::strcmp(argv[i_arg], "-c") == 0;
        std_noise |= std::strcmp(argv[i_arg], "-n") == 0;
        if (argv[i_arg][1] == '\0' || !std::strchr("ifrgsS", argv[i_arg][1]) || i_arg + 1 >= argc) {
            continue;
        }
        const char   opt = argv[i_arg][1];
        const char * val = argv[++i_arg];
        switch (opt) {
            case 'i': inputs.push_back(val);               break;
            case 'f': n_frames   = std::atoi(val);         break;
            case 'r': fps        = val;                    break;
            case 'g': cfg_scale  = (float) std::atof(val); break;
            case 's': schedule   = val;                    break;
            case 'S': flow_shift = (float) std::atof(val); break;
        }
    }
    std::vector<std::string> args(argv + i_arg, argv + argc);
    const bool is_vae = args.size() == 4 && args[0] == "vae";
    const bool is_gen = args.size() == 9 && args[0] == "gen";
    if (!is_vae && !is_gen) {
        std::printf("usage: %s [-c] [-f <frames>] vae <mmproj> <picture> <out>\n"
                    "       %s [-c] [-n] [-i <picture>]... [-f <frames>] [-r <fps>] [-g <cfg>] [-s <schedule>] [-S <shift>] gen <mmproj> <text model> <prompt> <width> <height> <steps> <seed> <out>\n", argv[0], argv[0]);
        return 1;
    }
    ggml_backend_load_all();

    llama_model   * model = nullptr;
    llama_context * lctx  = nullptr;
    if (is_gen) {
        llama_model_params mp = llama_model_default_params();
        model = llama_model_load_from_file(args[2].c_str(), mp);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 2048 + 4096 * inputs.size(); // a picture takes one token per 32 x 32 pixels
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

    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu   = !use_cpu;
    params.n_threads = 16;
    mtmd::context_ptr ctx(mtmd_init_from_file(args[1].c_str(), model, params));
    if (!ctx || !mtmd_support_gen_image(ctx.get())) {
        std::printf("%s has no picture generation model\n", args[1].c_str());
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
        n_frames = std::max(n_frames, 1);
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
            res = write_result(args[3], w, h, n_frames, fps, out) ? 0 : 1;
        }
    } else {
        mtmd_gen_image_params gp = mtmd_gen_image_params_default(ctx.get());
        gp.width   = std::atoi(args[4].c_str());
        gp.height  = std::atoi(args[5].c_str());
        if (std::atoi(args[6].c_str()) > 0) {
            gp.n_steps = std::atoi(args[6].c_str());
        }
        if (n_frames > 0) {
            gp.n_frames = n_frames;
        }
        if (cfg_scale > 0.0f) {
            gp.cfg_scale = cfg_scale;
        }
        gp.schedule   = schedule;
        gp.flow_shift = flow_shift;
        gp.seed    = (uint32_t) std::strtoul(args[7].c_str(), nullptr, 10);
        if (std_noise) {
            gp.noise = MTMD_GEN_IMAGE_NOISE_STD;
        }
        if (gp.width <= 0 || gp.height <= 0 || gp.n_frames <= 0) {
            return 1;
        }
        std::vector<unsigned char> out((size_t) gp.width * gp.height * 4 * gp.n_frames);
        std::vector<mtmd::bitmap> pictures;
        std::vector<const mtmd_bitmap *> picture_ptrs;
        for (const auto & path : inputs) {
            pictures.emplace_back(mtmd_helper_bitmap_init_from_file(ctx.get(), path.c_str(), false, mtmd_helper_init_opt_default()).bitmap);
            if (!pictures.back().ptr) {
                return 1;
            }
            picture_ptrs.push_back(pictures.back().ptr.get());
        }
        const mtmd_helper_gen_image_input inp = { args[3].c_str(), nullptr, picture_ptrs.data(), picture_ptrs.size() };
        res = mtmd_helper_gen_image(ctx.get(), lctx, 0, &inp, &gp, out.data());
        if (res == 0) {
            res = write_result(args[8], gp.width, gp.height, gp.n_frames, fps, out) ? 0 : 1;
        }
    }
    ctx.reset();
    llama_free(lctx);
    llama_model_free(model);
    return res;
}
