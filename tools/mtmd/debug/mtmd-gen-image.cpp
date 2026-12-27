#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// INTERNAL TOOL FOR DEBUGGING PURPOSES ONLY
// writes pictures as PAM (RGBA); -c runs the picture model on the CPU, -n takes the noise of the C++ library, each -i gives a picture to edit

static bool write_pam(const char * path, int w, int h, const std::vector<unsigned char> & rgba) {
    FILE * f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }
    std::fprintf(f, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", w, h);
    const bool ok = std::fwrite(rgba.data(), 1, rgba.size(), f) == rgba.size();
    return std::fclose(f) == 0 && ok;
}

int main(int argc, char ** argv) {
    bool use_cpu   = false;
    bool std_noise = false;
    std::vector<std::string> inputs;
    int  i_arg     = 1;
    for (; i_arg < argc && argv[i_arg][0] == '-'; i_arg++) {
        use_cpu   |= std::strcmp(argv[i_arg], "-c") == 0;
        std_noise |= std::strcmp(argv[i_arg], "-n") == 0;
        if (std::strcmp(argv[i_arg], "-i") == 0 && i_arg + 1 < argc) {
            inputs.push_back(argv[++i_arg]);
        }
    }
    std::vector<std::string> args(argv + i_arg, argv + argc);
    const bool is_vae = args.size() == 4 && args[0] == "vae";
    const bool is_gen = args.size() == 9 && args[0] == "gen";
    if (!is_vae && !is_gen) {
        std::printf("usage: %s [-c] vae <mmproj> <picture> <out.pam>\n"
                    "       %s [-c] [-n] [-i <picture>]... gen <mmproj> <text model> <prompt> <width> <height> <steps> <seed> <out.pam>\n", argv[0], argv[0]);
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
        const size_t n = (size_t) bmp.nx() * bmp.ny();
        std::vector<unsigned char> inp(n * 4, 255), out(n * 4);
        for (size_t i = 0; i < n; i++) {
            std::memcpy(&inp[i * 4], bmp.data() + i * 3, 3);
        }
        res = mtmd_gen_image_roundtrip(ctx.get(), bmp.nx(), bmp.ny(), inp.data(), out.data());
        if (res == 0) {
            double err = 0.0;
            for (size_t i = 0; i < n * 4; i++) {
                const double d = i % 4 == 3 ? 0.0 : (double) inp[i] - out[i];
                err += d * d;
            }
            std::printf("PSNR %.2f dB over the colors of %u x %u pixels\n", 10.0 * std::log10(255.0 * 255.0 / (err / (n * 3))), bmp.nx(), bmp.ny());
            res = write_pam(args[3].c_str(), bmp.nx(), bmp.ny(), out) ? 0 : 1;
        }
    } else {
        mtmd_gen_image_params gp = mtmd_gen_image_params_default();
        gp.width   = std::atoi(args[4].c_str());
        gp.height  = std::atoi(args[5].c_str());
        gp.n_steps = std::atoi(args[6].c_str());
        gp.seed    = (uint32_t) std::strtoul(args[7].c_str(), nullptr, 10);
        if (std_noise) {
            gp.noise = MTMD_GEN_IMAGE_NOISE_STD;
        }
        if (gp.width <= 0 || gp.height <= 0) {
            return 1;
        }
        std::vector<unsigned char> out((size_t) gp.width * gp.height * 4);
        std::vector<mtmd::bitmap> pictures;
        std::vector<const mtmd_bitmap *> picture_ptrs;
        for (const auto & path : inputs) {
            pictures.emplace_back(mtmd_helper_bitmap_init_from_file(ctx.get(), path.c_str(), false, mtmd_helper_init_opt_default()).bitmap);
            if (!pictures.back().ptr) {
                return 1;
            }
            picture_ptrs.push_back(pictures.back().ptr.get());
        }
        const mtmd_helper_gen_image_input inp = { args[3].c_str(), "", picture_ptrs.data(), picture_ptrs.size() };
        res = mtmd_helper_gen_image(ctx.get(), lctx, 0, &inp, &gp, out.data());
        if (res == 0) {
            res = write_pam(args[8].c_str(), gp.width, gp.height, out) ? 0 : 1;
        }
    }
    ctx.reset();
    llama_free(lctx);
    llama_model_free(model);
    return res;
}
