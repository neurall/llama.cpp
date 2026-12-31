#pragma once

// A picture or a clip from a file through the upscaler into another file. The command and the server use it.

#include "gen-image-run-fork.h"

#include <csignal>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

inline std::string upscale_ending(const std::string & path) {
    const size_t dot = path.find_last_of("./\\");
    std::string res = dot == std::string::npos || path[dot] != '.' ? "" : path.substr(dot);
    std::transform(res.begin(), res.end(), res.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return res;
}

// frames of a clip that are in memory at once: runs of 16 frames that share one, as many as 1 GiB holds of the result
inline int upscale_portion(size_t bytes_of_frame) {
    const size_t n = (size_t(1) << 30) / std::max<size_t>(bytes_of_frame, 1);
    return n < 31 ? 16 : (int) std::min<size_t>((n - 1) / 15, 16) * 15 + 1;
}

// a 3D object from a picture, as .png only the picture without its background. "": done, else what went wrong
inline std::string object_file(mtmd_context * ctx, const std::string & in, const std::string & out, uint32_t seed, const std::function<bool(const std::string &)> & said) {
    int w = 0, h = 0;
    const std::unique_ptr<unsigned char, void (*)(void *)> rgba(mtmd_helper_picture_rgba(in.c_str(), &w, &h), std::free);
    if (!rgba) { return in + " cannot be read as a picture"; }
    if (upscale_ending(out) == ".png") {
        std::vector<unsigned char> cut((size_t) w * h * 4);
        if (mtmd_gen_object_cut(ctx, w, h, rgba.get(), cut.data()) != 0) { return "the background was not cut off, the log says why"; }
        return write_result(out, w, h, 1, 0, cut.data()) ? "" : "failed to write " + out;
    }
    bool stopped = false;
    struct told { const std::function<bool(const std::string &)> & said; bool & stopped; } user { said, stopped };
    const int res = mtmd_gen_object(ctx, w, h, rgba.get(), seed, out.c_str(), [](const char * part, void * p) {
        auto & user = *(told *) p;
        user.stopped = !user.said(part);
        return !user.stopped;
    }, &user);
    return res == 0 ? "" : stopped ? "stopped" : res == 3 ? "failed to write " + out : "the object was not made, the log says why";
}

// name(clip) gives the file to write. said(frames, all, -1 = unknown): after each portion; false stops. "": done, else what went wrong
// scale and strength: of the options, 0 and below 0 when not given
inline std::string upscale_file(mtmd_context * ctx, const std::string & in, const std::function<std::string(bool)> & name, uint32_t seed, int scale, float strength, const std::function<bool(int, int)> & said) {
    if (scale != 0 && !mtmd_gen_image_upscale_how(ctx, scale, strength)) {
        return "this model does not make a picture " + std::to_string(scale) + " times larger";
    }
    if (scale == 0) { mtmd_gen_image_upscale_how(ctx, 0, strength); }
    const int k = mtmd_gen_image_upscale_factor(ctx);
    if (k == 1) {
        return "this model makes no picture larger";
    }
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    opt.video_params.fps_target            = 0.0f; // every frame
    opt.video_params.timestamp_interval_ms = 0;
    opt.video_params.no_soundtrack         = true;
    const auto got = mtmd_helper_bitmap_init_from_file(ctx, in.c_str(), false, opt);
    mtmd::bitmap bmp(got.bitmap);
    const std::unique_ptr<mtmd_helper_video, void (*)(mtmd_helper_video *)> video(got.video_ctx, mtmd_helper_video_free);
    if (!bmp.ptr || (!video && mtmd_bitmap_is_audio(bmp.ptr.get()))) {
        return in + " cannot be read as a picture or a clip";
    }
    auto with_alpha = [](const mtmd_bitmap * b, unsigned char * to) {
        const unsigned char * from = mtmd_bitmap_get_data(b);
        for (size_t i = 0, n = (size_t) mtmd_bitmap_get_nx(b) * mtmd_bitmap_get_ny(b); i < n; i++) {
            std::memcpy(to + i * 4, from + i * 3, 3);
            to[i * 4 + 3] = 255;
        }
    };
    const std::string out = name(video != nullptr);
    if (!video) {
        const int w = (int) bmp.nx(), h = (int) bmp.ny();
        std::vector<unsigned char> low_res((size_t) w * h * 4), large(low_res.size() * k * k);
        with_alpha(bmp.ptr.get(), low_res.data());
        if (mtmd_gen_image_upscale(ctx, w, h, 1, seed, low_res.data(), large.data()) != 0) {
            return "the picture could not be made larger, the log says why";
        }
        said(1, 1);
        return write_result(out, w * k, h * k, 1, 0, large.data()) ? "" : "failed to write " + out;
    }

    const auto info = mtmd_helper_video_get_info(video.get());
    const int w = (int) info.width, h = (int) info.height;
    const size_t n_small = (size_t) w * h * 4, n_large = n_small * k * k;
    const int n_portion = upscale_portion(n_large);
    // the frames go right into the file, with the sound of the clip as it is where the file can hold it
    char rate[32];
    std::snprintf(rate, sizeof(rate), "%.6g", info.fps > 0.0f ? info.fps : 24.0f);
    const std::string end = upscale_ending(in);
    const bool same = end == ".mp4" || end == ".mov" || end == ".m4v";
    std::vector<std::string> cmd = { "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-video_size", std::to_string(w * k) + "x" + std::to_string(h * k),
        "-framerate", rate, "-i", "-", "-i", in, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", same ? "copy" : "aac", "-pix_fmt", "yuv420p", "-crf", "16", out };
#ifndef _WIN32
    const auto before = std::signal(SIGPIPE, SIG_IGN); // an ffmpeg that stops is an error of the write
    struct back { decltype(before) was; ~back() { std::signal(SIGPIPE, was); } } restore { before };
#endif
    common_subproc proc;
    if (!proc.create(cmd, subprocess_option_search_user_path | subprocess_option_inherit_environment | subprocess_option_combined_stdout_stderr)) {
        return "ffmpeg is needed for clips and is not installed";
    }
    FILE * to = proc.stdin_file();
#ifdef _WIN32
    _setmode(_fileno(to), _O_BINARY);
#endif
    std::vector<unsigned char> low_res, large(n_large * n_portion);
    std::string error;
    int n_done = 0, n_now = 0; // frames that are written, and in `low_res`
    bool more = true;
    for (uint32_t i = 0; more && error.empty(); i++) {
        low_res.resize(n_small * n_portion);
        while (n_now < n_portion && more) {
            mtmd_bitmap * frame = nullptr;
            char * text = nullptr;
            more = mtmd_helper_video_read_next(video.get(), &frame, &text) == 0;
            std::free(text);
            if (frame) {
                with_alpha(frame, low_res.data() + n_now++ * n_small);
                mtmd_bitmap_free(frame);
            }
        }
        const int skip = i == 0 ? 0 : 1; // the last frame of the portion before is the first one of this
        if (n_now <= skip) {
            break;
        }
        if (mtmd_gen_image_upscale(ctx, w, h, n_now, seed + i, low_res.data(), large.data()) != 0) {
            error = "the clip could not be made larger, the log says why";
        } else if (std::fwrite(large.data() + skip * n_large, n_large, n_now - skip, to) != (size_t) (n_now - skip)) {
            error = "ffmpeg stopped";
        } else {
            n_done += n_now - skip;
            std::memmove(low_res.data(), low_res.data() + (n_now - 1) * n_small, n_small);
            n_now = 1;
            if (!said(n_done, info.n_frames > 0 ? std::max(n_done, info.n_frames) : -1)) { // a picture that starts behind the sound gives a few more
                error = "stopped";
            }
        }
    }
    proc.close_stdin();
    char line[512];
    while (std::fgets(line, sizeof(line), proc.stdout_file())) {
        LOG_WRN("ffmpeg: %s", line);
    }
    if (proc.join() != 0 && error.empty()) {
        error = "ffmpeg could not write " + out;
    }
    if (error.empty() && n_done == 0) {
        error = in + " has no frames";
    }
    if (!error.empty()) { // no half of a clip stays
        std::error_code ec;
        std::filesystem::remove(std::filesystem::u8path(out), ec);
    }
    return error;
}
