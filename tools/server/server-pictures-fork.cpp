// The server with a picture or video model: -m names its files as for the picture program, a chat request gets the name of the file that was made.
// The router starts it like a text model, so text and picture models swap as two text models do.

#include "server-pictures-fork.h"

#include "server-common.h"
#include "server-picture-request-fork.h"

#include <random>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>

static std::string files_of(const common_params & params) {
    std::string res = params.model.path;
    for (const auto & l : params.lora_adapters) {
        res += "," + l.path + ":" + std::to_string(l.scale);
    }
    return res;
}

bool server_makes_pictures_fork(const common_params & params) {
    if (params.model.path.empty() || !params.mmproj.path.empty()) {
        return false;
    }
    return mtmd_models_make(params.model.path) == MTMD_MAKES_PICTURES;
}

static gen_image_options g_defaults; // of the requests

bool server_take_picture_flags_fork(int & argc, char ** argv) {
    for (int i = 1; i + 1 < argc; i++) {
        const std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && mtmd_models_make(argv[i + 1]) == MTMD_MAKES_PICTURES) {
            try {
                g_defaults = picture_options_of(picture_flags_of(argc, argv), {});
            } catch (const std::exception & e) {
                fprintf(stderr, "error: %s\n", e.what());
                return false;
            }
            return true;
        }
    }
    return true;
}

std::string media_url_fork(const common_params & params, const server_http_req & req) {
    std::string host = params.hostnames.empty() ? "127.0.0.1" : params.hostnames[0];
    host += ":" + std::to_string(params.port);
    for (const auto & [k, v] : req.headers) {
        if (k.size() == 4 && string_starts_with(std::string { (char) std::tolower(k[0]), (char) std::tolower(k[1]), (char) std::tolower(k[2]), (char) std::tolower(k[3]) }, "host")) {
            host = v;
        }
    }
    return (params.ssl_file_cert.empty() ? "http://" : "https://") + host + params.api_prefix + MEDIA_PAGE;
}

server_http_res_ptr media_page_fork(const common_params & params, const server_http_req & req) {
    auto res = std::make_unique<server_http_res>();
    const std::string name = req.get_param("file");
    res->data = media_kind(name) ? media_read(params.media_path + name) : "";
    if (res->data.empty()) {
        res->status = 404;
        res->data = safe_json_to_str({ {"error", format_error_response("there is no such file", ERROR_TYPE_NOT_FOUND)} });
        return res;
    }
    const std::string end = name.substr(name.size() - 4);
    res->content_type = end == ".png" ? "image/png" : end == ".jpg" ? "image/jpeg" : end == ".gif" ? "image/gif" : end == ".wav" ? "audio/wav" : "video/mp4";
    return res;
}

std::string media_new_name(const char * start, const char * end) {
    char when[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(when, sizeof(when), "%Y%m%d-%H%M%S", std::localtime(&now));
    return std::string(start) + when + string_format("-%08x", std::random_device{}()) + end;
}

// runs a program of ffmpeg; its output
bool run_ffmpeg(const std::vector<std::string> & cmd, std::string & said) {
    common_subproc proc;
    if (!proc.create(cmd, subprocess_option_search_user_path | subprocess_option_inherit_environment | subprocess_option_combined_stdout_stderr | subprocess_option_no_window)) {
        return false;
    }
    char line[512];
    while (std::fgets(line, sizeof(line), proc.stdout_file())) { said += line; }
    return proc.join() == 0;
}

// every clip made here keeps its frames as clip-.../000001.jpg in a folder beside it
static std::string frames_folder(const std::string & clip) {
    return clip.substr(0, clip.size() - 4);
}

static std::vector<std::string> frames_kept(const std::string & clip) {
    std::vector<std::string> res;
    std::error_code ec;
    if (clip.size() > 4) {
        for (const auto & e : std::filesystem::directory_iterator(std::filesystem::u8path(frames_folder(clip)), ec)) {
            if (e.path().extension() == ".jpg") { res.push_back(e.path().u8string()); }
        }
    }
    std::sort(res.begin(), res.end());
    return res;
}

// from the frames that write_result left beside the clip, which are large and go
static void keep_frames(const std::string & clip, int n_frames) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string said;
    const fs::path dir = fs::u8path(frames_folder(clip));
    fs::create_directory(dir, ec);
    if (!run_ffmpeg({ "ffmpeg", "-y", "-loglevel", "error", "-i", clip + ".%04d.pam", "-q:v", "2", (dir / "%06d.jpg").u8string() }, said)) {
        SRV_WRN("the frames of %s are not kept as pictures: %s\n", clip.c_str(), said.c_str());
        return;
    }
    for (int i = 1; i <= n_frames; i++) { fs::remove(fs::u8path(clip + string_format(".%04d.pam", i)), ec); }
}

std::vector<clip_frame> media_frames(const std::string & clip, const std::string & spec) {
    namespace fs = std::filesystem;
    std::vector<clip_frame> res;
    std::string said;
    if (const auto kept = frames_kept(clip); !kept.empty()) { // a clip that was made here
        for (size_t i = 0; i < kept.size(); i++) {
            if (frame_taken(spec, (long long) i, (long long) kept.size())) { res.push_back({ (long long) i + 1, media_read(kept[i]) }); }
        }
        return res;
    }
    const std::string file = "file:" + clip; // a path, never an address
    long long total = 0;
    if (frames_share(spec).second == 1 && spec != "1") {
        if (!run_ffmpeg({ "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", file }, said)) {
            SRV_WRN("ffprobe %s: %s\n", clip.c_str(), said.c_str());
            return res;
        }
        total = std::atoll(said.c_str());
    }
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) / media_new_name("sparky-frames-", "");
    if (!fs::create_directory(dir, ec)) { return res; }
    std::vector<std::string> cmd = { "ffmpeg", "-y", "-loglevel", "error", "-i", file, "-map", "0:v:0", "-vf", frames_filter(spec, total), "-vsync", "0" };
    if (spec == "1" || spec[0] == '#') { cmd.insert(cmd.end(), { "-frames:v", "1" }); }
    cmd.insert(cmd.end(), { "-q:v", "2", (dir / "%06d.jpg").string() });
    said.clear();
    if (run_ffmpeg(cmd, said)) {
        std::vector<std::string> files;
        for (const auto & e : fs::directory_iterator(dir, ec)) { files.push_back(e.path().u8string()); }
        std::sort(files.begin(), files.end());
        long long i = 0; // ffmpeg took the frames by the same rule
        for (const auto & f : files) {
            while (!frame_taken(spec, i, total)) { i++; }
            res.push_back({ ++i, media_read(f) });
        }
    } else {
        SRV_WRN("ffmpeg %s: %s\n", clip.c_str(), said.c_str());
    }
    fs::remove_all(dir, ec);
    return res;
}

// the clip as a small moving picture beside it, for the page of a chat
static bool write_preview(const std::string & clip) {
    const std::string gif = clip.substr(0, clip.size() - 4) + ".gif";
    std::string said;
    const bool ok = run_ffmpeg({ "ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-vf", "scale='min(480,iw)':-2,split[a][b];[a]palettegen[p];[b][p]paletteuse", "-loop", "0", gif }, said);
    if (!ok) { SRV_WRN("ffmpeg: %s\n", said.c_str()); }
    return ok;
}

static json answer_of(const std::string & model, const std::string & id, const std::string & text, bool chunk) {
    json choice = { {"index", 0}, {"finish_reason", "stop"} };
    choice[chunk ? "delta" : "message"] = { {"role", "assistant"}, {"content", text} };
    return { {"id", id}, {"object", chunk ? "chat.completion.chunk" : "chat.completion"}, {"created", std::time(nullptr)}, {"model", model}, {"choices", json::array({ choice })} };
}

int server_run_pictures_fork(common_params & params, server_role & role, std::function<void(int)> & shutdown_handler, const std::function<void()> & install_signals,
        server_http_context::handler_t (*wrap)(server_http_context::handler_t)) {
    server_http_context http;
    if (!http.init(params)) {
        return 1;
    }
    g_defaults.seed = params.sampling.seed;
    const bool managed = role.is_managed_by_router();
    const std::string name = !params.model_alias.empty() ? *params.model_alias.begin() : params.model.path;

    // the requests are computed one after the other on this thread, as those of a text model
    struct work {
        std::string prompt, id, url;
        std::vector<std::string> pictures; // it changes or starts from
        gen_image_options o;
        std::string file, error;
        bool done = false;
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<work>> queue;
    std::atomic<bool> stopping { false }, changes { false };

    shutdown_handler = [&](int) {
        stopping.store(true);
        changed.notify_all();
    };

    auto ok = [](const json & data) {
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(data);
        return res;
    };
    auto health = wrap([&, ok](const server_http_req &) -> server_http_res_ptr { return ok({ {"status", "ok"} }); });
    auto models = wrap([&, ok](const server_http_req &) -> server_http_res_ptr {
        return ok({ {"object", "list"}, {"data", json::array({ { {"id", name}, {"object", "model"}, {"owned_by", "llamacpp"}, {"output_modalities", json::array({ "image" })} } })} });
    });
    auto chat = wrap([&, ok](const server_http_req & req) -> server_http_res_ptr {
        const json body = json::parse(req.body);
        auto job = std::make_shared<work>();
        job->prompt = picture_prompt_of(body);
        job->o      = picture_options_of(body, g_defaults);
        for (const auto & url : picture_inputs_of(body, changes.load())) {
            const size_t data = url.find(";base64,");
            if (url.compare(0, 5, "data:") != 0 || data == std::string::npos) { throw std::invalid_argument("a picture comes as data:, not by its address"); }
            const std::string file = params.media_path + media_new_name("picture-", ".png");
            std::ofstream out(std::filesystem::u8path(file), std::ios::binary);
            out << base64::decode(url.substr(data + 8));
            if (!out) { throw std::runtime_error("failed to write " + file); }
            job->pictures.push_back(file);
        }
        job->id     = gen_chatcmplid();
        job->url    = managed && body.contains("media_url") ? body.at("media_url").get<std::string>() : media_url_fork(params, req);
        {
            std::unique_lock<std::mutex> lock(mutex);
            queue.push_back(job);
            changed.notify_all();
            changed.wait(lock, [&] { return job->done || stopping.load(); });
        }
        if (!job->error.empty() || !job->done) {
            throw std::runtime_error(job->done ? job->error : "the server stops");
        }
        if (!json_value(body, "stream", false)) {
            return ok(answer_of(json_value(body, "model_shown", name), job->id, job->file, false));
        }
        auto res = std::make_unique<server_http_res>();
        res->content_type = "text/event-stream";
        res->data = "data: " + safe_json_to_str(answer_of(json_value(body, "model_shown", name), job->id, job->file, true)) + "\n\ndata: [DONE]\n\n";
        return res;
    });
    http.get("/media", wrap([&params](const server_http_req & req) { return media_page_fork(params, req); }));
    for (const char * path : { "/health", "/v1/health" }) {
        http.get(path, health);
    }
    for (const char * path : { "/models", "/v1/models" }) {
        http.get(path, models);
    }
    for (const char * path : { "/chat/completions", "/v1/chat/completions" }) {
        http.post(path, chat);
    }
    if (!http.start()) {
        return 1;
    }

    int res = 0;
    std::thread monitor;
    {
        gen_image_run run;
        const auto given = mtmd_models_sort(files_of(params));
        run.media = given.media;
        run.text  = given.text;
        run.o.ref_room = 1;
        bool started = false;
        try {
            started = run.start();
        } catch (const std::exception & e) {
            SRV_ERR("%s\n", e.what());
        }
        if (started) {
            changes = run.edits();
            http.is_ready.store(true);
            install_signals();
            for (const auto & address : http.listening_addresses) {
                SRV_INF("a picture model listens on %s, its files go to %s\n", address.c_str(), params.media_path.empty() ? "the working folder" : params.media_path.c_str());
            }
            if (managed) {
                monitor = role.setup(shutdown_handler);
                role.notify_to_router(server_state_to_str(SERVER_STATE_READY), { {"architecture", { {"input_modalities", json::array({ "text", "image" })}, {"output_modalities", json::array({ "image" })} }} });
            }
        } else {
            res = 1;
        }
        const gen_image_options own = run.o;
        while (started) {
            std::shared_ptr<work> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait_for(lock, std::chrono::milliseconds(200), [&] { return !queue.empty() || stopping.load(); }); // a signal handler sets the flag alone
                if (stopping.load()) {
                    break;
                }
                if (queue.empty()) {
                    continue;
                }
                job = queue.front();
                queue.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::string file, error;
            bool preview = false;
            try {
                run.o = job->o;
                run.o.images = job->pictures;
                run.place_images();
                const auto gp = run.make_params();
                std::vector<unsigned char> out;
                file = gp.n_frames > 1 ? media_new_name("clip-", ".mp4") : media_new_name("picture-", ".png");
                if (!run.make(job->prompt, out)) {
                    error = "the picture was not made, the server's log says why";
                } else {
                    size_t n_samples = 0;
                    int32_t rate = 0;
                    const float * sound = mtmd_gen_image_sound(run.ctx.get(), 0, &n_samples, &rate);
                    if (!write_result(params.media_path + file, gp.width, gp.height, gp.n_frames, run.o.fps, out.data(), sound, n_samples, rate) || !std::filesystem::exists(std::filesystem::u8path(params.media_path + file))) {
                        error = "failed to write " + params.media_path + file + (gp.n_frames > 1 ? " (a clip needs ffmpeg)" : "");
                    } else {
                        preview = gp.n_frames > 1 && write_preview(params.media_path + file);
                        if (gp.n_frames > 1) { keep_frames(params.media_path + file, gp.n_frames); }
                    }
                }
            } catch (const std::exception & e) {
                error = e.what();
            }
            run.o = own;
            SRV_INF("%s%s in %.2f s\n", (params.media_path + file).c_str(), error.empty() ? "" : (" FAILED: " + error).c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::lock_guard<std::mutex> lock(mutex);
            job->file  = error.empty() ? media_answer(job->url, file, preview) : "";
            job->error = error;
            job->done  = true;
            changed.notify_all();
        }
        stopping.store(true);
        changed.notify_all();
    }
    http.stop();
    http.join();
    if (monitor.joinable()) {
        monitor.join();
    }
    llama_backend_free();
    return res;
}
