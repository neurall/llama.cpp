// The server with a picture or video model: -m names its files as for the picture program, a chat request gets the name of the file that was made.
// The router starts it like a text model, so text and picture models swap as two text models do.

#include "server-pictures-fork.h"

#include "server-common.h"
#include "server-picture-request-fork.h"
#include "upscale-file-fork.h"
#include "server-cut-fork.h"
#include "server-models-list-fork.h"
#include "mesh-move-fork.h"
#include "splat-file-fork.h"

#include <random>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <filesystem>
#include <future>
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
    if (media_kind(name)) { media_wait(params.media_path + name, 60.0); }
    res->data = media_kind(name) ? media_read(params.media_path + name) : "";
    if (res->data.empty()) {
        res->status = 404;
        res->data = safe_json_to_str({ {"error", format_error_response("there is no such file", ERROR_TYPE_NOT_FOUND)} });
        return res;
    }
    const std::string end = name.substr(name.size() - 4);
    res->headers["Content-Disposition"] = "inline; filename=\"" + name + "\""; // saved under its own name, not as "media"
    res->content_type = end == ".png" ? "image/png" : end == ".jpg" ? "image/jpeg" : end == ".gif" ? "image/gif" : end == ".wav" ? "audio/wav" : end == ".glb" ? "model/gltf-binary" : end == ".ply" || end == ".spz" ? "application/octet-stream" : "video/mp4";
    return res;
}

std::string media_new_name(const char * start, const char * end, const std::string & words) {
    char when[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(when, sizeof(when), "%Y%m%d-%H%M%S", std::localtime(&now));
    return start + words + (words.empty() ? "" : "-") + when + string_format("-%08x", std::random_device{}()) + end;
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

json media_take(const common_params & params, std::string data, const std::string & title, const std::string & said) {
    const std::string kind = given_kind(data, said), words = media_words(title.substr(0, title.find_last_of('.')));
    if (kind.empty()) { throw std::invalid_argument(title + " is no picture, sound, clip or text"); }
    if (kind == "text") { return { {"kind", kind}, {"text", std::move(data)}, {"title", title} }; }
    const bool png = data[0] == '\x89', jpg = data[0] == '\xff' && kind == "image", mp4 = kind == "video" && data.compare(4, 8, "ftypqt  ") != 0 && data.compare(4, 4, "ftyp") == 0, wav = kind == "audio" && data.compare(0, 4, "RIFF") == 0;
    const std::string start = kind == "image" ? "picture-" : kind == "audio" ? "sound-" : "clip-", end = jpg ? ".jpg" : kind == "image" ? ".png" : kind == "audio" ? ".wav" : ".mp4";
    const std::string name = media_new_name(start.c_str(), end.c_str(), MEDIA_GIVEN + (words.empty() ? "" : "-" + words)), to = params.media_path + name;
    const bool as_is = png || jpg || mp4 || wav;
    const std::string file = as_is ? to : to + ".in";
    std::ofstream out(std::filesystem::u8path(file), std::ios::binary);
    out.write(data.data(), (std::streamsize) data.size());
    out.close();
    if (!out) { throw std::runtime_error("failed to write " + file); }
    if (!as_is) { // the kinds that the page and every model read
        std::string wrong;
        std::vector<std::string> cmd = { "ffmpeg", "-y", "-loglevel", "error", "-protocol_whitelist", "file", "-i", "file:" + file };
        if (kind == "image") { cmd.insert(cmd.end(), { "-frames:v", "1" }); }
        if (kind == "video") { cmd.insert(cmd.end(), { "-pix_fmt", "yuv420p", "-movflags", "+faststart" }); }
        cmd.push_back("file:" + to);
        const bool fine = run_ffmpeg(cmd, wrong);
        std::error_code ec;
        std::filesystem::remove(std::filesystem::u8path(file), ec);
        if (!fine) { std::filesystem::remove(std::filesystem::u8path(to), ec); throw std::invalid_argument(title + " cannot be read" + (wrong.empty() ? ", is ffmpeg installed?" : ": " + wrong)); }
    }
    return { {"kind", kind}, {"name", name}, {"title", title} };
}

std::string media_downloader(const char * key) { return models_config_value((get_server_exec_path().parent_path() / "config.ini").u8string(), key); }

std::string media_download_by(const std::string & program, const std::string & what, const std::string & to, const std::function<bool()> & should_stop, std::string & why) {
    namespace fs = std::filesystem;
    std::vector<std::string> cmd;
    try { cmd = chat_words(program); } catch (const std::exception & e) { why = std::string("the program for downloads in config.ini: ") + e.what(); return ""; }
    if (cmd.empty() || what.empty() || what[0] == '-') { why = "nothing to fetch"; return ""; } // never an option of that program
    const bool wget = std::filesystem::u8path(cmd[0]).stem() == "wget"; // its -o is a log
    cmd.insert(cmd.end(), { what, wget ? "-O" : "-o", to });
    const auto began = fs::file_time_type::clock::now() - std::chrono::seconds(2);
    common_subproc proc;
    if (!proc.create(cmd, subprocess_option_search_user_path | subprocess_option_inherit_environment | subprocess_option_combined_stdout_stderr | subprocess_option_no_window)) {
        why = "this program for downloads does not start: " + cmd[0];
        return "";
    }
    std::atomic<bool> done { false };
    std::thread watch([&] { while (!done.load()) { if (should_stop && should_stop()) { proc.terminate(); return; } std::this_thread::sleep_for(std::chrono::milliseconds(200)); } });
    std::string last;
    char line[512];
    while (std::fgets(line, sizeof(line), proc.stdout_file())) { if (const std::string said = string_strip(line); !said.empty()) { last = said; } }
    done = true;
    watch.join();
    const int code = proc.join();
    std::error_code ec;
    const fs::path file = fs::u8path(to);
    std::string found = fs::is_regular_file(file, ec) ? to : "";
    if (found.empty() && code == 0) { // it chose the ending itself
        for (const auto & e : fs::directory_iterator(file.has_parent_path() ? file.parent_path() : fs::path("."), ec)) {
            if (e.is_regular_file(ec) && e.path().stem() == file.stem() && e.last_write_time(ec) >= began) { found = (file.has_parent_path() ? e.path() : e.path().filename()).u8string(); }
        }
    }
    if (code != 0 || found.empty()) { why = cmd[0] + " did not get " + what + (last.empty() ? "" : ": " + last); return ""; }
    return found;
}

// the clip that a page shows. The kind is "": there is none, or nothing here can fetch it
static json media_take_page(const common_params & params, const std::string & url, const std::function<bool()> & should_stop) {
    if (!given_page(url)) { return { {"kind", ""} }; }
    const std::string program = media_downloader("dlv");
    if (program.empty()) { return { {"kind", ""} }; }
    std::string why;
    const std::string file = media_download_by(program, url, params.media_path + media_new_name("given-", ".mp4", "page"), should_stop, why);
    if (file.empty()) { SRV_INF("%s\n", why.c_str()); return { {"kind", ""} }; }
    std::ifstream in(std::filesystem::u8path(file), std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(file), ec);
    const std::string kind = given_kind(data);
    if (kind.empty() || kind == "text") { return { {"kind", ""} }; } // only what is seen or heard: the words of a page could be of one inside of this network
    return media_take(params, std::move(data), url, "");
}

json media_take_link(const common_params & params, const std::string & url, const std::function<bool()> & should_stop) {
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) { throw std::invalid_argument("only links of http and https can be read"); }
    common_remote_params remote;
    remote.max_size = 100 * 1024 * 1024; // as large as what the page can send
    remote.timeout  = 120;
    remote.resolve_host = [allow = params.media_allow_private_urls](const std::string & host) { return server_resolve_public_addr(host, allow); };
    auto [code, data] = common_remote_get_content(url, remote);
    const bool fine = code >= 200 && code < 300;
    if (!fine || given_kind(std::string(data.begin(), data.end())).empty()) { // a page, or a site that refuses programs
        const json clip = media_take_page(params, url, should_stop);
        if (fine || clip.at("kind") != "") { return clip; }
    }
    if (!fine) { throw std::invalid_argument("the link answers with error " + std::to_string(code)); }
    std::string file = url.substr(0, url.find_first_of("?#"));
    file = file.substr(file.find_last_of('/') + 1);
    std::string all(data.begin(), data.end());
    return media_take(params, std::move(all), file.empty() ? "file" : file, "");
}

// every clip made here keeps its frames as clip-.../000001.jpg in a folder beside it
static std::string frames_folder(const std::string & clip) {
    return clip.substr(0, clip.size() - 4);
}

static std::vector<std::string> frames_kept(const std::string & clip) {
    std::vector<std::string> res;
    std::error_code ec;
    if (clip.size() > 4) {
        media_wait(frames_folder(clip) + ".gif", 60.0); // both come after the answer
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
    if (!fs::exists(fs::u8path(clip + ".0001.pam"), ec)) { return; } // an upscaled clip went into its file right away: its frames come from there
    const fs::path dir = fs::u8path(frames_folder(clip));
    fs::create_directory(dir, ec);
    if (!run_ffmpeg({ "ffmpeg", "-y", "-loglevel", "error", "-i", clip + ".%04d.pam", "-q:v", "2", (dir / "%06d.jpg").u8string() }, said)) {
        SRV_WRN("the frames of %s are not kept as pictures: %s\n", clip.c_str(), said.c_str());
        return;
    }
    for (int i = 1; i <= n_frames; i++) { fs::remove(fs::u8path(clip + string_format(".%04d.pam", i)), ec); }
}

std::string media_with_sound(const std::string & clip, const std::string & sound, const std::string & to, bool mix) {
    std::string said;
    if (mix) { // a clip without sound has nothing to mix with
        run_ffmpeg({ "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", "file:" + clip }, said);
        mix = said.find("audio") != std::string::npos;
        said.clear();
    }
    // as long as the clip: silence behind a short sound, a long one is cut
    const bool fine = run_ffmpeg({ "ffmpeg", "-y", "-loglevel", "error", "-i", "file:" + clip, "-i", "file:" + sound, "-filter_complex",
        mix ? "[0:a:0]volume=0.5[a];[1:a:0]volume=0.5[b];[a][b]amix=inputs=2:duration=longest:normalize=0,apad[s]" : "[1:a:0]apad[s]",
        "-map", "0:v:0", "-map", "[s]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-fflags", "+shortest", "-max_interleave_delta", "100M", "file:" + to }, said);
    return fine ? "" : said.empty() ? "ffmpeg is not installed" : said;
}

static mtmd::bitmap picture_of(const std::string & data) {
    return mtmd::bitmap(mtmd_helper_bitmap_init_from_buf(nullptr, (const unsigned char *) data.data(), data.size(), false, mtmd_helper_init_opt_default()).bitmap);
}

std::pair<int, int> media_size(const std::string & picture) {
    const auto p = picture_of(picture);
    return p.ptr ? std::make_pair((int) p.nx(), (int) p.ny()) : std::make_pair(0, 0);
}

std::string media_mask(const std::string & model, const std::string & picture, const std::vector<std::array<double, 4>> & boxes, const std::string & to) {
    const auto p = picture_of(picture);
    if (!p.ptr) { return "the picture cannot be read"; }
    try {
        cut_network network(model);
        std::vector<uint8_t> all((size_t) p.nx() * p.ny(), 0);
        for (const auto & box : boxes) {
            const auto one = network.mask(p.data(), p.nx(), p.ny(), box);
            for (size_t i = 0; i < all.size(); i++) { all[i] = std::max(all[i], one[i]); }
        }
        std::vector<unsigned char> grey;
        for (const uint8_t v : all) { grey.insert(grey.end(), { v, v, v, 255 }); }
        return write_png(to, p.nx(), p.ny(), grey.data()) ? "" : "failed to write " + to;
    } catch (const std::exception & e) { return e.what(); }
}

std::string media_cut(const std::string & picture, const std::string & mask, const std::string & to) {
    const auto p = picture_of(picture), m = picture_of(mask);
    if (!p.ptr || !m.ptr) { return "the picture or its mask cannot be read"; }
    std::vector<float> part((size_t) m.nx() * m.ny());
    for (size_t i = 0; i < part.size(); i++) { part[i] = m.data()[i * 3]; }
    if (m.nx() != p.nx() || m.ny() != p.ny()) { part = cut_resample(part, m.nx(), m.ny(), 1, p.nx(), p.ny()); } // the picture was made larger since
    std::vector<unsigned char> rgba(part.size() * 4);
    for (size_t i = 0; i < part.size(); i++) { std::copy_n(p.data() + i * 3, 3, &rgba[i * 4]); rgba[i * 4 + 3] = (unsigned char) std::lround(part[i]); }
    return write_png(to, p.nx(), p.ny(), rgba.data()) ? "" : "failed to write " + to;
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

// sparky -p TEXT -o FILE answers one message: no page shows the clip, and no later message asks for its frames
std::string media_about_fork(const std::string & path) {
    const std::string end = path.size() > 4 ? path.substr(path.size() - 4) : "";
    try {
        if (end == ".glb") { return glb_file(path).told(); }
        if (end == ".ply") { return "Gaussians, " + splats_told(splats_of_ply(media_read(path))); }
        if (end == ".spz") {
            std::string head(400, '\0');
            std::ifstream(std::filesystem::u8path(path), std::ios::binary).read(&head[0], head.size());
            return "Gaussians, " + spz_told(head);
        }
    } catch (const std::exception &) {}
    return "";
}

static bool one_message() { return getenv("SPARKY_ONE_MESSAGE") != nullptr; }

// Behind the answer: the frames of a clip, and the clip as a small moving picture for the page of a chat, which takes longer than the clip itself. Until both are there FILE.part tells
// everyone who asks for them, a router in another process too, that they come
static std::future<void> write_beside(const std::string & clip, int n_frames) {
    namespace fs = std::filesystem;
    const std::string gif = clip.substr(0, clip.size() - 4) + ".gif", part = gif + MEDIA_PART;
    std::ofstream(fs::u8path(part)).close();
    return std::async(std::launch::async, [=]() {
        std::string said;
        std::error_code ec;
        keep_frames(clip, n_frames);
        if (run_ffmpeg({ "ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-vf", "scale='min(480,iw)':-2,split[a][b];[a]palettegen[p];[b][p]paletteuse", "-loop", "0", "-f", "gif", part }, said)) {
            fs::rename(fs::u8path(part), fs::u8path(gif), ec);
        } else {
            SRV_WRN("ffmpeg: %s\n", said.c_str());
            fs::remove(fs::u8path(part), ec);
        }
    });
}

// "step 3 of 20, 12 s left": the first step is slower than the others and does not count for the time
static std::string step_line(int step, int n_steps, double since_second) {
    std::string res = "step " + std::to_string(step + 1) + " of " + std::to_string(n_steps);
    if (step > 1) { res += string_format(", %.0f s left", std::ceil(since_second / (step - 1) * (n_steps - step))); }
    return res + "\n";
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
        std::vector<std::string> before;   // what the command before it in a line of the terminal made, or the last picture of the chat: a clip without a picture of its own starts from it, edt and -edit change it
        std::vector<picture_box> boxes;    // what a background remover keeps of it, none: the main thing
        std::string by;                    // "_up2": the short name of this model for the name of the file
        std::string larger;                // the picture or clip for an upscaler, a name made here or data:
        std::string mask, mask_file;       // --mask, and its file when one came with the request
        gen_image_options o;
        std::string file, error;
        std::string figure; // the last object of the chat: what was read from a clip moves it when it has bones
        bool        edit = false; // edt, -edit: the last picture is changed
        std::string named; // what the motion is called in the figure
        std::string told; // how far it is, since it was last read
        std::atomic<bool> stop { false }; // nobody waits for it any more
        std::atomic<bool> enough { false }; // what there is now is good
        bool looks_on = false; // the page wants to see it grow
        bool rest = false; // no work: the memory of the card goes to other models
        size_t freed = 0;
        json live;             // how it looks now, null: no news
        bool done = false;
        double seconds = 0;    // it took, 0: it was ended before its last step
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<work>> queue;
    std::shared_ptr<work> made_now;
    std::atomic<int> n_layer { 0 };
    std::atomic<size_t> weights { 0 };
    std::atomic<bool> stopping { false }, changes { false }, clips { false }, upscales { false }, moves { false }, asks { false }; // asks: a mesh and a sentence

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
        if (upscales.load()) {
            job->larger = body.contains("larger") ? body.at("larger").get<std::string>() : media_to_enlarge(body).first;
            if (job->larger.empty()) { job->larger = media_last(body, "object").first; } // a mesh for bones
            if (job->larger.compare(0, 5, "data:") != 0 && !media_kind(job->larger)) { throw std::invalid_argument("this model needs a picture (one that makes it larger, also a clip), as data: or by the name it got here"); }
            if (asks.load()) { job->prompt = picture_prompt_of(body); }
            job->figure = media_last(body, "object").first;
            { try { job->named = string_strip(picture_prompt_of(body)); } catch (const std::invalid_argument &) {} } // ani(kick): this model reads no text, it is the name of the motion
        } else {
            job->prompt = picture_prompt_asked(body);
            job->edit   = body.contains("edit");
            if (moves.load()) { job->larger = json_value(body, "larger", media_last(body, "object").first); } // what moves as the sentence says
        }
        for (const auto & b : json_value(body, "boxes", json::array())) { job->boxes.push_back({ b.at(0).get<double>(), b.at(1).get<double>(), b.at(2).get<double>(), b.at(3).get<double>() }); }
        job->o      = picture_options_of(body, g_defaults);
        job->mask   = json_value(body, "mask", std::string());
        const auto keep = [&](const std::string & url) {
            const size_t data = url.find(";base64,");
            if (url.compare(0, 5, "data:") != 0 || data == std::string::npos) { throw std::invalid_argument("a picture comes as data:, not by its address"); }
            const std::string file = params.media_path + (media_is_mesh(url) ? media_new_name("object-", ".glb") : media_new_name("picture-", ".png"));
            std::ofstream out(std::filesystem::u8path(file), std::ios::binary);
            out << base64::decode(url.substr(data + 8));
            if (!out) { throw std::runtime_error("failed to write " + file); }
            return file;
        };
        if (job->larger.compare(0, 5, "data:") == 0) {
            job->pictures.push_back(keep(job->larger));
            job->larger = job->pictures[0];
        } else if (!job->larger.empty()) {
            job->larger = params.media_path + job->larger;
        } else {
            for (const auto & url : picture_inputs_of(body, changes.load() || !job->mask.empty())) { job->pictures.push_back(keep(url)); }
            for (const auto & url : json_value(body, "before_fork", std::vector<std::string>())) { job->before.push_back(keep(url)); }
            if ((clips.load() || job->edit) && job->pictures.empty() && job->before.empty()) { if (const auto url = picture_before(body); !url.empty()) { job->before.push_back(keep(url)); } }
            if (job->edit && job->pictures.empty() && job->before.empty()) { throw std::invalid_argument("there is no picture in this chat to change: make one first, or give one"); }
        }
        if (job->figure.compare(0, 5, "data:") == 0) {
            job->pictures.push_back(keep(job->figure));
            job->figure = job->pictures.back();
        } else if (!job->figure.empty()) {
            job->figure = params.media_path + job->figure;
        }
        if (job->mask.compare(0, 5, "data:") == 0) { job->mask = job->mask_file = keep(job->mask); }
        else if (job->mask.find_first_not_of("0123456789.,%") != std::string::npos && job->mask != "auto") { throw std::invalid_argument("--mask takes a picture, a box left,top,right,bottom or auto"); }
        job->by     = media_by(body);
        job->id     = gen_chatcmplid();
        job->looks_on = json_value(body, "live", false) && json_value(body, "stream", false);
        job->url    = managed && body.contains("media_url") ? body.at("media_url").get<std::string>() : media_url_fork(params, req);
        {
            std::unique_lock<std::mutex> lock(mutex);
            queue.push_back(job);
            changed.notify_all();
        }
        // what was told since the last call; false when it is done
        const auto wait = [&mutex, &changed, &stopping, job, gone = req.should_stop](std::string & told, json & live) {
            std::unique_lock<std::mutex> lock(mutex);
            while (!changed.wait_for(lock, std::chrono::milliseconds(300), [&] { return job->done || stopping.load() || !job->told.empty() || !job->live.is_null(); })) {
                if (gone && gone()) { job->stop = true; }
            }
            told = std::exchange(job->told, "");
            live = std::exchange(job->live, json());
            return !job->done && !stopping.load();
        };
        const auto failed = [job] { return job->done ? job->error : std::string("the server stops"); };
        const std::string shown = json_value(body, "model_shown", name);
        if (!json_value(body, "stream", false)) {
            for (auto [told, live] = std::pair<std::string, json>(); wait(told, live);) {}
            if (!failed().empty()) { throw std::runtime_error(failed()); }
            return ok(answer_of(shown, job->id, job->file, false));
        }
        std::string first; // an error before the first step has its own status
        json seen;
        bool runs = wait(first, seen);
        if (!runs && !failed().empty()) { throw std::runtime_error(failed()); }
        auto res = std::make_unique<server_http_res>();
        res->content_type = "text/event-stream";
        res->next = [wait, failed, job, shown, first, seen, runs](std::string & out) mutable {
            std::string told = std::exchange(first, "");
            json live = std::exchange(seen, json());
            if (told.empty() && live.is_null() && runs) { runs = wait(told, live); }
            if (runs || !told.empty()) { // seen while it runs, no part of the answer
                json event = answer_of(shown, job->id, "", true);
                event["choices"][0]["delta"] = { {"reasoning_content", told} };
                event["choices"][0]["finish_reason"] = nullptr;
                if (!live.is_null()) { event["live"] = std::move(live); }
                out = "data: " + safe_json_to_str(event) + "\n\n";
                return true;
            }
            json last = answer_of(shown, job->id, job->file, true);
            if (job->seconds > 0) { last["timings"] = { {"seconds", job->seconds} }; }
            out = "data: " + safe_json_to_str(failed().empty() ? last : json { {"error", format_error_response(failed(), ERROR_TYPE_SERVER)} }) + "\n\ndata: [DONE]\n\n";
            return false;
        };
        return res;
    });
    http.post("/moe/rest", wrap([&, ok](const server_http_req &) { // the server wants the card for another model
        auto job = std::make_shared<work>();
        job->rest = true;
        std::unique_lock<std::mutex> lock(mutex);
        if (!queue.empty() || (made_now && !made_now->done)) { return ok({ {"success", false} }); }
        queue.push_back(job);
        changed.notify_all();
        changed.wait(lock, [&] { return job->done || stopping.load(); });
        return ok({ {"success", job->done}, {"freed", job->freed} });
    }));
    http.post("/moe/enough", wrap([&, ok](const server_http_req & req) { // the picture whose answer has this id: no more steps, what there is now is decoded
        const std::string id = json_value(json::parse(req.body), "id", std::string());
        std::lock_guard<std::mutex> lock(mutex);
        const bool mine = made_now && !made_now->done && made_now->id == id;
        if (mine) { made_now->enough = true; }
        return ok({ {"success", mine} });
    }));
    http.get("/moe/stats", wrap([&, ok](const server_http_req &) {
        json told = server_moe_stats_fork();
        told["open"] = json::parse(llama_pool_held_fork());
        told["server"] = { {"n_layer", n_layer.load()}, {"weights", weights.load()} };
        return ok(told);
    })); // .. stats .. of a chat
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
        const std::function<bool(int, int, int, int, int, const unsigned char *)> looker = [&](int step, int n_steps, int w, int h, int n, const unsigned char * data) {
            std::lock_guard<std::mutex> lock(mutex);
            const size_t size = (size_t) n * (h > 0 ? (size_t) w * h * 3 : 6);
            made_now->live = { {"step", step}, {"steps", n_steps}, {"width", w}, {"height", h}, {"n", n}, {"seed", run.o.seed}, {"data", base64::encode((const char *) data, size)} };
            changed.notify_all();
            return !made_now->enough.exchange(false); // of an object only this part of the work ends
        };
        const mtmd_gen_live_callback look = [](int32_t step, int32_t n_steps, int32_t w, int32_t h, int32_t n, const unsigned char * data, void * user) { return (*(const decltype(looker) *) user)(step, n_steps, w, h, n, data); };
        std::future<void> beside; // what is still written for the last clip
        bool started = false;
        try {
            started = run.start();
        } catch (const std::exception & e) {
            SRV_ERR("%s\n", e.what());
        }
        if (started) {
            changes  = run.edits() && !mtmd_gen_image_takes_refs(run.ctx.get()); // FLUX.2 makes a new picture when none is attached, but for edt and -edit
            upscales = mtmd_gen_image_upscale_factor(run.ctx.get()) > 1 || (mtmd_support_gen_object(run.ctx.get()) && !mtmd_gen_object_told(run.ctx.get()));
            clips = mtmd_gen_video_takes_first(run.ctx.get());
            size_t bytes = 0;
            n_layer = mtmd_gen_layers(run.ctx.get(), &bytes);
            weights = bytes;
            moves = mtmd_gen_object_told(run.ctx.get());
            asks  = mtmd_gen_object_moves(run.ctx.get());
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
            if (job->rest) {
                std::unique_lock<std::mutex> lock(mutex);
                if (queue.empty()) { // who asked is waiting for work meanwhile: not now
                    lock.unlock();
                    try { job->freed = run.rest(); } catch (const std::exception & e) { SRV_ERR("rest: %s\n", e.what()); }
                    lock.lock();
                }
                job->done = true;
                changed.notify_all();
                continue;
            }
            run.wake();
            const auto t0 = std::chrono::steady_clock::now();
            std::string file, error, mask, about;
            bool preview = false;
            try {
                run.o = job->o;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    made_now = job;
                }
                mtmd_gen_live(run.ctx.get(), job->looks_on ? look : nullptr, (void *) &looker);
                if (job->stop) { throw std::runtime_error("stopped"); }
                if (run.o.seed == UINT32_MAX) { run.o.seed = std::random_device{}(); } // told below the picture: the same one can be made again
                const auto made_from = [&](const std::string & what, const std::string & done, const std::string & end) {
                    namespace fs = std::filesystem;
                    const fs::path source = fs::u8path(what);
                    return source.parent_path() != fs::u8path(params.media_path + "x").parent_path() ? "" :
                        media_made_of(source.filename().u8string(), done, end, [&](const std::string & n) { return fs::exists(fs::u8path(params.media_path + n)); });
                };
                const auto made_of = [&](const std::string & done, const std::string & end) { return made_from(job->larger, done, end); };
                const auto draw = [&]() {
                run.o.images = job->pictures;
                if (run.o.images.empty() && (mtmd_gen_video_takes_first(run.ctx.get()) || job->edit)) { run.o.images = job->before; }
                run.o.mask   = job->mask;
                run.place_images();
                const auto gp = run.make_params();
                std::vector<unsigned char> out;
                const bool music = mtmd_support_gen_music(run.ctx.get());
                const bool told = mtmd_gen_object_told(run.ctx.get());
                bool onto = false; // the last object of the chat moves, not the figure of the model
                if (told && !job->larger.empty()) {
                    const glb_file object(job->larger);
                    onto = object.about.contains("skins");
                    if (onto) { mesh_move::figure_of(mesh_move::skeleton_of(object)); } // says now what would not go
                }
                file = told ? media_new_name("object-", (job->by + ".glb").c_str(), media_words(job->prompt, "")) : media_new_name(run.file_kind(gp.n_frames).first, (job->by + run.file_kind(gp.n_frames).second).c_str(), media_words(job->prompt, music ? "" : string_format("%dx%d", gp.width, gp.height)));
                std::chrono::steady_clock::time_point second;
                int n_steps = 0;
                const auto step = [&](int i, int n) {
                    const auto now = std::chrono::steady_clock::now();
                    if (i == 1) { second = now; }
                    n_steps = n;
                    std::lock_guard<std::mutex> lock(mutex);
                    job->told += step_line(i, n, std::chrono::duration<double>(now - second).count());
                    changed.notify_all();
                    return !job->stop && !stopping.load();
                };
                if (onto) { if (const std::string name = made_of(job->by, ".glb"); !name.empty()) { file = name; } }
                const auto parts = told ? mesh_move::parts_of(job->prompt) : std::vector<mesh_move::part>();
                std::vector<std::string> motions; // of each part, until they are one
                std::vector<float> seconds;
                const auto make_motion = [&]() {
                    if (!onto && parts.size() == 1 && parts[0].seconds == 0) { return run.tell(job->prompt, params.media_path + file, step); }
                    for (const auto & p : parts) {
                        if (p.seconds > 0) {
                            std::lock_guard<std::mutex> lock(mutex);
                            job->told += p.text + string_format(", %g s\n", p.seconds);
                            run.o.n_frames = std::max(20, (int) std::lround(p.seconds * 30)); // the shortest that it can, cut later
                        }
                        motions.push_back(params.media_path + file + "." + std::to_string(motions.size()) + ".motion");
                        seconds.push_back(p.seconds);
                        if (!run.tell(p.text, motions.back(), step)) { return false; }
                    }
                    return mesh_move::write(motions, seconds, onto ? job->larger : motions[0], params.media_path + file);
                };
                const auto clear_motions = [&]() { for (const auto & m : motions) { std::error_code ec; std::filesystem::remove(std::filesystem::u8path(m), ec); } };
                bool made = false;
                try { made = told ? make_motion() : run.make(job->prompt, out, step); } catch (...) { clear_motions(); throw; }
                clear_motions();
                about = "seed " + std::to_string(run.o.seed) + ", " + std::to_string(n_steps) + " steps";
                if (!run.warning.empty()) { about += ". Warning: " + run.warning; }
                if (!made) {
                    error = job->stop ? "stopped" : std::string(told ? "the motion" : "the picture") + " was not made, the server's log says why";
                } else if (told) {
                    if (!onto && !job->larger.empty()) { about += "\n\nthe object has no bones and stays as it is: give it some first, `rig.`"; }
                } else {
                    size_t n_samples = 0;
                    int32_t rate = 0;
                    const float * sound = mtmd_gen_image_sound(run.ctx.get(), 0, &n_samples, &rate);
                    if (mtmd_support_gen_music(run.ctx.get())) { n_samples = sound_samples(n_samples, rate, run.o.seconds); }
                    const std::string made_so = job->prompt + "\nSteps: " + std::to_string(n_steps) + ", Seed: " + std::to_string(run.o.seed) + string_format(", Size: %dx%d", gp.width, gp.height) + ", Model: " + name;
                    if (!write_result(params.media_path + file, gp.width, gp.height, gp.n_frames, run.o.fps > 0 ? run.o.fps : mtmd_gen_video_fps(run.ctx.get()), out.data(), sound, n_samples, rate, made_so, !one_message()) || !std::filesystem::exists(std::filesystem::u8path(params.media_path + file))) {
                        error = "failed to write " + params.media_path + file + (gp.n_frames > 1 && !music ? " (a clip needs ffmpeg)" : "");
                    } else {
                        if (!run.mask.empty()) { // can be given again: --mask mask-X.png
                            std::vector<unsigned char> grey;
                            for (const uint8_t v : run.mask) { grey.insert(grey.end(), { v, v, v, 255 }); }
                            const std::string name = media_new_name("mask-", ".png");
                            if (write_png(params.media_path + name, gp.width, gp.height, grey.data())) { mask = "\n\nmask: " + media_answer(job->url, name); }
                        }
                        if (gp.n_frames > 1 && !music && !one_message()) { beside = write_beside(params.media_path + file, gp.n_frames); preview = true; } // waits here for those of the last clip
                    }
                }
                };
                const auto enlarge = [&]() {
                    int n_frames = 1;
                    error = upscale_file(run.ctx.get(), job->larger, [&](bool clip) {
                        const std::string larger = "_x" + std::to_string(mtmd_gen_image_upscale_factor(run.ctx.get())) + job->by;
                        file = made_of(larger, clip ? ".mp4" : ".png");
                        if (file.empty()) { file = media_new_name(clip ? "clip-" : "picture-", (larger + (clip ? ".mp4" : ".png")).c_str()); }
                        preview = clip;
                        return params.media_path + file;
                    }, run.o.seed, run.o.scale, run.o.strength, [&](int n, int all) {
                        n_frames = n;
                        std::lock_guard<std::mutex> lock(mutex);
                        if (preview) { job->told += std::to_string(n) + (all > 0 ? " of " + std::to_string(all) : "") + " frames\n"; }
                        changed.notify_all();
                        return !job->stop && !stopping.load();
                    });
                    about = std::to_string(mtmd_gen_image_upscale_factor(run.ctx.get())) + " times larger";
                    if (error.empty() && preview && !one_message()) { beside = write_beside(params.media_path + file, n_frames); }
                };
                const auto build = [&]() {
                    const auto gp = run.make_params();
                    const bool cut = mtmd_gen_object_cuts_only(run.ctx.get());
                    file  = made_of(cut ? "_nobg" : job->by, cut ? ".png" : mtmd_gen_object_ending(run.ctx.get()));
                    if (file.empty()) { file = media_new_name(cut ? "picture-" : "object-", ((cut ? "_nobg" : job->by) + mtmd_gen_object_ending(run.ctx.get())).c_str()); }
                    about = cut ? "without its background" : mtmd_gen_object_bones_only(run.ctx.get()) ? "with bones" : mtmd_gen_object_motion_only(run.ctx.get()) ? "moves as in the clip" : "seed " + std::to_string(run.o.seed);
                    const bool onto = mtmd_gen_object_motion_only(run.ctx.get()) && !job->figure.empty() && glb_file(job->figure).about.contains("skins");
                    if (onto) {
                        mesh_move::figure_of(mesh_move::skeleton_of(glb_file(job->figure))); // says now what would not go
                        if (const std::string name = made_from(job->figure, job->by, ".glb"); !name.empty()) { file = name; }
                    }
                    const std::string motion = params.media_path + file + (onto ? ".motion" : "");
                    error = object_file(run.ctx.get(), job->larger, motion, run.o.seed, [&](const std::string & part) {
                        std::lock_guard<std::mutex> lock(mutex);
                        job->told += part + "\n";
                        changed.notify_all();
                        return !job->stop && !stopping.load();
                    }, job->boxes, job->prompt, &gp);
                    if (!onto && error.empty() && mtmd_gen_object_motion_only(run.ctx.get()) && !job->named.empty() && !mesh_move::name_motion(motion, job->named)) { error = "failed to write " + motion; }
                    if (onto) {
                        std::error_code ec;
                        try {
                            if (error.empty() && !mesh_move::write({ motion }, { 0.0f }, job->figure, params.media_path + file, /*clip=*/ true, job->named.empty() ? "motion" : job->named)) { error = "failed to write " + params.media_path + file; }
                        } catch (...) { std::filesystem::remove(std::filesystem::u8path(motion), ec); throw; }
                        std::filesystem::remove(std::filesystem::u8path(motion), ec);
                        about += ", on the bones of the last object";
                    }
                };
                if (job->larger.empty() || mtmd_gen_object_told(run.ctx.get())) { draw(); } else if (mtmd_support_gen_object(run.ctx.get())) { build(); } else { enlarge(); }
            } catch (const std::exception & e) {
                error = e.what();
            }
            run.o = own;
            if (!job->mask_file.empty()) { job->pictures.push_back(job->mask_file); }
            job->pictures.insert(job->pictures.end(), job->before.begin(), job->before.end());
            for (const auto & f : job->pictures) { std::error_code ec; std::filesystem::remove(std::filesystem::u8path(f), ec); } // copies of what came with the request
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            SRV_INF("%s%s in %.2f s\n", (params.media_path + file).c_str(), error.empty() ? "" : (" FAILED: " + error).c_str(), seconds);
            std::lock_guard<std::mutex> lock(mutex);
            job->seconds = job->enough ? 0 : seconds;
            job->file  = error.empty() ? media_answer(job->url, file, preview && !one_message()) + "\n\n" + about + mask : "";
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
