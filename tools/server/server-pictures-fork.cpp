// The server with a picture or video model: -m names its files as for the picture program, a chat request gets the name of the file that was made.
// The router starts it like a text model, so text and picture models swap as two text models do.

#include "server-pictures-fork.h"

#include "server-common.h"
#include "server-picture-request-fork.h"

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
        std::string prompt, id;
        gen_image_options o;
        std::string file, error;
        bool done = false;
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<work>> queue;
    std::atomic<bool> stopping { false };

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
        job->id     = gen_chatcmplid();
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
            return ok(answer_of(name, job->id, job->file, false));
        }
        auto res = std::make_unique<server_http_res>();
        res->content_type = "text/event-stream";
        res->data = "data: " + safe_json_to_str(answer_of(name, job->id, job->file, true)) + "\n\ndata: [DONE]\n\n";
        return res;
    });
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
        bool started = false;
        try {
            started = run.start();
        } catch (const std::exception & e) {
            SRV_ERR("%s\n", e.what());
        }
        if (started) {
            http.is_ready.store(true);
            install_signals();
            for (const auto & address : http.listening_addresses) {
                SRV_INF("a picture model listens on %s, its files go to %s\n", address.c_str(), params.media_path.empty() ? "the working folder" : params.media_path.c_str());
            }
            if (managed) {
                monitor = role.setup(shutdown_handler);
                role.notify_to_router(server_state_to_str(SERVER_STATE_READY), { {"output_modalities", json::array({ "image" })} });
            }
        } else {
            res = 1;
        }
        const gen_image_options own = run.o;
        int n_made = 0;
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
            try {
                run.o = job->o;
                const auto gp = run.make_params();
                std::vector<unsigned char> out;
                char when[32];
                const std::time_t now = std::time(nullptr);
                std::strftime(when, sizeof(when), "%Y%m%d-%H%M%S", std::localtime(&now));
                file = std::string(gp.n_frames > 1 ? "clip-" : "picture-") + when + "-" + std::to_string(++n_made) + (gp.n_frames > 1 ? ".mp4" : ".png");
                if (!run.make(job->prompt, out)) {
                    error = "the picture was not made, the server's log says why";
                } else {
                    size_t n_samples = 0;
                    int32_t rate = 0;
                    const float * sound = mtmd_gen_image_sound(run.ctx.get(), 0, &n_samples, &rate);
                    if (!write_result(params.media_path + file, gp.width, gp.height, gp.n_frames, run.o.fps, out.data(), sound, n_samples, rate) || !std::filesystem::exists(std::filesystem::u8path(params.media_path + file))) {
                        error = "failed to write " + params.media_path + file + (gp.n_frames > 1 ? " (a clip needs ffmpeg)" : "");
                    }
                }
            } catch (const std::exception & e) {
                error = e.what();
            }
            run.o = own;
            SRV_INF("%s%s in %.2f s\n", (params.media_path + file).c_str(), error.empty() ? "" : (" FAILED: " + error).c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::lock_guard<std::mutex> lock(mutex);
            job->file  = file;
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
