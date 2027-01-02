#include "server-common.h"
#include "http.h"
#include "server-teach-rules-fork.h"
#include "server-commands-fork.h"
#include "../cli/cli-commands-fork.h"
#include "splat-file-fork.h"
#include "own-folder-fork.h"
#include "server-read-fork.h"
#include "server-settings-fork.h"
#include "server-hardware-fork.h"
#include "server-hear-fork.h"
#include "server-models-list-fork.h"
#include "server-place-fork.h"
#include "server-pictures-fork.h"
#include "mtmd-parts.h"
#include "base64.hpp"
#include "server-models.h"
#include "server-context.h"
#include "server-stream.h"

#include "build-info.h"
#include "preset.h"
#include "download.h"
#include "fit.h"
#include "hf-cache.h"
#include "http.h"
#include "subproc.h"

#include <cpp-httplib/httplib.h> // TODO: remove this once we use HTTP client from download.h
#include <optional>

#include <functional>
#include <optional>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <deque>
#include <queue>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <cstring>

#ifndef _WIN32
extern char **environ;
#endif

#define DEFAULT_STOP_TIMEOUT 10 // seconds

// note: SIGPIPE is ignored by the server
static void request_child_exit(server_subproc & proc) {
    FILE * stdin_file = proc.sproc.stdin_file();
    if (stdin_file) {
        fprintf(stdin_file, "%s\n", CMD_ROUTER_TO_CHILD_EXIT);
        fflush(stdin_file);
    }
}

// single-threaded, watching all child processes at once
struct server_monitor {
    server_monitor(server_models & models) : models(models) {
        th = std::thread([this]() { run(); });
    }

    ~server_monitor() {
        push({ cmd_t::QUIT, {}, "", 0, false });
        th.join();
    }

    // thread-safe
    // kill_after > 0: force-kill the child after that many seconds
    void watch(const std::string & name, std::shared_ptr<server_subproc> proc, server_role_type role, int port, int kill_after = 0) {
        child_t c;
        c.name = name;
        c.proc = std::move(proc);
        c.role = role;
        c.port = port;
        if (kill_after > 0) {
            c.deadline = ggml_time_ms() + (int64_t) kill_after * 1000;
        }
        if (!c.proc->has_output()) {
            SRV_ERR("failed to get stdout/stderr of child process for name=%s\n", name.c_str());
            c.eof = true;
        }
        push({ cmd_t::WATCH, std::move(c), "", 0, false });
    }

    // thread-safe
    void stop(const std::string & name, int stop_timeout, bool send_exit) {
        push({ cmd_t::STOP, {}, name, stop_timeout, send_exit });
    }

private:
    struct child_t {
        std::string name;
        std::shared_ptr<server_subproc> proc;
        server_role_type role = SERVER_ROLE_INSTANCE;
        int port = 0;
        std::string buf[SERVER_SUBPROC_STREAMS]; // partial line of each pipe
        bool eof = false;     // output closed, waiting for the process to be reaped
        int64_t deadline = 0; // force-kill time in ms, 0 when no stop is pending
        bool stop_asked = false;
    };

    struct cmd_t {
        enum { WATCH, STOP, QUIT } type;
        child_t child;
        std::string name;
        int  stop_timeout;
        bool send_exit;
    };

    void push(cmd_t && cmd) {
        {
            std::lock_guard<std::mutex> lk(mu);
            cmds.push_back(std::move(cmd));
        }
        waiter.wake();
    }

    // returns true if the loop should exit
    bool handle_commands() {
        std::deque<cmd_t> batch;
        {
            std::lock_guard<std::mutex> lk(mu);
            batch.swap(cmds);
        }
        for (auto & cmd : batch) {
            switch (cmd.type) {
                case cmd_t::WATCH:
                    children.push_back(std::move(cmd.child));
                    break;
                case cmd_t::STOP:
                    // the newest child with this name is the one the registry knows
                    for (auto it = children.rbegin(); it != children.rend(); ++it) {
                        // a measure child has the same name, skip it
                        if (it->name != cmd.name || it->role == SERVER_ROLE_MEASURE) {
                            continue;
                        }
                        if (cmd.send_exit && !it->eof) {
                            request_child_exit(*it->proc);
                        }
                        it->stop_asked = true;
                        it->deadline = ggml_time_ms() + (int64_t) cmd.stop_timeout * 1000;
                        break;
                    }
                    break;
                case cmd_t::QUIT:
                    return true;
            }
        }
        return false;
    }

    // read what the child wrote, handle its commands and forward its logs, line by line
    void read_output(child_t & c) {
        for (int i = 0; i < SERVER_SUBPROC_STREAMS; i++) {
            read_stream(c, (server_subproc_stream) i);
        }
        c.eof = c.proc->output_closed();
    }

    void read_stream(child_t & c, server_subproc_stream stream) {
        char chunk[4096];
        std::string & buf = c.buf[stream];
        bool closed = false;
        while (true) {
            int n = c.proc->read_output(stream, chunk, sizeof(chunk));
            if (n < 0) {
                closed = true;
                break;
            }
            if (n == 0) {
                break;
            }
            buf.append(chunk, (size_t) n);
            size_t start = 0;
            while (true) {
                size_t nl = buf.find('\n', start);
                if (nl == std::string::npos) {
                    break;
                }
                on_line(c, stream, buf.substr(start, nl + 1 - start));
                start = nl + 1;
            }
            buf.erase(0, start);
            if (buf.size() > max_line) {
                buf.clear(); // a child that never writes a newline must not grow this without bound
            }
        }
        if (closed && !buf.empty()) {
            on_line(c, stream, buf);
            buf.clear();
        }
    }

    void on_line(child_t & c, server_subproc_stream stream, const std::string & line) {
        if (stream == SERVER_SUBPROC_STDERR) {
            LOGV(LOG_LEVEL_WARN, "[%5d] %s", c.port, line.c_str()); // forward log; the command line shows it with -v only
            if (c.role != SERVER_ROLE_MEASURE) {
                if (place_no_room(line)) { std::lock_guard<std::mutex> lk(models.mutex); models.place_said.insert(c.name); }
                models.on_child_log(c.name, line);
            }
        } else if (string_starts_with(line, CMD_CHILD_TO_ROUTER_STATE)) {
            LOG_DBG("[%5d] %s", c.port, line.c_str()); // prevent spamming the log
            models.handle_child_state(c.name, c.role, line);
        } else {
            SRV_WRN("[%5d] unexpected output on the command pipe: %s", c.port, line.c_str());
        }
    }

    void run() {
        while (true) {
            if (handle_commands()) {
                return;
            }

            // wait for output, a wakeup, or the next deadline;
            // a child whose output closed is polled for its exit every 50 ms
            int64_t now     = ggml_time_ms();
            int64_t timeout = -1;
            for (const auto & c : children) {
                if (c.eof) {
                    timeout = timeout < 0 ? 50 : std::min<int64_t>(timeout, 50);
                }
                if (c.deadline) {
                    int64_t d = std::max<int64_t>(0, c.deadline - now);
                    timeout = timeout < 0 ? d : std::min(timeout, d);
                }
            }
            std::vector<server_subproc *> procs;
            std::vector<child_t *>        owners;
            for (auto & c : children) {
                if (!c.eof) {
                    procs.push_back(c.proc.get());
                    owners.push_back(&c);
                }
            }
            std::vector<bool> ready;
            waiter.wait(procs, ready, timeout);
            for (size_t i = 0; i < owners.size(); i++) {
                if (ready[i]) {
                    read_output(*owners[i]);
                }
            }

            // deadlines and exits
            now = ggml_time_ms();
            for (auto it = children.begin(); it != children.end();) {
                if (it->deadline && now >= it->deadline && !it->proc->stopped.load(std::memory_order_acquire)) {
                    SRV_WRN("force-killing child process for name=%s after timeout\n", it->name.c_str());
                    it->proc->terminate();
                    it->deadline = 0;
                }
                if (it->eof && !it->proc->is_alive()) {
                    int exit_code = it->proc->join();
                    it->proc->stopped.store(true, std::memory_order_release);
                    models.on_child_exit(it->name, it->proc, it->role, exit_code);
                    if (exit_code != 0 && !it->stop_asked && it->role != SERVER_ROLE_MEASURE) { // it broke: its request only sees a closed connection
                        SRV_ERR("the process of %s ended by itself with status %d (0x%x)\n", it->name.c_str(), exit_code, (unsigned) exit_code);
                    }
                    SRV_INF("instance name=%s exited with status %d\n", it->name.c_str(), exit_code);
                    it = children.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    static constexpr size_t max_line = 1024 * 1024;

    server_models & models;
    std::mutex mu;
    std::deque<cmd_t> cmds;
    std::vector<child_t> children; // monitor thread only
    server_subproc::waiter waiter;
    std::thread th;
};

// short loopback budget for the resumable stream router to child JSON calls (probe, lookup,
// delete). distinct from params.timeout_read/write which only applies to the generation proxy
static constexpr int STREAM_LOOKUP_TIMEOUT_MS = 250;

// router already checked the origin; child sees a loopback Host, so do not forward origin headers
static bool is_browser_origin_header(const std::string & key) {
    std::string lower = key;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    return lower == "origin" || lower.compare(0, 10, "sec-fetch-") == 0;
}

static std::map<std::string, std::string> child_request_headers(const std::map<std::string, std::string> & headers) {
    std::map<std::string, std::string> out;
    for (const auto & [key, value] : headers) {
        if (!is_browser_origin_header(key)) {
            out.emplace(key, value);
        }
    }
    return out;
}

// the options the router owns, a child never gets them from a preset or a spawn request
static const char * ROUTER_RESERVED_ARGS[] = {
    "LLAMA_ARG_SSL_KEY_FILE",
    "LLAMA_ARG_SSL_CERT_FILE",
    "LLAMA_API_KEY",
    "LLAMA_ARG_API_KEY_FILE",
    "LLAMA_ARG_MODELS_DIR",
    "LLAMA_ARG_MODELS_MAX",
    "LLAMA_ARG_MODELS_MEMORY_MARGIN",
    "LLAMA_ARG_MODELS_PRESET",
    "LLAMA_ARG_MODELS_AUTOLOAD",
    "LLAMA_ARG_CONNECT",
    "LLAMA_ARG_CONNECT_CODE",
    "LLAMA_ARG_MCP_SERVERS_CONFIG",
    "LLAMA_ARG_MCP_SERVERS_JSON",
    "LLAMA_ARG_SERVICE_SOCK",
};

template<auto... fields>
static bool same_option(const common_params & a, const common_params & b) {
    return ((a.*fields == b.*fields) && ...);
}

template<std::string common_params::* field>
static bool same_path(const common_params & a, const common_params & b) {
    if (a.*field == b.*field) {
        return true;
    }
    std::error_code ec;
    return std::filesystem::equivalent(a.*field, b.*field, ec);
}

struct router_option {
    using compare_fn = bool (*)(const common_params &, const common_params &);
    compare_fn matches;
    bool is_path;

    router_option(compare_fn matches, bool is_path = false) : matches(matches), is_path(is_path) {}
};

static const std::map<std::string, router_option> ROUTER_OPTIONS = {
    {"LLAMA_ARG_SSL_KEY_FILE",                    {same_path<&common_params::ssl_file_key>, true}},
    {"LLAMA_ARG_SSL_CERT_FILE",                   {same_path<&common_params::ssl_file_cert>, true}},
    {"LLAMA_API_KEY",                             same_option<&common_params::api_keys>},
    {"LLAMA_ARG_API_KEY_FILE",                    {same_option<&common_params::api_keys>, true}},
    {"LLAMA_ARG_MODELS_DIR",                      {same_path<&common_params::models_dir>, true}},
    {"LLAMA_ARG_MODELS_MAX",                      same_option<&common_params::models_max>},
    {"LLAMA_ARG_MODELS_MEMORY_MARGIN",            same_option<&common_params::models_memory_margin>},
    {"LLAMA_ARG_MODELS_PRESET",                   {same_path<&common_params::models_preset>, true}},
    {"LLAMA_ARG_MODELS_AUTOLOAD",                 same_option<&common_params::models_autoload>},
    {"LLAMA_ARG_CONNECT",                         same_option<&common_params::server_connect>},
    {"LLAMA_ARG_CONNECT_CODE",                    same_option<&common_params::server_connect_code>},
    {"LLAMA_ARG_MCP_SERVERS_CONFIG",              {same_path<&common_params::mcp_servers_config>, true}},
    {"LLAMA_ARG_MCP_SERVERS_JSON",                same_option<&common_params::mcp_servers_json>},
    {"LLAMA_ARG_HOST",                            same_option<&common_params::hostnames>},
    {"LLAMA_ARG_PORT",                            same_option<&common_params::port>},
    {"LLAMA_ARG_API_PREFIX",                      same_option<&common_params::api_prefix>},
    {"LLAMA_ARG_THREADS_HTTP",                    same_option<&common_params::n_threads_http>},
    {"LLAMA_ARG_TIMEOUT",                         same_option<&common_params::timeout_read>},
    {"LLAMA_ARG_AGENT",                           same_option<&common_params::server_tools, &common_params::ui_mcp_proxy>},
    {"LLAMA_ARG_TOOLS",                           same_option<&common_params::server_tools>},
    {"LLAMA_ARG_TOOLS_RUNTIME",                   same_option<&common_params::server_tools_runtime>},
    {"LLAMA_ARG_ALLOW_UNAUTHENTICATED_TOOLS",     same_option<&common_params::server_tools_allow_unauth>},
    {"LLAMA_ARG_CORS_ORIGINS",                    same_option<&common_params::cors_origins>},
    {"LLAMA_ARG_CORS_HEADERS",                    same_option<&common_params::cors_headers>},
    {"LLAMA_ARG_CORS_METHODS",                    same_option<&common_params::cors_methods>},
    {"LLAMA_ARG_CORS_CREDENTIALS",                same_option<&common_params::cors_credentials>},
    {"LLAMA_ARG_UI",                              same_option<&common_params::ui>},
    {"LLAMA_ARG_UI_CONFIG",                       same_option<&common_params::ui_config_json>},
    {"LLAMA_ARG_UI_CONFIG_FILE",                  {same_option<&common_params::ui_config_json>, true}},
    {"LLAMA_ARG_UI_MCP_PROXY",                    same_option<&common_params::ui_mcp_proxy>},
    {"LLAMA_ARG_UI_MCP_PROXY_ALLOW_PRIVATE_URLS", same_option<&common_params::ui_mcp_proxy_allow_private_urls>},
};

common_preset server_models_router_options(const common_preset & preset) {
    common_preset router;
    for (const auto & [opt, value] : preset.options) {
        if (opt.env && ROUTER_OPTIONS.count(opt.env)) {
            router.options[opt] = value;
        }
    }
    return router;
}

static void check_router_options(const common_preset & preset, const common_params & current,
                                 const common_preset_context & ctx, const server_models::spawn_options & opts) {
    auto router = server_models_router_options(preset);
    common_preset auth;
    for (const char * key : { "LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE" }) {
        auto it = opts.env.find(key);
        if (it != opts.env.end()) {
            auth.set_option(ctx, key, it->second);
        }
    }
    if (router.options.empty() && auth.options.empty()) {
        return;
    }
    common_params wanted;
    try {
        for (auto * source : { &auth, &router }) {
            for (auto & [opt, value] : source->options) {
                if (!opts.cwd.empty() && !value.empty() && ROUTER_OPTIONS.at(opt.env).is_path) {
                    value = (std::filesystem::path(opts.cwd) / value).string();
                }
            }
            source->apply_to_params(wanted);
        }
    } catch (const std::exception &) {
        throw std::invalid_argument("invalid router options");
    }
    std::vector<std::string> differ;
    for (const auto & [opt, value] : auth.options) {
        if (!ROUTER_OPTIONS.at(opt.env).matches(current, wanted)) {
            differ.push_back(opt.env);
        }
    }
    for (const auto & [opt, value] : router.options) {
        if (!ROUTER_OPTIONS.at(opt.env).matches(current, wanted)) {
            differ.push_back(!opt.args_neg.empty() && value == "0" ? opt.args_neg.back() : opt.args.back());
        }
    }
    if (!differ.empty()) {
        throw std::invalid_argument("the running llama service uses other values for " + string_join(differ, ", ") +
                                    "; restart it with 'llama service restart' and these options");
    }
}

static void unset_reserved_args(common_preset & preset, bool unset_model_args) {
    for (const char * key : ROUTER_RESERVED_ARGS) {
        preset.unset_option(key);
    }
    if (unset_model_args) {
        preset.unset_option("LLAMA_ARG_MODEL");
        preset.unset_option("LLAMA_ARG_SHARD");
        preset.unset_option("LLAMA_ARG_MMPROJ");
        preset.unset_option("LLAMA_ARG_ALIAS");
        preset.unset_option("LLAMA_ARG_HF_REPO");
    }
}

static std::vector<std::string> get_environment() {
    std::vector<std::string> env;

#ifdef _WIN32
    LPWCH env_block = GetEnvironmentStringsW();
    if (!env_block) {
        return env;
    }
    for (LPWCH e = env_block; *e; e += wcslen(e) + 1) {
        env.emplace_back(wstring_to_utf8(e));
    }
    FreeEnvironmentStringsW(env_block);
#else
    if (environ == nullptr) {
        return env;
    }
    for (char ** e = environ; *e != nullptr; e++) {
        env.emplace_back(*e);
    }
#endif

    return env;
}

void server_model_meta::update_args(common_preset_context & ctx_preset, std::string bin_path) {
    // update params
    unset_reserved_args(preset, false);
    preset.set_option(ctx_preset, "LLAMA_ARG_HOST",  CHILD_ADDR);
    preset.set_option(ctx_preset, "LLAMA_ARG_PORT",  std::to_string(port));
    preset.set_option(ctx_preset, "LLAMA_ARG_ALIAS", name);
    // the child output goes through the router to its terminal, so it follows the router colors
    preset.set_option(ctx_preset, "LLAMA_ARG_LOG_COLORS", common_log_get_colors(common_log_main()) ? "on" : "off");
    // TODO: maybe validate preset before rendering ?
    // render args
    args = preset.to_args(bin_path);

    // unified binary dispatches by subcommand, re-inject it right after the
    // binary path so the child starts as 'llama serve ...' not 'llama ...'
    const char * app_cmd = std::getenv("LLAMA_APP_CMD");
    if (app_cmd != nullptr && app_cmd[0] != '\0' && !bin_path.empty()) {
        args.insert(args.begin() + 1, app_cmd);
    }
}

void server_model_meta::update_caps(const common_params & base) {
    // reset to the default so a failed refresh cannot keep old values
    architecture = server_model_architecture_json(false, false, false, {"text"});
    n_ctx_train  = 0;

    // resolve the model file offline; do not download
    common_params params;
    params.model = base.model;
    // --no-mmproj applies to child models and blocks auto-attached projectors
    params.no_mmproj = base.no_mmproj;
    try {
        preset.apply_to_params(params, {
            "LLAMA_ARG_MODEL",
            "LLAMA_ARG_MODEL_URL",
            "LLAMA_ARG_MMPROJ",
            "LLAMA_ARG_MMPROJ_URL",
            "LLAMA_ARG_MMPROJ_AUTO",
            "LLAMA_ARG_HF_REPO",
            "LLAMA_ARG_HF_FILE",
        });
        params.offline = true;
        common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, params);
    } catch (const std::exception & e) {
        LOG_WRN("failed to resolve the model of '%s': %s\n", name.c_str(), e.what());
        return;
    }

    bool inp_image = false;
    bool inp_audio = false;
    bool gen_audio = false;
    try {
        if (!params.no_mmproj && !params.mmproj.path.empty()) {
            mtmd_caps caps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
            inp_image = caps.inp_vision;
            inp_audio = caps.inp_audio;
            gen_audio = caps.gen_audio;
        }
    } catch (const std::exception & e) {
        LOG_WRN("failed to read the multimodal capabilities of '%s': %s\n", name.c_str(), e.what());
        // keep the output modalities from the GGUF metadata
    }

    // read the output modalities and the trained context from the GGUF metadata
    std::vector<std::string> output_modalities = {"text"};
    if (!params.model.path.empty()) {
        const common_gguf_info info = common_get_gguf_info(params.model.path);
        // same rule as mtmd_helper_get_capabilities()
        const bool can_chat = !gen_audio || info.has_chat_tmpl;
        output_modalities = server_model_output_modalities(info.decision_type, can_chat, gen_audio);
        n_ctx_train       = info.n_ctx_train;
    }

    // offline discovery cannot see video; a loaded model reports it
    architecture = server_model_architecture_json(inp_image, inp_audio, false, output_modalities);
}

//
// server_models
//

bool common_chat_commands_fork(); // arg.cpp, -sint
const std::string & common_chat_separator_fork(); // arg.cpp, -ssep
static std::map<std::string, std::string> g_chat_start; // fork: the model options the server got at its start

static std::vector<std::string> chat_download_folders();
static std::string beside_program(const char * name);
static std::string chat_models_dir(const common_params & params);
// every models.ini: the user's own come first, an update of the program leaves them as they are. The shipped one is the last
static std::vector<std::string> chat_lists(const common_params & params) {
    std::vector<std::string> lists;
    for (const auto & folder : model_folders_looked(chat_models_dir(params), chat_download_folders())) { lists.push_back((std::filesystem::u8path(folder) / "models.ini").u8string()); }
    lists.push_back(beside_program("models.ini"));
    return lists;
}
server_models::server_models(
        const common_params & params,
        int argc,
        char ** argv)
            : ctx_preset(LLAMA_EXAMPLE_SERVER),
              base_params(params),
              base_env(get_environment()),
              base_preset(ctx_preset.load_from_args(argc, argv)),
              sched(std::make_unique<server_models_sched>(*this)),
              monitor(std::make_unique<server_monitor>(*this)) {
    // propagate base params to child
    unset_reserved_args(base_preset, true);

    // fork: -sint: the model of the start is that of a chat that has named none, not an option of every model
    if (common_chat_commands_fork()) {
        for (auto it = base_preset.options.begin(); it != base_preset.options.end();) {
            const auto & names = it->first.args;
            const auto is = [&](const char * name) { return std::find_if(names.begin(), names.end(), [&](const auto & a) { return std::string(a) == name; }) != names.end(); };
            const char * key = nullptr;
            for (const char * k : { "--lora", "--lora-scaled", "-lorah", "-loral", "-mh", "-ml" }) { if (is(k)) { key = k; } }
            if (key) { g_chat_start[key] = it->second; }
            it = key || is("-sint") || is("-ssep") ? base_preset.options.erase(it) : std::next(it);
        }
        if (!params.model.hf_repo.empty())    { g_chat_start["-hf"] = params.model.hf_repo; }
        else if (!params.model.path.empty())  { g_chat_start["-m"]  = params.model.path; }
        if (!params.mmproj.path.empty())      { g_chat_start["--mmproj"] = params.mmproj.path; }
    }

    // do not propagate these options, but allow preset to explicitly set them
    base_preset.unset_option("LLAMA_ARG_LOG_FILE");

    // set binary path
    try {
        bin_path = get_server_exec_path().string();
    } catch (const std::exception & e) {
        bin_path = argv[0];
        SRV_WRN("failed to get server executable path: %s\n", e.what());
        SRV_WRN("using original argv[0] as fallback: %s\n", argv[0]);
    }

    const std::string shipped = (get_server_exec_path().parent_path() / "models.ini").u8string();
    models_config_use(beside_program("config.ini"));
    models_alias_use(chat_lists(params));
    models_known_use(models_known(shipped));
    unfinished_downloads.load();
    load_models();
    debug_fake_timing = !common_get_env("LLAMA_SERVER_DEBUG_FAKE_TIMING").empty();
}

server_models::~server_models() = default;

void server_models::instance_t::request_exit() const {
    if (subproc) {
        request_child_exit(*subproc);
    }
}

// aliases and tags from the --alias and --tags options of the preset (comma-separated)
static void parse_aliases_tags(server_model_meta & meta) {
    std::string alias_str;
    if (meta.preset.get_option("LLAMA_ARG_ALIAS", alias_str) && !alias_str.empty()) {
        for (auto & alias : string_split<std::string>(alias_str, ',')) {
            alias = string_strip(alias);
            if (!alias.empty()) {
                meta.aliases.insert(alias);
            }
        }
    }
    std::string tags_str;
    if (meta.preset.get_option("LLAMA_ARG_TAGS", tags_str) && !tags_str.empty()) {
        for (auto & tag : string_split<std::string>(tags_str, ',')) {
            tag = string_strip(tag);
            if (!tag.empty()) {
                meta.tags.insert(tag);
            }
        }
    }
}

void server_models::add_model(server_model_meta && meta) {
    if (mapping.find(meta.name) != mapping.end()) {
        throw std::runtime_error(string_format("model '%s' appears multiple times", meta.name.c_str()));
    }

    // check model name does not conflict with existing aliases
    for (const auto & [key, inst] : mapping) {
        if (inst.meta.aliases.count(meta.name)) {
            throw std::runtime_error(string_format("model name '%s' conflicts with alias of model '%s'",
                meta.name.c_str(), key.c_str()));
        }
    }

    parse_aliases_tags(meta);

    // validate aliases do not conflict with existing names or aliases
    for (const auto & alias : meta.aliases) {
        if (mapping.find(alias) != mapping.end()) {
            throw std::runtime_error(string_format("alias '%s' for model '%s' conflicts with existing model name",
                alias.c_str(), meta.name.c_str()));
        }
        for (const auto & [key, inst] : mapping) {
            if (inst.meta.aliases.count(alias)) {
                throw std::runtime_error(string_format("alias '%s' for model '%s' conflicts with alias of model '%s'",
                    alias.c_str(), meta.name.c_str(), key.c_str()));
            }
        }
    }

    meta.update_args(ctx_preset, bin_path); // render args
    meta.update_caps(base_params);
    std::string name = meta.name;
    mapping[name] = instance_t{
        /* subproc */ nullptr,
        /* meta    */ std::move(meta)
    };
}

static bool has_sidecar(const std::vector<std::string> & sidecars, const std::string & kind) {
    return std::find(sidecars.begin(), sidecars.end(), kind) != sidecars.end();
}

// reject a sidecar kind no download can pull
static void check_sidecar(const std::string & kind) {
    std::vector<std::string> kinds;
    for (const auto & s : common_download_sidecars()) {
        kinds.emplace_back(s.name);
    }
    if (!has_sidecar(kinds, kind)) {
        throw std::invalid_argument("unknown sidecar '" + kind + "', expected one of " + string_join(kinds, ", "));
    }
}

// the sidecars a download asks for; by default the ones -hf pulls without a draft type
static std::vector<std::string> parse_sidecars(const json & body) {
    std::vector<std::string> defaults;
    for (const auto & s : common_download_sidecars()) {
        if (!s.draft) {
            defaults.emplace_back(s.name);
        }
    }
    std::vector<std::string> sidecars = json_value(body, "sidecars", defaults);
    for (const auto & kind : sidecars) {
        check_sidecar(kind);
    }
    return sidecars;
}

// the download options of a model with its sidecars, the plan a removal purges partials from
static common_download_opts sidecar_download_opts(const common_params & params, const std::vector<std::string> & sidecars) {
    common_download_opts opts;
    opts.bearer_token = params.hf_token;
    for (const auto & kind : sidecars) {
        common_download_opts_add_sidecar(opts, kind);
    }
    return opts;
}

// the HF repo a model resolves from: a preset names its own, a cached model is
// listed under it, and a local file or a models dir entry has none
static std::string model_hf_repo(const server_model_meta & meta) {
    std::string hf_repo;
    if (meta.preset.get_option("LLAMA_ARG_HF_REPO", hf_repo) && !hf_repo.empty()) {
        return hf_repo;
    }
    return meta.source == SERVER_MODEL_SOURCE_CACHE ? meta.name : "";
}

// the sidecar kinds of a HF repo present on disk, as the offline plan resolves them
static json cached_sidecars(const std::string & hf_repo) {
    common_params_model model;
    model.hf_repo = hf_repo;

    common_download_opts opts;
    opts.offline = true;
    for (const auto & s : common_download_sidecars()) {
        opts.*s.opt = true;
    }

    return common_download_plan_sidecars(common_download_get_hf_plan(model, opts));
}

// replace any inherited value of `key` in a child environment
static void set_child_env(std::vector<std::string> & env, const std::string & key, const std::string & value) {
    env.erase(std::remove_if(env.begin(), env.end(), [&](const std::string & e) {
        return e.rfind(key + "=", 0) == 0;
    }), env.end());
    env.push_back(key + "=" + value);
}

// where the unfinished downloads are remembered, inside the model cache
static std::string unfinished_downloads_path() {
    return hf_cache::get_cache_path() + "/unfinished-downloads.json";
}

void server_unfinished_downloads::load() {
    std::ifstream in(unfinished_downloads_path());
    if (!in) {
        return;
    }
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::lock_guard<std::mutex> lk(mutex);
    try {
        json data = json::parse(raw);
        for (const auto & d : data.value("downloads", json::array())) {
            server_unfinished_download download;
            download.model    = json_value(d, "model", std::string());
            download.sidecars = json_value(d, "sidecars", std::vector<std::string>());
            for (const auto & p : d.value("partials", json::array())) {
                download.partials.push_back({ json_value(p, "kind", std::string()), json_value(p, "path", std::string()) });
            }
            if (!download.model.empty()) {
                downloads.push_back(std::move(download));
            }
        }
    } catch (const std::exception & e) {
        LOG_WRN("failed to read unfinished downloads: %s\n", e.what());
    }
}

void server_unfinished_downloads::save() {
    json data;
    data["downloads"] = json::array();
    for (const auto & d : downloads) {
        json partials = json::array();
        for (const auto & p : d.partials) {
            partials.push_back({ {"kind", p.kind}, {"path", p.path} });
        }
        data["downloads"].push_back({ {"model", d.model}, {"sidecars", d.sidecars}, {"partials", partials} });
    }
    try {
        fs_write_atomic(unfinished_downloads_path(), data.dump());
    } catch (const std::exception & e) {
        LOG_WRN("failed to record unfinished downloads: %s\n", e.what());
    }
}

void server_unfinished_downloads::delete_partials(const std::vector<common_download_partial> & parts) {
    for (const auto & p : parts) {
        const bool shared = std::any_of(downloads.begin(), downloads.end(), [&](const server_unfinished_download & d) {
            return std::any_of(d.partials.begin(), d.partials.end(), [&](const common_download_partial & q) {
                return q.path == p.path;
            });
        });
        if (shared) {
            continue;
        }
        std::error_code ec;
        std::filesystem::remove(p.path, ec);
    }
}

void server_unfinished_downloads::add(const server_unfinished_download & download) {
    std::lock_guard<std::mutex> lk(mutex);
    std::vector<common_download_partial> stale;
    auto it = std::find_if(downloads.begin(), downloads.end(), [&](const auto & d) { return d.model == download.model; });
    if (it != downloads.end()) {
        stale = std::move(it->partials);
        *it = download;
    } else {
        downloads.push_back(download);
    }
    save();
    delete_partials(stale);
}

void server_unfinished_downloads::forget(const std::string & model) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = std::find_if(downloads.begin(), downloads.end(), [&](const auto & d) { return d.model == model; });
    if (it != downloads.end()) {
        downloads.erase(it);
        save();
    }
}

bool server_unfinished_downloads::remove(const std::string & model) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = std::find_if(downloads.begin(), downloads.end(), [&](const auto & d) { return d.model == model; });
    if (it == downloads.end()) {
        return false;
    }
    auto partials = std::move(it->partials);
    downloads.erase(it);
    save();
    delete_partials(partials);
    return true;
}

bool server_unfinished_downloads::remove_sidecar(const std::string & model, const std::string & kind) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = std::find_if(downloads.begin(), downloads.end(), [&](const auto & d) { return d.model == model; });
    if (it == downloads.end() || !has_sidecar(it->sidecars, kind)) {
        return false;
    }
    it->sidecars.erase(std::remove(it->sidecars.begin(), it->sidecars.end(), kind), it->sidecars.end());

    std::vector<common_download_partial> dropped;
    auto & partials = it->partials;
    auto pos = std::stable_partition(partials.begin(), partials.end(), [&](const common_download_partial & p) {
        return p.kind != kind;
    });
    dropped.assign(pos, partials.end());
    partials.erase(pos, partials.end());

    save();
    delete_partials(dropped);
    return true;
}

std::vector<server_unfinished_download> server_unfinished_downloads::get_all() {
    std::lock_guard<std::mutex> lk(mutex);
    return downloads;
}

std::vector<server_unfinished_download> server_models::unfinished_downloads_get() {
    return unfinished_downloads.get_all();
}

void server_models::unfinished_downloads_remove(const std::string & name) {
    // under the lock, so a download of the same tag cannot start while its files go
    std::lock_guard<std::mutex> lk(mutex);
    if (mapping.find(name) != mapping.end()) {
        throw std::invalid_argument("model '" + name + "' is downloading");
    }
    // a name with no record is no model: its files belong to the cached tags of the repo
    if (!unfinished_downloads.remove(name)) {
        throw std::runtime_error("model name=" + name + " is not found");
    }
    bool ok = common_download_remove(name);
    SRV_INF("removing unfinished download name=%s (%s)\n", name.c_str(), ok ? "succeeded" : "nothing cached");
    // other clients still list it as a paused download
    notify_sse("model_remove", name, {});
}

bool server_models::remove_sidecar(const std::string & name, const std::string & kind) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end() && (it->second.meta.is_running() || it->second.meta.status == SERVER_MODEL_STATUS_DOWNLOADING)) {
        throw std::invalid_argument("model '" + name + "' is in use, unload it first");
    }
    // a sidecar that only ever landed as a partial is still something removed
    bool ok = unfinished_downloads.remove_sidecar(name, kind);
    ok = common_download_remove_sidecars(name, sidecar_download_opts(base_params, { kind })) || ok;
    SRV_INF("removing sidecar %s of model name=%s (%s)\n", kind.c_str(), name.c_str(), ok ? "succeeded" : "nothing cached");
    return ok;
}

void server_models::notify_sse(const std::string & event, const std::string & model_id, const json & data) {
    sse.notify(event, model_id, data);
}

void server_models::load_models() {
    // Phase 1: load presets from all sources - pure I/O, no lock needed
    // 1. cached models
    common_presets cached_models = ctx_preset.load_from_cache();
    SRV_TRC("Loaded %zu cached model presets from %s\n", cached_models.size(), hf_cache::get_cache_path().c_str());
    // 2. local models from --models-dir
    common_presets local_models;
    if (!base_params.models_dir.empty()) {
        for (const auto & folder : model_folders(base_params.models_dir)) { // fork: several, commas between them
            for (auto & [key, preset] : ctx_preset.load_from_models_dir(folder)) { local_models.emplace(key, std::move(preset)); }
        }
        SRV_TRC("Loaded %zu local model presets from %s\n", local_models.size(), base_params.models_dir.c_str());
    }
    // 3. custom-path models from presets
    common_preset global = {};
    common_presets custom_presets = {};
    if (!base_params.models_preset.empty()) {
        custom_presets = ctx_preset.load_from_ini(base_params.models_preset, global);
        SRV_TRC("Loaded %zu custom model presets from %s\n", custom_presets.size(), base_params.models_preset.c_str());
    }

    // cascade, apply global preset first
    cached_models  = ctx_preset.cascade(global, cached_models);
    local_models   = ctx_preset.cascade(global, local_models);
    custom_presets = ctx_preset.cascade(global, custom_presets);

    // note: if a model exists in both cached and local, local takes precedence
    common_presets final_presets;
    std::unordered_map<std::string, server_model_source> source_map;
    for (const auto & [name, preset] : cached_models) {
        final_presets[name] = preset;
        source_map[name] = SERVER_MODEL_SOURCE_CACHE;
    }
    for (const auto & [name, preset] : local_models)  {
        final_presets[name] = preset;
        source_map[name] = SERVER_MODEL_SOURCE_MODELS_DIR;
    }
    for (const auto & [name, custom] : custom_presets) {
        if (final_presets.find(name) != final_presets.end()) {
            final_presets[name].merge(custom);
        } else {
            final_presets[name] = custom;
        }
        source_map[name] = SERVER_MODEL_SOURCE_PRESET;
    }

    // overlay router's own CLI args on top of every model preset so that
    // e.g. `llama-server --temp 0` is honoured by all child processes
    for (auto & [name, preset] : final_presets) {
        preset.merge(base_preset);
    }

    auto get_source = [&](const std::string & name) {
        return source_map.count(name) ? source_map.at(name) : SERVER_MODEL_SOURCE_PRESET;
    };

    // hide cache models whose resolved file is already used by a preset with dedup-cache-models enabled
    std::set<std::string> hidden_models;
    {
        std::set<std::string> preset_paths;
        auto add_hf_path = [&preset_paths](const common_preset & preset, const char * repo_key, const char * file_key) {
            std::string hf_repo;
            if (!preset.get_option(repo_key, hf_repo) || hf_repo.empty()) {
                return;
            }
            std::string hf_file;
            preset.get_option(file_key, hf_file);
            std::string path = common_download_resolve_path(hf_repo, hf_file);
            if (!path.empty()) {
                preset_paths.insert(path);
            }
        };
        for (const auto & [name, preset] : custom_presets) {
            std::string val;
            if (!preset.get_option(COMMON_ARG_PRESET_DEDUP_CACHE_MODELS, val) || !common_arg_utils::is_truthy(val)) {
                continue;
            }
            add_hf_path(preset, "LLAMA_ARG_HF_REPO", "LLAMA_ARG_HF_FILE");
            add_hf_path(preset, "LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_ARG_SPEC_DRAFT_MODEL");
        }
        if (!preset_paths.empty()) {
            for (const auto & [name, preset] : cached_models) {
                if (get_source(name) != SERVER_MODEL_SOURCE_CACHE) {
                    continue; // merged with another source, not a pure cache entry
                }
                std::string path = common_download_resolve_path(name);
                if (!path.empty() && preset_paths.count(path)) {
                    SRV_INF("hiding cache model name=%s (deduplicated by a preset)\n", name.c_str());
                    hidden_models.insert(name);
                }
            }
        }
    }

    // Helpers that read `mapping` - must be called while holding the lock.
    auto join_set = [](const std::set<std::string> & s) {
        std::string result;
        for (const auto & v : s) {
            if (!result.empty()) result += ", ";
            result += v;
        }
        return result;
    };
    auto log_available_models = [&]() {
        SRV_INF("Available models (%zu):\n", mapping.size());
        if (mapping.empty()) {
            SRV_INF("%s", "  no models found on the system (visit https://llama.app/models for suggestions)\n");
        } else {
            for (const auto & [name, inst] : mapping) {
                const std::string source = server_model_source_to_string(inst.meta.source);

                std::string info;
                if (!inst.meta.aliases.empty()) info += " (aliases: " + join_set(inst.meta.aliases) + ")";
                if (!inst.meta.tags.empty())    info += " [tags: "    + join_set(inst.meta.tags)    + "]";

                SRV_INF("  [%10s] %s%s\n", source.c_str(), name.c_str(), info.c_str());
            }
        }
    };
    auto apply_stop_timeout = [&]() {
        for (auto & [name, inst] : mapping) {
            std::string val;
            if (inst.meta.preset.get_option(COMMON_ARG_PRESET_STOP_TIMEOUT, val)) {
                try {
                    inst.meta.stop_timeout = std::stoi(val);
                } catch (...) {
                    SRV_WRN("invalid stop-timeout value '%s' for model '%s', using default %d seconds\n",
                        val.c_str(), name.c_str(), DEFAULT_STOP_TIMEOUT);
                    inst.meta.stop_timeout = DEFAULT_STOP_TIMEOUT;
                }
            }
        }
    };
    auto apply_hidden = [&]() {
        for (auto & [name, inst] : mapping) {
            inst.meta.hidden = hidden_models.count(name) > 0;
        }
    };
    // update_args() injects HOST/PORT/ALIAS/LOG_COLORS, so strip them before comparing presets
    auto preset_options_for_compare = [](common_preset p) {
        p.unset_option("LLAMA_ARG_HOST");
        p.unset_option("LLAMA_ARG_PORT");
        p.unset_option("LLAMA_ARG_ALIAS");
        p.unset_option("LLAMA_ARG_LOG_COLORS");
        return p.options;
    };

    // Phase 2: acquire the lock once for all mapping mutations.
    // We temporarily release it only when calling functions that acquire it internally (unload)
    std::unique_lock<std::mutex> lk(mutex);

    need_reload = false;
    bool is_first_load = mapping.empty();

    if (is_first_load) {
        // FIRST LOAD: add all models, then unlock for autoloading
        for (const auto & [name, preset] : final_presets) {
            server_model_meta meta{
                /* source        */ get_source(name),
                /* preset        */ preset,
                /* name          */ name,
                /* aliases       */ {},
                /* tags          */ {},
                /* port          */ 0,
                /* status        */ SERVER_MODEL_STATUS_UNLOADED,
                /* last_used     */ 0,
                /* args          */ std::vector<std::string>(),
                /* loaded_info   */ {},
                /* progress      */ {},
                /* exit_code     */ 0,
                /* stop_timeout  */ DEFAULT_STOP_TIMEOUT,
                // /* need_download */ false,
            };
            add_model(std::move(meta));
        }
        apply_stop_timeout();
        apply_hidden();
        log_available_models();
        sched->measure_unmeasured(lk);

        // skipped on reload, see startup_models
        if (startup_models.has_value()) {
            std::vector<std::string> models_to_load;
            for (const auto & [name, inst] : mapping) {
                std::string val;
                if (inst.meta.preset.get_option(COMMON_ARG_PRESET_LOAD_ON_STARTUP, val) && common_arg_utils::is_truthy(val)) {
                    models_to_load.push_back(name);
                }
            }
            if ((int)models_to_load.size() > base_params.models_max) {
                throw std::runtime_error(string_format(
                    "number of models to load on startup (%zu) exceeds models_max (%d)",
                    models_to_load.size(), base_params.models_max));
            }

            // to be lazy-loaded after main() setup phase is completed
            startup_models = std::move(models_to_load);
        }

        lk.unlock();
    } else {
        // RELOAD: diff the new preset list against the current mapping and reconcile
        is_reloading = true;

        // find running models whose source was removed or whose preset changed
        std::vector<std::string> to_unload;
        for (const auto & [name, inst] : mapping) {
            if (!inst.meta.is_running() || inst.meta.is_spawned()) continue;
            auto it = final_presets.find(name);
            if (it == final_presets.end()) {
                to_unload.push_back(name); // removed from source
            } else if (preset_options_for_compare(inst.meta.preset) != preset_options_for_compare(it->second)) {
                to_unload.push_back(name); // preset changed
            }
        }

        // unload() acquires the lock internally, so release before each call
        for (const auto & name : to_unload) {
            SRV_INF("(reload) unloading model name=%s (source updated or removed)\n", name.c_str());
            lk.unlock();
            unload(name);
            lk.lock();
        }

        // wait for all targeted models to reach UNLOADED; cv.wait handles unlock/relock
        cv.wait(lk, [&]() {
            for (const auto & name : to_unload) {
                auto it = mapping.find(name);
                if (it != mapping.end() && it->second.meta.is_running()) return false;
            }
            return true;
        });

        // erase models no longer in any source
        for (auto it = mapping.begin(); it != mapping.end(); ) {
            if (it->second.meta.status == SERVER_MODEL_STATUS_DOWNLOADING) {
                ++it; // download thread is still busy, skip
            } else if (it->second.meta.status == SERVER_MODEL_STATUS_DOWNLOADED) {
                // download finished, safe to erase
                it = mapping.erase(it);
            } else if (it->second.meta.is_spawned() && (it->second.meta.is_running() || it->second.meta.evicted)) {
                ++it; // started by a spawn request, not from a source
            } else if (final_presets.find(it->first) == final_presets.end()) {
                SRV_INF("(reload) removing model name=%s (no longer in source)\n", it->first.c_str());
                it = mapping.erase(it);
            } else {
                ++it;
            }
        }

        // update presets for non-running models still in source
        for (auto & [name, inst] : mapping) {
            if (inst.meta.is_running() || inst.meta.evicted) continue;
            auto it = final_presets.find(name);
            if (it == final_presets.end()) continue; // erased above

            if (preset_options_for_compare(inst.meta.preset) != preset_options_for_compare(it->second)) {
                // different args, different memory: measure again
                inst.meta.memory = {};
            }
            inst.meta.preset = it->second;
            if (inst.meta.is_spawned()) {
                // a spawned model that exited and is in a source now, for ex. the -hf it downloaded
                inst.meta.source = get_source(name);
                inst.meta.spawn_cwd.clear();
                inst.meta.spawn_env.clear();
                inst.shadow.reset();
            }

            // re-parse aliases, then validate against other models
            std::set<std::string> new_aliases;
            std::string alias_str;
            if (inst.meta.preset.get_option("LLAMA_ARG_ALIAS", alias_str) && !alias_str.empty()) {
                for (auto & alias : string_split<std::string>(alias_str, ',')) {
                    alias = string_strip(alias);
                    if (!alias.empty()) new_aliases.insert(alias);
                }
            }
            inst.meta.aliases.clear();
            for (const auto & alias : new_aliases) {
                bool conflict = false;
                for (const auto & [other_name, other_inst] : mapping) {
                    if (other_name == name) continue;
                    if (other_name == alias || other_inst.meta.aliases.count(alias)) {
                        SRV_WRN("(reload) alias '%s' for model '%s' conflicts with model '%s', skipping\n",
                            alias.c_str(), name.c_str(), other_name.c_str());
                        conflict = true;
                        break;
                    }
                }
                if (!conflict) inst.meta.aliases.insert(alias);
            }

            // re-parse tags
            inst.meta.tags.clear();
            std::string tags_str;
            if (inst.meta.preset.get_option("LLAMA_ARG_TAGS", tags_str) && !tags_str.empty()) {
                for (auto & tag : string_split<std::string>(tags_str, ',')) {
                    tag = string_strip(tag);
                    if (!tag.empty()) inst.meta.tags.insert(tag);
                }
            }

            inst.meta.exit_code = 0; // clear failed state so the model can be reloaded
            inst.meta.update_args(ctx_preset, bin_path);
            inst.meta.update_caps(base_params);
        }

        // add models that are new in this reload, load-on-startup is not honored here since a
        // reload never spawns an instance
        for (const auto & [name, preset] : final_presets) {
            if (mapping.find(name) == mapping.end()) {
                server_model_meta meta{
                    /* source        */ get_source(name),
                    /* preset        */ preset,
                    /* name          */ name,
                    /* aliases       */ {},
                    /* tags          */ {},
                    /* port          */ 0,
                    /* status        */ SERVER_MODEL_STATUS_UNLOADED,
                    /* last_used     */ 0,
                    /* args          */ std::vector<std::string>(),
                    /* loaded_info   */ {},
                    /* progress      */ {},
                    /* exit_code     */ 0,
                    /* stop_timeout  */ DEFAULT_STOP_TIMEOUT,
                    // /* need_download */ false,
                };
                add_model(std::move(meta));
            }
        }

        apply_stop_timeout();
        apply_hidden();
        sched->measure_unmeasured(lk);

        // clear reload flag under the lock, this releases the load() calls waiting on !is_reloading
        is_reloading = false;
        cv.notify_all();

        log_available_models();

        lk.unlock();

        notify_sse("models_reload", "*");
    }
}

void server_models::load_startup_models() {
    std::vector<std::string> to_load;
    {
        std::lock_guard<std::mutex> lk(mutex);
        if (!startup_models.has_value()) {
            return; // already drained
        }
        to_load = std::move(*startup_models);
        startup_models.reset();
    }
    for (const auto & name : to_load) {
        SRV_INF("(startup) loading model %s\n", name.c_str());
        load(name);
    }
    if (common_chat_commands_fork()) {
        SRV_INF("%s", "chat commands are on: a message may begin with the short name of a model and a dot, sd. a red fox\n");
        chat_state start;
        start.model = g_chat_start;
        if (!start.model.empty()) {
            spawn_options opts;
            opts.args = chat_model_args(start);
            opts.name = string_join(opts.args, " ");
            spawn(opts);
        }
    }
}

// files a chat named by their address
struct chat_downloads {
    std::string token; // for huggingface.co
    struct file { std::string name, url, path; model_licence licence = {}; }; // the short name it will have
    std::vector<file> files;         // that are not here yet
    std::string folder;
    std::vector<named_model> entries; // for models.ini when all are here
    std::vector<listed_model> there;
};

std::pair<size_t, size_t> common_ram_fork(); // common.cpp

// the short name of a model that runs, else its own name
static std::string chat_name_of(const server_model_meta & meta, const std::vector<listed_model> & there) {
    std::string files;
    meta.preset.get_option("LLAMA_ARG_MODEL", files);
    for (const auto & m : there) { if (!files.empty() && (m.path == files || m.path.substr(0, m.path.find(',')) == files.substr(0, files.find(',')))) { return m.acronym; } }
    return meta.name;
}

// the cards, the RAM and what each model that runs takes of them, in GiB
struct chat_memory {
    std::vector<card_memory> cards;
    double ram_free = 0, ram_all = 0;
    std::vector<std::pair<server_model_meta, std::map<std::string, double>>> models; // "CUDA0", "RAM"
    std::map<std::string, json> told; // by model: its /moe/stats
    std::map<std::string, std::map<std::string, double>> spare; // by model: what it holds of a card and has no use for now
};
// 0000:41:00.0 and 00000000:41:00.0
static bool same_bus(const std::string & a, const std::string & b) {
    const auto same = [](char x, char y) { return std::tolower((unsigned char) x) == std::tolower((unsigned char) y); };
    return a.size() >= 12 && b.size() >= 12 && std::equal(a.end() - 12, a.end(), b.end() - 12, same);
}
static chat_memory chat_memory_now(const std::vector<server_model_meta> & all, const std::string & program) {
    constexpr double GIB = 1024.0 * 1024 * 1024;
    chat_memory res;
    std::string said, free_now;
    run_ffmpeg({ "nvidia-smi", "--query-gpu=pci.bus_id,memory.free,pcie.link.gen.max,pcie.link.width.max,utilization.gpu", "--format=csv,noheader,nounits" }, free_now);
    // true: nvidia-smi tells of every card
    const auto tell_free = [&](std::vector<card_memory> & cards) {
        size_t n = 0;
        for (const auto & line : string_split<std::string>(free_now, '\n')) {
            char bus[32] = {};
            double free = 0, busy = -1;
            int gen = 0, width = 0;
            if (sscanf(line.c_str(), "%31[^,], %lf, %d, %d, %lf", bus, &free, &gen, &width, &busy) < 4 || strlen(bus) < 12) { continue; }
            for (auto & c : cards) {
                if (!same_bus(c.bus, bus)) { continue; }
                n++;
                c.free = free / 1024;
                c.busy = busy;
                if (c.slot.empty()) { c.slot = string_format("x%dg%d", width, gen); } // Windows does not tell it
            }
        }
        return n > 0 && n == cards.size();
    };
    // a full card has no room for the program that lists it: what the cards are is known from the first time, before a model ran
    static std::mutex known_mutex;
    static std::vector<card_memory> known;
    {
        std::lock_guard<std::mutex> lock(known_mutex);
        res.cards = known;
        if (!tell_free(res.cards)) {
            run_ffmpeg({ program, "--list-devices" }, said); // the router itself touches no card. It takes seconds
            res.cards = cards_of(said);
            if (known.empty() && std::all_of(res.cards.begin(), res.cards.end(), [](const card_memory & c) { return c.all > 0; })) { known = res.cards; }
            for (auto k : known) {
                const auto it = std::find_if(res.cards.begin(), res.cards.end(), [&](const card_memory & c) { return c.device == k.device; });
                k.free = it != res.cards.end() && it->all > 0 ? it->free : 0;
                if (it == res.cards.end()) { res.cards.push_back(k); } else { *it = k; }
            }
            tell_free(res.cards);
        }
    }
    const auto [ram_free, ram_all] = common_ram_fork();
    res.ram_free = ram_free / GIB;
    res.ram_all  = ram_all / GIB;
    std::map<std::pair<int, std::string>, double> used; // GiB by process and card, not on Windows
    said.clear();
    if (run_ffmpeg({ "nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory", "--format=csv,noheader,nounits" }, said)) {
        for (const auto & line : string_split<std::string>(said, '\n')) {
            int pid = 0;
            char bus[32] = {};
            double mib = 0;
            if (sscanf(line.c_str(), "%d, %31[^,], %lf", &pid, bus, &mib) != 3 || strlen(bus) < 12) { continue; }
            for (const auto & c : res.cards) { if (same_bus(c.bus, bus)) { used[{ pid, c.device }] += mib / 1024; } }
        }
    }
    for (const auto & meta : all) {
        if (!meta.is_running()) { continue; }
        std::map<std::string, double> held;
        if (meta.memory.effective) { for (const auto & d : meta.memory.effective->devices) { held[d.is_device() ? d.name : "RAM"] += d.self() / GIB; } }
        json now;
        httplib::Client cli(CHILD_ADDR, meta.port);
        cli.set_connection_timeout(2);
        cli.set_read_timeout(2);
        if (const auto r = cli.Get("/moe/stats"); r && r->status == 200) { try { now = json::parse(r->body); } catch (const std::exception &) {} }
        const int pid = now.is_object() ? json_value(now, "pid", 0) : 0;
        if (now.is_object()) { held["RAM"] = std::max(held["RAM"], json_value(now, "ram_used", 0.0) / GIB); } // what it does not tell by itself: a voice, a picture model
        for (const auto & c : res.cards) { if (const auto it = used.find({ pid, c.device }); it != used.end()) { held[c.device] = it->second; } }
        if (now.is_object() && now.contains("map") && now["map"].is_object()) { // its pools take whole cards: their free blocks do not count
            const auto & map = now["map"];
            for (const auto & c : map["cards"]) {
                const std::string dev = c["dev"].get<std::string>();
                const double free = c["gb"]["f"].get<double>();
                held[dev] = std::max(0.0, std::max(held[dev], c["gib"].get<double>()) - free);
                for (auto & card : res.cards) { if (card.device == dev) { card.free += free; } }
                res.spare[meta.name][dev] += free;
            }
            if (map.contains("ram")) {
                const double free = map["ram"]["gb"]["f"].get<double>();
                held["RAM"] = std::max(0.0, std::max(held["RAM"], map["ram"]["gib"].get<double>()) - free);
                res.ram_free += free;
            }
        }
        if (now.is_object() && now.contains("bandwidth") && now["bandwidth"].is_object()) {
            for (const auto & l : now["bandwidth"]["links"]) { for (auto & card : res.cards) { if (card.device == l["dev"].get<std::string>()) { card.gbs = std::max(card.gbs, l["max_gbs"].get<double>()); } } }
        }
        res.told[meta.name] = now;
        res.models.push_back({ meta, held });
    }
    // what is not free and no model told of: of the only one, else of those that run, by what they told
    for (const auto & card : res.cards) {
        double told = 0;
        for (auto & [meta, held] : res.models) { told += held[card.device]; }
        const double more = card.all - card.free - told;
        for (auto & [meta, held] : res.models) { if (more > 0) { held[card.device] += told > 0 ? more * held[card.device] / told : more / res.models.size(); } }
    }
    return res;
}

static std::string chat_stats(server_models & models, const std::string & program, const std::vector<listed_model> & there) {
    const auto gib = [](double n) { return string_format("%.1f GiB", n); };
    const auto now = chat_memory_now(models.get_all_meta(), program);
    std::string rows;
    for (const auto & [meta, held] : now.models) {
        std::string where;
        for (const auto & [name, n] : held) { if (n >= 0.05) { where += (where.empty() ? "" : ", ") + name + " " + gib(n); } }
        rows += "| `" + chat_name_of(meta, there) + "` | " + server_model_status_to_string(meta.status) + " | " + (where.empty() ? "not told" : where) + " |\n";
    }
    std::string res = "| memory | free | of | link |\n|---|---:|---:|---|\n";
    for (const auto & c : now.cards) { res += "| " + c.device + ", " + c.name + " | " + gib(c.free) + " | " + gib(c.all) + " | " + link_name(c.slot, c.gbs) + " |\n"; }
    res += "| RAM | " + gib(now.ram_free) + " | " + gib(now.ram_all) + " | |\n";
    return res + (rows.empty() ? "\nNo model is loaded." : "\n| model | state | takes |\n|---|---|---|\n" + rows);
}

std::string server_models::tray_loaded_fork() {
    std::string res;
    for (const auto & meta : get_all_meta()) { if (meta.is_running()) { res += meta.name + " " + server_model_status_to_string(meta.status) + "\n"; } }
    return res;
}
tray_memory server_models::tray_memory_fork(const common_params & params) {
    const auto now   = chat_memory_now(get_all_meta(), bin_path);
    const auto there = models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()));
    tray_memory res;
    res.ram_free = now.ram_free;
    for (const auto & c : now.cards) { res.vram_free.push_back(c.free); }
    for (const auto & [meta, held] : now.models) {
        tray_model m { chat_name_of(meta, there) };
        for (const auto & [name, n] : held) { if (name == "RAM") { m.ram = n; } }
        for (const auto & c : now.cards) { const auto it = held.find(c.device); m.vram.push_back(it == held.end() ? 0 : it->second); }
        res.models.push_back(std::move(m));
    }
    return res;
}

// percent of all threads since the last look, -1 = the first or not known
static double cpu_busy() {
    static std::mutex one;
    static uint64_t idle_was = 0, all_was = 0;
    uint64_t idle = 0, all = 0;
#if defined(_WIN32)
    FILETIME i, k, u;
    if (!GetSystemTimes(&i, &k, &u)) { return -1; }
    const auto n = [](const FILETIME & t) { return (uint64_t) t.dwHighDateTime << 32 | t.dwLowDateTime; };
    idle = n(i); all = n(k) + n(u); // the kernel's time holds the idle one
#else
    std::ifstream f("/proc/stat");
    std::string word;
    if (!(f >> word) || word != "cpu") { return -1; }
    uint64_t v = 0;
    for (int at = 0; at < 8 && f >> v; at++) { all += v; idle += at == 3 || at == 4 ? v : 0; }
#endif
    std::lock_guard<std::mutex> lk(one);
    const double res = all_was > 0 && all > all_was ? 100.0 * (1.0 - (double) (idle - idle_was) / (all - all_was)) : -1;
    idle_was = idle;
    all_was  = all;
    return res;
}

json server_models::load_fork(const common_params & params) {
    const auto now   = chat_memory_now(get_all_meta(), bin_path);
    const auto there = models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()));
    constexpr double GIB = 1024.0 * 1024 * 1024;
    std::vector<double> cached(now.cards.size() + 1, 0.0); // what the pools hold: RAM, then the cards
    json models = json::array();
    for (const auto & [meta, held] : now.models) {
        const auto of = now.told.find(meta.name);
        const json told = of != now.told.end() && of->second.is_object() ? of->second : json::object(), server = json_value(told, "server", json::object());
        const auto at = [&](const std::string & dev) { const auto it = held.find(dev); return it == held.end() ? 0.0 : it->second; };
        const json map = told.contains("map") && told["map"].is_object() ? told["map"] : json::object(), open = json_value(told, "open", json::array());
        const double all = json_value(server, "weights", 0.0) / GIB;
        std::vector<double> has = { at("RAM") };
        if (map.contains("ram")) { has[0] = map["ram"]["gib"].get<double>() - map["ram"]["gb"]["f"].get<double>(); }
        for (const auto & c : now.cards) {
            double n = open.empty() && !map.contains("cards") ? at(c.device) : 0; // a card that it does not name holds its context at most
            for (const auto & o : open) { if (json_value(o, "dev", std::string()) == c.device) { n = json_value(o, "weights", 0.0); } }
            if (open.empty() && map.contains("cards")) {
                for (const auto & m : map["cards"]) { if (m["dev"] == c.device) { const auto & g = m["gb"]; n = 0; for (const char * k : { "m", "E", "e", "D" }) { n += g[k].get<double>(); } } }
            }
            has.push_back(n);
        }
        if (all > 0) { for (auto & n : has) { n = std::min(n, all); } } // a process holds more than weights
        for (size_t i = 0; i < has.size(); i++) { cached[i] += has[i]; }
        json where = json::array();
        for (const auto & w : place_layers(has, all, json_value(server, "n_layer", 0))) { where.push_back({ {"gib", w.gib}, {"layers", w.layers} }); }
        models.push_back({ {"name", chat_name_of(meta, there)}, {"where", where} });
    }
    const auto part = [](double n, double all) { return all > 0 ? std::clamp(n / all, 0.0, 1.0) : 0.0; };
    json places = json::array({ { {"name", "RAM"}, {"busy", cpu_busy()}, {"used", part(now.ram_all - now.ram_free, now.ram_all)}, {"cached", part(cached[0], now.ram_all)} } });
    for (size_t i = 0; i < now.cards.size(); i++) {
        const auto & c = now.cards[i];
        places.push_back({ {"name", "GPU" + std::to_string(i + 1)}, {"busy", c.busy}, {"used", part(c.all - c.free, c.all)}, {"cached", part(cached[i + 1], c.all)} });
    }
    return { {"places", places}, {"models", models} };
}

// makes a place for a model that is loaded next: which others go, and what it may take of each card
void server_models::place_fork(const std::string & name) {
    std::lock_guard<std::mutex> one(place_mutex);
    while (!place_once_fork(name)) { SRV_INF("%s: a model that had to go is asked again, the place is looked for anew\n", name.c_str()); }
}

void server_models::place_rest_fork(const std::string & name) {
    for (const auto & meta : get_all_meta()) {
        if (!meta.is_running() || meta.status == SERVER_MODEL_STATUS_LOADING || meta.name == name || place_rests.count(meta.name)) { continue; }
        {
            std::lock_guard<std::mutex> lk(mutex);
            const auto it = mapping.find(meta.name);
            if (it == mapping.end() || !it->second.can_evict()) { continue; } // it works
        }
        httplib::Client cli(CHILD_ADDR, meta.port);
        cli.set_connection_timeout(2);
        cli.set_read_timeout(20);
        const auto r = cli.Post("/moe/rest", "{}", "application/json");
        if (!r || r->status != 200) { continue; } // a model that cannot
        const json said = json::parse_no_throw(r->body);
        if (!said.is_object() || !json_value(said, "success", false)) { continue; }
        place_rests.insert(meta.name);
        SRV_INF("%s waits and gave %.1f GiB of the cards to %s\n", meta.name.c_str(), json_value(said, "freed", 0.0) / 1024 / 1024 / 1024, name.c_str());
    }
}

int server_models::place_turn_fork(const std::string & name) {
    std::lock_guard<std::mutex> one(place_mutex);
    return place_turns[name];
}

std::unique_ptr<server_models::request_guard> server_models::acquire_fork(const std::string & name, bool autoload, int & tries, const std::function<bool()> & should_stop) {
    while (true) {
        const int turn = place_turn_fork(name);
        try { return acquire_request(name, autoload, true, should_stop); }
        catch (const std::runtime_error &) { if (!autoload || ++tries >= place_most_tries || !place_more_fork(name, 0, turn, should_stop)) { throw; } }
    }
}

void server_models::place_wake_fork(const std::string & name, const std::function<bool()> & should_stop) {
    while (true) {
        {
            std::lock_guard<std::mutex> one(place_mutex);
            if (!place_rests.count(name)) { return; }
            const auto all = get_all_meta();
            const bool given = place_loads > 0 || std::any_of(all.begin(), all.end(), [](const server_model_meta & m) { return m.status == SERVER_MODEL_STATUS_LOADING; });
            if (!given || (should_stop && should_stop())) {
                place_rests.erase(name);
                place_rest_fork(name);
                return;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50)); // a model loads into the room that this one gave
    }
}

bool server_models::place_more_fork(const std::string & name, int port, int turn, const std::function<bool()> & should_stop) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200)); // its log comes by another way than its answer
    {
        std::lock_guard<std::mutex> one(place_mutex);
        std::lock_guard<std::mutex> lk(mutex);
        const auto it = mapping.find(name);
        if (it == mapping.end()) { return false; }
        if (place_turns[name] != turn) { return true; } // another request that failed with it has it started again
        if (!place_said.count(name)) { return false; }
        if (port > 0 && it->second.meta.is_running() && it->second.meta.port != port) { return true; } // another request had it started again already
        const auto share = place_share.find(name);
        const bool whole = share == place_share.end() || share->second.empty();
        if (whole && std::none_of(mapping.begin(), mapping.end(), [&](const auto & m) { return m.first != name && m.second.meta.is_running(); })) { return false; } // it had all that there is
        place_said.erase(name);
        place_turns[name]++;
        const size_t on = place_first.count(name) ? (size_t) std::atoi(place_first[name].c_str() + place_first[name].find_first_of("0123456789")) : 0; // CUDA1
        const double had = whole ? 1e3 : share->second[on < share->second.size() ? on : 0]; // whole: all that the others left, so now they go
        place_short[name] = 2 * std::max(had, place_short.count(name) ? place_short[name] / 2 : 0.0);
        SRV_WRN("%s: %s of its card was not enough, its request is made again with more: the models used least go\n", name.c_str(), whole ? "what the others left" : string_format("%.1f GiB", had).c_str());
    }
    while (!unload_idle_fork(name)) {
        if (should_stop && should_stop()) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    wait(name, [](const server_model_meta & m) { return !m.is_running(); });
    return true;
}

// looks and stops under one lock: a request that arrived after the plan was made is never cut off
bool server_models::unload_idle_fork(const std::string & name) {
    std::lock_guard<std::mutex> lk(mutex);
    const auto it = mapping.find(name);
    if (it == mapping.end() || !it->second.meta.is_running()) { return true; }
    if (!it->second.can_evict()) { return false; }
    SRV_INF("stopping model instance name=%s\n", name.c_str());
    request_stop(name, true);
    return true;
}

bool server_models::place_once_fork(const std::string & name) {
    const auto all = get_all_meta();
    place_share.erase(name);
    place_first.erase(name);
    place_only.erase(name);
    place_closed.erase(name);
    if (std::string files; [&] { const auto meta = get_meta(name); return meta && meta->preset.get_option("LLAMA_ARG_MODEL", files) && models_on_cpu(files); }()) { return true; } // nobody has to go for it
    static const auto cards_known = chat_memory_now({}, bin_path); // while they are empty
    if (std::none_of(all.begin(), all.end(), [&](const server_model_meta & m) { return m.is_running() && m.name != name; })) { return true; }
    // what a model that is still loading will take is not known: it could take the room that is given away here
    for (const auto & m : all) { if (m.name != name) { wait(m.name, [](const server_model_meta & o) { return o.status != SERVER_MODEL_STATUS_LOADING; }); } }
    place_rests.erase(name);
    place_rest_fork(name);
    const auto now = chat_memory_now(get_all_meta(), bin_path);
    std::vector<double> cards;
    for (const auto & c : now.cards) { cards.push_back(c.all); }
    std::vector<place_model> running;
    for (const auto & [meta, held] : now.models) {
        place_model m { meta.name, meta.last_used };
        m.uses = (double) std::max<int64_t>(1, meta.uses);
        {
            std::lock_guard<std::mutex> lk(mutex);
            m.busy = !mapping[meta.name].can_evict();
        }
        for (const auto & c : now.cards) { const auto it = held.find(c.device); m.need.push_back(it == held.end() ? 0 : it->second); }
        m.share = place_rests.count(meta.name) ? m.need : place_share[meta.name]; // at rest it holds no more than it needs for that
        double sum = 0;
        for (const double n : m.need) { sum += n; }
        if (const auto it = held.find("RAM"); it != held.end()) { m.ram = it->second; }
        // with a share of the cards it took what it got, not what it needs
        if (auto & took = place_took[meta.name]; (m.share.empty() && !place_rests.count(meta.name)) || sum > took.first) { took = { sum, m.ram }; }
        // started without a share it does not always hold all there was: a small one leaves the rest free, and stays
        if (const auto sp = now.spare.find(meta.name); m.share.empty() && sp != now.spare.end()) {
            m.share = m.need;
            for (size_t c = 0; c < now.cards.size(); c++) { if (const auto it = sp->second.find(now.cards[c].device); it != sp->second.end()) { m.share[c] += it->second; } }
        }
        if (json_value(meta.architecture, "output_modalities", std::vector<std::string>()) == std::vector<std::string> { "image" } && sum > PLACE_STREAMED) {
            for (double & n : m.need) { n *= PLACE_STREAMED / sum; }
        }
        running.push_back(m);
    }
    std::string files, more;
    if (const auto meta = get_meta(name)) {
        meta->preset.get_option("LLAMA_ARG_MODEL", files);
        if (meta->preset.get_option("LLAMA_ARG_MMPROJ", more)) { files += "," + more; }
    }
    double size = 0;
    for (const auto & f : string_split<std::string>(files, ',')) { size += models_file_size(f) / 1024.0 / 1024 / 1024; }
    double all_cards = 0;
    for (const double c : cards) { all_cards += c; }
    const auto took = place_took.find(name);
    const bool ran = took != place_took.end();
    auto need = place_need_of(size, mtmd_models_make(files) == MTMD_MAKES_PICTURES, ran ? took->second.first : 0, ran ? took->second.second : 0, all_cards);
    if (const auto it = place_short.find(name); it != place_short.end()) { for (double * n : { &need.vram, &need.most, &need.card }) { *n = std::max(*n, it->second); } }
    const auto plan = place_best(cards, running, need, now.ram_free, base_params.models_max > 0 ? base_params.models_max - 1 : -1, ggml_time_ms());
    for (const auto & other : plan.unload) {
        SRV_INF("%s goes, %s needs %.1f GiB of the cards and %.1f GiB of RAM, %.1f GiB of RAM are free\n", other.c_str(), name.c_str(), need.vram, need.ram, now.ram_free);
        if (!unload_idle_fork(other)) { return false; }
        wait(other, [](const server_model_meta & m) { return !m.is_running(); });
        place_share.erase(other);
    }
    if (plan.only) {
        place_only[name] = now.cards[plan.first].device;
        place_share[name] = plan.share;
        SRV_INF("%s takes %s alone, it fits there beside the others\n", name.c_str(), place_only[name].c_str());
        return true;
    }
    for (const size_t c : place_full(cards, running, plan.unload)) { place_closed[name] += (place_closed[name].empty() ? "" : ",") + now.cards[c].device; }
    if (const auto it = place_closed.find(name); it != place_closed.end()) { SRV_INF("%s does not use %s, the others have filled it\n", name.c_str(), it->second.c_str()); }
    if (plan.first > 0) {
        place_first[name] = now.cards[plan.first].device;
        SRV_INF("%s: %s is its first card, there is more room\n", name.c_str(), place_first[name].c_str());
    }
    if (!plan.share.empty()) {
        std::string told;
        for (const double s : plan.share) { told += (told.empty() ? "" : ", ") + string_format("%.1f", s); }
        SRV_INF("%s starts with %s GiB of the cards, the rest stays for the others\n", name.c_str(), told.c_str());
        place_share[name] = plan.share;
    }
    return true;
}

static std::string chat_unload(server_models & models, const std::vector<listed_model> & there, const std::vector<std::string> & names) {
    std::string res;
    for (const auto & word : names) {
        const auto meant = models_meant(there, word, false);
        bool found = false;
        for (const auto & meta : models.get_all_meta()) {
            const std::string name = chat_name_of(meta, there);
            if (!meta.is_running() || (word != "all" && meta.name != word && std::none_of(meant.begin(), meant.end(), [&](const listed_model & m) { return m.acronym == name; }))) { continue; }
            models.unload(meta.name);
            models.wait(meta.name, [](const server_model_meta & m) { return !m.is_running(); });
            res += (res.empty() ? "" : "\n\n") + ("`" + name + "` is unloaded.");
            found = true;
        }
        if (!found) { res += (res.empty() ? "" : "\n\n") + (word + " is not loaded."); }
    }
    return res;
}

// fork: a chat with -sint: carries out its commands and names the model in body. An answer: the server's own, the request goes to no model
// fork: a request to a model of another server. No redirect is followed: the token goes to the address the user gave and nowhere else
static server_http_res_ptr chat_remote(const named_model & to, const std::string & path, const json & body, const std::function<bool()> & should_stop) {
    const auto url = common_http_parse_url(to.oai + path);
    std::map<std::string, std::string> headers = { { "Accept", "application/json, text/event-stream" } };
    if (!body.is_null())   { headers["Content-Type"]  = "application/json"; }
    if (!to.token.empty()) { headers["Authorization"] = "Bearer " + to.token; }
    return std::make_unique<server_http_proxy>(body.is_null() ? "GET" : "POST", url.scheme, url.host, url.port, url.path, headers, body.is_null() ? "" : safe_json_to_str(body),
        std::map<std::string, uploaded_file>(), should_stop, 600, 600, server_resolve_public_addr(url.host, true));
}

static std::string chat_all_of(server_http_res & res) {
    std::string data = res.data;
    for (bool go = res.is_stream(); go;) {
        std::string piece;
        go = res.next(piece);
        data += piece;
    }
    return data;
}

// why a server gave no answer, in its own words
static std::string chat_refusal(const std::string & name, int status, const std::string & data) {
    const json said = json::parse_no_throw(data);
    std::string why = said.is_object() && said.contains("error") ? said["error"].is_object() ? json_value(said["error"], "message", std::string()) : said["error"].is_string() ? said["error"].get<std::string>() : "" : "";
    if (why.empty()) { why = data.substr(0, 200); }
    return name + " did not answer (HTTP " + std::to_string(status) + ")" + (why.empty() ? "" : ": " + why);
}

static std::string chat_download_folder() { return fs_get_download_folders().front().u8string(); }
static std::vector<std::string> chat_download_folders() {
    std::vector<std::string> res;
    for (const auto & folder : fs_get_download_folders()) { res.push_back(folder.u8string()); }
    return res;
}

// a shipped file beside the program
static std::string beside_program(const char * name) { return (get_server_exec_path().parent_path() / name).u8string(); }

// the folders of --models-dir and those that a chat named with .models, which settings.ini keeps. A server that is open to other computers has those of --models-dir only
static std::string chat_models_dir(const common_params & params) {
    return chat_reached_from_elsewhere(params.hostnames) ? params.models_dir : folders_joined(params.models_dir, settings_folders(settings_file(beside_program("settings.ini"), json())));
}

// -m q4 on the command line: the files of that model, "" = none is here
std::string chat_files_of_word(const std::string & word);
std::string chat_files_of_word(const std::string & word) {
    common_params params; // with the folders of config.ini and of the environment
    char self[] = "sparky", * argv[] = { self, nullptr };
    common_params_parse(1, argv, params, LLAMA_EXAMPLE_SERVER);
    models_config_use(beside_program("config.ini"));
    const auto folders = model_folders_looked(chat_models_dir(params), chat_download_folders());
    const auto lists = chat_lists(params);
    models_alias_use(lists);
    models_known_use(models_known(lists.back()));
    for (const auto & m : models_meant(models_find(folders), models_alias(word), /*loras=*/ false)) { if (m.missing.empty()) { return m.path; } }
    return "";
}

// the kinds of files that the model of a short name is given, for media_on_disk()
static const std::vector<named_model> & chat_known_models();
static bool chat_speaks(const server_model_meta & meta) {
    std::string files;
    meta.preset.get_option("LLAMA_ARG_MODEL", files);
    return models_speak(json_value(meta.architecture, "output_modalities", std::vector<std::string>()), files, chat_known_models());
}
std::string chat_reads_of_word(const std::string & word);
std::string chat_reads_of_word(const std::string & word) {
    static const bool lists = []() {
        common_params params;
        models_alias_use(chat_lists(params));
        models_known_use(chat_known_models());
        return true;
    }();
    (void) lists;
    const std::string name = models_known_name(models_alias(word));
    for (const auto & k : chat_known_models()) {
        if (k.acronym == name) { return !k.reads.empty() ? k.reads : k.type == "Listening" ? "wav mp4" : k.type == "Larger pictures and clips" ? "png mp4" : k.type.rfind("Text", 0) == 0 ? "" : "png"; }
    }
    return "";
}

// where models.ini lies: in the folders of the models, or beside what a chat downloaded when none was given
static std::vector<std::string> chat_ini_folders(const common_params & params) {
    auto res = model_folders(chat_models_dir(params));
    if (res.empty()) { res = chat_download_folders(); }
    return res;
}

static std::vector<named_model> chat_remotes(const common_params & params) {
    std::vector<named_model> res;
    for (const auto & folder : chat_ini_folders(params)) {
        for (const auto & e : models_ini_read(folder)) { if (!e.oai.empty()) { res.push_back(e); } }
    }
    return res;
}

static const std::vector<named_model> & chat_known_models() {
    static const auto known = models_known(beside_program("models.ini"));
    return known;
}

static const std::vector<model_licence> & chat_licences() {
    static const auto res = models_licences(beside_program("models.ini"));
    return res;
}

// finds the licence of each file. Returned: those that the user loads by hand, because theirs is not free for any use
static std::vector<held_file> chat_held(std::vector<chat_downloads::file> & files) {
    std::vector<held_file> res;
    std::map<std::string, model_licence> asked;
    for (auto & f : files) {
        const bool shipped = std::any_of(chat_known_models().begin(), chat_known_models().end(), [&](const named_model & e) { return std::find(e.urls.begin(), e.urls.end(), f.url) != e.urls.end(); });
        auto found = licences_of(chat_licences(), { f.url });
        if (!shipped) { // an address that a user gave: its page tells, but not that a barred model is free
            const std::string repo = licence_repo(f.url);
            if (repo.empty()) { res.push_back({ { "", "no licence named", f.url, "" }, f.url, f.path }); continue; }
            if (!asked.count(repo)) {
                std::string licence, name, link;
                std::vector<std::string> bases;
                try {
                    common_remote_params asks;
                    asks.timeout = 15;
                    const auto [status, data] = common_remote_get_content("https://huggingface.co/api/models/" + repo, asks);
                    const json said = json::parse_no_throw(std::string(data.begin(), data.end()));
                    const json card = said.is_object() ? json_value(said, "cardData", json::object()) : json::object();
                    licence = json_value(card, "license", std::string());
                    name    = json_value(card, "license_name", std::string());
                    link    = json_value(card, "license_link", std::string());
                    const json base = json_value(card, "base_model", json());
                    for (const auto & b : base.is_array() ? base : json::array({ base })) { if (b.is_string()) { bases.push_back(b.get<std::string>()); } }
                } catch (const std::exception & e) { SRV_WRN("licence of %s: %s\n", repo.c_str(), e.what()); } // then it counts as one that names none
                asked[repo] = licence_of_copy(chat_licences(), licence_of_tags(repo, licence, name, link), f.url, bases);
            }
            found = { licence_of_copy(chat_licences(), asked[repo], f.url, {}) };
        }
        if (found.empty()) { found = { { "", "no licence named", f.url, "" } }; }
        f.licence = found[0];
        if (!licence_free(found[0])) { res.push_back({ found[0], f.url, f.path }); }
    }
    if (settings_downloads_all(settings_file(beside_program("settings.ini"), json()))) { res.clear(); }
    return res;
}

// a model that is loaded from the web when it is named: { its name, its addresses with commas between them }, by one or the other
static std::pair<std::string, std::string> chat_known(const std::string & word, const std::string & url = "") {
    const std::string name = models_known_name(word);
    for (const auto & e : chat_known_models()) { if (!url.empty() && !e.urls.empty() && e.urls[0] == url) { return { e.acronym, string_join(e.urls, ",") }; } } // the background remover, not TRELLIS that needs it
    for (const auto & e : chat_known_models()) {
        if (url.empty() ? e.acronym == name : std::find(e.urls.begin(), e.urls.end(), url) != e.urls.end()) { return { e.acronym, string_join(e.urls, ",") }; }
    }
    return {};
}

static std::string chat_rules_here(const std::vector<listed_model> & there) {
    std::map<std::string, std::string> names;
    for (const auto & m : there) { if (m.missing.empty() && m.type != "Text, no chat") { std::string & all = names[m.clips ? "Clips" : m.type]; all += (all.empty() ? "" : ", ") + m.acronym; } }
    const auto loads = [](const named_model & e) { return std::all_of(e.urls.begin(), e.urls.end(), [](const std::string & u) { const auto l = licences_of(chat_licences(), { u }); return !l.empty() && licence_free(l[0]); }); };
    for (const auto & e : chat_known_models()) { if (loads(e)) { names.insert({ e.type, e.acronym }); } } // nothing of its kind is here: it comes when it is asked for
    for (const auto & e : chat_known_models()) { names.insert({ e.type, e.acronym }); } // its user has to load it
    std::string res;
    for (const auto & [type, all] : names) {
        const std::string does = type == "Clips" ? "Make clips, from words alone or from the last picture, cannot answer a question" : type == "Pictures and clips" ? "Draw or change pictures, cannot answer a question" : type == "Text, reads pictures or sound" ? "See pictures and answer questions about them, answer text too" :
            type == "Text" ? "Answer text only, see no picture" : type == "Speech" ? "Speak TEXT" : type == "Music" ? "Make music and songs, cannot answer a question" : type == "Larger pictures and clips" ? "Make the last picture or clip larger, need no TEXT" : type == "3D objects" ? "Make a 3D object (.glb) of the last picture, which shows one thing, need no TEXT" : type == "Pictures without background" ? "Remove the background of the last picture. TEXT names the thing that stays, without TEXT it is the main one" : type;
        res += does + ": " + all + "\n";
    }
    const std::string file = media_read(beside_program("rules.ini"));
    return chat_rules(file.empty() ? TEACH_RULES : file, common_chat_separator_fork(), res);
}

// what a word of a chat names: 1 a model, 2 a LoRA, 3 a model of another server, 0 nothing
// a dot behind the word, "sd.": the whole short name is meant, no part of a name. An older name (also = in models.ini) counts when it has a digit: "ace" and "ming" are words
static int chat_named(const std::string & word, const std::vector<listed_model> & there, const std::vector<named_model> & remotes) {
    if (word.size() > 1 && word.back() == '.') {
        const std::string name = models_alias(word.substr(0, word.size() - 1));
        for (const auto & m : there) { if (m.acronym == name) { return m.type == "LoRA" ? 2 : 1; } }
        const std::string known = chat_known(name).first;
        return !known.empty() && (known == name || name.find_first_of("0123456789") != std::string::npos) ? 1 : 0;
    }
    if (std::any_of(remotes.begin(), remotes.end(), [&](const named_model & e) { return e.acronym == word; })) { return 3; }
    return !models_meant(there, word, false).empty() ? 1 : !models_meant(there, word, true).empty() ? 2 : chat_known(word).first.empty() ? 0 : 1;
}

// a message from the command line with the rules for the text model that answers it. Named none: the one behind llm in models.ini, without that one the largest text model that the cards and the RAM hold, and when none is here the one behind llm in models.ini from the web
// body: the chat it belongs to. One that stays with a model that is none of text goes there as it is
static std::string chat_taught_here(const common_params & params, const std::string & text, const json & body = json::object()) {
    const auto there = models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()));
    if (const char * asked = llama_moe_get_opt("model-word"); asked && *asked) { // -m WORD
        if (const std::string w = chat_word_unknown(asked, [&](const std::string & x) { return chat_named(x, there, chat_remotes(params)); }); !w.empty()) { return "-m " + w + ". x"; } // says that there is none
    }
    const auto is_text = [&](const std::string & word) {
        const auto meant = models_meant(there, word, false);
        if (meant.empty()) { for (const auto & e : chat_known_models()) { if (e.acronym == models_known_name(word)) { return e.type.rfind("Text", 0) == 0; } } }
        return !meant.empty() ? meant[0].type.rfind("Text", 0) == 0 : !chat_is_url(word) && mtmd_models_make(word) == MTMD_MAKES_TEXT;
    };
    const std::string picked = json_value(body, "picked", std::string()); // what a page shows as its model answers, whatever the chat says
    const std::string stays = !picked.empty() ? picked : chat_stays_with(body, [&](const std::string & w) { return chat_named(w, there, chat_remotes(params)); });
    if (!stays.empty() && !is_text(stays)) { return text; }
    const std::string first = models_alias("llm");
    std::string name = !stays.empty() ? stays : !models_meant(there, first, false).empty() && is_text(first) ? first : "";
    if (name.empty()) {
        double room = common_ram_fork().second;
        for (const auto & card : chat_memory_now({}, get_server_exec_path().string()).cards) { room += card.all * 1024 * 1024 * 1024; }
        unsigned long long most = 0;
        for (const auto & m : there) { if (m.type.rfind("Text", 0) == 0 && m.type != "Text, no chat" && m.missing.empty() && m.size > most && m.size < room) { most = m.size; name = m.acronym; } }
    }
    if (name.empty()) { name = chat_known(first).first; }
    const std::string res = chat_taught(text, common_chat_separator_fork(), [&](const std::string & w) { return chat_named(w, there, chat_remotes(params)); }, is_text, name);
    const std::string begin = name + ".\n";
    if (!name.empty() && name != first && text.rfind(begin, 0) != 0 && res.rfind(begin, 0) == 0) { fprintf(stderr, "no model is named and none is called %s: %s answers\n", first.c_str(), name.c_str()); }
    return res;
}

// rma ADDRESS TOKEN NAME MODEL. and rmd NAME.; what the chat is told
static std::string chat_remote_change(const common_params & params, const std::vector<std::string> & words, const std::function<bool(const std::string &)> & here, const std::function<bool()> & should_stop) {
    const auto folders = chat_ini_folders(params);
    const std::string name = words[words[0] == "add" ? 3 : 1];
    if (words[0] == "remove") {
        bool gone = false;
        for (const auto & folder : folders) { gone = models_ini_drop(folder, name) || gone; }
        if (!gone) { throw std::invalid_argument("there is no remote model " + name); }
        return name + " is removed, its token too. A chat in which it was added still shows the token.";
    }
    if (here(name)) { throw std::invalid_argument(name + " is the name of a model here, take another one"); }
    named_model entry;
    entry.acronym = name;
    entry.oai     = words[1];
    entry.token   = words[2];
    entry.model   = words[4];
    auto got = chat_remote(entry, "/models", json(), should_stop);
    const std::string data = chat_all_of(*got);
    const json list = got->status == 200 ? json::parse_no_throw(data) : json();
    std::vector<std::string> ids;
    if (list.is_object() && list.contains("data") && list["data"].is_array()) {
        for (const auto & m : list["data"]) { if (const auto id = json_value(m, "id", std::string()); !id.empty()) { ids.push_back(id); } }
    }
    if (got->status == 401 || got->status == 403 || (ids.empty() && entry.model.empty())) { throw std::invalid_argument(chat_refusal(entry.oai, got->status, data)); }
    if (entry.model.empty() && (ids.size() == 1 || std::find(ids.begin(), ids.end(), name) != ids.end())) { entry.model = ids.size() == 1 ? ids[0] : name; }
    if (entry.model.empty() || (!ids.empty() && std::find(ids.begin(), ids.end(), entry.model) == ids.end())) {
        std::string some;
        for (size_t i = 0; i < ids.size() && i < 60; i++) { some += (i ? ", `" : "`") + ids[i] + "`"; }
        throw std::invalid_argument((entry.model.empty() ? "this server has several models, name one behind " + name : "this server has no model " + entry.model) + ": " + some);
    }
    for (const auto & c : entry.model) { if ((unsigned char) c < 32) { throw std::invalid_argument("the server's model name has a line end in it"); } }
    for (const auto & folder : folders) { models_ini_drop(folder, name); }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::u8path(folders[0]), ec);
    models_ini_add(folders[0], entry);
    const auto url = common_http_parse_url(entry.oai);
    std::string res = "`" + name + "` is " + entry.model + " at " + url.host + ". `@" + name + " Hello` talks to it, `ask @" + name + " ...` lets the model of this chat ask it. It gets what is said to it, not the rest of the chat.";
    if (!entry.token.empty()) {
        res += "\n\n**Warning:** the token stands as plain text in " + (std::filesystem::u8path(folders[0]) / "models.ini").u8string() + ". Whoever can read that file can use it. This chat shows it too: delete the chat, or your message with it, when others see it.";
        if (url.scheme == "http" && !common_http_is_loopback(url.host)) { res += " The address is http, so the token also goes over the network unencrypted: use https when the server has it."; }
        res += " `rmd " + name + ".` takes it out of the file.";
    }
    return res;
}

// the model behind a command, by [alias] in models.ini: { its folder, its address }. The folder has the name of the page it comes from, as many files are called model.safetensors
static std::pair<std::string, std::string> chat_command_model(const std::string & command) {
    const std::string name = models_alias(command);
    const auto urls = models_needed(beside_program("models.ini"), name);
    if (urls.empty()) { throw std::invalid_argument("models.ini has no address for the model of " + command + (name == command ? ": " + command + " = NAME below [alias] names it" : ", " + name)); }
    const std::string page = urls[0].substr(0, urls[0].find("/resolve/"));
    return { page.substr(page.rfind('/') + 1), urls[0] };
}

// fork: a model that writes down speech on the CPU stays in this process from its first use on: with its 72 MB it is in nobody's way
static hear_model_fork & chat_ear(const std::string & file) {
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<hear_model_fork>> kept;
    std::lock_guard<std::mutex> lock(mutex);
    auto & model = kept[file];
    if (!model) { model = hear_load_fork(file); }
    return *model;
}

static server_http_res_ptr chat_commands_run(server_models & models, const std::string & program, const common_params & params, const server_http_req & req, json & body, std::function<std::string(const std::string &)> & more, chat_downloads & wanted,
        const std::function<std::string(const json &)> & ask) { // ask: what a model of this server answers to a request
    auto res = std::make_unique<server_http_res>();
    std::string name = json_value(body, "model", std::string());
    const std::string shown = name.empty() ? "sparky" : name;
    auto say = [&](const std::string & text) { chat_answer(*res, body, shown, CHAT_OWN + text); return std::move(res); };
    const std::string sep = common_chat_separator_fork();
    const auto cmd = [&](const std::string & options, const std::string & text = "") { return "`" + options + "." + (text.empty() ? "" : " " + text) + "`"; };
    const std::string help =
        "Begin a message with the short name of a model and a dot, the text comes behind it:\n\n" +
        cmd("fl2", "a red fox") + ", also with settings, " + cmd("fl2 --seed 7", "a red fox") + ". The next messages go to the same model. A name or a command alone on its line needs no dot. A dot in front always means a command: `.models`, `.sd a red fox`.\n\n" +
        cmd("-m /models/qwen.gguf", "Hello") + "\n\n" +
        cmd("-m /models/network.gguf,/models/text-encoder.gguf,/models/vae.safetensors --steps 8", "a red fox") + "\n\n" +
        cmd("--lora /models/pixel-art.safetensors") + " adds a LoRA, an address (https://...) does for both, " + cmd("rld") + " loads the model without LoRAs. " + cmd("--temp 0.2") + ", " + cmd("--seed 7") + ", " + cmd("-n 500") + " set how it answers.\n\n" +
        cmd("--image /pictures/a.png", "What is this?") + " gives a file to any model that reads it, " + "`--audio` and `--video` too. What a model made in this chat reaches the next model by itself: one that edits changes the last picture as you say, one that sees tells about it when a message says describe. " + cmd("xtr 1") + " gives it the first frame alone of the last clip, " + cmd("xtr 3") + " the first, middle and last, " + cmd("xtr 25%") + " every fourth; without it all frames. " + cmd("frm 45") + " shows one frame of it, " + cmd("frm") + " the one that the last answer names. Ask about frames right after a clip was made, and those that the answer names are shown below it.\n\n" +
        cmd("--mask 40%,5%,75%,40%", "a green hat") + " draws only this box of the last picture anew (left, top, right, bottom; pixels too), " + cmd("--mask name.png") + " the white parts of a picture. " + cmd("--mask auto", "remove the ball") + " lets an editing model change what it wants and puts everything else back exactly.\n\n" +
        cmd("getmask NAME") + " makes a mask of what you name in the last picture, " + cmd("setmask NAME") + " cuts it out: the rest gets transparent. " + cmd("to spz") + " makes the last .ply of Gaussians a small .spz.\n\n" +
        cmd("sau") + " puts the last sound of the chat on its last clip, " + cmd("aau") + " mixes it with the clip's own. Both make a new clip.\n\n" +
        cmd("mls") + " shows the models, " + cmd("lrs") + " the LoRAs, " + cmd("mls /models,/more") + " those of other folders. `.read /books/*.txt` reads text files for the next question, `.read -r /books *victor*.txt|md` those of the folders below too. " + cmd("sts") + " tells the free memory and what is loaded, " + cmd("unl NAME") + " unloads it. `@NAME Hello` talks to another model, `ask @NAME how much is 1+1` lets the model of this chat ask it. " + cmd("rma https://api.example.com/v1 TOKEN NAME") + " adds a model of another server under a name. " + cmd("rls NAME", "make a picture book of three pages") + " tells a text model how it uses the others; the commands it writes run in their order, with names of models and settings only. The names there do for `-m` and `--lora`, several with spaces or commas between them: " + cmd("olmoe --temp 0.2", "Hello") + ".\n\n"
        "What a chat has set stays for that chat. A path with spaces stands in quotes.";
    chat_commands c;
    std::vector<listed_model> found;
    std::vector<std::string> folders = model_folders(chat_models_dir(params));
    bool looked = false;
    const auto look = [&]() -> const std::vector<listed_model> & {
        if (!looked) { found = models_find(folders.empty() ? model_folders_looked("", chat_download_folders()) : folders); }
        looked = true;
        return found;
    };
    // the files behind a short name, the text itself when it is a file or a name that is known
    const auto files_of = [&](const std::string & word, bool loras) {
        std::error_code ec;
        if (word == "none" || word.find_first_of("/\\,") != std::string::npos || std::filesystem::is_regular_file(std::filesystem::u8path(word), ec)) { return word; }
        const auto known = loras ? std::nullopt : models.get_meta(word);
        if (known.has_value() && known->source != SERVER_MODEL_SOURCE_MODELS_DIR) { return word; } // from a folder it has one file, below stand all that belong together
        const auto meant = models_meant(look(), word, loras);
        if (meant.empty()) { return word; }
        if (meant.size() > 1) {
            std::string names;
            for (const auto & m : meant) { names += (names.empty() ? "`" : ", `") + m.acronym + "`"; }
            throw std::invalid_argument(word + " can be " + names);
        }
        if (!meant[0].missing.empty()) { throw std::invalid_argument(word + " needs " + meant[0].missing + ", name all its files behind -m"); }
        return meant[0].path;
    };
    const auto table = [&](bool loras) {
        std::vector<listed_model> some;
        for (const auto & m : look()) {
            const bool here = c.asked.empty() || std::any_of(c.asked.begin(), c.asked.end(), [&](const std::string & f) { return m.path.rfind(f, 0) == 0; });
            if (here && (m.type == "LoRA") == loras) { some.push_back(m); }
        }
        std::string where;
        for (const auto & f : c.asked.empty() ? folders : c.asked) { where += (where.empty() ? "" : ", ") + f; }
#ifdef _WIN32
        const std::string where_models = "**Where are your models?** Write the folder behind the command: `.models D:\\models`. Several have commas between them. They are kept for every chat and every start.";
#else
        const std::string where_models = "**Where are your models?** Write the folder behind the command: `.models /home/me/models`. Several have commas between them. They are kept for every chat and every start.";
#endif
        if (some.empty() && !loras && folders.empty()) { return where_models + "\n\n"; }
        if (some.empty()) { return "No " + std::string(loras ? "LoRA" : "model") + " lies in " + (where.empty() ? "the folder where sparky was started" : where) + ". " + cmd("mls /models") + " looks in another folder.\n\n"; }
        std::string away;
        for (const auto & e : loras ? std::vector<named_model>() : chat_remotes(params)) { away += "| `@" + e.acronym + "` | " + e.model + " | " + e.oai + " |\n"; }
        const std::string ask = loras || !folders.empty() || !models_up(".").empty() ? "" : where_models + "\n\n";
        return ask + models_table(some) + (away.empty() ? "" : "\n**Remote**\n\n| name | model | address |\n|---|---|---|\n" + away) + "\n";
    };
    try {
        const bool open = chat_reached_from_elsewhere(params.hostnames);
        if (chat_from_own_page(req.headers) && !json_value(body, "of_model", false)) { // what a model writes reads no files
            std::vector<std::string> readable = model_folders(chat_models_dir(params));
            readable.push_back(params.media_path);
            if (const std::string told = read_into(body, [&](const std::string & file) { return chat_media_allowed(file, !open, readable); }); !told.empty()) { return say(told); }
        }
        // folders that the chat named before hold for the names of its later messages
        const auto remotes = chat_remotes(params);
        const auto words = [&](const std::string & word) { const int n = chat_named(word, look(), remotes); return n != 3 && models.get_meta(word).has_value() ? 1 : n; };
        json first = body;
        for (const auto & f : chat_commands_of(first, {}, sep, [](const std::string & w) { return w.back() != '.'; }).folders) {
            if (open) { return say(std::string(CHAT_NOT_DONE) + "this server is open to other computers, so a chat sees the files of --models-dir only."); }
            folders.push_back(f);
        }
        const auto rules = [&] { return chat_rules_here(look()); };
        const bool of_model = json_value(body, "of_model", false); // what a taught model asks of another one: that one is not taught
        c = chat_commands_of(body, {}, sep, words, of_model ? std::function<std::string()>() : rules);
        if (const auto it = c.state.model.find("-m"); it != c.state.model.end()) {
            if (it->second == "ed" || it->second == "edt") { body["edit"] = ""; } // whatever model is behind it, it changes the last picture
            for (const auto & e : remotes) { if (e.acronym == it->second) { throw std::invalid_argument(e.acronym + " is a model of another server: @" + e.acronym + " Hello talks to it"); } }
        }
        if (c.any && !chat_from_own_page(req.headers)) { return say(std::string(CHAT_NOT_DONE) + "the commands of a chat are taken from the page of this server and from programs, not from another web page."); }
        const bool local = !open;
        if (c.list == "stats")  { return say(chat_stats(models, program, look())); }
        if (c.list == "unload") { return say(chat_unload(models, look(), c.asked)); }
        if (!c.remote.empty()) {
            if (open) { return say(std::string(CHAT_NOT_DONE) + "this server is open to other computers, so no chat adds or removes models of other servers."); }
            return say(chat_remote_change(params, c.remote, [&](const std::string & w) { return models.get_meta(w).has_value() || std::any_of(look().begin(), look().end(), [&](const listed_model & m) { return m.acronym == w; }); }, req.should_stop));
        }
        std::string kept;
        if (!c.list.empty() && !c.asked.empty()) { // for the next chats and the next start
            try {
                const std::string file = beside_program("settings.ini"), before = settings_folders(settings_file(file, json()));
                const std::string all = folders_joined(before, folders_there(c.asked));
                if (all != before) { settings_file(file, json { {"folders", { {"models", all} }} }); kept = "Kept for every chat and every start, in " + file + ".\n\n"; }
            } catch (const std::exception & e) { kept = std::string("**Warning:** only this chat knows the folder: ") + e.what() + "\n\n"; }
        }
        if (!c.list.empty()) { return say(kept + table(c.list == "loras") + cmd("sts") + " tells what is loaded, " + cmd("NAME", "Hello") + " loads a model by its name, " + cmd("--lora NAME") + " a LoRA."); }
        std::vector<std::string> readable = model_folders(chat_models_dir(params));
        readable.push_back(params.media_path);
        const auto frames = [&params, local, readable](const std::string & file, bool made_here, const std::string & spec) {
            return made_here ? media_frames(params.media_path + file, spec) : chat_media_allowed(file, local, readable) ? media_frames(file, spec) : std::vector<clip_frame>();
        };
        // the picture of one frame as a part of an answer, "" when the clip has no such frame
        const auto show = [frames, &params, url = media_url_fork(params, req)](const std::string & clip, bool made_here, const std::string & number) -> std::string {
            const auto got = frames(clip, made_here, "#" + number);
            if (got.empty()) { return ""; }
            const std::string file = media_new_name("picture-", ".jpg");
            std::ofstream out(std::filesystem::u8path(params.media_path + file), std::ios::binary);
            out.write(got[0].data.data(), (std::streamsize) got[0].data.size());
            out.close();
            if (!out) { throw std::invalid_argument("failed to write " + params.media_path + file); }
            return media_answer(url, file);
        };
        if (!c.sound.empty()) {
            auto [clip, clip_here]   = media_last_clip(body);
            auto [sound, sound_here] = media_last(body, "audio");
            for (size_t i = 1; i < c.sound.size(); i++) {
                const std::string & name = c.sound[i];
                const char * kind = media_kind(name);
                const std::string end = name.size() > 4 ? name.substr(name.size() - 4) : "";
                if (kind ? !strcmp(kind, "video") : end == ".mp4" || end == ".mkv" || end == ".mov" || end == "webm") { clip = name; clip_here = kind; } else { sound = name; sound_here = kind; }
            }
            if (clip.empty())  { throw std::invalid_argument("there is no clip in this chat to put a sound on"); }
            if (sound.empty()) { throw std::invalid_argument("there is no sound in this chat yet: make one, or name a file"); }
            for (const auto & [file, here] : { std::pair { clip, clip_here }, std::pair { sound, sound_here } }) {
                if (!here && !chat_media_allowed(file, local, readable)) { throw std::invalid_argument("this server may not read " + file); }
            }
            namespace fs = std::filesystem;
            const auto there = [&](const std::string & name) { std::error_code ec; return fs::exists(fs::u8path(params.media_path + name), ec); };
            const std::string made = clip_here ? media_next_name(clip, there) : media_new_name("clip-", ".mp4");
            const std::string wrong = media_with_sound(clip_here ? params.media_path + clip : clip, sound_here ? params.media_path + sound : sound, params.media_path + made, c.sound[0] == "append");
            if (!wrong.empty()) { throw std::invalid_argument("the sound did not get on the clip: " + wrong); }
            const auto gif = [](const std::string & name) { return name.substr(0, name.size() - 4) + ".gif"; };
            std::error_code ec;
            if (clip_here) { media_wait(params.media_path + gif(clip), 60.0); }
            const bool preview = clip_here && fs::copy_file(fs::u8path(params.media_path + gif(clip)), fs::u8path(params.media_path + gif(made)), ec);
            auto res = std::make_unique<server_http_res>(); // without CHAT_OWN: it is the last clip of the chat now
            chat_answer(*res, body, shown, media_answer(media_url_fork(params, req), made, preview));
            return res;
        }
        if (!c.to.empty()) {
            auto [file, file_here] = media_last(body, "object");
            if (c.to.size() > 1) { file = c.to[1]; file_here = media_kind(file) != nullptr; }
            if (file.empty()) { throw std::invalid_argument("there is no 3D object in this chat yet: make one, or name a .ply file"); }
            if (file.size() > 4 && file.compare(file.size() - 4, 4, ".spz") == 0) { throw std::invalid_argument(file + " has this format already"); }
            if (file.size() < 5 || file.compare(file.size() - 4, 4, ".ply") != 0) { throw std::invalid_argument(file + " is a mesh: only a .ply file of Gaussians becomes .spz"); }
            if (!file_here && !chat_media_allowed(file, local, readable)) { throw std::invalid_argument("this server may not read " + file); }
            const std::string from = file_here ? params.media_path + file : file, data = media_read(from);
            if (data.empty()) { throw std::invalid_argument(file + " cannot be read"); }
            const std::string made = media_new_name("object-", ".spz"), packed = splats_to_spz(splats_of_ply(data));
            std::ofstream out(std::filesystem::u8path(params.media_path + made), std::ios::binary);
            out.write(packed.data(), (std::streamsize) packed.size());
            out.close();
            if (!out) { throw std::invalid_argument("failed to write " + params.media_path + made); }
            auto res = std::make_unique<server_http_res>(); // without CHAT_OWN: it is the last object of the chat now
            chat_answer(*res, body, shown, media_answer(media_url_fork(params, req), made) + string_format("\n\n%.1f MB, the .ply had %.1f MB", packed.size() / 1e6, data.size() / 1e6));
            return res;
        }
        const auto look_at = [&](const std::string & file, bool made_here) { // the bytes of a picture that a chat names
            const size_t inside = file.compare(0, 5, "data:") == 0 ? file.find(";base64,") : std::string::npos;
            return inside != std::string::npos ? base64::decode(file.substr(inside + 8)) : made_here ? media_read(params.media_path + file) : chat_media_allowed(media_on_disk(file), local, readable) ? media_read(media_on_disk(file)) : "";
        };
        const auto find_boxes = [&](const std::string & thing, const std::string & data, int w, int h, const std::string & with_box) {
            std::vector<listed_model> seeing;
            for (const auto & m : look()) { if (m.missing.empty() && m.type == "Text, reads pictures or sound") { seeing.push_back(m); } }
            if (seeing.empty()) { throw std::invalid_argument("no model that sees pictures is here to find " + thing + ". A box needs none: " + with_box); }
            const auto loaded = [&, all = models.get_all_meta()](const listed_model & m) {
                const std::string first = m.path.substr(0, m.path.find(','));
                return std::any_of(all.begin(), all.end(), [&](const server_model_meta & meta) { return meta.is_running() && meta.name.find(first) != std::string::npos; });
            };
            std::stable_sort(seeing.begin(), seeing.end(), [&](const listed_model & a, const listed_model & b) { const bool x = loaded(a), y = loaded(b); return x != y ? x : a.size < b.size; });
            const std::string said = ask({ {"model", shown}, {"of_model", true}, {"stream", false}, {"temperature", 0}, {"max_tokens", 1024}, {"chat_template_kwargs", { {"enable_thinking", false} }}, {"messages", json::array({ { {"role", "user"}, {"content", json::array({
                { {"type", "text"}, {"text", seeing[0].acronym + ". " + string_format(MASK_ASKS, thing.c_str())} },
                { {"type", "image_url"}, {"image_url", { {"url", "data:image/any;base64," + base64::encode(data)} }} } })} } })} });
            const auto boxes = mask_boxes(said, w, h);
            SRV_INF("%s finds %s: %s\n", seeing[0].acronym.c_str(), thing.c_str(), said.c_str());
            if (boxes.empty()) { throw std::invalid_argument(seeing[0].acronym + " finds no " + thing + " in the picture. A box does it too: " + with_box); }
            return boxes;
        };
        if (!c.mask.empty()) {
            const auto [file, file_here] = media_to_enlarge(body);
            const char * kind = media_kind(file);
            if (file.empty() || (kind && strcmp(kind, "image") != 0)) { throw std::invalid_argument("there is no picture in this chat to cut something out of"); }
            const std::string data = look_at(file, file_here);
            const auto [w, h] = media_size(data);
            if (!w) { throw std::invalid_argument("the last picture of this chat cannot be read"); }
            const std::string url = media_url_fork(params, req), thing = c.mask[1], words = media_words(thing);
            const auto shows = [&](const std::string & kind_of, const std::string & made) { return "![" + kind_of + "](" + url + made + ")\n\n[" + made + "](" + url + made + ")"; };
            auto res = std::make_unique<server_http_res>(); // without CHAT_OWN: what was cut out is the last picture of the chat now
            if (c.mask[0] == "setmask") {
                const std::string mask = media_last_mask(body, words);
                if (mask.empty()) { throw std::invalid_argument("this chat has no mask" + (thing.empty() ? "" : " of " + thing) + " yet: `getmask " + (thing.empty() ? "NAME" : thing) + ".` makes it"); }
                const std::string made = media_new_name("picture-", ".png", media_words("cut out " + (thing.empty() ? "" : thing)));
                if (const auto wrong = media_cut(data, media_read(params.media_path + mask), params.media_path + made); !wrong.empty()) { throw std::invalid_argument(wrong); }
                chat_answer(*res, body, shown, shows("picture", made));
                return res;
            }
            const auto mine = model_folders_looked(chat_models_dir(params), chat_download_folders());
            std::string cutter;
            const auto [mask_folder, mask_url] = chat_command_model("getmask");
            for (const auto & folder : mine) {
                const std::string at = (std::filesystem::u8path(folder) / mask_folder / "model.safetensors").u8string();
                std::error_code ec;
                if (std::filesystem::exists(std::filesystem::u8path(at), ec)) { cutter = at; break; }
            }
            if (cutter.empty()) {
                if (open) { throw std::invalid_argument("the model that cuts out is not here, and this server is open to other computers, so a chat downloads nothing"); }
                wanted.folder = mine[0];
                wanted.files.push_back({ mask_folder, mask_url, (std::filesystem::u8path(mine[0]) / mask_folder / "model.safetensors").u8string() });
                return nullptr;
            }
            std::vector<std::array<double, 4>> boxes;
            static const std::regex four("[0-9.]+%?(,[0-9.]+%?){3}");
            if (std::regex_match(thing, four)) {
                const auto ends = string_split<std::string>(thing, ',');
                std::array<double, 4> box;
                for (int i = 0; i < 4; i++) { box[i] = std::atof(ends[i].c_str()) * (ends[i].back() == '%' ? (i % 2 ? h : w) / 100.0 : 1.0); }
                boxes.push_back(box);
            } else { // a model that sees finds it: one that is loaded before one that is not, then the smallest
                boxes = find_boxes(thing, data, w, h, "`getmask 10%,20%,60%,90%.`");
                if (boxes.size() > 16) { boxes.resize(16); } // two seconds each
            }
            const std::string made = media_new_name("mask-", ".png", words);
            if (const auto wrong = media_mask(cutter, data, boxes, params.media_path + made); !wrong.empty()) { throw std::invalid_argument(wrong); }
            chat_answer(*res, body, shown, shows("mask", made));
            return res;
        }
        if (c.frame) { // no model is needed for it
            const auto [clip, made_here] = media_last_clip(body);
            if (clip.empty()) { throw std::invalid_argument("there is no clip in this chat to take frames from"); }
            const std::string number = std::to_string(c.frame);
            const std::string shows = show(clip, made_here, number);
            if (shows.empty()) { throw std::invalid_argument(clip + " has no frame " + number); }
            auto res = std::make_unique<server_http_res>(); // without CHAT_OWN: the next model sees this picture
            chat_answer(*res, body, shown, shows + "\n\nFrame " + number + " of " + clip.substr(clip.find_last_of("/\\") + 1));
            return res;
        }
        // a download that was stopped: some files of the model are here and look like a model of their own. All of them came when models.ini has the name
        const auto cut_off = [&](const std::string & word) {
            const auto mine = model_folders(chat_models_dir(params));
            const std::string folder = mine.empty() ? chat_download_folder() : mine[0];
            const auto [name, urls] = chat_known(word);
            if (urls.empty()) { return false; }
            const auto entries = models_ini_read(folder);
            if (std::any_of(entries.begin(), entries.end(), [&, own = name](const named_model & e) { return e.acronym == own; })) { return false; }
            bool some = false, all = true;
            for (const auto & url : string_split<std::string>(urls, ',')) {
                const auto file = std::filesystem::u8path(folder) / std::filesystem::u8path(chat_url_file(url).second);
                std::error_code ec;
                const bool here = std::filesystem::exists(file, ec);
                some = some || (here && std::filesystem::exists(std::filesystem::u8path(file.u8string() + ".etag"), ec)); // written by our download alone
                all  = all && here;
            }
            return some && !all;
        };
        if (const auto it = c.state.model.find("-m"); it != c.state.model.end()) { // a known name that means nothing here: its addresses
            std::string all;
            for (const auto & one : string_split<std::string>(it->second, ',')) {
                const std::string from = !cut_off(one) && (models.get_meta(one).has_value() || !models_meant(look(), one, false).empty()) ? "" : chat_known(one).second;
                all += (all.empty() ? "" : ",") + (from.empty() ? one : from);
            }
            it->second = all;
        }
        const auto web = [&](const char * key) { const auto it = c.state.model.find(key); return it != c.state.model.end() && it->second.find("://") != std::string::npos; };
        if (web("-m") || web("--mmproj") || web("-md") || std::any_of(std::begin(CHAT_LORAS), std::end(CHAT_LORAS), web)) {
            if (open) { return say(std::string(CHAT_NOT_DONE) + "this server is open to other computers, so a chat downloads nothing."); }
            if (web("--mmproj") && c.state.model.count("-m")) { // one entry that loads both the next time
                c.state.model["-m"] += "," + c.state.model["--mmproj"];
                c.state.model.erase("--mmproj");
            }
            const auto mine = model_folders(chat_models_dir(params));
            wanted.folder = mine.empty() ? chat_download_folder() : mine[0];
            auto known = models_ini_read(wanted.folder);
            auto there = look();
            for (const char * key : { "-m", "--mmproj", "-md", "--lora", "--lora-scaled", "-lorah", "-loral" }) {
                if (!web(key)) { continue; }
                std::string all;
                named_model entry;
                const bool lora = std::find(std::begin(CHAT_LORAS), std::end(CHAT_LORAS), std::string(key)) != std::end(CHAT_LORAS), named = lora || !strcmp(key, "-m");
                const auto finish = [&] { // a model is all its files, each LoRA is one by itself
                    const bool has = std::any_of(known.begin(), known.end(), [&](const named_model & k) { return k.files == entry.files; });
                    if (named && !has && std::any_of(entry.urls.begin(), entry.urls.end(), [](const std::string & u) { return !u.empty(); })) {
                        known.push_back(entry);
                        wanted.entries.push_back(entry);
                        there.push_back({ lora ? "LoRA" : "Text", entry.acronym, entry.acronym, entry.files[0] });
                    }
                    entry = {};
                };
                for (std::string one : string_split<std::string>(c.state.model[key], ',')) {
                    const std::string scale = lora && strcmp(key, "--lora") ? chat_lora_scale(one) : "";
                    one = one.substr(0, one.size() - scale.size());
                    entry.lora = lora;
                    entry.urls.push_back("");
                    if (chat_is_url(one)) {
                        const auto [url, name] = chat_url_file(one);
                        entry.urls.back() = url;
                        const std::string known_as = chat_known("", url).first, own = known_as.empty() ? models_new_name(there, name, lora) : known_as;
                        if (entry.acronym.empty()) { entry.acronym = own; }
                        auto taken = known;
                        taken.push_back(entry); // two files of one model can have the same name
                        one = models_place(wanted.folder, taken, url, name);
                        const std::string first = one.substr(0, one.size() - name.size());
                        const auto parts = common_download_get_all_parts(url);
                        std::error_code ec;
                        std::string same = parts.size() == 1 && !std::filesystem::exists(std::filesystem::u8path(one), ec) ? models_text_here(there, name, !known_as.empty()) : "";
                        if (same.empty() && parts.size() == 1 && !known_as.empty() && !std::filesystem::exists(std::filesystem::u8path(one), ec)) { same = models_file_here(folders.empty() ? model_folders_looked("", chat_download_folders()) : folders, name); }
                        if (!same.empty()) { one = same; }
                        for (const auto & part : same.empty() ? parts : decltype(parts)()) {
                            const std::string path = first + chat_url_file(part).second;
                            if (!std::filesystem::exists(std::filesystem::u8path(path))) { wanted.files.push_back({ entry.acronym, part, path }); } // named by the model that is loaded, not by another that has this file too
                        }
                    }
                    entry.files.push_back(one);
                    if (lora) { finish(); }
                    all += (all.empty() ? "" : ",") + one + scale;
                }
                if (!lora) { finish(); }
                c.state.model[key] = all;
            }
            wanted.there = look();
            if (!wanted.files.empty()) { return nullptr; }
            for (const auto & entry : models_entries(wanted.entries, look())) { models_ini_add(wanted.folder, entry); } // they were here
        }
        if (const auto it = c.state.model.find("-m"); it != c.state.model.end()) {
            std::vector<std::string> items;
            for (const auto & one : string_split<std::string>(it->second, ',')) { items.push_back(files_of(one, false)); }
            if (items.size() == 1) {
                it->second = items[0];
            } else {
                const auto given = models_group(items);
                if (given.models.empty()) { c.state.model.erase("-m"); } else { it->second = given.models[0]; }
                if (!given.loras.empty()) {
                    std::string & all = c.state.model["--lora"];
                    all += (all.empty() ? "" : ",") + string_join(given.loras, ",");
                }
            }
        }
        if (const auto it = c.state.model.find("--lora"); it != c.state.model.end()) {
            std::string all;
            for (const auto & one : string_split<std::string>(it->second, ',')) { all += (all.empty() ? "" : ",") + files_of(one, true); }
            it->second = all;
        }
        for (const char * key : { "--lora-scaled", "-lorah", "-loral" }) {
            const auto it = c.state.model.find(key);
            if (it == c.state.model.end()) { continue; }
            std::string all;
            for (const auto & one : string_split<std::string>(it->second, ',')) {
                const std::string scale = chat_lora_scale(one);
                all += (all.empty() ? "" : ",") + files_of(one.substr(0, one.size() - scale.size()), true) + scale;
            }
            it->second = all;
        }
        const auto listed = models.get_meta(c.state.model.count("-m") ? c.state.model.at("-m") : name);
        std::map<std::string, std::string> base = g_chat_start;
        if (listed.has_value()) {
            base.clear();
            for (const auto & [env, key] : std::map<std::string, std::string> { { "LLAMA_ARG_MODEL", "-m" }, { "LLAMA_ARG_MMPROJ", "--mmproj" }, { "LLAMA_ARG_HF_REPO", "-hf" } }) {
                if (std::string v; listed->preset.get_option(env, v) && !v.empty()) { base[key] = v; }
            }
            if (c.state.model.count("-m")) { c.state.model.erase("-m"); } // its name, not a file
        } else {
            if (const auto why = chat_files_refused(c.state, local, model_folders(chat_models_dir(params))); !why.empty()) { return say(CHAT_NOT_DONE + why + "."); }
        }
        std::string ear = c.state.model.count("-m") ? c.state.model.at("-m") : "";
        if (listed.has_value()) { listed->preset.get_option("LLAMA_ARG_MODEL", ear); }
        if (ear.find("inyasr") != std::string::npos && hear_reads_fork(ear)) {
            const auto t0 = std::chrono::steady_clock::now();
            hear_model_fork & model = chat_ear(ear);
            std::string sound;
            const json spoken = body["messages"].empty() ? json() : body["messages"].back(); // the name alone only loads it: no message is left then
            if (const json content = json_value(spoken, "content", json()); content.is_array()) {
                for (const auto & part : content) { if (json_value(part, "type", std::string()) == "input_audio") { sound = base64::decode(part.at("input_audio").at("data").get<std::string>()); } }
            }
            if (sound.empty() && !c.only) {
                const auto [file, made_here] = media_last(body, "audio");
                sound = made_here ? media_read(params.media_path + file) : chat_media_allowed(media_on_disk(file, "wav mp4"), local, readable) ? media_read(media_on_disk(file, "wav mp4")) : "";
                if (sound.empty()) { throw std::invalid_argument("there is no sound in this chat to write down"); }
            }
            if (sound.empty()) { return say(string_format("Ready in %.1f s: ", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) + ear); }
            std::vector<float> pcm;
            if (!mtmd_sound_fork((const unsigned char *) sound.data(), sound.size(), 16000, pcm)) { throw std::invalid_argument("the sound is no wav, mp3 or flac"); }
            const std::string said = hear_fork(model, pcm, json_value(body, "language", std::string()));
            SRV_INF("%.1f s of sound written down in %.2f s on the CPU\n", pcm.size() / 16000.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            chat_answer(*res, body, shown, said);
            return std::move(res);
        }
        if (listed.has_value() && c.state.model.empty()) {
            name = listed->name;
        } else {
            chat_fill(c.state, base);
            if (!c.state.model.count("-m") && !c.state.model.count("-hf")) { return say("No model is loaded. These are here:\n\n" + table(false) + help); }
            server_models::spawn_options opts;
            opts.args = chat_model_args(c.state);
            opts.name = string_join(opts.args, " ");
            if (const auto blind = c.state.model.count("-m") ? models_blind(c.state.model.at("-m")) : ""; !blind.empty() && !chat_looks(body) && !(of_model && !(media_last(body, "image").first + media_last(body, "video").first).empty())) { // the projector comes when it is needed
                if (const auto seeing = models.get_meta(opts.name); !seeing.has_value() || !seeing->is_running()) {
                    c.state.model["-m"] = blind;
                    opts.args = chat_model_args(c.state);
                    opts.name = string_join(opts.args, " ");
                }
            }
            name = opts.name;
            static std::mutex first; // two requests at once for a model that never ran: one starts it
            std::lock_guard<std::mutex> one(first);
            if (!models.get_meta(name).has_value()) { models.spawn(opts); }
        }
        body["model"] = name;
        const auto t0 = std::chrono::steady_clock::now();
        int tries = 0;
        models.acquire_fork(name, true, tries, req.should_stop); // waits until the model is there: only then it says what it reads. A failure is told in the chat
        if (const auto meta = models.get_meta(name); meta.has_value()) {
            std::string files;
            meta->preset.get_option("LLAMA_ARG_MODEL", files);
            if (mtmd_models_make(files) == MTMD_MAKES_PICTURES) {
                body["media_url"] = media_url_fork(params, req);
                if (json_value(body, "by", std::string()).empty() || mtmd_models_upscale(files)) { body["by"] = chat_name_of(*meta, models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()))); }
                if (mtmd_models_upscale(files) || mtmd_models_object(files)) { // up2. alone is a request: it takes the last picture or clip
                    const bool told = mtmd_models_told(files), bones = told || mtmd_models_bones(files), motion = mtmd_models_motion(files); // told: an object with bones moves so, without one a figure of its own
                    auto [file, made_here] = bones || motion ? media_last(body, bones ? "object" : "video") : media_to_enlarge(body);
                    const json * words = mtmd_object_part(files).rfind("cutter", 0) == 0 ? chat_last_text(body) : nullptr; // "brn2. the red fox": that one stays, without words the main thing
                    if (const std::string thing = words ? string_strip(words->get<std::string>()) : ""; !thing.empty() && !file.empty()) {
                        const std::string data = look_at(file, made_here);
                        const auto [w, h] = media_size(data);
                        if (!w) { throw std::invalid_argument("the last picture of this chat cannot be read"); }
                        json boxes = json::array();
                        for (const auto & b : find_boxes(thing, data, w, h, "`getmask 10%,20%,60%,90%.`")) { boxes.push_back(json::array({ b[0], b[1], b[2], b[3] })); }
                        body["boxes"] = boxes;
                    }
                    if (!file.empty() && !made_here && file.compare(0, 5, "data:") != 0) {
                        // shortcut: the whole file goes to the model in the request, a clip of some GB would need its path there
                        const std::string there = media_on_disk(file, bones ? "glb" : "png mp4"), data = chat_media_allowed(there, local, readable) ? media_read(there) : "";
                        if (data.empty()) { throw std::invalid_argument("there is no file " + file); }
                        file = (bones ? "data:model/gltf-binary;base64," : "data:image/any;base64,") + base64::encode(data);
                    }
                    if (!file.empty()) {
                        body["larger"] = file;
                        return nullptr;
                    }
                    if (!c.only && !told) { throw std::invalid_argument(bones ? "there is no 3D object in this chat for this model" : motion ? "there is no clip of a person in this chat for this model" : "there is no picture or clip in this chat for this model"); }
                }
            } else {
                // a question about frames: those that the answer names are shown below it
                if (const std::string clip = chat_frames_asked(body); !clip.empty()) {
                    more = [show, clip](const std::string & said) {
                        std::string res;
                        auto named = chat_frames_named(said);
                        if (named.size() > 4) { named.resize(4); } // more would hide the answer
                        for (const auto & number : named) {
                            try {
                                if (const auto text = show(clip, true, number); !text.empty()) { res += "\n\nframe " + number + "\n\n" + text; }
                            } catch (const std::exception & e) { SRV_WRN("frame %s of %s: %s\n", number.c_str(), clip.c_str(), e.what()); }
                        }
                        return res;
                    };
                }
            }
            const auto read = [&](const std::string & file, bool made_here) {
                return made_here ? media_read(params.media_path + file) : chat_media_allowed(media_on_disk(file), local, readable) ? media_read(media_on_disk(file)) : "";
            };
            media_feed(body, json_value(meta->architecture, "input_modalities", std::vector<std::string>()), read, frames);
            const std::string dropped = given_voice(body), voice = dropped.empty() ? json_value(body, "voice_file", std::string()) : dropped;
            body.erase("voice_file");
            if (!voice.empty() && chat_speaks(*meta)) {
                const std::string data = read(voice, media_kind(voice) != nullptr);
                if (data.empty()) { throw std::invalid_argument("there is no file " + voice); }
                body["speaker_ref_b64"] = base64::encode(data);
            }
        }
        if (!c.only) { return nullptr; }
        char took[32];
        snprintf(took, sizeof(took), "%.1f", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return say("Ready in " + std::string(took) + " s: " + name + (c.state.fields.empty() ? "" : "\n\nSettings of this chat: " + safe_json_to_str(c.state.fields)));
    } catch (const std::exception & e) {
        return say(std::string(CHAT_NOT_DONE) + e.what() + ".\n\n" + help);
    }
}

// fork: loads the files a chat named by their address and tells how far it is, then the request runs as if they had been there
static server_http_res_ptr chat_download(const chat_downloads & wanted, const json & body, const std::string & shown, const std::function<bool()> & should_stop, std::function<server_http_res_ptr()> go_on) {
    struct state : common_download_callback {
        std::mutex mutex;
        std::condition_variable changed;
        std::string text, error;
        bool done = false;
        std::atomic<bool> stop { false };
        // of the file that comes now
        std::string name, path;
        size_t first = 0;
        int told = -1;
        std::chrono::steady_clock::time_point t0;
        double said = 0; // seconds

        bool loud = false; // a model wrote the command and its answer comes in one piece: that has no place for this, the terminal has
        bool often = false; // a page draws a bar of it
        void tell(const std::string & line) {
            if (loud) { fprintf(stderr, "%s\n", line.c_str()); return; }
            std::lock_guard<std::mutex> lock(mutex);
            text += line + "\n";
            changed.notify_all();
        }
        void on_start(const common_download_progress &) override { told = -1; }
        void on_update(const common_download_progress & p) override {
            if (p.total == 0) { return; }
            if (told < 0) {
                first = p.downloaded;
                t0    = std::chrono::steady_clock::now();
                said  = 0;
                std::error_code ec;
                const auto room = std::filesystem::space(std::filesystem::u8path(path).parent_path(), ec);
                if (!ec && room.available < p.total - p.downloaded) {
                    error = string_format("it has %.1f GiB, the disk of %s has %.1f GiB free", p.total / 1024.0 / 1024 / 1024, path.c_str(), room.available / 1024.0 / 1024 / 1024);
                    stop  = true;
                    return;
                }
            }
            const int step = (int) (p.downloaded * 20 / p.total); // a line every 5 % or 10 s, one a second at most
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (told < 0 || p.downloaded == p.total || (now > said + 1 && (often || step > told || now > said + 10))) {
                told = step;
                said = now;
                tell(name + " " + chat_download_line(p.downloaded, p.total, p.downloaded - first, now));
            }
        }
        void on_done(const common_download_progress &, bool) override {}
        bool is_cancelled() const override { return stop; }
    };
    struct answer : server_http_res {
        std::shared_ptr<state> s = std::make_shared<state>();
        std::thread thread;
        server_http_res_ptr then;
        void on_complete() override { if (then) { then->on_complete(); } }
        ~answer() override {
            s->stop = true;
            if (thread.joinable()) { thread.join(); }
        }
    };
    auto res = std::make_unique<answer>();
    res->s->loud  = json_value(body, "of_model", false) && !json_value(body, "stream", false);
    res->s->often = json_value(body, "return_progress", false);
    res->thread = std::thread([s = res->s, wanted] {
        for (const auto & [name, url, path, licence] : wanted.files) {
            s->name = name;
            s->path = path;
            s->tell(name + ": downloading " + url + " to " + path);
            if (!licence.name.empty()) { s->tell(name + ": licence " + licence.name + ", " + licence.url); }
            common_download_opts opts;
            opts.callback = s.get();
            const bool hf = url.rfind("https://huggingface.co/", 0) == 0;
            if (hf) { opts.bearer_token = wanted.token; } // nobody else sees it
            int status = -1;
            try {
                std::filesystem::create_directories(std::filesystem::u8path(path).parent_path());
                status = common_download_file_single(url, path, opts);
                std::string magic(4, 0);
                std::ifstream(std::filesystem::u8path(path), std::ios::binary).read(magic.data(), 4);
                if (status >= 200 && status < 400 && path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0 && magic != "GGUF") {
                    std::filesystem::remove(std::filesystem::u8path(path));
                    s->error = "it is not a GGUF file";
                }
            } catch (const std::exception & e) { s->error = e.what(); }
            if (!s->error.empty() || status < 200 || status >= 400) {
                std::lock_guard<std::mutex> lock(s->mutex);
                s->error = url + " was not loaded: " + (!s->error.empty() ? s->error : hf && (status == 401 || status == 403) ? "its owner gives it only to those who asked. Ask for access on " + url.substr(0, url.find("/resolve/")) + " , make a token on https://huggingface.co/settings/tokens and start sparky with it, HF_TOKEN=hf_..." :
                    status > 0 ? "the server there answers " + std::to_string(status) : "no connection, or it was cut");
                break;
            }
        }
        if (s->error.empty()) {
            try {
                for (auto & e : models_entries(wanted.entries, wanted.there)) {
                    std::vector<model_licence> own;
                    for (const auto & f : wanted.files) {
                        if (std::find(e.urls.begin(), e.urls.end(), f.url) != e.urls.end() && std::none_of(own.begin(), own.end(), [&](const model_licence & l) { return l.name == f.licence.name; })) { own.push_back(f.licence); }
                    }
                    e.licence = licences_named(own);
                    models_ini_add(wanted.folder, e);
                    s->tell("Next time `" + std::string(e.lora ? "--lora " : "") + e.acronym + ".` loads it.");
                }
            } catch (const std::exception & e) { SRV_WRN("%s\n", e.what()); }
        }
        std::lock_guard<std::mutex> lock(s->mutex);
        s->done = true;
        s->changed.notify_all();
    });
    // text that came since the last call; false when all is there
    auto wait = [s = res->s, should_stop](std::string & text) {
        std::unique_lock<std::mutex> lock(s->mutex);
        while (!s->changed.wait_for(lock, std::chrono::milliseconds(500), [&] { return s->done || !s->text.empty(); })) {
            if (should_stop()) { s->stop = true; }
        }
        text = std::exchange(s->text, "");
        return !s->done || !text.empty();
    };
    auto finish = [r = res.get(), body, shown, go_on]() {
        if (r->s->error.empty()) { return go_on(); }
        auto told = std::make_unique<server_http_res>();
        chat_answer(*told, body, shown, std::string(CHAT_OWN) + CHAT_NOT_DONE + r->s->error + ".");
        return server_http_res_ptr(std::move(told));
    };
    if (!json_value(body, "stream", false)) {
        for (std::string text; wait(text);) {}
        res->thread.join();
        return finish();
    }
    res->content_type = "text/event-stream";
    res->next = [r = res.get(), wait, finish, shown](std::string & out) {
        out.clear();
        if (!r->then) {
            std::string text;
            if (wait(text)) {
                out = chat_event(shown, { {"reasoning_content", text} }); // seen while it runs, no part of the answer
                return true;
            }
            r->then = finish();
            if (r->then->status != 200) { // the stream has begun: told in it
                server_http_res told;
                chat_answer(told, { {"stream", true} }, shown, std::string(CHAT_OWN) + CHAT_NOT_DONE + r->then->data);
                out = told.data;
                return false;
            }
            if (!r->then->is_stream()) {
                out = r->then->data;
                return false;
            }
        }
        return r->then->next(out);
    };
    return res;
}

// fork: an answer with text behind it that depends on the answer
// before: stands in front of the answer
static server_http_res_ptr chat_more(server_http_res_ptr from, bool stream, std::function<std::string(const std::string &)> more, std::string before = "", const std::string & shown = "") {
    struct with_more : server_http_res {
        server_http_res_ptr from;
        chat_stream_more add;
        void on_complete() override { from->on_complete(); }
    };
    auto res = std::make_unique<with_more>();
    res->content_type = from->content_type;
    res->headers      = from->headers;
    res->add.more     = more ? std::move(more) : [](const std::string &) { return std::string(); };
    res->from         = std::move(from);
    if (!before.empty()) { res->add.shown = shown; }
    if (stream && res->from->is_stream()) {
        if (!before.empty()) { before = chat_event(shown, { {"role", "assistant"}, {"content", before} }); }
        res->next = [r = res.get(), before](std::string & out) mutable {
            if (!before.empty()) { out = std::exchange(before, ""); return true; }
            bool go = true;
            do {
                std::string piece;
                go  = r->from->next(piece);
                out = r->add.take(piece, !go);
            } while (go && out.empty());
            return go;
        };
        return res;
    }
    res->data = res->from->data;
    for (bool go = res->from->is_stream(); go;) {
        std::string piece;
        go = res->from->next(piece);
        res->data += piece;
    }
    json answer = json::parse_no_throw(res->data);
    if (answer.is_object() && answer.contains("choices") && !answer["choices"].empty() && answer["choices"][0].contains("message") && answer["choices"][0]["message"]["content"].is_string()) {
        json & content = answer["choices"][0]["message"]["content"];
        content = before + content.get<std::string>() + res->add.more(content.get<std::string>());
        if (!before.empty()) { answer["model"] = shown; }
        res->data = safe_json_to_str(answer);
    }
    return res;
}

// fork: the commands in the answer of a text model run one after the other when it is complete, what they give stands below it. find: the commands in an answer. run: one
// of them, with the answer so far
static server_http_res_ptr chat_act(server_http_res_ptr from, bool stream, const std::string & shown, std::function<std::vector<std::pair<std::string, std::string>>(const std::string &)> find,
        std::function<server_http_res_ptr(const std::string & command, const std::string & said, bool stream)> run, bool chain = false) { // chain: each one takes what the one before it made, without that the rest is left out
    struct acting : server_http_res {
        server_http_res_ptr from;
        chat_stream_more add;
        std::vector<std::pair<std::string, std::string>> todo;
        size_t at = 0;
        bool told = false;
        size_t made = 0;         // files before the command that runs
        server_http_res_ptr part; // the answer of the command that runs
        chat_live live;
        void on_complete() override { for (auto * r : { &from, &part }) { if (*r) { (*r)->on_complete(); } } }
    };
    // the answer to a command, or the reason why there is none
    const auto begin = [run](const std::pair<std::string, std::string> & c, const std::string & said, bool stream, std::string & wrong) -> server_http_res_ptr {
        if (!c.second.empty()) { wrong = CHAT_NOT_DONE + c.second + "."; return nullptr; }
        server_http_res_ptr res;
        try { res = run(c.first, said, stream); } catch (const std::exception & e) { wrong = std::string(CHAT_NOT_DONE) + e.what() + "."; return nullptr; } // a model that does not load: the next command still runs
        if (res && res->status != 200) { wrong = CHAT_NOT_DONE + chat_refusal("the model", res->status, chat_all_of(*res)) + "."; res->on_complete(); return nullptr; }
        return res;
    };
    const auto head = [](const std::string & command) { return "\n\n`" + command + "`\n\n"; };
    auto res = std::make_unique<acting>();
    res->content_type = from->content_type;
    res->headers      = from->headers;
    res->add.more     = [](const std::string &) { return std::string(); };
    res->add.hold     = true;
    res->from         = std::move(from);
    if (stream && res->from->is_stream()) {
        res->next = [r = res.get(), find, begin, head, shown, chain](std::string & out) {
            while (r->from) {
                std::string piece;
                const bool go = r->from->next(piece);
                out = r->add.take(piece, !go);
                if (!go) { // the model is free now: another one may need its place
                    r->from->on_complete();
                    r->from.reset();
                    if (r->add.done) { r->todo = find(r->add.said); }
                }
                if (!out.empty()) { return true; }
            }
            while (r->part) {
                std::string piece;
                const bool go = r->part->is_stream() && r->part->next(piece);
                if (!r->part->is_stream()) { piece = r->part->data; }
                out = r->live.take(piece, !go, shown);
                if (!go) {
                    r->part->on_complete();
                    r->part.reset();
                    r->add.said += r->live.text;
                    if (chain && media_names(r->add.said, true).size() == r->made) { r->at = r->todo.size(); }
                }
                if (!out.empty()) { return true; }
            }
            if (r->at == r->todo.size()) {
                out = std::exchange(r->add.held, "");
                return false;
            }
            const auto & c = r->todo[r->at];
            if (!r->told) { // a page shows which one of how many
                json doing = { {"at", r->at}, {"all", json::array()} };
                for (const auto & t : r->todo) { doing["all"].push_back(t.first); }
                r->add.said += head(c.first);
                r->told = true;
                out = chat_event(shown, { {"content", head(c.first)}, {"doing", doing} });
                return true;
            }
            std::string wrong;
            r->live = {};
            r->made = media_names(r->add.said, true).size();
            r->part = begin(c, r->add.said, true, wrong);
            r->told = false;
            r->at++;
            r->add.said += wrong;
            if (chain && !wrong.empty()) { r->at = r->todo.size(); }
            out = chat_event(shown, { {"content", wrong} });
            return true;
        };
        return res;
    }
    res->data = chat_all_of(*res->from);
    res->from->on_complete();
    res->from.reset();
    json answer = json::parse_no_throw(res->data);
    if (answer.is_object() && answer.contains("choices") && !answer["choices"].empty() && answer["choices"][0].contains("message") && json_value(answer["choices"][0]["message"], "content", json()).is_string()) {
        std::string said = answer["choices"][0]["message"]["content"];
        for (const auto & c : find(said)) {
            said += head(c.first);
            std::string wrong;
            chat_live live;
            const size_t made = media_names(said, true).size();
            if (const auto part = begin(c, said, false, wrong)) {
                live.take(chat_all_of(*part), true, shown);
                part->on_complete();
            }
            said += wrong + live.text;
            if (chain && media_names(said, true).size() == made) { break; }
        }
        answer["choices"][0]["message"]["content"] = said;
        res->data = safe_json_to_str(answer);
    }
    return res;
}

// fork: "@olmo how much is 1+1" is answered by that model alone, "ask @olmo how much is 1+1" by the model of the chat, which reads what the other one said. nullptr: the chat's
// model is to answer. others: what stands above its answer. here: a request to this server
// taught: the answer is from a model that was told how to write commands
static server_http_res_ptr chat_others(server_models & models, const common_params & params, const server_http_req & req, json & body, const std::string & shown, std::string & others, bool & taught,
        const std::function<server_http_res_ptr(const server_http_req &)> & here) {
    json * text = chat_last_text(body);
    if (!text || text->get<std::string>().find('@') == std::string::npos) { return nullptr; }
    const auto there   = models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()));
    const auto remotes = chat_remotes(params);
    const auto remote  = [&](const std::string & w) { return std::find_if(remotes.begin(), remotes.end(), [&](const named_model & e) { return e.acronym == w; }); };
    const std::string sep = common_chat_separator_fork();
    const auto named = [&](const std::string & w) { return chat_named(w, there, remotes); };
    json told_to = body; // with the rules in it, for the one they were meant for
    std::string pupil;
    for (auto & m : told_to["messages"]) {
        json one = { {"messages", json::array({ m })} };
        json * t = chat_last_text(one);
        if (!t) { continue; }
        std::string words = t->get<std::string>();
        if (!chat_teach_far(words, sep, named, chat_rules_here(there))) { continue; }
        pupil += words.substr(0, words.find(' ')) + " ";
        *t = words;
        m = one["messages"][0];
    }
    std::string said_by_user = chat_last_text(told_to)->get<std::string>(), command;
    bool prompt = false;
    while (chat_command_of(said_by_user, command, sep, named, &prompt)) {}
    const auto asks = chat_asks_of(said_by_user, [&](const std::string & w) { return remote(w) != remotes.end() || (w.size() > 2 && (models.get_meta(w).has_value() || !models_meant(there, w, false).empty())); });
    if (asks.empty()) { return nullptr; }
    const auto not_done = [&](const std::string & why) { auto res = std::make_unique<server_http_res>(); chat_answer(*res, body, shown, std::string(CHAT_OWN) + CHAT_NOT_DONE + why + "."); return res; };
    if (!chat_from_own_page(req.headers)) { return not_done("other models are asked from the page of this server and from programs, not from another web page"); }
    const std::string start = said_by_user.substr(said_by_user.find_first_not_of(" \t\r\n"));
    const bool direct = command.empty() && start.rfind("@" + asks[0].first, 0) == 0, stream = direct && asks.size() == 1 && json_value(body, "stream", false);
    taught = direct && asks.size() == 1 && pupil.find("@" + asks[0].first + " ") != std::string::npos;
    std::string told;
    for (const auto & [name, question] : asks) {
        json messages = direct ? chat_thread_of(told_to["messages"], name) : json::array();
        messages.push_back({ {"role", "user"}, {"content", question} });
        json asked = { {"messages", messages}, {"stream", stream} };
        for (const char * field : { "max_tokens", "reasoning_effort", "chat_template_kwargs" }) { if (body.contains(field)) { asked[field] = body[field]; } } // length and thinking hold for whoever answers
        server_http_res_ptr got;
        if (const auto to = remote(name); to != remotes.end()) {
            try {
                asked["model"] = to->model;
                got = chat_remote(*to, "/chat/completions", asked, req.should_stop);
            } catch (const std::exception & e) { return not_done(name + " was not reached: " + e.what()); }
            if (got->status != 200) { const std::string data = chat_all_of(*got); return not_done(chat_refusal(name, got->status, data)); }
        } else {
            asked["model"] = shown;
            asked["messages"][0]["content"] = sep + " -m " + name + " " + sep + " " + messages[0]["content"].get<std::string>();
            server_http_req one = req;
            one.body = safe_json_to_str(asked);
            got = here(one);
            if (got->status != 200) { const std::string data = chat_all_of(*got); return not_done(chat_refusal(name, got->status, data)); }
            if (!got->is_stream() && got->data.find(CHAT_OWN) != std::string::npos) { return got; } // why it did not start
        }
        const std::string before = "**" + name + ":** ";
        if (stream) { return chat_more(std::move(got), true, nullptr, before, shown); }
        const std::string data = chat_all_of(*got);
        const json answer = json::parse_no_throw(data);
        std::string said = answer.is_object() && answer.contains("choices") && answer["choices"].is_array() && !answer["choices"].empty() ? json_value(json_value(answer["choices"][0], "message", json::object()), "content", std::string()) : "";
        said.erase(0, std::min(said.find_first_not_of(" \t\r\n"), said.size()));
        if (said.empty()) { return not_done(name + " gave an empty answer"); }
        others += (others.empty() ? "" : "\n\n") + before + said;
        told   += "\n\n(This chat reaches @" + name + ": it was asked already and the user sees its answer above yours. It said: " + said + ")";
    }
    if (direct) {
        auto res = std::make_unique<server_http_res>(); // without CHAT_OWN: the models of this chat read it later
        chat_answer(*res, body, shown, others);
        return res;
    }
    others += "\n\n";
    *text = text->get<std::string>() + told;
    return nullptr;
}

// fork: a model that only speaks reads the last message aloud, the chat gets the file
static server_http_res_ptr chat_speak(const common_params & params, server_http_req asked, const json & body, const std::function<server_http_res_ptr(const server_http_req &)> & post) {
    const std::string url = media_url_fork(params, asked);
    asked.path = "/v1/audio/speech";
    json request = { {"model", body.at("model")}, {"response_format", "wav"} };
    if (const std::string voice = json_value(body, "speaker_ref_b64", voice_of(body)); !voice.empty()) { request["speaker_ref_b64"] = voice; }
    for (const char * key : { "lang", "seed", "seconds" }) { if (body.contains(key)) { request[key] = body.at(key); } }
    json words = body;
    if (json & content = words["messages"].back()["content"]; content.is_array()) {
        for (auto & part : content) { if (json_value(part, "type", std::string()) == "input_audio") { part["of_chat"] = true; } } // the voice, not words
    }
    request["input"] = picture_prompt_of(words);
    asked.body = safe_json_to_str(request);
    auto got = post(asked);
    std::string sound = got->data;
    for (bool more = got->is_stream(); more;) {
        std::string piece;
        more = got->next(piece);
        sound += piece;
    }
    wav_even(sound);
    auto res = std::make_unique<server_http_res>();
    std::string text;
    if (got->status != 200 || sound.compare(0, 4, "RIFF") != 0) {
        text = std::string(CHAT_OWN) + CHAT_NOT_DONE + "the model did not speak. " + sound.substr(0, 300);
    } else if (!json_value(body, "save_file", true)) { // the page's spoken confirmations: nothing for the folder of made files
        text = "[sound](data:audio/wav;base64," + base64::encode(sound) + ")";
    } else {
        const std::string name = media_new_name("sound-", ".wav", media_words(picture_prompt_of(words)));
        std::ofstream file(std::filesystem::u8path(params.media_path + name), std::ios::binary);
        file.write(sound.data(), (std::streamsize) sound.size());
        file.close();
        text = file ? media_answer(url, name) : std::string(CHAT_OWN) + CHAT_NOT_DONE + "failed to write " + params.media_path + name;
    }
    chat_answer(*res, body, body.at("model_shown").get<std::string>(), text);
    return res;
}

void server_models::update_meta(const std::string & name, const server_model_meta & meta) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        it->second.meta = meta;
    }
    cv.notify_all(); // notify wait_until_loading_finished
}

bool server_models::has_model(const std::string & name) {
    std::lock_guard<std::mutex> lk(mutex);
    if (mapping.find(name) != mapping.end()) {
        return true;
    }
    for (const auto & [key, inst] : mapping) {
        if (inst.meta.aliases.count(name)) {
            return true;
        }
    }
    return false;
}

std::optional<server_model_meta> server_models::get_meta(const std::string & name) {
    std::unique_lock<std::mutex> lk(mutex);
    if (need_reload) {
        lk.unlock();
        load_models();
        lk.lock();
    }

    auto it = mapping.find(name);
    if (it != mapping.end()) {
        return it->second.meta;
    }
    for (const auto & [key, inst] : mapping) {
        if (inst.meta.aliases.count(name)) {
            return inst.meta;
        }
    }
    return std::nullopt;
}

std::vector<server_model_meta> server_models::get_all_meta() {
    std::unique_lock<std::mutex> lk(mutex);
    if (need_reload) {
        lk.unlock();
        load_models();
        lk.lock();
    }

    std::vector<server_model_meta> result;
    result.reserve(mapping.size());
    for (const auto & [name, inst] : mapping) {
        result.push_back(inst.meta);
    }
    return result;
}

void server_models::load(const std::string & name) {
    load(name, load_options{});
}

void server_models::load(const std::string & name, const load_options & opts) {
    struct loads_t { std::atomic<int> * n = nullptr; ~loads_t() { if (n) { (*n)--; } } } loads; // until its state says that it loads
    // the fake load time of a model; a download worker loads none
    if (debug_fake_timing && opts.role == SERVER_ROLE_INSTANCE) {
        // do not hold the mutex here, other requests must keep making progress
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }

    if (!opts.custom_meta.has_value()) {
        if (!has_model(name)) {
            throw std::runtime_error("model name=" + name + " is not found");
        }
        if (opts.role == SERVER_ROLE_INSTANCE) {
            if (common_chat_commands_fork()) { place_loads++; loads.n = &place_loads; place_fork(name); } else { sched->make_room(name); }
        }
    }

    std::unique_lock<std::mutex> lk(mutex);
    // edge case: block until any in-progress reload has finished so we always load
    // against the freshest preset and a consistent mapping state
    cv.wait(lk, [this]() { return !is_reloading; });

    // a download over an existing entry is decided under the lock, so a load of the
    // same model cannot start in between: a paused download or an idle cached model
    // is downloaded again with its files kept, a download on its way and a running
    // model are refused, and a preset or local model is not a download
    if (opts.role == SERVER_ROLE_DOWNLOAD) {
        auto it = mapping.find(name);
        if (it != mapping.end()) {
            const auto & cur = it->second.meta;
            if (cur.status == SERVER_MODEL_STATUS_DOWNLOADING) {
                throw std::invalid_argument("model '" + name + "' is already downloading");
            }
            if (cur.is_running()) {
                throw std::invalid_argument("model '" + name + "' is running, unload it first");
            }
            if (cur.source != SERVER_MODEL_SOURCE_CACHE) {
                throw std::invalid_argument("model '" + name + "' already exists");
            }
            SRV_INF("resuming download for model '%s'\n", name.c_str());
        }

        // two downloads writing the same partial would interleave their bytes
        for (const auto & d : unfinished_downloads.get_all()) {
            auto other = mapping.find(d.model);
            if (d.model == name || other == mapping.end() || other->second.meta.status != SERVER_MODEL_STATUS_DOWNLOADING) {
                continue;
            }
            for (const auto & p : d.partials) {
                const bool shared = std::any_of(opts.partials.begin(), opts.partials.end(), [&](const common_download_partial & q) {
                    return q.path == p.path;
                });
                if (shared) {
                    throw std::invalid_argument("model '" + name + "' shares files with the download of '" + d.model + "' on its way, retry once it is done");
                }
            }
        }
    }

    auto meta = opts.custom_meta.has_value() ? *opts.custom_meta : mapping[name].meta;
    if (meta.status != SERVER_MODEL_STATUS_UNLOADED) {
        SRV_INF("model %s is not ready\n", name.c_str());
        return;
    }

    // Re-check capacity under the lock to prevent concurrent loads from
    // exceeding models_max. Without this, the window between make_room()
    // releasing its lock and this lock_guard acquiring allows multiple
    // threads to each observe capacity and all proceed to load.
    // Download workers do not use models_max slots.
    if (opts.role == SERVER_ROLE_INSTANCE && sched->limits_exceeded(lk, name, /* verbose */ false)) {
        throw std::runtime_error("model limit reached, try again later");
    }

    // prepare new instance info
    instance_t inst;
    inst.meta             = meta;
    inst.meta.port        = common_http_get_free_port();
    inst.meta.status      = SERVER_MODEL_STATUS_LOADING;
    inst.meta.loaded_info = json{};
    inst.meta.last_used   = ggml_time_ms();
    inst.meta.evicted     = false;

    if (inst.meta.port <= 0) {
        throw std::runtime_error("failed to get a port number");
    }

    inst.subproc = std::make_shared<server_subproc>();
    {
        SRV_INF("spawning server instance with name=%s on port %d\n", inst.meta.name.c_str(), inst.meta.port);

        inst.meta.update_args(ctx_preset, bin_path); // render args

        std::vector<std::string> child_args = inst.meta.args; // copy
        std::vector<std::string> child_env  = base_env; // copy
        for (const auto & kv : inst.meta.spawn_env) {
            const size_t eq = kv.find('=');
            set_child_env(child_env, kv.substr(0, eq), eq == std::string::npos ? "" : kv.substr(eq + 1));
        }
        child_env.push_back(std::string(SERVER_ENV_ROUTER_PORT) + "=" + std::to_string(base_params.port));
        if (std::string files; opts.role == SERVER_ROLE_INSTANCE && inst.meta.preset.get_option("LLAMA_ARG_MODEL", files) && models_on_cpu(files)) {
            child_args.push_back("--no-warmup"); // it is started for one sentence, which is its warm-up
            child_args.insert(child_args.end(), { "--sleep-idle-seconds", "5" }); // one sentence often follows the other, then it leaves the RAM
            set_child_env(child_env, "LLAMA_ARG_DEVICE", "none");
            set_child_env(child_env, "LLAMA_ARG_MMPROJ_OFFLOAD", "0");
        }
        if (opts.role == SERVER_ROLE_INSTANCE && common_chat_commands_fork() && std::any_of(mapping.begin(), mapping.end(), [&](const auto & m) { return m.first != name && m.second.meta.is_running(); })) {
            set_child_env(child_env, "SPARKY_ROOM_BESIDE", "1"); // without room it stops and says so: others can go
        }
        const auto only = place_only.find(name);
        const bool one_card = only != place_only.end() && opts.role == SERVER_ROLE_INSTANCE;
        if (std::string given; one_card && !inst.meta.preset.get_option("LLAMA_ARG_DEVICE", given)) { set_child_env(child_env, "LLAMA_ARG_DEVICE", only->second); }
        if (const auto it = place_closed.find(name); it != place_closed.end() && opts.role == SERVER_ROLE_INSTANCE) { set_child_env(child_env, "GGML_FULL_CARDS", it->second); }
        if (const auto it = place_first.find(name); it != place_first.end() && opts.role == SERVER_ROLE_INSTANCE) { set_child_env(child_env, "GGML_FIRST_CARD", it->second); }
        if (const auto it = place_share.find(name); it != place_share.end() && opts.role == SERVER_ROLE_INSTANCE && !it->second.empty() && !one_card) {
            std::string mib;
            for (const double s : it->second) { mib += (mib.empty() ? "" : ",") + std::to_string((long long) (s * 1024)); }
            set_child_env(child_env, "GGML_SIM_VRAM_MB", mib);
            set_child_env(child_env, "GGML_SIM_SHARED", "1"); // its own use counts, not that of the others
        }

        if (opts.role == SERVER_ROLE_DOWNLOAD) {
            inst.meta.status = SERVER_MODEL_STATUS_DOWNLOADING;
            child_env.push_back(std::string(SERVER_ENV_CHILD_ROLE) + "=" + server_role_type_to_str(SERVER_ROLE_DOWNLOAD));
            child_env.push_back("LLAMA_ARG_HF_REPO=" + name);

            // the sidecars as -hf would pull them: the draft types, and the mmproj switch
            // for the one that is not a draft
            bool        mmproj = false;
            std::string spec_types;
            for (const auto & s : common_download_sidecars()) {
                if (!has_sidecar(opts.sidecars, s.name)) {
                    continue;
                }
                if (s.draft) {
                    spec_types += (spec_types.empty() ? "" : ",") + std::string("draft-") + s.name;
                } else {
                    mmproj = true;
                }
            }
            set_child_env(child_env, "LLAMA_ARG_MMPROJ_AUTO", mmproj ? "1" : "0");
            set_child_env(child_env, "LLAMA_ARG_SPEC_TYPE", spec_types.empty() ? "none" : spec_types);
        }

        SRV_INF("%s", "spawning server instance with args:\n");
        for (const auto & arg : child_args) {
            SRV_INF("  %s\n", arg.c_str());
        }
        inst.meta.args = child_args; // save for debugging

        // the child writes its commands to stdout and its logs to stderr
        int options = subprocess_option_no_window;
        const char * cwd = inst.meta.spawn_cwd.empty() ? nullptr : inst.meta.spawn_cwd.c_str();
        if (!inst.subproc->sproc.create(child_args, options, child_env, cwd)) {
            throw std::runtime_error("failed to spawn server instance");
        }
    }

    inst.log = std::make_shared<server_log_ring>();
    {
        std::lock_guard<std::mutex> lk_logs(logs_mutex);
        log_rings[name] = inst.log;
    }

    // remember the download: the partial files carry a content hash, not the name
    if (opts.role == SERVER_ROLE_DOWNLOAD) {
        unfinished_downloads.add({ name, opts.sidecars, opts.partials });
    }

    // old process should have exited already, but just in case, we clean it up here
    {
        auto it = mapping.find(name);
        if (it != mapping.end()) {
            if (it->second.subproc && it->second.subproc->is_alive()) {
                SRV_WRN("old process for model name=%s is still alive, this is unexpected\n", name.c_str());
                it->second.subproc->terminate(); // force kill
            }
            inst.shadow = std::move(it->second.shadow);
        }
    }

    notify_sse("model_status", name, {
        {"status", server_model_status_to_string(inst.meta.status)},
    });

    auto proc = inst.subproc;
    int  port = inst.meta.port;
    mapping[name] = std::move(inst);
    if (opts.role == SERVER_ROLE_INSTANCE) {
        sched->on_spawned(lk, name);
    }
    monitor->watch(name, proc, opts.role, port);
    cv.notify_all();
}

void server_models::request_stop(const std::string & name, bool send_exit) {
    auto it = mapping.find(name);
    if (it == mapping.end() || stopping_models.count(name)) {
        return;
    }
    stopping_models.insert(name);
    monitor->stop(name, it->second.meta.stop_timeout, send_exit);
}

void server_models::watch_child(const std::string & name, std::shared_ptr<server_subproc> proc, server_role_type role, int port, int kill_after) {
    monitor->watch(name, std::move(proc), role, port, kill_after);
}

void server_models::on_child_exit(const std::string & name, const std::shared_ptr<server_subproc> & proc, server_role_type role, int exit_code) {
    if (role == SERVER_ROLE_MEASURE) {
        sched->on_measure_exit(name, proc, exit_code);
        return;
    }
    std::unique_lock<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it == mapping.end() || it->second.subproc != proc) {
        return; // entry erased, or a newer instance took the name
    }
    auto & inst = it->second;
    inst.subproc.reset();
    inst.req_count = 0;
    stopping_models.erase(name);
    if (inst.log) {
        inst.log->close();
    }
    if (role == SERVER_ROLE_DOWNLOAD) {
        // instance will be cleaned up on next load_models() call
        cv.notify_all();
        return;
    }

    if (inst.meta.evicted) {
        SRV_INF("spawned model name=%s was evicted, keeping its entry\n", name.c_str());
    } else if (inst.shadow.has_value()) {
        // the name goes back to the entry the spawned model shadowed, before the status is broadcast
        SRV_INF("spawned model name=%s exited, restoring the %s entry\n",
            name.c_str(), server_model_source_to_string(inst.shadow->source).c_str());
        inst.meta = std::move(*inst.shadow);
        inst.shadow.reset();
    }
    update_status(lk, name, { SERVER_MODEL_STATUS_UNLOADED, exit_code });
}

//
// service API: spawn
//

// backend and device selection, for ex. CUDA_VISIBLE_DEVICES or GGML_VK_VISIBLE_DEVICES
static const char * SPAWN_ENV_PREFIXES[] = {
    "GGML_",
    "CUDA_",
    "HIP_",
    "ROCR_",
    "HSA_",
    "MUSA_",
    "SYCL_",
    "ONEAPI_",
    "ZE_",
};

// the environment a spawn request may set: the variables of the arg table and the backend ones, except the ones the router owns
static bool is_spawn_env_allowed(const common_preset_context & ctx, const std::string & key) {
    for (const char * reserved : ROUTER_RESERVED_ARGS) {
        if (key == reserved) {
            return false;
        }
    }
    if (key == "LLAMA_CACHE") {
        return true;
    }
    for (const char * prefix : SPAWN_ENV_PREFIXES) {
        if (string_starts_with(key, prefix)) {
            return true;
        }
    }
    for (const auto & opt : ctx.ctx_params.options) {
        if (opt.env != nullptr && key == opt.env) {
            return true;
        }
    }
    return false;
}

std::map<std::string, std::string> server_models_spawn_env() {
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    std::map<std::string, std::string> out;
    for (const auto & kv : get_environment()) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) {
            continue;
        }
        std::string key = kv.substr(0, eq);
        if (is_spawn_env_allowed(ctx, key)) {
            out[key] = kv.substr(eq + 1);
        }
    }
    return out;
}

std::string server_models::spawn(const spawn_options & opts) {
    // parse the args the way the child will
    std::vector<std::string> args = { "llama-server" };
    args.insert(args.end(), opts.args.begin(), opts.args.end());
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }
    common_preset preset;
    try {
        preset = ctx_preset.load_from_args((int) argv.size(), argv.data());
    } catch (const std::exception & e) {
        throw std::invalid_argument(e.what());
    }
    if (opts.check_router_options) {
        check_router_options(preset, base_params, ctx_preset, opts);
    }
    unset_reserved_args(preset, false);

    // a relative model path is relative to the cwd of the request
    if (!opts.cwd.empty()) {
        for (const char * key : { "LLAMA_ARG_MODEL", "LLAMA_ARG_MMPROJ", "LLAMA_ARG_SPEC_DRAFT_MODEL" }) {
            std::string val;
            if (preset.get_option(key, val) && !val.empty() && std::filesystem::path(val).is_relative()) {
                preset.set_option(ctx_preset, key, (std::filesystem::path(opts.cwd) / val).string());
            }
        }
    }

    std::string name = opts.name;
    if (name.empty()) {
        common_params p;
        preset.apply_to_params(p, { "LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_DOCKER_REPO" });
        if (!p.model.hf_repo.empty() && common_download_split_repo_tag(p.model.hf_repo).second.empty()) {
            // -hf without a tag: add the tag of the file the child will load, so the name matches the cache entry
            common_download_opts dl_opts;
            dl_opts.bearer_token = base_params.hf_token;
            if (auto it = opts.env.find("HF_TOKEN"); it != opts.env.end()) {
                dl_opts.bearer_token = it->second;
            }
            try {
                const auto plan = common_download_get_hf_plan(p.model, dl_opts);
                const std::string tag = plan.primary.path.empty() ? "" : common_download_get_tag(plan.primary.path);
                if (!tag.empty()) {
                    p.model.hf_repo += ":" + tag;
                    preset.set_option(ctx_preset, "LLAMA_ARG_HF_REPO", p.model.hf_repo);
                }
            } catch (const std::exception & e) {
                SRV_WRN("spawn: cannot resolve the tag of %s: %s\n", p.model.hf_repo.c_str(), e.what());
            }
        }
        name = p.model.get_name();
        if (p.model.hf_repo.empty() && p.model.docker_repo.empty() && !p.model.path.empty()) {
            name = std::filesystem::path(p.model.path).stem().string();
        }
        if (name.empty()) {
            throw std::invalid_argument("no model specified, use -m or -hf");
        }
    }

    // the request args win over the router args
    common_preset full = base_preset;
    full.merge(preset);
    full.name = name;

    std::vector<std::string> env;
    for (const auto & [key, value] : opts.env) {
        if (opts.check_router_options && (key == "LLAMA_API_KEY" || key == "LLAMA_ARG_API_KEY_FILE")) {
            continue;
        }
        if (is_spawn_env_allowed(ctx_preset, key)) {
            env.push_back(key + "=" + value);
        } else {
            SRV_WRN("spawn of model name=%s: ignoring environment variable %s\n", name.c_str(), key.c_str());
        }
    }

    std::unique_lock<std::mutex> lk(mutex);
    cv.wait(lk, [this]() { return !is_reloading; });

    auto busy = [](const server_model_meta & m) {
        return m.is_running() || m.status == SERVER_MODEL_STATUS_DOWNLOADING;
    };
    auto it = mapping.find(name);
    if (it != mapping.end() && busy(it->second.meta)) {
        if (!opts.replace) {
            throw std::invalid_argument("model '" + name + "' is already running");
        }
        SRV_INF("spawn of model name=%s replaces the running instance\n", name.c_str());
        lk.unlock();
        unload(name);
        lk.lock();
        wait(lk, name, [&](const server_model_meta & m) { return !busy(m); });
        it = mapping.find(name);
    }

    // a spawned model that took the name of a listed one gives it back when it exits
    std::optional<server_model_meta> shadow;
    if (it != mapping.end()) {
        shadow = it->second.meta.is_spawned() ? it->second.shadow : std::optional<server_model_meta>(it->second.meta);
    }

    server_model_meta meta;
    meta.source       = SERVER_MODEL_SOURCE_SPAWNED;
    meta.preset       = full;
    meta.name         = name;
    meta.status       = SERVER_MODEL_STATUS_UNLOADED;
    meta.stop_timeout = DEFAULT_STOP_TIMEOUT;
    meta.spawn_cwd    = opts.cwd;
    meta.spawn_env    = env;
    parse_aliases_tags(meta);
    for (const auto & alias : meta.aliases) {
        for (const auto & [key, inst] : mapping) {
            if (key != name && (key == alias || inst.meta.aliases.count(alias))) {
                throw std::invalid_argument("alias '" + alias + "' conflicts with model '" + key + "'");
            }
        }
    }
    meta.update_args(ctx_preset, bin_path);
    meta.update_caps(base_params);

    instance_t inst;
    inst.meta    = std::move(meta);
    inst.shadow  = std::move(shadow);
    mapping[name] = std::move(inst);
    lk.unlock();

    notify_sse("models_reload", "*");
    try {
        load(name);
    } catch (...) {
        // nothing started: give the name back
        std::lock_guard<std::mutex> lk_err(mutex);
        auto it_err = mapping.find(name);
        if (it_err != mapping.end() && it_err->second.meta.is_spawned() && !it_err->second.meta.is_running()) {
            if (it_err->second.shadow.has_value()) {
                it_err->second.meta = std::move(*it_err->second.shadow);
                it_err->second.shadow.reset();
            } else {
                mapping.erase(it_err);
            }
        }
        throw;
    }
    return name;
}

std::shared_ptr<server_log_ring> server_models::get_log_ring(const std::string & name) {
    std::lock_guard<std::mutex> lk(logs_mutex);
    auto it = log_rings.find(name);
    return it == log_rings.end() ? nullptr : it->second;
}

void server_models::on_child_log(const std::string & name, const std::string & line) {
    if (auto ring = get_log_ring(name)) {
        ring->push(line);
    }
}

void server_models::unload(const std::string & name) {
    std::unique_lock<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        if (it->second.meta.status == SERVER_MODEL_STATUS_DOWNLOADING) {
            SRV_INF("cancelling download for model name=%s\n", name.c_str());
            it->second.download_stop_requested = true;
            it->second.request_exit();
            // for convenience, we wait the status change here
            wait(lk, name, [](const server_model_meta & new_meta) {
                return new_meta.status != SERVER_MODEL_STATUS_DOWNLOADING;
            });
        } else if (it->second.meta.is_running()) {
            SRV_INF("stopping model instance name=%s\n", name.c_str());
            bool loading = it->second.meta.status == SERVER_MODEL_STATUS_LOADING;
            if (loading) {
                // special case: if model is in loading state, unloading means force-killing it
                SRV_WRN("model name=%s is still loading, force-killing\n", name.c_str());
                it->second.subproc->terminate();
            }
            request_stop(name, !loading);
            // status change will be handled by the monitor
        } else {
            SRV_WRN("model instance name=%s is not running\n", name.c_str());
        }
    }
}

void server_models::unload_all() {
    std::unique_lock<std::mutex> lk(mutex);
    sched->cancel_measurements(lk);
    for (auto & [name, inst] : mapping) {
        if (inst.meta.status == SERVER_MODEL_STATUS_DOWNLOADING) {
            SRV_INF("cancelling download for model name=%s\n", name.c_str());
            inst.download_stop_requested = true;
            inst.request_exit();
        } else if (inst.meta.is_running()) {
            SRV_INF("stopping model instance name=%s\n", name.c_str());
            bool loading = inst.meta.status == SERVER_MODEL_STATUS_LOADING;
            if (loading) {
                inst.subproc->terminate();
            }
            request_stop(name, !loading);
        }
    }
    // wait for every child to exit, the monitor force-kills the ones that ignore the exit command
    cv.wait(lk, [this, &lk]() {
        if (sched->is_measuring(lk)) {
            return false;
        }
        for (const auto & [name, inst] : mapping) {
            if (inst.meta.is_running() || inst.meta.status == SERVER_MODEL_STATUS_DOWNLOADING) {
                return false;
            }
        }
        return true;
    });
}

void server_models::update_status(const std::string & name, const update_status_args & args) {
    std::unique_lock<std::mutex> lk(mutex);
    update_status(lk, name, args);
}

void server_models::update_status(std::unique_lock<std::mutex> & lk, const std::string & name, const update_status_args & args) {
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        auto & meta = it->second.meta;
        meta.status      = args.status;
        meta.exit_code   = args.exit_code;
        if (args.status == SERVER_MODEL_STATUS_UNLOADED) {
            // the instance may exit in the middle of a download, drop its stale progress
            if (meta.loaded_info.is_object()) {
                meta.loaded_info.erase("progress");
            }
        }
        if (!args.loaded_info.is_null()) {
            meta.loaded_info = args.loaded_info;
            // the child replaces both arrays in full; a bad or missing value changes nothing
            if (args.loaded_info.contains("architecture") && args.loaded_info.at("architecture").is_object()) {
                const json & child_arch = args.loaded_info.at("architecture");
                for (const char * key : { "input_modalities", "output_modalities" }) {
                    if (!child_arch.contains(key) || !child_arch.at(key).is_array()) {
                        continue;
                    }
                    std::vector<std::string> modalities;
                    bool valid = true;
                    for (const auto & m : child_arch.at(key)) {
                        if (!m.is_string()) {
                            valid = false;
                            break;
                        }
                        modalities.push_back(m.get<std::string>());
                    }
                    if (valid) {
                        meta.architecture[key] = std::move(modalities);
                    }
                }
            }
        }
        if (!args.progress.is_null()) {
            meta.progress = args.progress;
        }
        switch (args.status) {
            case SERVER_MODEL_STATUS_LOADED:   sched->on_ready(lk, name, args.memory); break;
            case SERVER_MODEL_STATUS_SLEEPING: sched->on_sleeping(lk, name);           break;
            case SERVER_MODEL_STATUS_UNLOADED: sched->on_unloaded(lk, name);           break;
            default:                                                                   break;
        }
        // a model that comes up idle or goes down changes the slot count for queued requests
        sched->tick(lk);
    }
    // broadcast status change to SSE
    {
        json data = {
            {"status", server_model_status_to_string(args.status)},
        };
        if (args.status == SERVER_MODEL_STATUS_UNLOADED) {
            data["exit_code"] = args.exit_code;
        }
        if (!args.loaded_info.is_null()) {
            data["info"] = args.loaded_info;
        }
        if (!args.progress.is_null()) {
            data["progress"] = args.progress;
        }
        if (args.memory.has_value()) {
            data["memory"] = args.memory->to_json();
        }
        // note: notify_sse doesn't acquire the lock, so no deadlock here
        notify_sse("status_change", name, data);
    }
    cv.notify_all();
}

void server_models::update_download_progress(const std::string & name, const common_download_progress & progress, bool done, bool ok) {
    json curr;
    bool stopped = false;
    {
        std::lock_guard<std::mutex> lk(mutex);
        auto it = mapping.find(name);
        if (it != mapping.end()) {
            if (done) {
                // mark the instance to be erased on next load_models() call
                it->second.meta.status = SERVER_MODEL_STATUS_DOWNLOADED;
                need_reload = true;
                stopped = it->second.download_stop_requested;

                // a download that failed keeps its tag: its partial files are still
                // there and re-posting the tag resumes them
                if (ok) {
                    unfinished_downloads.forget(name);
                }
            } else {
                json & info = it->second.meta.loaded_info;
                if (!info.contains("progress")) {
                    info["progress"] = json{};
                }
                info["progress"][progress.url] = {
                    {"done",  progress.downloaded},
                    {"total", progress.total},
                };
                curr = it->second.meta.loaded_info; // copy
            }
        }
    }
    if (done) {
        cv.notify_all(); // notify in case unload() is waiting for download to be cancelled
        // a stop a client asked for (pause or cancel) is no error: say so, so that every
        // client, not only the one that asked, can tell it from a failed download
        if (ok) {
            notify_sse("download_finished", name, {});
        } else {
            notify_sse("download_failed", name, stopped ? json{{"stopped", true}} : json{});
        }
    } else {
        notify_sse("download_progress", name, curr);
    }
}

// an instance that pulls files while loading keeps running, so unlike update_download_progress()
// this only ends the download feed: no status change, no exit
void server_models::finish_instance_download(const std::string & name, bool ok) {
    {
        std::lock_guard<std::mutex> lk(mutex);
        auto it = mapping.find(name);
        if (it == mapping.end()) {
            return;
        }
        json & info = it->second.meta.loaded_info;
        if (info.contains("progress")) {
            info.erase("progress");
        }
    }
    if (ok) {
        notify_sse("download_finished", name, {});
    } else {
        notify_sse("download_failed", name, {});
    }
}

bool server_models::remove(const std::string & name) {
    // do everything under one lock acquisition; avoid get_meta() /
    // unload() because they can trigger load_models() which erases
    // transient DOWNLOADING / DOWNLOADED entries as a side-effect
    std::unique_lock<std::mutex> lk(mutex);

    auto it = mapping.find(name);
    if (it == mapping.end()) {
        throw std::runtime_error("model name=" + name + " is not found");
    }
    if (it->second.meta.source != SERVER_MODEL_SOURCE_CACHE) {
        throw std::runtime_error("model name=" + name + " is not removable (not from cache)");
    }

    if (it->second.meta.status == SERVER_MODEL_STATUS_DOWNLOADING) {
        // cancel in-flight download
        SRV_INF("cancelling download for model name=%s\n", name.c_str());
        it->second.download_stop_requested = true;
        it->second.request_exit();
    } else if (it->second.meta.is_running()) {
        // stop running instance
        SRV_INF("stopping model instance name=%s\n", name.c_str());
        bool loading = it->second.meta.status == SERVER_MODEL_STATUS_LOADING;
        if (loading) {
            it->second.subproc->terminate();
        }
        request_stop(name, !loading);
    }

    // wait until the child is gone
    wait(lk, name, [](const server_model_meta & meta) {
        return meta.status == SERVER_MODEL_STATUS_UNLOADED
            || meta.status == SERVER_MODEL_STATUS_DOWNLOADED;
    });

    // load_models() may have erased the entry during the wait; the files go under the
    // lock, so a download of the same tag cannot start meanwhile
    mapping.erase(name);
    unfinished_downloads.remove(name);

    // best-effort: a cancelled download may have no cached files
    bool ok = common_download_remove(name);
    SRV_INF("removing model name=%s from cache (%s)\n", name.c_str(), ok ? "succeeded" : "nothing cached");
    notify_sse("model_remove", name, {});
    return true;
}

void server_models::wait(const std::string & name, std::function<bool(const server_model_meta &)> predicate) {
    std::unique_lock<std::mutex> lk(mutex);
    wait(lk, name, predicate);
}

void server_models::wait(std::unique_lock<std::mutex> & lk, const std::string & name, std::function<bool(const server_model_meta &)> predicate) {
    cv.wait(lk, [this, &name, &predicate]() {
        auto it = mapping.find(name);
        if (it != mapping.end()) {
            return predicate(it->second.meta);

        }
        // model was removed from mapping by another code path (e.g. load_models()).
        // nothing left to wait for - tell the caller to proceed.
        return true;
    });
}

bool server_models::ensure_model_ready(std::unique_lock<std::mutex> & lk, const std::string & name, const std::function<bool()> & should_stop) {
    bool queued   = false;
    bool did_load = false;
    {
        auto it = mapping.find(name);
        if (it == mapping.end()) {
            throw std::runtime_error("model name=" + name + " is not found");
        }
        if (!stopping_models.count(name) && it->second.meta.is_ready_or_sleep()) {
            return false;
        }
        if (it->second.meta.status == SERVER_MODEL_STATUS_UNLOADED) {
            // the queue entry protects the model from eviction until its waiters leave
            sched->join(lk, name);
            sched->tick(lk);
            queued = true;
        }
    }

    // while queued, this is also where the load happens: the head of the queue does it
    SRV_INF("waiting until model name=%s is fully loaded...\n", name.c_str());
    auto leave_queue = [this, &queued, &lk, &name]() {
        if (queued) {
            sched->leave(lk, name);
            queued = false;
        }
    };

    try {
        bool saw_loading = false;
        while (true) {
            auto it = mapping.find(name);
            if (it == mapping.end()) {
                break; // removed by another code path, nothing to wait for
            }
            if (stopping_models.count(name)) {
                // a stopping instance takes no new request, the next instance serves it
                if (!queued) {
                    sched->join(lk, name);
                    sched->tick(lk);
                    queued = true;
                }
                if (should_stop && should_stop()) {
                    throw std::runtime_error("request cancelled while waiting for model name=" + name);
                }
                cv.wait_for(lk, std::chrono::milliseconds(200));
                continue;
            }
            const server_model_status status = it->second.meta.status;

            if (status == SERVER_MODEL_STATUS_LOADED || status == SERVER_MODEL_STATUS_SLEEPING) {
                break;
            }
            if (status == SERVER_MODEL_STATUS_DOWNLOADING || status == SERVER_MODEL_STATUS_DOWNLOADED) {
                break; // do not wait on a download child
            }
            if (status == SERVER_MODEL_STATUS_LOADING) {
                saw_loading = true;
            } else if (status == SERVER_MODEL_STATUS_UNLOADED) {
                if (did_load || saw_loading) {
                    // a spawn happened and the instance came back down
                    if (it->second.meta.is_failed()) {
                        throw std::runtime_error("model name=" + name + " failed to load");
                    }
                    break; // unloaded by another code path, caller reports "not running"
                }
                if (!queued) {
                    break; // not queued, and the load someone else started fell over
                }
            }

            if (should_stop && should_stop()) {
                // if a model was evicted for us, the free slot goes to the next waiter
                throw std::runtime_error("request cancelled while waiting for model name=" + name);
            }

            // our turn: our model is at the head, and a slot really did free up
            if (status == SERVER_MODEL_STATUS_UNLOADED && sched->try_claim(lk, name)) {
                lk.unlock();
                bool ok = true;
                try {
                    SRV_INF("slot available, loading queued model name=%s\n", name.c_str());
                    load(name);
                    did_load = true;
                } catch (const std::exception & e) {
                    // lost a race for the slot, stay in line and retry
                    SRV_WRN("queued load of name=%s did not go through: %s\n", name.c_str(), e.what());
                    ok = false;
                }
                lk.lock();
                sched->claim_done(lk, name, ok);
                sched->tick(lk);
                continue;
            }

            cv.wait_for(lk, std::chrono::milliseconds(200));
        }
    } catch (...) {
        leave_queue();
        sched->tick(lk); // a slot freed for this waiter goes to the next one
        throw;
    }
    leave_queue();

    return true;
}

server_models::request_guard::request_guard(server_models & models, const std::string & name, instance_t & inst, bool waited)
    : models(models), name(name), proc(inst.subproc), port(inst.meta.port), waited(waited) {
    inst.req_count++;
}

server_models::request_guard::~request_guard() {
    std::unique_lock<std::mutex> lk(models.mutex);
    auto it = models.mapping.find(name);
    if (it == models.mapping.end() || it->second.subproc != proc) {
        return;
    }
    if (--it->second.req_count == 0) {
        models.sched->tick(lk);
    }
}

std::unique_ptr<server_models::request_guard> server_models::acquire_request(const std::string & name, bool autoload, bool update_last_used, const std::function<bool()> & should_stop) {
    std::unique_lock<std::mutex> lk(mutex);
    bool waited = autoload && ensure_model_ready(lk, name, should_stop);
    auto it = mapping.find(name);
    if (it == mapping.end() || !it->second.can_proxy() || stopping_models.count(name)) {
        throw std::invalid_argument("model name=" + name + " is not running");
    }
    if (update_last_used) {
        it->second.meta.last_used = ggml_time_ms();
        it->second.meta.uses++;
    }
    return std::make_unique<request_guard>(*this, name, it->second, waited);
}

server_http_res_ptr server_models::proxy_request(const server_http_req & req, const std::string & method, std::unique_ptr<request_guard> guard, bool detached) {
    if (debug_fake_timing) {
        // sleep after req_count++, so the model counts as busy while we wait here
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
    SRV_TRC("proxying request to model %s on port %d\n", guard->name.c_str(), guard->port);
    std::string proxy_path = req.path;
    if (!req.query_string.empty()) {
        proxy_path += '?' + req.query_string;
    }
    auto proxy = std::make_unique<server_http_proxy>(
            method,
            "http",
            CHILD_ADDR,
            guard->port,
            proxy_path,
            child_request_headers(req.headers),
            req.body,
            req.files,
            // a detached request belongs to a replay session
            detached
                ? std::function<bool()>([]() { return false; })
                : req.should_stop,
            base_params.timeout_read,
            base_params.timeout_write
            );

    proxy->guard = std::move(guard);

    return proxy;
}

void server_models::proxy_ws(const server_http_req & req, server_http_context::ws_conn & conn, const std::string & name, bool autoload) {
    auto send_error = [&conn](const std::string & message) {
        conn.send(safe_json_to_str(json {
            {"type", "error"},
            {"error", {{"type", "server_error"}, {"code", nullptr}, {"message", message}, {"param", nullptr}}},
        }));
        conn.close();
    };

    std::unique_ptr<request_guard> guard;
    try {
        guard = acquire_request(name, autoload, true, req.should_stop);
    } catch (const std::exception & e) {
        send_error(e.what());
        return;
    }
    SRV_TRC("proxying websocket to model %s on port %d\n", name.c_str(), guard->port);

    std::string url = std::string("ws://") + CHILD_ADDR + ":" + std::to_string(guard->port) + req.path;
    if (!req.query_string.empty()) {
        url += '?' + req.query_string;
    }
    // the client library adds its own upgrade headers
    httplib::Headers headers;
    for (const auto & [key, value] : req.headers) {
        std::string lower = key;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        if (lower == "host" || lower == "connection" || lower == "upgrade" || lower.compare(0, 14, "sec-websocket-") == 0
                || is_browser_origin_header(key)) {
            continue;
        }
        headers.emplace(key, value);
    }

    {
        httplib::ws::WebSocketClient upstream(url, headers);
        if (!upstream.connect()) {
            send_error("failed to connect to model name=" + name);
        } else {
            // client to child
            std::thread pump([&]() {
                std::string msg;
                while (true) {
                    const int res = conn.read(msg);
                    if (res == 0 || !(res == 1 ? upstream.send(msg) : upstream.send(msg.data(), msg.size()))) {
                        break;
                    }
                }
                upstream.close();
            });
            // child to client
            std::string msg;
            while (true) {
                const auto res = upstream.read(msg);
                if (res == httplib::ws::Fail || !(res == httplib::ws::Text ? conn.send(msg) : conn.send_binary(msg))) {
                    break;
                }
            }
            conn.close();
            pump.join();
        }
    }
}

void server_models::handle_child_state(const std::string & name, server_role_type role, const std::string & raw_input) {
    server_state state;
    json payload;

    try {
        json data = json::parse(raw_input.substr(strlen(CMD_CHILD_TO_ROUTER_STATE)));
        state = server_state_from_str(json_value(data, "state", std::string()));
        payload = json_value(data, "payload", json{});
    } catch (const std::exception & e) {
        SRV_ERR("failed to parse child state update for name=%s: %s\n", name.c_str(), e.what());
        return;
    }

    switch (state) {
        case SERVER_STATE_DOWNLOADING:
            {
                std::string result = json_value(payload, "result", std::string());
                std::string url    = json_value(payload, "url",    std::string());
                auto request_exit = [&]() {
                    std::lock_guard<std::mutex> lk(mutex);
                    auto it = mapping.find(name);
                    if (it != mapping.end()) {
                        return it->second.request_exit();
                    }
                };
                if (result == "download_finished" || result == "download_failed") {
                    const bool ok = (result == "download_finished");
                    if (role == SERVER_ROLE_DOWNLOAD) {
                        // a download child only fetches files, an instance keeps loading the model
                        update_download_progress(name, {}, true, ok);
                        request_exit();
                    } else {
                        finish_instance_download(name, ok);
                    }
                } else if (!url.empty()) {
                    common_download_progress p;
                    p.url        = url;
                    p.downloaded = json_value(payload, "downloaded", (size_t)0);
                    p.total      = json_value(payload, "total", (size_t)0);
                    update_download_progress(name, p, false);
                }
            } break;
        case SERVER_STATE_LOADING:
            {
                update_status(name, {
                    SERVER_MODEL_STATUS_LOADING,
                    0,
                    nullptr, // no loaded_info yet
                    payload,
                });
            } break;
        case SERVER_STATE_MEASURING:
            {
                sched->handle_measured(name, payload);
            } break;
        case SERVER_STATE_READY:
            {
                std::optional<server_model_memory> memory;
                json info = payload;
                if (info.contains("memory")) {
                    try {
                        memory = server_model_memory::from_json(info.at("memory"));
                    } catch (const std::exception & e) {
                        SRV_WRN("malformed memory report from model name=%s: %s\n", name.c_str(), e.what());
                    }
                    info.erase("memory");
                }
                update_status(name, {
                    SERVER_MODEL_STATUS_LOADED,
                    0,
                    // note: payload can be empty if this is a wakeup from sleep
                    info.size() > 0 ? info : nullptr,
                    {}, // reset progress info
                    memory,
                });
            } break;
        case SERVER_STATE_SLEEPING:
            {
                update_status(name, { SERVER_MODEL_STATUS_SLEEPING });
                // fork: a voice on the CPU ends: asleep it keeps half of its RAM, and to start again takes as long as to wake up
                const auto meta = get_meta(name);
                if (std::string files; meta && meta->preset.get_option("LLAMA_ARG_MODEL", files) && models_on_cpu(files)) { unload_idle_fork(name); }
            } break;
        default:
            // should never happen, but just in case
            GGML_ASSERT(false && "unexpected state from child server");
    }
}

//
// server_models_sse
//

// RAII wrapper similar to server_response_reader, but doesn't use server_queue
static std::atomic<int> sse_client_id_counter = 0;
struct server_models_sse_client {
    server_response & queue_results;
    int client_id;
    server_models_sse_client(server_response & q)
            : queue_results(q), client_id(sse_client_id_counter.fetch_add(1, std::memory_order_relaxed)) {
        SRV_DBG("new SSE client connected, assigned client_id=%d\n", client_id);
        queue_results.add_waiting_task_id(client_id);
    }
    ~server_models_sse_client() {
        SRV_DBG("SSE client disconnected, removing client_id=%d\n", client_id);
        queue_results.remove_waiting_task_id(client_id);
    }

    // return nullptr if should_stop() is true before receiving a result
    // note: if one error is received, it will stop further processing and return error result
    server_task_result_ptr next(const std::function<bool()> & should_stop) {
        while (true) {
            static const int http_polling_seconds = 1; // check should_stop every 1 second
            server_task_result_ptr result = queue_results.recv_with_timeout({client_id}, http_polling_seconds);
            if (result == nullptr) {
                // timeout, check stop condition
                if (should_stop()) {
                    return nullptr;
                }
                // continue waiting otherwise
            } else {
                SRV_DBG("recv result for client_id=%d: %s\n", client_id, safe_json_to_str(result->to_json()).c_str());
                return result;
            }
        }
        // should not reach here
    }
};

void server_models_sse::notify(const std::string & event, const std::string & model_id, const json & data) {
    std::unique_ptr<server_task_result_router> result = std::make_unique<server_task_result_router>();
    result->data = {
        {"model", model_id},
        {"event", event},
    };
    if (!data.is_null()) {
        result->data["data"] = data;
    }
    SRV_DBG("notifying SSE clients about event '%s' for model '%s': %s\n", event.c_str(), model_id.c_str(), safe_json_to_str(result->data).c_str());
    // under the lock, so that a client connecting meanwhile gets this event either replayed or queued, not both
    std::lock_guard<std::mutex> lk(mutex);
    if (replay_last) {
        last_event = result->data;
    }
    queue.broadcast(std::move(result));
}

server_http_context::handler_t server_models_sse::make_handler(std::function<bool()> should_stop) {
    return [this, should_stop = std::move(should_stop)](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        std::shared_ptr<server_models_sse_client> sse_client;
        std::string pending; // the replayed event, sent first
        {
            std::lock_guard<std::mutex> lk(mutex);
            sse_client = std::make_shared<server_models_sse_client>(queue);
            if (replay_last && !last_event.is_null()) {
                pending = "data: " + safe_json_to_str(last_event) + "\n\n";
            }
        }
        res->next = [should_stop, sse_client, pending = std::move(pending), &req](std::string & output) mutable -> bool {
            if (!pending.empty()) {
                output = std::move(pending);
                pending.clear();
                return true;
            }
            auto result = sse_client->next([&]() {
                return should_stop() || req.should_stop();
            });
            if (result == nullptr) {
                return false; // client disconnected or should_stop
            }
            output = "data: " + safe_json_to_str(result->to_json()) + "\n\n";
            return true; // listen for the next event
        };
        return res;
    };
}

//
// server_models_routes
//

static void res_ok(std::unique_ptr<server_http_res> & res, const json & response_data) {
    res->status = 200;
    res->data = safe_json_to_str(response_data);
}

static void res_err(std::unique_ptr<server_http_res> & res, const json & error_data) {
    res->status = json_value(error_data, "code", 500);
    res->data = safe_json_to_str({{ "error", error_data }});
}

static bool router_validate_model(std::string & name, server_models & models, bool models_autoload, std::unique_ptr<server_http_res> & res) {
    if (name.empty()) {
        res_err(res, format_error_response("model name is missing from the request", ERROR_TYPE_INVALID_REQUEST));
        return false;
    }
    auto meta = models.get_meta(name);
    if (!meta.has_value()) {
        res_err(res, format_error_response(string_format("model '%s' not found", name.c_str()), ERROR_TYPE_INVALID_REQUEST));
        return false;
    }
    // resolve alias to canonical model name
    name = meta->name;
    if (!models_autoload && !meta->is_running()) {
        res_err(res, format_error_response("model is not loaded", ERROR_TYPE_INVALID_REQUEST));
        return false;
    }
    return true;
}

static bool is_autoload(const common_params & params, const server_http_req & req) {
    std::string autoload = req.get_param("autoload");
    if (autoload.empty()) {
        return params.models_autoload;
    } else {
        return autoload == "true" || autoload == "1";
    }
}

// percent encode one query or path component, covers reserved chars without pulling in
// httplib::detail. used by the stream routes to forward conversation_id to children safely
static std::string encode_qs(const std::string & in) {
    std::string out;
    out.reserve(in.size() * 3);
    for (unsigned char c : in) {
        bool safe = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
                 || c == '-' || c == '_' || c == '.' || c == '~';
        if (safe) {
            out.push_back(char(c));
        } else {
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%%%02X", c);
            out.append(buf, 3);
        }
    }
    return out;
}

// resolve the child that owns a conversation's stream session via the conv_id -> model map
// populated when the POST was routed. single map lookup then a meta lookup, no polling, no
// parsing of the conv id. returns nullopt when nothing maps, the caller answers not found and
// the client recovers
static std::optional<server_model_meta> resolve_child_for_conv(
        server_models & models, const std::string & conversation_id) {
    if (conversation_id.empty()) {
        return std::nullopt;
    }
    auto tracked = models.conv_models.lookup(conversation_id);
    if (!tracked.has_value()) {
        return std::nullopt;
    }
    auto meta = models.get_meta(*tracked);
    if (meta.has_value() && meta->is_ready()) {
        return meta;
    }
    return std::nullopt;
}


// parse an integer preset option, rejecting negative or out-of-range values and trailing characters that std::stoi would silently accept
static bool parse_preset_int(const std::string & str, int64_t min_value, int64_t max_value, int64_t & value) {
    try {
        size_t pos = 0;
        const int64_t parsed = std::stoll(str, &pos);
        if (pos != str.size() || parsed < min_value || parsed > max_value) {
            return false;
        }
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

// read an integer option from the model preset (the per-model values with the router's explicit CLI args applied on top); returns false when the option is set but invalid, and leaves value untouched when it is not set
static bool read_preset_int(const common_preset & preset, const char * key, int64_t min_value, int64_t max_value, int64_t & value) {
    std::string str;
    if (!preset.get_option(key, str)) {
        return true;
    }
    return parse_preset_int(str, min_value, max_value, value);
}

// the slot context a model will report once loaded, computed from its resolved configuration with the same steps the child applies when it starts (see server_context::n_ctx_slot): an auto --parallel becomes 4 slots over a unified KV cache, --kv-unified-per-slot sizes the KV pool when no ctx size is pinned, a ctx size of 0 allocates the trained maximum, the total is padded to a multiple of 256 and split by --parallel, and the result is capped by --kv-unified-per-slot and by the trained maximum
static uint32_t resolve_slot_context_length(const server_model_meta & meta, const common_params & params) {
    if (meta.n_ctx_train == 0) {
        return 0;
    }

    int64_t n_ctx = params.n_ctx;
    int64_t n_parallel = params.n_parallel;
    int64_t kv_unified_per_slot = params.kv_unified_per_slot;
    // the child parses these with std::stoi, so an invalid preset value makes it load with a different size or fail: report nothing rather than guess
    if (!read_preset_int(meta.preset, "LLAMA_ARG_CTX_SIZE", 0, INT32_MAX, n_ctx) ||
        !read_preset_int(meta.preset, "LLAMA_ARG_N_PARALLEL", -1, INT32_MAX, n_parallel) || n_parallel == 0 ||
        !read_preset_int(meta.preset, "LLAMA_ARG_KV_UNIFIED_PER_SLOT", 0, INT32_MAX, kv_unified_per_slot)) {
        return 0;
    }
    // a ctx size set in the merged preset (per-model, or the router's CLI value applied on top) wins over the router params, including 0 (the trained maximum)
    std::string ctx_size;
    const bool ctx_size_resolved = meta.preset.get_option("LLAMA_ARG_CTX_SIZE", ctx_size);
    if (n_ctx < 0) {
        n_ctx = 0;
    }

    std::string kv_unified_str;
    bool kv_unified = meta.preset.get_option("LLAMA_ARG_KV_UNIFIED", kv_unified_str)
        ? common_arg_utils::is_truthy(kv_unified_str)
        : params.kv_unified;

    if (n_parallel < 0) {
        // --parallel auto: the child starts 4 slots over a unified KV cache
        n_parallel = 4;
        kv_unified = true;
    }
    if (kv_unified_per_slot > 0 && n_ctx == 0 && !ctx_size_resolved) {
        // no ctx size pinned: the child sizes the KV pool from the per-slot limit
        n_ctx = n_parallel * kv_unified_per_slot;
    }
    if (n_ctx > INT32_MAX) {
        return 0;
    }

    uint32_t total = n_ctx == 0 ? meta.n_ctx_train : uint32_t(n_ctx);
    total = GGML_PAD(total, 256);

    uint32_t slot = kv_unified
        ? total
        : GGML_PAD(total / uint32_t(std::max<int64_t>(1, n_parallel)), 256);

    if (kv_unified_per_slot > 0) {
        slot = std::min(slot, uint32_t(kv_unified_per_slot));
    }
    return std::min(slot, meta.n_ctx_train);
}

void server_models_routes::init_routes() {
    if (!common_subproc::is_supported()) {
        throw std::runtime_error("subprocess is not enabled on this build");
    }

    this->get_router_props = [this](const server_http_req & req) {
        std::string name = req.get_param("model");
        if (name.empty() || (name == "sparky" && common_chat_commands_fork())) {
            // main instance
            auto res = std::make_unique<server_http_res>();
            json props = {
                // TODO: add support for this in Llama Chat
                {"role",                 "router"},
                {"max_instances",        params.models_max},
                {"models_autoload",      params.models_autoload},
                // this is a dummy response to make sure the UI doesn't break
                {"model_alias", "llama-server"},
                {"model_path",  "none"},
                {"default_generation_settings", {
                    {"params", json{}},
                    {"n_ctx",  0},
                }},
                // New key
                {"ui_settings",          ui_settings},
                {"build_info",           std::string(llama_build_info())},
                {"cors_proxy_enabled",   params.ui_mcp_proxy},
            };
            if (!name.empty()) { props["modalities"] = { {"vision", true}, {"audio", true}, {"video", true} }; }
            if (!params.server_connect_code.empty()) {
                props["connect_code"] = params.server_connect_code;
            }
            res_ok(res, props);
            return res;
        }
        return proxy_get(req);
    };

    this->proxy_get = [this](const server_http_req & req) {
        std::string method = "GET";
        std::string name = req.get_param("model");
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            return error_res;
        }
        return models.proxy_request(req, method, models.acquire_request(name, autoload, false, req.should_stop));
    };

    this->proxy_ws = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        std::string name = req.get_param("model");
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            // error_res holds {"error": {...}}, send it as a websocket error event
            json err = json::parse(error_res->data);
            err["type"] = "error";
            conn.send(safe_json_to_str(err));
            conn.close();
            return;
        }
        models.proxy_ws(req, conn, name, autoload);
    };

    this->post_enough_fork = [this](const server_http_req & req) {
        bool success = false;
        for (const auto & meta : models.get_all_meta()) {
            if (!meta.is_running()) { continue; }
            httplib::Client cli(CHILD_ADDR, meta.port);
            cli.set_connection_timeout(2);
            cli.set_read_timeout(2);
            if (const auto r = cli.Post("/moe/enough", req.body, "application/json"); r && r->status == 200) { success = success || r->body.find("true") != std::string::npos; }
        }
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str({ {"success", success} });
        return res;
    };

    this->get_defaults_fork = [this](const server_http_req & req) {
        const std::string name = models_alias(req.get_param("name"));
        json out = json::object();
        for (const auto & m : models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()))) {
            if (m.acronym != name || !m.missing.empty() || m.type.compare(0, 4, "Text") == 0) { continue; }
            try {
                const auto d = mtmd_models_defaults(mtmd_models_sort(m.path).media);
                out = { {"makes", d.makes}, {"width", d.width}, {"height", d.height}, {"seconds", d.fps > 0 ? d.n_frames / d.fps : 0.0}, {"steps", d.n_steps}, {"cfg_scale", d.cfg_scale},
                    {"flow_shift", d.flow_shift}, {"sampling_method", d.sampler}, {"scheduler", d.schedule}, {"scales", d.scales} };
            } catch (const std::exception & e) { SRV_DBG("%s: %s\n", name.c_str(), e.what()); } // the load says what is wrong
            break;
        }
        if (out.empty()) { // not here yet
            for (const auto & e : chat_known_models()) { if (e.acronym == name && !e.usual.empty()) { out = json::parse_no_throw(e.usual); } }
            if (!out.is_object()) { out = json::object(); }
        }
        if (out.contains("steps")) {
            for (int i = 0; const char * s = mtmd_gen_image_sampler_name(i); i++)  { out["samplers"].push_back(s); }
            for (int i = 0; const char * s = mtmd_gen_image_schedule_name(i); i++) { out["schedules"].push_back(s); }
        }
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(out);
        return res;
    };

    this->post_given_fork = [this](const server_http_req & req) {
        if (!chat_from_own_page(req.headers)) { throw std::invalid_argument("files are taken from the page of this server only"); }
        auto res = std::make_unique<server_http_res>();
        const std::string title = req.get_param("title");
        res->data = safe_json_to_str(title.empty() ? media_take_link(params, json::parse(req.body).at("url").get<std::string>(), req.should_stop) : media_take(params, req.body, title, req.get_param("kind")));
        return res;
    };

    // the computer as [speed ...] of models.ini names it; asked once, by the first page
    static const auto hardware = []() -> const std::string & {
        static const std::string res = [] {
            std::string said;
            run_ffmpeg({ get_server_exec_path().u8string(), "--list-devices" }, said);
            const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            return models_hardware(cards_of(said), cpu ? ggml_backend_dev_description(cpu) : "", cpu_dies_now(), memory_line_now(), common_ram_fork().second / 1073741824.0);
        }();
        return res;
    };

    this->speed_fork = [this](const server_http_req & req) {
        if (!chat_from_own_page(req.headers)) { throw std::invalid_argument("speeds are taken from the page of this server only"); }
        const json sent = json::parse(req.body);
        const std::string name = models_alias(json_value(sent, "name", std::string()));
        const auto number = [&](const char * key) { const double v = json_value(sent, key, 0.0); return v > 0 && v < 1e7 ? v : 0.0; };
        const auto folders = chat_ini_folders(params);
        if (name.empty() || name.size() > 40 || folders.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != std::string::npos) { throw std::invalid_argument("no model of this name"); }
        std::map<std::string, double> gbs; // what a model that runs measured at its start
        for (const auto & meta : models.get_all_meta()) {
            if (!meta.is_running()) { continue; }
            httplib::Client cli(CHILD_ADDR, meta.port);
            cli.set_connection_timeout(2);
            cli.set_read_timeout(2);
            const auto r = cli.Get("/moe/stats");
            const json now = r && r->status == 200 ? json::parse_no_throw(r->body) : json();
            if (!now.is_object() || !now.contains("machine")) { continue; }
            const auto & m = now["machine"];
            gbs["ram"] = std::max(gbs["ram"], json_value(m, "ram_gbs", 0.0));
            gbs["ssd"] = std::max(gbs["ssd"], json_value(m, "ssd_gbs", 0.0));
            int n = 0;
            for (const auto & l : m["links_gbs"]) { auto & to = gbs["pcie" + std::to_string(++n)]; to = std::max(to, l.get<double>()); }
        }
        models_speed_set(folders[0], hardware(), name, number("seconds"), number("read"), number("written"), gbs);
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(json { {"speed", models_speeds((std::filesystem::u8path(folders[0]) / "models.ini").u8string(), hardware())[name]} });
        return res;
    };

    this->line_fork = [this](const server_http_req & req) {
        const json sent = json::parse(req.body);
        json answer = json::object();
        const auto wrong = [&](const std::string & text, bool only_names) {
            const auto there = models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()));
            const auto remotes = chat_remotes(params);
            std::vector<std::string> names;
            for (const auto & m : there) { names.push_back(m.acronym); }
            for (const auto & e : chat_known_models()) { names.push_back(e.acronym); }
            for (const auto & [task, model] : models_aliases()) { names.push_back(task); }
            return chat_wrong(text, [&](const std::string & w) { return chat_named(w, there, remotes); }, names, only_names);
        };
        if (sent.contains("check")) { // what a person wrote, before anything of it runs: { text, names: -m WORD } each
            for (const auto & one : sent.at("check")) {
                const auto bad = wrong(one.at("text").get<std::string>(), json_value(one, "names", false));
                if (!bad.what.empty()) { answer = { {"why", bad.what}, {"word", bad.word}, {"at", bad.at}, {"text", one.at("text")} }; break; }
            }
        } else if (sent.contains("line")) {
            std::string why;
            json cells = json::array();
            const auto all = cli_cells(sent.at("line").get<std::string>(), why);
            chat_fault bad; // before the first one starts
            for (const auto & c : all) { if (bad.what.empty()) { bad = wrong(c.text, true); } }
            if (!bad.what.empty()) { why = bad.what; answer["word"] = bad.word; }
            for (const auto & c : why.empty() ? all : std::vector<cli_message>()) {
                // as it is written in a chat: what a program takes stands behind the name of the model
                const size_t end = c.text.find(". ");
                const std::string name = c.text.substr(0, end), text = end == std::string::npos ? "" : c.text.substr(end + 2);
                const auto quoted = [](const std::string & a) { return a.find_first_of(" \t") == std::string::npos ? a : "\"" + a + "\""; };
                std::string options, files;
                for (const auto & a : c.server) { options += " " + quoted(a); }
                for (const auto & f : c.media) { files += " -img " + quoted(f); }
                cells.push_back({ {"name", name}, {"options", options}, {"text", text}, {"shown", name + options + files + (text.empty() ? "." : ". " + text)}, {"media", c.media}, {"out", c.out}, {"goes_on", c.goes_on}, {"command", c.command} });
            }
            answer["cells"] = cells;
            if (!why.empty()) { answer["why"] = why; }
        } else { // made: what the cells before it made, { file, name, text, out } each, in this order
            cli_names names;
            std::vector<std::pair<std::string, std::string>> made; // as the terminal keeps them, run_job()
            std::map<std::string, std::string> file_of;
            for (const auto & m : sent.at("made")) {
                const std::string file = m.at("file"), name = m.at("name"), text = json_value(m, "text", std::string()), out = json_value(m, "out", std::string());
                const std::string as = names.of(file, name.substr(0, name.find_first_of(" .(")), [](const std::string &) { return false; });
                file_of[as] = file;
                made.emplace_back("", as);
                if (!out.empty()) { made.emplace_back(out, as); made.emplace_back(std::filesystem::u8path(out).stem().u8string(), as); }
                if (!text.empty()) { made.emplace_back(text, as); }
            }
            const std::string word = sent.at("name"), reads = chat_reads_of_word(word.substr(0, word.find_first_of(" .(")));
            for (const auto & given : sent.at("find")) {
                const auto it = file_of.find(cli_made_of(made, given.get<std::string>(), reads)); // one of the disk is left to the message itself, which asks who may read it
                answer["files"].push_back(it == file_of.end() ? json() : json(it->second));
            }
        }
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(answer);
        return res;
    };
    this->rename_fork = [this](const server_http_req & req) {
        if (!chat_from_own_page(req.headers)) { throw std::invalid_argument("names are taken from the page of this server only"); }
        const json sent = json::parse(req.body);
        std::string old = json_value(sent, "name", std::string()), now = json_value(sent, "to", std::string());
        if (!old.empty() && old[0] == '@') { old.erase(0, 1); if (!now.empty() && now[0] == '@') { now.erase(0, 1); } } // a model of another server
        if (now.size() < 2 || now.size() > 16 || now.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos || !isalnum((unsigned char) now[0])) {
            throw std::invalid_argument("A short name has 2 to 16 small letters or digits, - and _ between them.");
        }
        static const std::set<std::string> fixed = { "llm", "asr", "asrsk", "tts", "ttssk", "getmask" }, tables = { "alias", "profiles", "popular", "licence", "global" };
        if (fixed.count(old)) { throw std::invalid_argument("The chat page itself asks for " + old + ", so this name stays."); }
        static std::mutex one;
        std::lock_guard<std::mutex> lock(one);
        const auto folders = chat_ini_folders(params);
        std::string file;
        bool found = models_aliases().count(old) > 0, taken = fixed.count(now) || tables.count(now) || models_aliases().count(now);
        for (const auto & m : models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()))) {
            if (m.acronym == old && m.type != "LoRA") { found = true; file = m.path.substr(0, m.path.find(',')); }
            taken = taken || m.acronym == now;
        }
        for (const auto & e : chat_remotes(params)) { found = found || e.acronym == old; taken = taken || e.acronym == now; }
        for (const auto & e : chat_known_models()) {
            found = found || e.acronym == old;
            taken = taken || e.acronym == now || (e.acronym != old && std::find(e.also.begin(), e.also.end(), now) != e.also.end());
        }
        if (!found || folders.empty()) { throw std::invalid_argument("There is no model " + old + "."); }
        const auto own = models_own_names(chat_lists(params));
        if (own.count(old) && own.at(old) == now) { taken = false; } // back to the name it had
        if (taken && now != old) { throw std::invalid_argument("The name " + now + " is taken."); }
        if (now != old) {
            models_rename(chat_lists(params), folders[0], old, now, file);
            models_alias_use(chat_lists(params));
        }
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(json { {"name", now} });
        return res;
    };

    this->settings_fork = [](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        const json sent = req.body.empty() ? json() : json::parse(req.body);
        if (!sent.is_null() && !chat_from_own_page(req.headers)) { throw std::invalid_argument("settings are taken from the page of this server only"); }
        if (sent.is_object() && sent.contains("folders")) { throw std::invalid_argument("folders are named in a chat: .models"); }
        json all = json::object();
        for (const auto & [name, keys] : settings_file(beside_program("settings.ini"), sent)) {
            if (name == "folders" || name.empty()) { continue; }
            all[name] = json::object();
            for (const auto & [key, value] : keys) { all[name][key] = value; }
        }
        res->data = safe_json_to_str(all);
        return res;
    };

    this->get_names_fork = [this](const server_http_req &) {
        json list = json::array();
        std::set<std::string> here;
        const auto title = [](const std::string & name) { for (const auto & e : chat_known_models()) { if (e.acronym == models_alias(name)) { return e.title; } } return std::string(); }; // for a page that speaks and listens
        const auto file = [](const std::string & path) { return path.substr(path.find_last_of("/\\") + 1); };
        std::map<std::string, shown_at> places;
        std::map<std::string, std::string> speeds;
        for (const auto & folder : chat_ini_folders(params)) { speeds.merge(models_speeds((std::filesystem::u8path(folder) / "models.ini").u8string(), hardware())); }
        speeds.merge(models_speeds(beside_program("models.ini"), hardware()));
        std::map<std::string, std::string> names_of;
        const auto put = [&](const std::string & name, const std::string & type, bool there, const std::string & licence, const std::string & all_names, const std::string & own_title, unsigned long long size) { // all_names: its title and its file, size: of all its files
            const auto at = models_shown_at(type, all_names);
            if (here.insert(name).second) { list.push_back({ {"name", name}, {"type", type}, {"here", there}, {"title", title(name).empty() || (there && type.rfind("Text", 0) == 0) ? own_title : title(name)}, {"licence", licence}, {"size", size}, {"speed", speeds[models_alias(name)]}, {"group", at.title}, {"profiles", json::parse_no_throw(models_profiles(all_names))} }); places[name] = at; names_of[name] = all_names; }
        };
        const auto licence = [](const std::vector<std::string> & files) { return licences_line(licences_of(chat_licences(), files)); };
        if (common_chat_commands_fork()) {
            for (const auto & m : models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()))) { if (m.missing.empty()) { const std::string type = m.clips ? "Clips" : m.type; put(m.acronym, type, true, licence(string_split<std::string>(m.path, ',')), m.name + " " + file(m.path), models_title_of(m.name, m.path.substr(0, m.path.find(','))), m.size + m.draft); } }
            for (const auto & e : chat_remotes(params)) { put("@" + e.acronym, "Text", true, "", e.model, e.model, 0); }
            for (const auto & e : chat_known_models()) { put(e.acronym, e.type, false, licence(e.urls), e.title + " " + file(e.urls[0]), e.title, e.size); }
            for (const auto & [task, model] : models_aliases()) { // by the name of the task too
                for (const auto & m : json(list)) { if (m.at("name") == model) { put(task, m.at("type").get<std::string>(), m.at("here").get<bool>(), m.at("licence").get<std::string>(), names_of.at(model), m.at("title").get<std::string>(), m.at("size").get<unsigned long long>()); } }
            }
            for (const auto & [name, model] : models_own_names(chat_lists(params))) { // the user's name for it stands in its place
                if (!here.count(name)) { continue; }
                for (size_t i = list.size(); i-- > 0;) { if (list[i].at("name") == model) { list.erase(i); } else if (list[i].at("name") == name) { list[i]["of"] = model; } }
            }
            const auto place = [&](const json & m) { const auto & at = places.at(m.at("name").get<std::string>()); return std::make_tuple(at.group, !m.at("here").get<bool>(), at.known); };
            std::vector<json> all(list.begin(), list.end());
            std::stable_sort(all.begin(), all.end(), [&](const json & a, const json & b) { return place(a) < place(b); });
            list = all;
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(list);
        return res;
    };

    this->post_chat_fork = [this](const server_http_req & req) {
        if (!common_chat_commands_fork()) {
            return proxy_post(req);
        }
        json body = json::parse(req.body);
        if (json_value(body, "teach", false)) { // from the command line
            server_http_req one = req;
            body.erase("teach");
            if (json * text = chat_last_text(body)) { *text = chat_taught_here(params, text->get<std::string>(), body); }
            body.erase("picked");
            one.body = safe_json_to_str(body);
            return post_chat_fork(one);
        }
        // the answer comes under the name that was asked for: a page sends no message to a model that is not in its list
        const std::string shown = json_value(body, "model", std::string("sparky"));
        const bool of_model = json_value(body, "of_model", false); // a command that a model wrote: it asks no others, and commands in its answer are text
        const auto find = [this](const std::string & said) {
            // no line looks like one: the folders need no look
            if (chat_commands_in(said, [](const std::string & w) { return w.back() == '.'; }).empty()) { return std::vector<std::pair<std::string, std::string>>(); }
            const auto there = models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()));
            return chat_commands_in(said, [&](const std::string & w) { return chat_named(w, there, {}); });
        };
        const auto run = [this, req, find](const std::string & command, const std::string & said, bool stream) -> server_http_res_ptr {
            if (req.should_stop && req.should_stop()) { return nullptr; }
            server_http_req one = req;
            json asks = json::parse(req.body);
            asks["messages"].push_back({ {"role", "assistant"}, {"content", said} });
            for (auto & m : asks["messages"]) { // the one that is asked would write the commands it sees
                if (json_value(m, "role", std::string()) != "assistant" || !m.contains("content") || !m["content"].is_string()) { continue; }
                m["content"] = chat_without_commands(m["content"], find(m["content"]));
            }
            asks["messages"].push_back({ {"role", "user"}, {"content", command} });
            asks["stream"]   = stream;
            asks["of_model"] = true;
            one.body = safe_json_to_str(asks);
            return post_chat_fork(one);
        };
        { // a chain of names: the first one answers, the others follow. In what was said before, the first one stands for all of them
            const auto there = models_find(model_folders_looked(chat_models_dir(params), chat_download_folders()));
            std::vector<chat_step> chain;
            for (auto & m : body["messages"]) {
                if (json_value(m, "role", std::string()) != "user") { continue; }
                json one = { {"messages", json::array({ m })} };
                json * t = chat_last_text(one);
                if (!t) { continue; }
                std::string rest = t->get<std::string>();
                chain = chat_chain_of(rest, [&](const std::string & w) { return chat_named(w, there, {}); });
                if (chain.empty()) { continue; }
                chain = chat_with_larger(chain, [&](const std::string & w) {
                    const std::string name = models_alias(w);
                    for (const auto & l : there) { if (l.acronym == name) { return l.type; } }
                    for (const auto & e : chat_known_models()) { if (e.acronym == models_known_name(name)) { return e.type; } }
                    return std::string();
                });
                chain[0].text = rest;
                *t = chain[0].message();
                m = one["messages"][0];
            }
            if (!chain.empty() && !of_model) {
                server_http_req one = req;
                body["of_model"] = true;
                one.body = safe_json_to_str(body);
                auto first = post_chat_fork(one);
                if (first->status != 200) { return first; }
                std::vector<std::pair<std::string, std::string>> rest;
                for (size_t i = 1; i < chain.size(); i++) { rest.push_back({ chain[i].message(), "" }); }
                const auto next = [rest](const std::string & said) { return media_names(said, true).empty() ? std::vector<std::pair<std::string, std::string>>() : rest; };
                return chat_act(std::move(first), json_value(body, "stream", false), shown, next, run, /*chain=*/ true);
            }
        }
        if (const json * text = chat_last_text(body)) { // the name as it was typed stands in the name of the file
            std::string word = text->get<std::string>();
            word = word.substr(0, word.find_first_of(". \n"));
            body["by"] = chat_named(word + ".", models_find(model_folders_looked(chat_models_dir(params), chat_download_folders())), {}) ? word : "";
        }
        std::string others;
        bool taught = false;
        if (auto res = of_model ? nullptr : chat_others(models, params, req, body, shown, others, taught, [this](const server_http_req & r) { return post_chat_fork(r); })) {
            return taught && res->status == 200 ? chat_act(std::move(res), json_value(body, "stream", false), shown, find, run) : std::move(res);
        }
        std::function<std::string(const std::string & said)> more;
        chat_downloads wanted;
        wanted.token = params.hf_token;
        const auto ask = [this, &req](const json & asks) {
            server_http_req one = req;
            one.body = safe_json_to_str(asks);
            auto got = post_chat_fork(one);
            const std::string all = chat_all_of(*got);
            got->on_complete();
            if (got->status != 200) { throw std::invalid_argument(chat_refusal("the model", got->status, all)); }
            return json_value(json_value(json::parse(all).at("choices").at(0), "message", json::object()), "content", std::string());
        };
        auto res = chat_commands_run(models, models.bin_path, params, req, body, more, wanted, ask);
        if (!wanted.files.empty()) {
            if (const auto held = chat_held(wanted.files); !held.empty()) {
                auto no = std::make_unique<server_http_res>();
                chat_answer(*no, body, shown, std::string(CHAT_OWN) + CHAT_NOT_DONE + licence_held_text(wanted.files[0].name, held));
                return no;
            }
            return chat_download(wanted, body, shown, req.should_stop, [this, asked = req] { return post_chat_fork(asked); });
        }
        if (res) {
            return res;
        }
        server_http_req asked = req;
        body["model_shown"] = shown;
        asked.body = safe_json_to_str(body);
        asked.params["autoload"] = "true";
        const auto meta = models.get_meta(json_value(body, "model", std::string()));
        if (meta.has_value() && chat_speaks(*meta)) {
            return chat_speak(params, asked, body, [&](const server_http_req & r) { return proxy_post(r); });
        }
        if (json * text = chat_last_text(body)) {
            const std::string rules = meta.has_value() && json_value(meta->architecture, "output_modalities", std::vector<std::string>()) == std::vector<std::string> { "text" } ? media_page_rules(body, [&](const std::string & file) { return media_about_fork(params.media_path + file); }) : "";
            if (!rules.empty()) { *text = rules + "\n\n" + text->get<std::string>(); asked.body = safe_json_to_str(body); }
        }
        auto got = proxy_post(asked);
        got = (more || !others.empty()) && got->status == 200 ? chat_more(std::move(got), json_value(body, "stream", false), std::move(more), others, shown) : std::move(got);
        if (got->status != 200 || body.contains("media_url") || of_model) { return got; }
        return chat_act(std::move(got), json_value(body, "stream", false), shown, find, run);
    };

    this->proxy_post = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string method = "POST";
        json body = json::parse(req.body);
        std::string name = json_value(body, "model", std::string());
        bool autoload = is_autoload(params, req);
        auto error_res = std::make_unique<server_http_res>();
        if (!router_validate_model(name, models, autoload, error_res)) {
            return error_res;
        }
        // remember which child serves this conversation so the stream routes can route straight
        // to it without polling, keyed on the exact conv id from the header. registered before
        // the load wait so a stop issued while the model loads can erase the entry and cancel
        // this request instead of leaving an orphan generation
        std::string conv_id = server_stream_conv_id_from_headers(req.headers);
        uint64_t ticket = models.conv_models.remember(conv_id, name);
        // a dead socket must not cancel a session request, only a stop does (checked right below)
        auto should_stop = ticket == 0 ? req.should_stop : nullptr;
        constexpr int most_tries = server_models::place_most_tries;
        int tries = 0;
        const auto acquire = [this, name, autoload, should_stop](int & tries) { return models.acquire_fork(name, autoload, tries, should_stop); };
        auto guard = acquire(tries);
        if (ticket != 0 && !models.conv_models.alive(conv_id, ticket)) {
            SRV_INF("request for conv_id=%s cancelled while model name=%s was loading\n",
                    conv_id.c_str(), name.c_str());
            res_err(error_res, format_error_response(
                    "request cancelled by a stop while the model was loading", ERROR_TYPE_INVALID_REQUEST));
            return error_res;
        }
        // a session request that waited for a load detaches from the client socket: the
        // client may have dropped during the wait (page reload) and the session buffer must
        // still receive the generation for a later resume
        bool detached = guard->waited && ticket != 0;
        if (!autoload || !common_chat_commands_fork()) { return models.proxy_request(req, method, std::move(guard), detached); }
        // out of memory beside other models: these go and the request is made again, also when its answer has begun
        struct again : server_http_res {
            server_http_res_ptr now;
            int port = 0, turn = 0;
            void on_complete() override { if (now) { now->on_complete(); } }
        };
        auto res = std::make_unique<again>();
        const auto ask = [this, req, method, detached, name](again & r, std::unique_ptr<server_models::request_guard> g) {
            models.place_wake_fork(name, detached ? std::function<bool()>() : req.should_stop);
            r.turn = models.place_turn_fork(name);
            r.port = g->port;
            r.now = models.proxy_request(req, method, std::move(g), detached);
        };
        const auto stops = detached ? std::function<bool()>() : req.should_stop;
        ask(*res, std::move(guard));
        while (res->now->status >= 500) {
            std::string all = res->now->data;
            for (bool go = res->now->is_stream(); go;) { std::string part; go = res->now->next(part); all += part; }
            res->now->data = all;
            res->now->next = nullptr;
            const int port = res->port, turn = res->turn;
            auto failed = std::move(res->now); // it holds the model
            auto plain = std::make_unique<server_http_res>();
            plain->status = failed->status; plain->data = failed->data; plain->headers = failed->headers; plain->content_type = failed->content_type;
            failed->on_complete();
            failed.reset();
            if (++tries >= most_tries || !models.place_more_fork(name, port, turn, stops)) { return plain; }
            ask(*res, acquire(tries));
        }
        res->status = res->now->status; res->data = res->now->data; res->headers = res->now->headers; res->content_type = res->now->content_type;
        if (res->now->is_stream()) {
            res->next = [this, r = res.get(), ask, acquire, name, stops, tries, most_tries](std::string & out) mutable {
                const bool go = r->now->next(out);
                if (out.compare(0, 9, "data: {\"e") != 0 || out.find("\"error\"") == std::string::npos || ++tries >= most_tries) { return go; }
                const int port = r->port, turn = r->turn;
                r->now->on_complete();
                auto rest = std::make_unique<server_http_res>();
                rest->next = [](std::string &) { return false; };
                r->now = std::move(rest); // the model is free
                if (!models.place_more_fork(name, port, turn, stops)) { return false; } // the error stays in out
                try { ask(*r, acquire(tries)); } catch (const std::exception &) { return false; }
                if (r->now->status != 200) {
                    std::string all;
                    for (bool more = r->now->is_stream(); more;) { std::string part; more = r->now->next(part); all += part; }
                    out = "data: " + all + "\n\ndata: [DONE]\n\n";
                    return false;
                }
                out = ": again\n\n"; // a comment of the stream
                return true;
            };
        }
        return server_http_res_ptr(std::move(res));
    };

    this->post_router_models_load = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body = json::parse(req.body);
        std::string name = json_value(body, "model", std::string());
        auto meta = models.get_meta(name);
        if (!meta.has_value()) {
            res_err(res, format_error_response("model is not found", ERROR_TYPE_NOT_FOUND));
            return res;
        }
        if (meta->is_running()) {
            res_err(res, format_error_response("model is already running", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        models.load(meta->name);
        res_ok(res, {{"success", true}});
        return res;
    };

    this->get_router_models = [this](const server_http_req & req) {
        bool reload = !req.get_param("reload", "").empty();
        if (reload) {
            models.load_models();
        }
        auto res = std::make_unique<server_http_res>();
        json models_json = json::array();
        auto all_models = models.get_all_meta();
        std::time_t t = std::time(0);
        // a download on its way has no files to resolve yet, only the kinds it pulls
        const auto unfinished = models.unfinished_downloads_get();

        for (const auto & meta : all_models) {
            if (meta.hidden) {
                continue; // cache model deduplicated by a preset
            }
            json status {
                {"value",  server_model_status_to_string(meta.status)},
                {"args",   meta.args},
            };
            if (!meta.preset.name.empty()) {
                common_preset preset_copy = meta.preset;
                unset_reserved_args(preset_copy, false);
                preset_copy.unset_option("LLAMA_ARG_HOST");
                preset_copy.unset_option("LLAMA_ARG_PORT");
                preset_copy.unset_option("LLAMA_ARG_ALIAS");
                preset_copy.unset_option("LLAMA_ARG_TAGS");
                status["preset"] = preset_copy.to_ini();
            }
            if (meta.is_failed()) {
                status["exit_code"] = meta.exit_code;
                status["failed"]    = true;
            }
            if (meta.evicted) {
                status["evicted"] = true; // unloaded to make room, the next request starts it again
            }

            json model_info = json {
                {"id",            meta.name},
                {"aliases",       meta.aliases},
                {"tags",          meta.tags},
                {"object",        "model"},    // for OAI-compat
                {"owned_by",      "llamacpp"}, // for OAI-compat
                {"created",       t},          // for OAI-compat
                {"status",        status},
                {"architecture",  meta.architecture},
                {"source",        server_model_source_to_string(meta.source)},
                {"can_remove",    meta.source == SERVER_MODEL_SOURCE_CACHE},
                // {"need_download", meta.need_download},
                // TODO: add other fields from the GGUF metadata
            };

            // context_length is the per-request usable context window, i.e. the value clients size their requests with
            uint32_t context_length = 0;
            if (meta.is_running() && meta.loaded_info.is_object()) {
                // a running instance reports its slot context: the allocated ctx size split by --parallel
                const json child_meta = json_value(meta.loaded_info, "meta", json::object());
                context_length = json_value(child_meta, "n_ctx", uint32_t(0));
            }
            if (context_length == 0) {
                // not loaded (or the child has not reported yet): compute the slot context the model will run with from its resolved configuration, so the value is the same in every load state
                context_length = resolve_slot_context_length(meta, params);
            }
            if (context_length > 0) {
                model_info["context_length"] = context_length;
            }

            if (models.sched->memory_enabled()) {
                model_info["memory"] = meta.memory.to_json();
            }

            // the sidecars a model has on disk, resolved as -hf would load them, for a
            // model that resolves from a HF repo. A download on its way reports the
            // kinds it pulls, as an unfinished one does
            const auto it_unfinished = std::find_if(unfinished.begin(), unfinished.end(),
                [&](const server_unfinished_download & d) { return d.model == meta.name; });
            const std::string hf_repo = model_hf_repo(meta);

            if (it_unfinished != unfinished.end() && meta.status == SERVER_MODEL_STATUS_DOWNLOADING) {
                model_info["sidecars"] = it_unfinished->sidecars;
            } else if (!hf_repo.empty()) {
                const json cached = cached_sidecars(hf_repo);
                model_info["sidecars"] = cached;

                // the sidecars of an unfinished download of this model that are not on
                // disk yet: a POST with the kind resumes one, a DELETE with it drops it
                if (it_unfinished != unfinished.end()) {
                    std::vector<std::string> incomplete;
                    for (const auto & p : it_unfinished->partials) {
                        if (!p.kind.empty() && !has_sidecar(incomplete, p.kind) &&
                            std::find(cached.begin(), cached.end(), p.kind) == cached.end()) {
                            incomplete.push_back(p.kind);
                        }
                    }
                    if (!incomplete.empty()) {
                        model_info["incomplete_sidecars"] = incomplete;
                    }
                }
            }

            // merge with loaded_info from the child process if available
            if (meta.is_running()) {
                for (auto it = meta.loaded_info.begin(); it != meta.loaded_info.end(); ++it) {
                    if (!model_info.contains(it.key())) {
                        model_info[it.key()] = it.value();
                    }
                }
            }
            models_json.push_back(model_info);
        }

        if (common_chat_commands_fork()) { // fork: a chat program needs a model to choose before it sends the first command
            models_json.push_back({ {"id", "sparky"}, {"object", "model"}, {"owned_by", "llamacpp"}, {"created", t}, {"status", { {"value", "loaded"}, {"args", json::array()} }},
                {"architecture", { {"input_modalities", json::array({"text", "image", "audio", "video"})}, {"output_modalities", json::array({"text"})} }} }); // the page takes files then; a model that cannot read one says so
        }

        const json architecture_default = json {
            {"input_modalities",  json::array({"text"})},
            {"output_modalities", json::array({"text"})},
        };

        // a download that never finished has no instance: report it as incomplete so
        // the UI can offer to resume it, without starting anything
        for (const auto & d : unfinished) {
            if (models.has_model(d.model)) {
                continue; // complete, or downloading right now
            }
            models_json.push_back(json {
                {"id",           d.model},
                {"aliases",      json::array()},
                {"tags",         json::array()},
                {"object",       "model"},
                {"owned_by",     "llamacpp"},
                {"created",      t},
                {"status",       json { {"value", server_model_status_to_string(SERVER_MODEL_STATUS_INCOMPLETE)}, {"args", json::array()} }},
                {"architecture", architecture_default},
                {"source",       server_model_source_to_string(SERVER_MODEL_SOURCE_CACHE)},
                {"can_remove",   true},
                {"sidecars",     d.sidecars},
            });
        }

        res_ok(res, {
            {"data", models_json},
            {"object", "list"},
        });
        return res;
    };

    this->post_router_models_unload = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body = json::parse(req.body);
        std::string name = json_value(body, "model", std::string());
        auto model = models.get_meta(name);
        if (!model.has_value()) {
            res_err(res, format_error_response("model is not found", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!model->is_running() && model->status != SERVER_MODEL_STATUS_DOWNLOADING) {
            res_err(res, format_error_response("model is not running", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        models.unload(model->name);
        const std::string wait = req.get_param("wait");
        if (wait == "1" || wait == "true") {
            // a new port means another request already started the model again
            const int port = model->port;
            models.wait(model->name, [port](const server_model_meta & m) {
                return !m.is_running() || m.port != port;
            });
        }
        res_ok(res, {{"success", true}});
        return res;
    };

    this->get_router_models_sse = models.sse.make_handler([this]() {
        return stopping.load(std::memory_order_relaxed);
    });

    this->post_router_models = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();

        json body = json::parse(req.body);
        std::string name = json_value(body, "model", std::string());
        if (name.empty()) {
            throw std::invalid_argument("model must be a non-empty string");
        }
        const auto sidecars = parse_sidecars(body);

        common_params_model model;
        model.hf_repo = name;

        // validate by fetching metadata, through the plan the download follows
        common_download_hf_plan plan;
        try {
            plan = common_download_get_hf_plan(model, sidecar_download_opts(params, sidecars));
        } catch (...) {
            SRV_ERR("unknown error while validating model '%s'\n", name.c_str());
            // other exceptions will be handled by the outer ex_wrapper()
            throw;
        }

        // a tag that resolves no file has nothing to download
        if (plan.preset.path.empty() && plan.primary.path.empty() && common_download_plan_sidecars(plan).empty()) {
            throw std::invalid_argument("model '" + name + "' resolves no file to download");
        }

        // then, proceed with the actual download; load() decides over an existing entry
        SRV_INF("starting download for model '%s'\n", name.c_str());
        {
            server_models::load_options load_opts;
            load_opts.role = SERVER_ROLE_DOWNLOAD;
            load_opts.custom_meta = server_model_meta{};
            load_opts.custom_meta->source = SERVER_MODEL_SOURCE_CACHE;
            load_opts.custom_meta->name   = name;
            load_opts.sidecars            = sidecars;
            load_opts.partials            = common_download_plan_partials(plan);
            models.load(name, load_opts);
        }

        res_ok(res, {{"success", true}});
        return res;
    };

    this->del_router_models = [this](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();

        std::string name = req.get_param("model");
        if (name.empty()) {
            throw std::invalid_argument("model must be a non-empty string");
        }

        // a sidecar alone goes, the model keeps its files
        std::string sidecar = req.get_param("sidecar");
        if (!sidecar.empty()) {
            check_sidecar(sidecar);
            res_ok(res, {{"success", models.remove_sidecar(name, sidecar)}});
            return res;
        }

        // a download listed from an earlier run has no instance, only its tag and
        // its partial files
        if (!models.has_model(name)) {
            models.unfinished_downloads_remove(name);
            res_ok(res, {{"success", true}});
            return res;
        }

        models.remove(name); // throws on error

        res_ok(res, {{"success", true}});
        return res;
    };

    this->router_stream_get = [this](const server_http_req & req) {
        // GET /v1/stream?conv_id=<id>&from=N. resolve the owning child from the conv_id -> model
        // map, 404 when nothing maps
        auto res = std::make_unique<server_http_res>();
        std::string conv_id = req.get_param("conv_id");
        if (conv_id.empty()) {
            res_err(res, format_error_response("Missing conversation id in path", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        std::optional<server_model_meta> owner = resolve_child_for_conv(models, conv_id);
        if (!owner.has_value()) {
            // a registered conv whose model is still loading earns a retry: the session appears
            // once the load ends and the pending request reaches the child
            auto tracked = models.conv_models.lookup(conv_id);
            auto meta = tracked.has_value() ? models.get_meta(*tracked) : std::nullopt;
            bool transient = meta.has_value() && (meta->status == SERVER_MODEL_STATUS_LOADING ||
                                                  meta->status == SERVER_MODEL_STATUS_DOWNLOADING ||
                                                  meta->status == SERVER_MODEL_STATUS_DOWNLOADED);
            if (transient) {
                res_err(res, format_error_response("Stream owner model is loading, retry later", ERROR_TYPE_UNAVAILABLE));
            } else {
                res_err(res, format_error_response("Stream not found or expired", ERROR_TYPE_NOT_FOUND));
            }
            return res;
        }
        std::string from = req.get_param("from");
        std::string child_path = "/v1/stream?conv_id=" + encode_qs(conv_id);
        if (!from.empty()) {
            child_path += "&from=" + from;
        }
        SRV_TRC("proxying stream resume to model %s on port %d, path=%s\n",
                owner->name.c_str(), owner->port, child_path.c_str());
        auto proxy = std::make_unique<server_http_proxy>(
                "GET",
                "http",
                CHILD_ADDR,
                owner->port,
                child_path,
                child_request_headers(req.headers),
                req.body,
                req.files,
                req.should_stop,
                params.timeout_read,
                params.timeout_write);
        return std::unique_ptr<server_http_res>(std::move(proxy));
    };

    this->router_streams_lookup = [this](const server_http_req & req) {
        // POST /v1/streams/lookup. resolve each requested conv id to its owning child via the
        // map, group the ids per child, and query only the children that actually own some of
        // them instead of fanning out to every ready child. a child only answers for the ids
        // it owns, never lists anything else
        auto res = std::make_unique<server_http_res>();
        std::vector<std::string> requested;
        try {
            json body = json::parse(req.body);
            if (body.contains("conversation_ids") && body["conversation_ids"].is_array()) {
                for (const auto & v : body["conversation_ids"]) {
                    if (v.is_string() && !v.get<std::string>().empty()) {
                        requested.push_back(v.get<std::string>());
                    }
                }
            }
        } catch (const std::exception &) {
            res_ok(res, json::array());
            return res;
        }

        // group requested ids by the child port that owns them, drop ids that map to nothing
        std::unordered_map<int, json> per_child;
        for (const auto & cid : requested) {
            auto owner = resolve_child_for_conv(models, cid);
            if (!owner.has_value()) {
                continue;
            }
            per_child[owner->port].push_back(cid);
        }

        json aggregated = json::array();
        for (auto & [port, ids] : per_child) {
            json child_body = {{"conversation_ids", ids}};
            httplib::Client cli(CHILD_ADDR, port);
            cli.set_connection_timeout(0, STREAM_LOOKUP_TIMEOUT_MS * 1000);
            cli.set_read_timeout(0, STREAM_LOOKUP_TIMEOUT_MS * 1000);
            cli.set_write_timeout(0, STREAM_LOOKUP_TIMEOUT_MS * 1000);
            auto resp = cli.Post("/v1/streams/lookup", child_body.dump(), "application/json");
            if (!resp || resp->status != 200) {
                continue;
            }
            try {
                json child_arr = json::parse(resp->body);
                if (!child_arr.is_array()) {
                    continue;
                }
                for (auto & entry : child_arr) {
                    if (entry.is_object()) {
                        aggregated.push_back(entry);
                    }
                }
            } catch (const std::exception &) {
                continue;
            }
        }
        res_ok(res, aggregated);
        return res;
    };

    this->router_stream_delete = [this](const server_http_req & req) {
        // DELETE /v1/stream?conv_id=<id>. resolve the owning child via the map and forward only to
        // it, evict_and_cancel is idempotent on the child
        auto res = std::make_unique<server_http_res>();
        std::string conv_id = req.get_param("conv_id");
        if (conv_id.empty()) {
            res_err(res, format_error_response("Missing conversation id in path", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        std::string child_path = "/v1/stream?conv_id=" + encode_qs(conv_id);
        auto owner = resolve_child_for_conv(models, conv_id);
        if (owner.has_value()) {
            httplib::Client cli(CHILD_ADDR, owner->port);
            cli.set_connection_timeout(0, STREAM_LOOKUP_TIMEOUT_MS * 1000);
            cli.set_read_timeout(0, STREAM_LOOKUP_TIMEOUT_MS * 1000);
            cli.set_write_timeout(0, STREAM_LOOKUP_TIMEOUT_MS * 1000);
            auto resp = cli.Delete(child_path.c_str());
            (void) resp; // the child logs its own miss when the session is unknown there
        } else if (auto tracked = models.conv_models.lookup(conv_id); tracked.has_value()) {
            // the entry exists but its model is still loading: the forget below erases it,
            // which cancels the request parked in proxy_post before the generation starts
            SRV_INF("router stop for conv_id=%s while model name=%s is loading, cancelling the pending request\n",
                    conv_id.c_str(), tracked->c_str());
        } else {
            SRV_WRN("router stop for unknown conv_id=%s, no owning child in the conv map\n",
                    conv_id.c_str());
        }
        // drop the tracking entry, the session is being torn down
        models.conv_models.forget(conv_id);
        res->status = 204;
        res->content_type = "application/json";
        return res;
    };
}



//
// server_http_proxy
//

static std::string to_lower_copy(const std::string & value) {
    std::string lowered(value.size(), '\0');
    std::transform(value.begin(), value.end(), lowered.begin(), [](unsigned char c) { return std::tolower(c); });
    return lowered;
}

static bool should_strip_proxy_header(const std::string & header_name) {
    // Headers that get duplicated when router forwards child responses
    if (header_name == "server" ||
        header_name == "transfer-encoding" ||
        header_name == "content-length" || // quick fix for https://github.com/ggml-org/llama.cpp/issues/17710
        header_name == "keep-alive") {
        return true;
    }

    // Router injects CORS, child also sends them: duplicate
    if (header_name.rfind("access-control-", 0) == 0) {
        return true;
    }

    return false;
}

static std::string generate_multipart_boundary() {
    thread_local std::mt19937 gen(std::random_device{}());
    static const char chars[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    std::uniform_int_distribution<> dis(0, sizeof(chars) - 2);
    std::string boundary = "----llama-cpp-proxy-";
    for (int i = 0; i < 16; i++) {
        boundary += chars[dis(gen)];
    }
    return boundary;
}

static std::string build_multipart_body(
        const json & form_fields,
        const std::map<std::string, uploaded_file> & files,
        const std::string & boundary) {
    static auto sanitize_field = [](const std::string & text) {
        std::string result;
        result.reserve(text.size());
        for (char c : text) {
            if (c != '\n' && c != '\r' && c != '"') {
                result += c;
            }
        }
        return result;
    };

    std::ostringstream body;

    for (const auto & [key, value] : form_fields.items()) {
        if (value.is_array()) {
            for (const auto & item : value) {
                body << "--" << boundary << "\r\n";
                body << "Content-Disposition: form-data; name=\"" << sanitize_field(key) << "\"\r\n";
                body << "\r\n";
                if (!item.is_string()) {
                    throw std::invalid_argument("expected string");
                }
                body << item.get<std::string>() << "\r\n";
            }
        } else {
            body << "--" << boundary << "\r\n";
            body << "Content-Disposition: form-data; name=\"" << sanitize_field(key) << "\"\r\n";
            body << "\r\n";
            if (!value.is_string()) {
                throw std::invalid_argument("expected string");
            }
            body << value.get<std::string>() << "\r\n";
        }
    }

    for (const auto & [key, file] : files) {
        body << "--" << boundary << "\r\n";
        body << "Content-Disposition: form-data; name=\"" << sanitize_field(key) << "\"";
        if (!file.filename.empty()) {
            body << "; filename=\"" << sanitize_field(file.filename) << "\"";
        }
        body << "\r\n";
        if (!file.content_type.empty()) {
            body << "Content-Type: " << sanitize_field(file.content_type) << "\r\n";
        } else {
            body << "Content-Type: application/octet-stream\r\n";
        }
        body << "\r\n";
        body.write(reinterpret_cast<const char*>(file.data.data()), file.data.size());
        body << "\r\n";
    }

    body << "--" << boundary << "--\r\n";
    return body.str();
}

server_http_proxy::server_http_proxy(
        const std::string & method,
        const std::string & scheme,
        const std::string & host,
        int port,
        const std::string & path,
        const std::map<std::string, std::string> & headers,
        const std::string & body,
        const std::map<std::string, uploaded_file> & files,
        const std::function<bool()> should_stop,
        int32_t timeout_read,
        int32_t timeout_write,
        const std::string & resolved_addr
        ) {
    // shared between reader and writer threads
    auto cli  = std::make_shared<httplib::ClientImpl>(host, port);
    auto pipe = std::make_shared<server_pipe<msg_t>>();

    if (scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        cli.reset(new httplib::SSLClient(host, port));
#else
        throw std::runtime_error("HTTPS requested but CPPHTTPLIB_OPENSSL_SUPPORT is not defined");
#endif
    }

    // setup Client
    if (!resolved_addr.empty()) {
        // pin the checked address; a redirect could lead to an unchecked one
        cli->set_direct_hostname_addr_map({{host, resolved_addr}});
    }
    cli->set_follow_location(resolved_addr.empty());
    cli->set_connection_timeout(timeout_read, 0); // use --timeout value instead of hardcoded 5 s
    cli->set_write_timeout(timeout_read, 0); // reversed for cli (client) vs srv (server)
    cli->set_read_timeout(timeout_write, 0);
    this->status = 500; // to be overwritten upon response
    auto cancelled = std::make_shared<std::atomic<bool>>(false); // the reader left: the broken connection is ours, no error
    this->cleanup_pipes = [pipe, cli, cancelled]() {
        cancelled->store(true);
        pipe->close_read();
        pipe->close_write();
        cli->stop();
    };

    // wire up the receive end of the pipe
    this->next = [pipe, should_stop](std::string & out) -> bool {
        msg_t msg;
        bool has_next = pipe->read(msg, should_stop);
        if (!msg.data.empty()) {
            out = std::move(msg.data);
        }
        return has_next; // false if EOF or pipe broken
    };

    // build the header message forwarded to the reader thread, stripping internal proxy headers
    auto make_header_msg = [](const httplib::Response & response) {
        msg_t msg;
        msg.status = response.status;
        for (const auto & [key, value] : response.headers) {
            const auto lowered = to_lower_copy(key);
            if (should_strip_proxy_header(lowered)) {
                continue;
            }
            if (lowered == "content-type") {
                msg.content_type = value;
                continue;
            }
            msg.headers[key] = value;
        }
        return msg;
    };

    // true once response_handler has already forwarded the headers
    auto headers_sent = std::make_shared<std::atomic<bool>>(false);

    // wire up the HTTP client
    // note: do NOT capture `this` pointer, as it may be destroyed before the thread ends
    httplib::ResponseHandler response_handler = [pipe, headers_sent, make_header_msg](const httplib::Response & response) {
        headers_sent->store(true);
        return pipe->write(make_header_msg(response)); // send headers first
    };
    httplib::ContentReceiverWithProgress content_receiver = [pipe](const char * data, size_t data_length, size_t, size_t) {
        // send data chunks
        // returns false if pipe is closed / broken (signal to stop receiving)
        return pipe->write({{}, 0, std::string(data, data_length), ""});
    };

    // when files are present, the body was converted from multipart form data to JSON
    // we need to reconstruct the multipart body for the downstream server
    std::string effective_body = body;
    std::string override_content_type;
    bool has_files = !files.empty();

    if (has_files) {
        json form_fields = json::parse_no_throw(body);
        if (!form_fields.is_discarded()) {
            auto boundary = generate_multipart_boundary();
            effective_body = build_multipart_body(form_fields, files, boundary);
            override_content_type = "multipart/form-data; boundary=" + boundary;
        } else {
            throw std::runtime_error("failed to parse multipart form fields JSON");
        }
    }

    // prepare the request to destination server
    httplib::Request req;
    {
        req.method = method;
        req.path = path;
        for (const auto & [key, value] : headers) {
            const auto lowered = to_lower_copy(key);
            if (lowered == "accept-encoding") {
                // disable Accept-Encoding to avoid compressed responses
                continue;
            }
            if (lowered == "transfer-encoding") {
                // the body is already decoded
                continue;
            }
            if (lowered == "content-length") {
                // let httplib calculate Content-Length from the actual body
                continue;
            }
            if (lowered == "content-type") {
                if (has_files) {
                    // we set our own Content-Type with the new boundary
                    continue;
                }
                // when no files but the original request was multipart,
                // the body is now JSON, so correct the Content-Type
                if (value.find("multipart/form-data") != std::string::npos) {
                    override_content_type = "application/json; charset=utf-8";
                    continue;
                }
            }
            if (lowered == "host") {
                bool is_default_port = (scheme == "https" && port == 443) || (scheme == "http" && port == 80);
                const std::string url_host = common_http_format_host(host);
                req.set_header(key, is_default_port ? url_host : url_host + ":" + std::to_string(port));
            } else {
                req.set_header(key, value);
            }
        }
        req.body = effective_body;
        if (!override_content_type.empty()) {
            req.set_header("Content-Type", override_content_type);
        }
        req.response_handler = response_handler;
        req.content_receiver = content_receiver;
    }

    // start the proxy thread
    SRV_DBG("start proxy thread %s %s\n", req.method.c_str(), req.path.c_str());
    this->thread = std::thread([cli, pipe, req, headers_sent, make_header_msg, cancelled]() {
        auto result = cli->send(std::move(req));
        if (result.error() != httplib::Error::Success) {
            auto err_str = httplib::to_string(result.error());
            if (cancelled->load()) {
                SRV_DBG("request cancelled: %s\n", err_str.c_str());
            } else {
                SRV_ERR("http client error: %s\n", err_str.c_str());
            }
            pipe->write({{}, 500, "", ""}); // header
            pipe->write({{}, 0, "proxy error: " + err_str, ""}); // body
        } else if (!headers_sent->load()) {
            // httplib skips response_handler for bodyless statuses like 204, send headers here instead
            pipe->write(make_header_msg(*result));
        }
        pipe->close_write(); // signal EOF to reader
        SRV_DBG("%s", "client request thread ended\n");
    });
    this->thread.detach();

    // wait for the first chunk (headers)
    {
        msg_t header;
        if (pipe->read(header, should_stop)) {
            SRV_DBG("%s", "received response headers\n");
            this->status  = header.status;
            this->headers = std::move(header.headers);
            if (!header.content_type.empty()) {
                this->content_type = std::move(header.content_type);
            }
        } else {
            SRV_DBG("%s", "no response headers received (request cancelled?)\n");
        }
    }
}
