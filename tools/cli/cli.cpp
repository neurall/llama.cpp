#include "arg.h"
#include "common.h"
#include "log.h"

#include "cli-context.h"
#include "cli-ui.h"
#include "mtmd-parts.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <signal.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <fcntl.h>
#include <spawn.h>
extern char ** environ;
#endif

void cli_open(const std::string & file) {
    const auto path = std::filesystem::absolute(std::filesystem::u8path(file));
#ifdef _WIN32
    const bool well = (INT_PTR) ShellExecuteW(nullptr, L"open", path.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL) > 32;
#else
#ifdef __APPLE__
    const char * program = "open";
#else
    const char * program = "xdg-open";
#endif
    const std::string name = path.string();
    char * argv[] = { const_cast<char *>(program), const_cast<char *>(name.c_str()), nullptr };
    posix_spawn_file_actions_t quiet;
    posix_spawn_file_actions_init(&quiet);
    for (const int to : { 0, 1, 2 }) { posix_spawn_file_actions_addopen(&quiet, to, "/dev/null", to ? O_WRONLY : O_RDONLY, 0); }
    pid_t pid = 0;
    const bool well = posix_spawnp(&pid, program, &quiet, nullptr, argv, environ) == 0;
    posix_spawn_file_actions_destroy(&quiet);
#endif
    if (!well) { ui::show_message("-opn: nothing here opens " + file); }
}

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void signal_handler(int) {
    if (cli_context::interrupted().load()) {
        // second Ctrl+C - exit immediately
        // make sure to clear colors before exiting (not using LOG or console.cpp here to avoid deadlock)
        fprintf(stdout, "\033[0m\n");
        fflush(stdout);
        std::exit(130);
    }
    cli_context::interrupted().store(true);
}
#endif

// satisfies -Wmissing-declarations
int llama_cli(int argc, char ** argv);

int llama_pictures(int argc, char ** argv); // tools/mtmd/debug/mtmd-gen-image.cpp
int llama_speech(int argc, char ** argv);   // tools/tts/tts.cpp

// fork: -p without a model: a message with chat commands. The server of all models runs in this process, each model in one of its own
static bool cli_message_params(const cli_message & message, const char * program, common_params & params, std::vector<std::string> & args) {
    args = { program, "-sint", "--media-path", std::filesystem::current_path().string() };
    args.insert(args.end(), message.server.begin(), message.server.end());
    std::vector<char *> argv;
    for (auto & a : args) { argv.push_back(a.data()); }
    argv.push_back(nullptr);
    if (!common_params_parse((int) args.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER)) { return false; }
    params.prompt   = message.text;
    params.out_file = message.out;
    for (const auto & files : message.media) { for (const auto & file : string_split<std::string>(files, ',')) { params.image.push_back(file); } }
#ifdef _WIN32
    _putenv_s("LLAMA_APP_CMD", "serve-child"); // what the models are started with
#else
    setenv("LLAMA_APP_CMD", "serve-child", 1);
#endif
    return true;
}

int llama_cli(int argc, char ** argv) {
    // fork: the model says what it makes. Pictures, clips and speech have options of their own
    // shortcut: a model named by -m only; one of -hf is not on the drive yet
    std::string why, out;
    std::vector<char *> given(argv, argv + argc);
    const auto said = [&](const char * name) { // takes it out of the line
        const auto at = std::find_if(given.begin() + 1, given.end(), [&](const char * a) { return !strcmp(a, name); });
        const bool is = at != given.end();
        if (is) { given.erase(at); }
        return is;
    };
    const bool opens_last = said("-opn1"), opens = said("-opn") && !opens_last;
    argc = (int) given.size();
    given.push_back(nullptr);
    argv = given.data();
    for (int i = 1; i + 1 < argc; i++) { if (!strcmp(argv[i], "-o") || !strcmp(argv[i], "--output")) { out = argv[i + 1]; } }
    std::vector<cli_message> jobs = cli_messages_of(std::vector<std::string>(argv, argv + argc), why);
    if (!why.empty()) { fprintf(stderr, "error: %s\n", why.c_str()); return 1; }
    const cli_message message = jobs.empty() ? cli_message_of(argc, argv) : jobs[0];
    for (int i = 1; i + 1 < argc && !message.on; i++) {
        if (const std::string arg = argv[i]; arg == "-m" || arg == "--model" || arg == "-mh" || arg == "-ml") {
            const auto makes = mtmd_models_make(argv[i + 1]);
            if (makes != MTMD_MAKES_TEXT) {
                const int res = makes == MTMD_MAKES_PICTURES ? llama_pictures(argc, argv) : llama_speech(argc, argv);
                if (!res && (opens || opens_last) && !out.empty()) { cli_open(out); }
                return res;
            }
        }
    }

    common_params params;

    params.verbosity = LOG_LEVEL_ERROR; // by default, less verbose logs
    common_log_set_verbosity_thold(params.verbosity); // the options are not read yet, a GPU module may load before

    common_init();

    std::vector<std::string> server_args;
    if (message.on ? !cli_message_params(message, argv[0], params, server_args) : !common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI)) {
        return 1;
    }

    // pinned weights like llama-server when the model fits in RAM (auto mode only; -lm overrides): expert cache uploads
    // read them by direct DMA (the 8 GB laptop Qwen3.6: CLI decode 47.4 t/s with mmap vs ~54 pinned in the server)
    params.auto_pin = true;
    llama_backend_init();
    llama_numa_init(params.numa);

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    cli_context ctx_cli(params);
    ctx_cli.server_args = server_args;
    ctx_cli.jobs = jobs;
    ctx_cli.opens = opens;
    ctx_cli.opens_last = opens_last;

    if (!ctx_cli.init()) {
        return 1;
    }

    return ctx_cli.run();
}
