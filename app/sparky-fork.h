#pragma once

// fork: one program for all. Options without a command in front:
// --port, --host and the options only a server has make it the server, anything else is the command line of llama-cli (chat, pictures, clips, speech by the model's files)
#include <cstring>
#include <string>

// is it run by its own name? sp, and sparky as it was called before
inline bool sparky_is(const std::string & file) { return file == "sp" || file == "sp.exe" || file == "SP.EXE" || file.rfind("sparky", 0) == 0; }

// a link with the name of an old program does what that program did
inline const char * sparky_command_of_link(const char * path) {
    std::string name = path;
    name = name.substr(name.find_last_of("/\\") + 1);
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".exe") == 0) { name.resize(name.size() - 4); }
    static const char * const known[][2] = { { "llama-server", "serve-child" }, { "llama-cli", "cli" }, { "llama-completion", "completion" }, { "llama-bench", "bench" },
        { "llama-batched-bench", "batched-bench" }, { "llama-fit-params", "fit-params" }, { "llama-quantize", "quantize" }, { "llama-perplexity", "perplexity" } };
    for (const auto & k : known) {
        if (name == k[0]) { return k[1]; }
    }
    return nullptr;
}

// the command that the options ask for, nullptr: there is a command, or nothing at all
inline const char * sparky_command(int argc, const char * const * argv) {
    if (const char * link = argc > 0 ? sparky_command_of_link(argv[0]) : nullptr) {
        return link;
    }
    if (argc < 2 || argv[1][0] != '-' || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "-hold") || !strcmp(argv[1], "--version") || !strcmp(argv[1], "--licenses") || !strcmp(argv[1], "--credits")) {
        return nullptr;
    }
    bool asks = false; // -p TEXT or a picture: one answer from the command line, also with folders of models
    for (int i = 1; i < argc; i++) { asks = asks || !strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt") || !strcmp(argv[i], "--image") || !strcmp(argv[i], "-img") || !strcmp(argv[i], "-fromto") || !strcmp(argv[i], "--fromto") || !strcmp(argv[i], "--init-img"); }
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt")) {
            i++;   // a prompt may be anything
        } else {
            for (const char * server : { "--port", "--host", "--models-dir", "--models-preset", "-sint", "--chat-commands" }) {
                if (!strcmp(argv[i], server) && !(asks && !strncmp(server, "--models-", 9))) { return "serve-child"; }   // llama-server as it is; the router starts its models with the same command
            }
        }
    }
    return "cli";
}
