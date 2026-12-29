#pragma once
// fork: one program for all (user 2026-12-29: "cant we have just one? sparky? and server is deduced via port switch?"). Options without a command in front:
// --port or --host make it the server, anything else is the command line of llama-cli (chat, pictures, clips, speech by the model's files)
#include <cstring>

// the command that the options ask for, nullptr: there is a command, or nothing at all
inline const char * sparky_command(int argc, const char * const * argv) {
    if (argc < 2 || argv[1][0] != '-' || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--version") || !strcmp(argv[1], "--licenses") || !strcmp(argv[1], "--credits")) {
        return nullptr;
    }
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt")) {
            i++;   // a prompt may be anything
        } else if (!strcmp(argv[i], "--port") || !strcmp(argv[i], "--host")) {
            return "serve-child";   // llama-server as it is; the router starts its models with the same command
        }
    }
    return "cli";
}
