// one program: which command its options mean (app/sparky-fork.h)
#include "../app/one-sparky-fork.h"
#include "../app/sparky-fork.h"
#ifndef _WIN32
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
static void is(std::vector<const char *> args, const std::string & want, const char * program = "sparky") {
    args.insert(args.begin(), program);
    const char * got = sparky_command((int) args.size(), args.data());
    if ((got ? got : "") != want) { printf("FAIL: %s: %s, not %s\n", args.size() > 1 ? args[1] : "nothing", got ? got : "nothing", want.c_str()); fails++; }
}
int main() {
    for (const char * own : { "sp", "sp.exe", "sparky", "sparky.exe", "sparky-b20939.exe" }) { if (!sparky_is(own)) { printf("FAIL: %s is not its name\n", own); fails++; } }
    for (const char * other : { "", "llama", "llama-server", "spa", "sp2" }) { if (sparky_is(other)) { printf("FAIL: %s is its name\n", other); fails++; } }
    is({ "-m", "model.gguf" }, "cli");
    is({ "-m", "network,text,vae", "-p", "a red fox", "-o", "fox.png" }, "cli");
    is({ "-m", "model.gguf", "--port", "8080" }, "serve-child");
    is({ "--host", "0.0.0.0", "-m", "model.gguf" }, "serve-child");
    is({ "--port", "8080" }, "serve-child");
    is({ "--models-dir", "/models" }, "serve-child");
    is({ "--models-preset", "models.ini" }, "serve-child");
    is({ "-sint", "--models-dir", "/models" }, "serve-child");
    is({ "-m", "model.gguf", "--chat-commands" }, "serve-child");
    is({ "-m", "model.gguf", "-p", "--models-dir" }, "cli");
    is({ "-m", "model.gguf", "-p", "--port" }, "cli");
    is({ "-p", "draw a fox" }, "cli");
    is({ "--models-dir", "/models", "-p", "sdxl.a fox" }, "cli");
    is({ "-m", "upscale", "--image", "fox.png", "--models-dir", "/models" }, "cli");
    is({ "-m", "upscale", "-img", "fox.png", "--models-dir", "/models" }, "cli");
    is({ "serve", "-m", "model.gguf" }, "");
    is({ "cli", "--port", "1" }, "");
    is({}, ""); is({ "--help" }, ""); is({ "-h" }, ""); is({ "--version" }, "");
    // links with the old names
    is({ "-m", "model.gguf" }, "serve-child", "/a/llama-server");
    is({}, "serve-child", "llama-server");
    is({ "--help" }, "cli", "C:\\x\\llama-cli.exe");
    is({ "-m", "m", "--port", "1" }, "cli", "./llama-cli");
    is({ "x" }, "quantize", "/a/llama-quantize");
    is({}, "", "/a/llama");
    // one at a time: what loads a model waits for its turn, what only tells something does not
    const auto turn = [&](const char * c, std::vector<std::string> args, bool want) { if (sparky_takes_turn(c, args) != want) { printf("turn of %s: FAILED\n", c); fails++; } };
    turn("serve-child", { "-sint" }, true); turn("cli", { "-p", "a fox" }, true); turn("serve", {}, true);
    turn("serve-child", { "--list-devices" }, false); turn("cli", { "--help" }, false); turn("version", {}, false); turn("download", { "x" }, false); turn("service", { "stop" }, false);
    const auto page = [&](const char * u, bool want) { if (sparky_page_ok(u) != want) { printf("page %s: FAILED\n", u); fails++; } };
    page("http://localhost:8080/", true); page("https://localhost:1/api", true); page("", false); page("http://localhost:1/';rm x'", false); page("http://elsewhere.org/", false); page("http://localhost:1/$(x)", false);
#ifndef _WIN32
    {   // the second of two processes gets no turn while the first lives, and one after it ended; a process of the first is free
        unsetenv("SPARKY_RUNS"); unsetenv("SPARKY_MANY");
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("test-sparky-fork-" + std::to_string(getpid()));
        std::filesystem::create_directories(dir);
        const auto other = [&](const char * runs) {
            fflush(stdout);
            const pid_t p = fork();
            if (p == 0) { if (runs) { setenv("SPARKY_RUNS", runs, 1); } _exit(sparky_turn(false, dir) ? 1 : 2); }
            int st = 0; waitpid(p, &st, 0); return WEXITSTATUS(st);
        };
        int go[2]; if (pipe(go) != 0) { return 1; }
        const pid_t first = fork();
        if (first == 0) { const char c = sparky_turn(false, dir) ? 'y' : 'n'; if (write(go[1], &c, 1) != 1) {} pause(); _exit(0); }
        char c = 0; if (read(go[0], &c, 1) != 1) {}
        const int busy = other(nullptr), child = other("/tmp/x");
        kill(first, SIGKILL); waitpid(first, nullptr, 0);
        const int after = other(nullptr);
        if (c != 'y' || busy != 2 || child != 1 || after != 1) { printf("one at a time: FAILED %c %d %d %d\n", c, busy, child, after); fails++; }
        std::filesystem::remove_all(dir);
    }
#endif
    printf("%s\n", fails ? "FAILED" : "one program: all passed");
    return fails != 0;
}
