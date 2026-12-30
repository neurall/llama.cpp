// one program: which command its options mean (app/sparky-fork.h)
#include "../app/sparky-fork.h"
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
    is({ "--models-dir", "/models", "-p", ".. sdxl .. a fox" }, "cli");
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
    printf("%s\n", fails ? "FAILED" : "one program: all passed");
    return fails != 0;
}
