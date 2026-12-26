// fork: the planner module (src/llama-planmod-fork.h): the planner's decisions that are still being found, as code a running server loads again when this file's
// build changes. Build and swap: fork/tools/tokdbg.py module (g++ -std=c++17 -O2 -shared -fPIC -I src -o planner-module.so this file), about a second.
// A decision that has stopped changing moves into the engine's own code and leaves this file.
// Not part of the library: no CMake file names it.
#include "llama-planmod-fork.h"

void planner_step(const planner_io * io) {
    (void) io;   // nothing decided here yet: the engine's own planner runs
}
