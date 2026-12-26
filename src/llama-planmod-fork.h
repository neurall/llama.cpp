// fork: the planner module's interface. --moe planner-module=FILE names a shared object with the planner's decisions as code: it is rebuilt in a second and
// swapped while the server runs, the model stays loaded (user 2026-12-26: "reloadable planner module ... rebuild instant and logic complexity not crippled").
// A token debugger session changes the module's source, builds it (fork/tools/tokdbg.py module), runs the same stretch of tokens again and compares.
// The engine calls planner_step at the start of every outermost decode call of the main context with what it watches; the module answers with option values
// (any --moe option: a feature's switch, a pass length, a constant of the planner). An option nobody set on the command line or through the debugger then has the
// module's value; an option the module did not set in its last step has the code's own default. A decision belongs to an attention type and to watched values,
// never to a model's name: the module is not told which model runs, so a model nobody has seen takes the same decisions.
// The module's source: tools/planner-module/planner-module-fork.cpp. The loader: src/llama-moestate-fork.cpp (llama_planmod_step_fork).
#pragma once

#include <cstring>

extern "C" {
struct planner_io {
    int                  version;   // 1; a module that knows a lower number only must not read fields added later
    const char *         phase;     // the attention type at this position: "full" | "window" | "sparse" | "recurrent" (ppx_phase)
    int                  n_vars;    // the watched numbers, by name (llama_planmod_step_fork has the list; one that is missing was never measured)
    const char * const * names;
    const double *       values;
    void *               ud;
    void (*set)(void * ud, const char * option, const char * value);   // this option has this value until the next step
    void (*log)(void * ud, const char * text);                         // a line in the server's log
};
// the one function a module must have
void planner_step(const struct planner_io * io);
}

// a watched number by name, `none` when the engine has not measured it
static inline double planmod_var(const planner_io * io, const char * name, double none) {
    for (int i = 0; i < io->n_vars; ++i) { if (strcmp(io->names[i], name) == 0) { return io->values[i]; } }
    return none;
}
static inline bool planmod_phase(const planner_io * io, const char * phase) { return io->phase && strcmp(io->phase, phase) == 0; }
