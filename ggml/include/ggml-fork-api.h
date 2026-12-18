#pragma once

// fork: C linkage plus GGML_API's export/import for the fork's own functions defined in C++ files. `GGML_FORK_API` is
// `extern "C" extern`, which clang accepts and gcc rejects ("invalid use of 'extern' in linkage specification").
#ifdef GGML_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef GGML_BUILD
#            define GGML_FORK_VIS __declspec(dllexport)
#        else
#            define GGML_FORK_VIS __declspec(dllimport)
#        endif
#    else
#        define GGML_FORK_VIS __attribute__((visibility("default")))
#    endif
#else
#    define GGML_FORK_VIS
#endif
#define GGML_FORK_API extern "C" GGML_FORK_VIS
