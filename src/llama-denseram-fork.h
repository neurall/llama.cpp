#pragma once
// fork: the weights of a model without experts that stay in RAM (layers that come and go, the CPU's layers, the token table) live in the RAM pool, as the experts do
// (user 2026-12-23: "store all dense stuff to pool"): one owner of the host memory, read past the page cache, pinned for full upload speed, no mapping.
// test: tests/test-denseram-fork.cpp
#include <cstddef>

static bool g_dense_ram = false;   // the file being loaded is the one whose RAM-side weights the pool owns

// does the loader leave this tensor to the pool? host: its place is RAM. lazy: a table read by rows on demand keeps its own path. as_in_file: its bytes are the
// file's; one the loader converts has no place in the file to read again. no_alloc: a dry load only measures
static inline bool dense_ram_takes_fork(bool host, bool lazy, bool as_in_file, bool no_alloc) { return host && !lazy && as_in_file && !no_alloc; }
