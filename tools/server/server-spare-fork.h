// fork: the prompt cache's spare buffer. A saved state lands in a fresh allocation, and its first write faults in every page: Inkling 2 Mini's 103.6 MiB
// prompt save paid 26576 page faults (4 KiB pages, no THP) inside the 72.5 ms copy that held request 2 back (2026-11-30). So when a request ends, the
// server prepares (allocates and touches, on a background thread) a spare of the slot's state size, and the next save of that state lands in it.
// The spare is cache RAM: it counts in the cache's size and its limit, it is only made where llama_moe_ram_short_fork lets that RAM go, and no entry
// is evicted to make room for it (the save itself still evicts as before).
#pragma once

#include <cstddef>

// a save of `need` bytes takes the spare of `have` bytes: big enough, and the part it leaves unused (counted as cache RAM while the entry lives)
// at most the state itself, so a taken spare never holds more than twice the bytes of a fresh allocation
static inline bool server_spare_take_fork(size_t have, size_t need) {
    return need > 0 && have >= need && have - need <= need;
}

// bytes of the spare to prepare, 0: keep what is there (or none); a spare the state would not take is replaced. need: the state a save of the slot would write; have: the spare's bytes now;
// cache_size: the cache's bytes, the spare included; limit: the cache's limit (0: none); ram_short: llama_moe_ram_short_fork for `need` more bytes.
static inline size_t server_spare_bytes_fork(size_t need, size_t have, size_t cache_size, size_t limit, bool ram_short) {
    if (need == 0 || ram_short || server_spare_take_fork(have, need)) {
        return 0;
    }
    if (limit > 0 && cache_size - have + need > limit) {   // the old spare goes, the new one must fit beside the entries as they are
        return 0;
    }
    return need;
}
