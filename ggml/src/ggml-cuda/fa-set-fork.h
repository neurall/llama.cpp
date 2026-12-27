// fork: which flash-attention kernels a run can call, for the CUDA tail area of the expert pool (ggml_backend_cuda_kernels_bytes_set_fork). Pure functions,
// no CUDA: tests/test-fa-set-fork.cpp runs them.
// The tail area is CUDA's own memory if every kernel this run can call were loaded. Loading every kernel of the build (CUDA_MODULE_LOADING=EAGER) counts
// the flash-attention instances of every head size and K/V type pair: 1982 of 2068 MiB on a 3090 (merge build, 5351 instances), where Qwen3.8 (256/256,
// the default KV tiers f16, q8_0, q4_0) can call 114 MiB of them. The pool's tail then took 1154 MiB, its lend shrank and a 14k prompt ran in 5 passes, 147
// against 211 i/s (2026-12-11).
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>

// the head sizes and ggml types of a flash-attention kernel from its mangled name: flash_attn_ext_f16<DKQ, DV, ...type_K, type_V...>, flash_attn_tile<DKQ, DV,
// ...>, flash_attn_ext_vec<D, ...> (DKQ = DV = D). false: not one of them (combine and fixup kernels are no instance of a K/V pair: they stay counted)
static inline bool fa_kernel_key_fork(const char * name, int & dk, int & dv, int & tk, int & tv) {
    static const char * const fam[3] = { "_Z18flash_attn_ext_f16I", "_Z15flash_attn_tileI", "_Z18flash_attn_ext_vecI" };
    int f = -1;
    for (int i = 0; i < 3; ++i) { if (strncmp(name, fam[i], strlen(fam[i])) == 0) { f = i; } }
    if (f < 0) { return false; }
    const char * a = strstr(name, "ILi");
    if (!a) { return false; }
    dk = atoi(a + 3);
    const char * b = strstr(a + 3, "ELi");
    if (f == 2) { dv = dk; } else if (b) { dv = atoi(b + 3); } else { return false; }
    const char * t = strstr(name, "L9ggml_type");
    const char * u = t ? strstr(t, "ELS0_") : nullptr;
    if (!u) { return false; }
    tk = atoi(t + 11);
    tv = atoi(u + 5);
    return true;
}

// is the kernel (dk, dv, tk, tv) in the set: "dk:dv:tk:tv;..." (0 for dk and dv: any head size), "all": every one
static inline bool fa_set_has_fork(const char * spec, int dk, int dv, int tk, int tv) {
    if (!spec) { return false; }
    if (strcmp(spec, "all") == 0) { return true; }
    for (const char * p = spec; *p; ) {
        int a = -1, b = -1, c = -1, d = -1;
        char * e = nullptr;
        a = (int) strtol(p, &e, 10); if (*e == ':') { b = (int) strtol(e + 1, &e, 10); }
        if (*e == ':') { c = (int) strtol(e + 1, &e, 10); }
        if (*e == ':') { d = (int) strtol(e + 1, &e, 10); }
        if ((a == 0 || a == dk) && (b == 0 || b == dv) && c == tk && d == tv) { return true; }
        const char * n = strchr(p, ';');
        if (!n) { break; }
        p = n + 1;
    }
    return false;
}

// a set can end with "@2,8,": the ggml types of all matrices that this run reads. true: the kernel works on a type that is not among them, so the run cannot call it.
// always: types that no file has to hold (F32, F16, BF16, integers), as "0,1,30,". Only a program that knows all its files says it (--moe kernel-types, a single picture)
static inline bool fa_set_other_type_fork(const char * spec, const char * name, const char * always) {
    const char * types = spec ? strchr(spec, '@') : nullptr;
    if (!types) { return false; }
    const auto has = [](const char * list, int t) {
        for (const char * p = list; *p; ) {
            char * e = nullptr;
            const int v = (int) strtol(p, &e, 10);
            if (e == p) { break; }
            if (v == t) { return true; }
            p = *e == ',' ? e + 1 : e;
        }
        return false;
    };
    for (const char * p = strstr(name, "9ggml_type"); p; p = strstr(p + 10, "9ggml_type")) {
        const char * d = p + 10;
        if (*d < '0' || *d > '9') { continue; }
        const int t = atoi(d);
        if (!has(types + 1, t) && !has(always, t)) { return true; }
    }
    return false;
}

// CUDA's own memory with the kernels this run can call: every kernel loaded (all: eager less lazy), less every flash-attention instance (fa_all, all of them
// loaded lazily), plus the instances of the set (fa_set, only they loaded lazily). fa_all 0: not measured, all stands.
static inline size_t fa_kernels_bytes_fork(size_t all, size_t fa_all, size_t fa_set) {
    if (fa_all == 0 || fa_all > all) { return all; }
    return all - fa_all + (fa_set < fa_all ? fa_set : fa_all);
}

// two measures of what the kernels take on a card agree: within one allocation granule (2 MiB) of each other. Without NVML a measure reads the card's
// used memory, which another program's allocation or exit between its steps moves by at least a granule (ggml_cuda_kmeasure_fork)
static inline bool kmeasure_agree_fork(size_t a, size_t b) {
    const size_t gran = 2u << 20;
    return (a > b ? a - b : b - a) <= gran;
}
