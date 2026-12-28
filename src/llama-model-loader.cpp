#include "llama-liveopt-fork.h"
#include "../ggml/src/ggml-read-fork.h"
#include "llama-fork.h"   // fork API
#include "llama-model-loader.h"
#include "llama-pinplan-fork.h"
#include "llama-hcq8-fork.h"
#include "llama-sidefile-fork.h"
#include "llama-densecache-fork.h"
#include <filesystem>
static std::string g_dense_cache_out;   // fork: the dense cache this load writes (empty: none), set by the constructor, read by load_all_data
#include "llama-backend-fork.h"
#include "llama-moestate-fork.h"
#include <map>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <map>
#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#endif

#include "ggml-alloc.h"
#include "ggml.h"
#include "../ggml/src/ggml-backend-impl.h"
#ifndef _WIN32
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#endif   // fork: the no-access buffer type below
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

// fork: the experts the RAM pool owns (--moe rampool, the model past the pin budget) get no file mapping at all (user 2026-11-30 "ram is precious and remove stupid
// mmap"): their tensors live in reserved address space nothing may read (no RAM, no page cache), the loader reads nothing into it, and the RAM pool and the expert
// cache read them from the file (exps_file_locs). A reader left on such a tensor's data faults at once instead of paging the SSD in. --moe pool-nomap=0: the mapping
static std::mutex g_noaccess_mu;
static std::vector<std::pair<uintptr_t, uintptr_t>> g_noaccess;   // [lo, hi) of every no-access buffer
bool llama_loader_noaccess_fork(const void * p) {   // declared where used (no header edit)
    std::lock_guard<std::mutex> lk(g_noaccess_mu);
    for (const auto & r : g_noaccess) { if ((uintptr_t) p >= r.first && (uintptr_t) p < r.second) { return true; } }
    return false;
}
void llama_loader_noaccess_add_fork(const void * p, size_t n) {   // the expert cache's own no-access space (split views): one table, one test for every reader
    std::lock_guard<std::mutex> lk(g_noaccess_mu);
    g_noaccess.push_back({ (uintptr_t) p, (uintptr_t) p + n });
}
static const char * noaccess_name(ggml_backend_buffer_type_t) { return "CPU_NoAccess"; }
static size_t noaccess_align(ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); }
static bool noaccess_is_host(ggml_backend_buffer_type_t) { return true; }
static ggml_backend_buffer_t noaccess_alloc(ggml_backend_buffer_type_t, size_t size) {
    size = std::max<size_t>(size, 1);
#ifdef _WIN32
    void * p = VirtualAlloc(nullptr, size, MEM_RESERVE, PAGE_NOACCESS);
#else
    void * p = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { p = nullptr; }
#endif
    if (!p) { return nullptr; }
    { std::lock_guard<std::mutex> lk(g_noaccess_mu); g_noaccess.push_back({ (uintptr_t) p, (uintptr_t) p + size }); }
    return ggml_backend_cpu_buffer_from_ptr(p, size);   // kept for the process (address space only)
}
static ggml_backend_buffer_type_t noaccess_buft() {
    static ggml_backend_buffer_type t = {
        /* .iface   = */ {
            /* .get_name         = */ noaccess_name,
            /* .alloc_buffer     = */ noaccess_alloc,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ noaccess_align,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ noaccess_is_host,
        },
        /* .device  = */ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
        /* .context = */ nullptr,
    };
    return &t;
}
// for the weights of a network that is no text model and does not fit in RAM (tools/mtmd)
LLAMA_API ggml_backend_buffer_type_t llama_noaccess_buft_fork(void);   // declared where it is called, no header edit
LLAMA_API ggml_backend_buffer_type_t llama_noaccess_buft_fork(void) { return noaccess_buft(); }
static bool g_pool_nomap = false;
#include "llama-denseram-fork.h"
#ifndef _WIN32
// a segfault of a no-mmap load names its reader (any reader of the no-access expert space left), then crashes as before
static void nomap_on_segv(int, siginfo_t * si, void *) {
    char buf[128];
    const int n = snprintf(buf, sizeof buf, "pool-nomap: segfault reading %p, stack:\n", si->si_addr);
    if (n > 0) { (void) !write(2, buf, (size_t) n); }
    void * st[48];
    backtrace_symbols_fd(st, backtrace(st, 48), 2);
}
#endif
#include "gguf.h"
#include "llama-hparams.h"
#include "llama.h"

#include <algorithm>
#include <set>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <memory>
#include <thread>

LLAMA_API void llama_moe_host_pending_fork(const void * base, bool pending);   // fork: llama-moecache-fork.cpp (no shared header)
#include <regex>
#include <unordered_set>
#include "llama-gguf-compat-fork.h"   // fork: other tools' names for our architectures

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_F8_E4M3:   name = LLAMA_FTYPE_PREFIX "F8_E4M3"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX "PTQ1_0 - 1.75 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(path.size() + 1, 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr<float>(const std::string & key, std::vector<float> & result, bool required);

    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 3>>(enum llm_kv kid, std::array<float, 3> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 8>>(enum llm_kv kid, std::array<float, 8> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            if (tmp > LLAMA_POOLING_TYPE_RANK) {
                throw std::runtime_error(format("invalid pooling type %u for key %s", tmp, llm_kv(kid).c_str()));
            }
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);


llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;
    if (const char * pb = llama_moe_get_opt("pin-budget")) { pin_budget = (size_t) strtoull(pb, nullptr, 10); }   // fork: bytes that may stay pinned although mmap is on
#if defined(__linux__)
    // Freeze guard: 109 and 110 GiB pinned froze a 125 GiB machine (2026-11-02), 101 ran. No budget above RAM - 24 GiB unless --moe pin-force=1 (a test of the boundary itself).
    if (pin_budget > 0 && !llama_moe_get_opt("pin-force")) {
        const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
        const char * held = llama_moe_get_opt("sim-ram-held");   // --moe sim-ram: the simulated machine's RAM, not PC1's
        const size_t phys = pages > 0 && page > 0 ? (size_t) pages * (size_t) page : 0, total = phys - std::min(phys, held ? (size_t) strtoull(held, nullptr, 10) : 0), keep = (size_t) 24 << 30;
        const char * rpo = llama_moe_get_opt("rampool"), * plo = llama_moe_get_opt("pin-lazy");
        const bool pool_sizes = rpo && atoi(rpo) != 0 && !(plo && atoi(plo) != 0);   // the RAM pool sizes itself from RAM available (pin_plan_fork_guard)
        size_t opt = pin_budget;
        const size_t cut = pin_plan_fork_guard(pin_budget, total, keep, pool_sizes, &opt);
        if (cut < pin_budget) {
            LLAMA_LOG_WARN("%s: pin budget %.1f GiB is above RAM %.1f GiB - 24 GiB (more froze a 125 GiB machine): the loader pins up to %.1f GiB%s; --moe pin-force=1 allows it\n", __func__,
                    pin_budget / 1073741824.0, total / 1073741824.0, cut / 1073741824.0, opt > cut ? ", the RAM pool sizes itself from RAM available" : "");
            if (opt != pin_budget) { llama_moe_set_opt("pin-budget", std::to_string(opt).c_str()); }   // the cut for every reader of the option: pin-lazy's thread (llama-moecache-fork.cpp) pins up to it, not to the asked budget
            pin_budget = cut;
        }
    }
#endif

    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

    int n_compat_skipped = 0;   // fork: tensors of such a file left out (gguf_compat_skip_tensor_fork)
    std::string compat_arch;   // fork: the file's own architecture name when it is another tool's (llama-gguf-compat-fork.h)
    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        if (const char * ours = gguf_compat_arch_fork(arch_name)) {   // fork: another tool's names for an architecture we have (llama-gguf-compat-fork.h)
            LLAMA_LOG_WARN("%s: architecture '%s' read as '%s' (keys and tensor names mapped in memory)\n", __func__, arch_name.c_str(), ours);
            compat_arch = arch_name;
            gguf_compat_kv_fork(metadata_ptr.get(), arch_name, ours);
            arch_name = ours;
        }
        if (const std::string bare = gguf_compat_bare_fork(metadata_ptr.get()); !bare.empty()) {   // fork: weights alone: settings and tokenizer from their sizes and from what we know of the model
            compat_arch = bare;
            gguf_compat_bare_kv_fork(metadata_ptr.get(), [&](const std::string & name, int dim) {
                const ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
                if (!t) { throw std::runtime_error(format("%s: a file without settings lacks the tensor %s", fname.c_str(), name.c_str())); }
                return t->ne[dim];
            }, [&](const std::string & name) {
                const ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
                std::string bytes(ggml_nbytes(t), 0);
                llama_file f(fname.c_str(), "rb");
                f.seek(gguf_get_data_offset(metadata) + gguf_get_tensor_offset(metadata, gguf_find_tensor(metadata, name.c_str())), SEEK_SET);
                f.read_raw(&bytes[0], bytes.size());
                return bytes;
            });
            get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name);
            LLAMA_LOG_INFO("%s: %s: settings and tokenizer are the ones built in\n", __func__, bare.c_str());
        }
        if (gguf_compat_sidecar_fork(metadata_ptr.get(), fname)) {   // fork: no tokenizer in the file: tokenizer.gguf beside it
            LLAMA_LOG_WARN("%s: tokenizer and chat template read from tokenizer.gguf beside the model\n", __func__);
        } else if (const char * target = llama_moe_get_opt("target-file"); target && fname != target && gguf_compat_target_vocab_fork(metadata_ptr.get(), target)) {
            LLAMA_LOG_WARN("%s: this draft file has no tokenizer: its target's is used\n", __func__);
        }
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            if (!compat_arch.empty() && gguf_compat_skip_tensor_fork(compat_arch, tensor_name)) { n_elements -= ggml_nelements(cur); n_bytes -= ggml_nbytes(cur); n_compat_skipped++; continue; }
            llama_tensor_weight w(files.back().get(), 0, metadata, cur);   // fork: found in the file by its own name, kept under ours
            if (!compat_arch.empty()) { ggml_set_name(cur, gguf_compat_tensor_fork(compat_arch, tensor_name).c_str()); tensor_name = cur->name; }
            weights_map.emplace(tensor_name, w);
        }
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(fname.size() + 1, 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (skip_shard_order_validation && idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= ggml_nelements(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += ggml_nelements(cur);
                n_bytes    += ggml_nbytes(cur);
                if (!compat_arch.empty() && gguf_compat_skip_tensor_fork(compat_arch, tensor_name)) { n_elements -= ggml_nelements(cur); n_bytes -= ggml_nbytes(cur); n_compat_skipped++; continue; }
                llama_tensor_weight w(files.back().get(), file_idx, ctx_gguf.get(), cur);   // fork: as in the main file
                if (!compat_arch.empty()) { ggml_set_name(cur, gguf_compat_tensor_fork(compat_arch, cur->name).c_str()); }
                weights_map.emplace(std::string(cur->name), w);
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
            declared_tensors -= n_compat_skipped;   // fork: tensors that hold metadata (gguf_compat_skip_tensor_fork) are in the count, not in the model
            if (declared_tensors != (int) weights_map.size()) {
                if (n_split > 1 && !has_extras) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }

        // fork: --moe tensor-file=PATH[,PATH]: a side GGUF's tensors replace the model's of the same name and shape, its type and bytes are read
        // (llama-sidefile-fork.h). The side file is one more source file, so every reader that follows a weight's file index (mmap, O_DIRECT, the
        // expert cache's file offsets, the memory-fit probe) takes the side bytes without knowing about it.
        // fork (--moe dense-cache, set by common): the main model's tensors a start converted at load are a side file of their own from the next start on
        // (llama-densecache-fork.h); no cache yet: load_all_data writes it. Only for the model the path was made for (a draft loaded after it is another file).
        std::vector<std::string> side_paths;
        if (const char * tf = llama_moe_get_opt("tensor-file")) { side_paths = llama_side_paths_fork(tf); }
        // fork: Magnitude's GGUFs (magnitudedev/Ergo-GGUF, key <arch>.operand_recipe.version) keep each non-routed matrix as MXFP8: F8_E4M3 codes in
        // X.weight plus UE8M0 exponents in X.scale, which llama.cpp has no op for, and name four tensors their own way. The X.scale tensors are dropped,
        // the names mapped, and the matrices come as Q8_0 from the side file fork/mxfp8_side.py writes (mxfp8-q8.gguf beside the model, read on its own).
        std::vector<std::string> mx_f8;
        if (gguf_find_key(metadata, (arch_name + ".operand_recipe.version").c_str()) >= 0) {
            static const std::pair<const char *, const char *> ren[] = { { ".post_attention_res_scale.weight", ".attn_resid_scale.weight" },
                { ".post_ffw_res_scale.weight", ".ffn_resid_scale.weight" }, { ".ffn_exp_out_norm.weight", ".ffn_post_exp_norm.weight" },
                { ".ffn_shexp_out_norm.weight", ".ffn_post_shexp_norm.weight" } };
            size_t n_ren = 0;
            for (auto it = weights_map.begin(); it != weights_map.end();) {
                const std::string name = it->first;
                if (name.size() > 6 && name.compare(name.size() - 6, 6, ".scale") == 0) {
                    const auto wt = weights_map.find(name.substr(0, name.size() - 6) + ".weight");
                    if (wt != weights_map.end() && wt->second.tensor->type == GGML_TYPE_F8_E4M3) {
                        mx_f8.push_back(wt->first);
                        n_elements -= ggml_nelements(it->second.tensor);
                        n_bytes    -= ggml_nbytes(it->second.tensor);
                        it = weights_map.erase(it);
                        continue;
                    }
                }
                bool moved = false;
                for (const auto & [from, to] : ren) {
                    const size_t lf = strlen(from);
                    if (name.size() > lf && name.compare(name.size() - lf, lf, from) == 0) {
                        const std::string nn = name.substr(0, name.size() - lf) + to;
                        ggml_set_name(it->second.tensor, nn.c_str());
                        auto w = it->second;
                        it = weights_map.erase(it);
                        weights_map.emplace(nn, w);
                        n_ren++; moved = true;
                        break;
                    }
                }
                if (!moved) { ++it; }
            }
            std::string side = fname.substr(0, fname.find_last_of("/\\") + 1) + "mxfp8-q8.gguf";   // npos + 1 = 0: no directory
            const char * tf = llama_moe_get_opt("tensor-file");
            std::error_code ec;
            const bool auto_side = (!tf || !*tf) && std::filesystem::exists(side, ec);
            if (auto_side) { side_paths.push_back(side); }
            LLAMA_LOG_WARN("%s: Magnitude MXFP8 GGUF: %zu scale tensors dropped, %zu tensors renamed%s%s\n", __func__, mx_f8.size(), n_ren,
                    auto_side ? ", the matrices as Q8_0 from " : "", auto_side ? side.c_str() : "");
        }
        g_dense_cache_out.clear();
        if (const char * dc = llama_moe_get_opt("dense-cache-path"), * dm = llama_moe_get_opt("dense-cache-model"); dc && *dc && dm && fname == dm && side_paths.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(dc, ec)) {   // a cache this load refuses (another build's layout, a damaged file) is removed and written again, never a failed load
                std::string bad;
                {
                    ggml_context * cctx = nullptr;
                    gguf_init_params cp = { /*.no_alloc = */ true, /*.ctx = */ &cctx };
                    gguf_context_ptr cg { gguf_init_from_file(dc, cp) };
                    if (!cg) { bad = "cannot read the GGUF"; }
                    for (ggml_tensor * cur = cctx ? ggml_get_first_tensor(cctx) : nullptr; cur && bad.empty(); cur = ggml_get_next_tensor(cctx, cur)) {
                        const auto it = weights_map.find(cur->name);
                        bad = llama_side_tensor_refusal_fork(cur->name, cur->ne, it == weights_map.end() ? nullptr : it->second.tensor->ne, false);
                    }
                    if (cctx) { ggml_free(cctx); }
                }
                if (!bad.empty()) {
                    LLAMA_LOG_WARN("%s: dense cache %s refused (%s): removed, this start converts and writes it again\n", __func__, dc, bad.c_str());
                    std::filesystem::remove(dc, ec);
                    if (!no_alloc) { g_dense_cache_out = dc; }
                }
            }
            if (g_dense_cache_out.empty() && std::filesystem::exists(dc, ec)) {
                side_paths.push_back(dc);
                LLAMA_LOG_INFO("%s: dense cache %s: the converted tensors of an earlier start (--moe dense-cache=0: convert again)\n", __func__, dc);
            } else if (!no_alloc) {
                g_dense_cache_out = dc;
            }
        }
        if (!side_paths.empty()) {
            std::set<std::string> taken;
            for (const std::string & path : side_paths) {
                struct gguf_init_params side_params = {
                    /*.no_alloc = */ true,
                    /*.ctx      = */ &ctx,
                };
                gguf_context_ptr ctx_gguf { gguf_init_from_file(path.c_str(), side_params) };
                if (!ctx_gguf) {
                    throw std::runtime_error(format("--moe tensor-file: cannot read the GGUF %s", path.c_str()));
                }
                files.emplace_back(new llama_file(path.c_str(), "rb", use_direct_io));
                contexts.emplace_back(ctx);
                const uint16_t idx = (uint16_t) (files.size() - 1);
                size_t n = 0, b_model = 0, b_side = 0;
                for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                    const auto it = weights_map.find(cur->name);
                    const std::string why = llama_side_tensor_refusal_fork(cur->name, cur->ne, it == weights_map.end() ? nullptr : it->second.tensor->ne, taken.count(cur->name) > 0);
                    if (!why.empty()) {
                        throw std::runtime_error(format("--moe tensor-file %s: %s", path.c_str(), why.c_str()));
                    }
                    taken.insert(cur->name);
                    b_model += ggml_nbytes(it->second.tensor);
                    b_side  += ggml_nbytes(cur);
                    n_bytes  = n_bytes - ggml_nbytes(it->second.tensor) + ggml_nbytes(cur);
                    it->second = llama_tensor_weight(files.back().get(), idx, ctx_gguf.get(), cur);
                    n++;
                }
                if (n == 0) {
                    throw std::runtime_error(format("--moe tensor-file %s: the file holds no tensors", path.c_str()));
                }
                LLAMA_LOG_INFO("%s: side file %s: %zu tensors replace the model's, %.2f GiB in the model -> %.2f GiB from the side file\n", __func__,
                        path.c_str(), n, b_model / 1073741824.0, b_side / 1073741824.0);
            }
        }
        for (const std::string & n : mx_f8) {
            if (weights_map.at(n).tensor->type == GGML_TYPE_F8_E4M3) {
                throw std::runtime_error(format("%s is MXFP8 (F8_E4M3 with a separate scale tensor), which llama.cpp cannot run: write its Q8_0 side file with "
                        "python3 fork/mxfp8_side.py %s (mxfp8-q8.gguf beside the model, read on its own)", n.c_str(), fname.c_str()));
            }
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
    } else {
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();

    // (fork) lazy pin: a MoE model with a pin budget loads nothing pinned. The weights stay mapped (no prefetch, nothing read at load) and the MoE cache's
    // prefetch thread reads whole expert tensors with parallel preads into pinned buffers while the server already runs (only with --moe pin-lazy=1; the default pins in tensor order at load)
    if (pin_budget > 0) {
        const char * pl = llama_moe_get_opt("pin-lazy");
        bool has_exps = false;
        for (const auto & kv : weights_map) { if (kv.first.find("_exps.") != std::string::npos) { has_exps = true; break; } }
        if (has_exps && pl && atoi(pl) != 0) {   // opt-in (--moe pin-lazy=1): by default the pinned part is read from the SSD straight into pinned memory at load, no mapping first
            llama_moe_set_opt("pin-lazy", "1");
            pin_budget = 0;
        }
    }

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            const size_t MAX_VALUE_LEN = 40;
            std::string value          = gguf_kv_to_str(metadata, i, MAX_VALUE_LEN);
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }
    {   // fork: the RAM pool owns the experts (the model past the pin budget): no mapping (g_pool_nomap above)
        const char * rp = llama_moe_get_opt("rampool"), * nm = llama_moe_get_opt("pool-nomap");
        g_pool_nomap = this->use_mmap && rp && atoi(rp) != 0 && (pin_budget > 0 || llama_moe_get_opt("pin-budget")) && n_bytes > pin_budget && !(nm && atoi(nm) == 0);
        if (g_pool_nomap) {
#ifndef _WIN32
            { void * st[1]; (void) backtrace(st, 1); }   // loads libgcc now: its first call allocates, which a signal handler must not
            struct sigaction sa = {};
            sa.sa_sigaction = nomap_on_segv; sa.sa_flags = SA_SIGINFO | SA_RESETHAND; sigemptyset(&sa.sa_mask);
            sigaction(SIGSEGV, &sa, nullptr);
#endif
            this->use_mmap = false;
            llama_moe_set_opt("pool-nomap", "1");
            LLAMA_LOG_INFO("%s: no file mapping: the RAM pool reads the experts from the file, the other weights are read into host buffers\n", __func__);
        }
    }

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;
    const char * dense_ram = llama_moe_get_opt("dense-ram-file");
    g_dense_ram = !this->use_mmap && !g_pool_nomap && !check_tensors && file == nullptr && dense_ram && fname == dense_ram;
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, const ggml_tensor * scale_meta, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_SET_ROWS:
            {
                // w holds the row indices (e.g. d2t)
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                op_tensor = ggml_set_rows(ctx, a, b, w);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], 512, w->ne[2], w->ne[3]);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_ext(ctx, w, b, s, nullptr);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                ggml_tensor * s = scale_meta ? ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, scale_meta->ne) : nullptr;
                op_tensor = ggml_mul_mat_id_ext(ctx, w, b, ids, s, nullptr);
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, const ggml_tensor * scale_meta, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w) {
    if (mode == LLAMA_LAZY_MODE_OFF) {
        return false;
    }

    // do not lazy-read small tensors, it has significant overhead and is not worth it
    constexpr size_t auto_min_size = 4ull * 1024 * 1024 * 1024;
    if (mode != LLAMA_LAZY_MODE_ON && ggml_nbytes(t) <= auto_min_size) {
        return false;
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
        return false;
    }

    if (w) {
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        tensors.insert(name);

        LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
    }

    return true;
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty()) {
                max_n_tensors += hparams.n_layer()*256; // this should be well above what any model actually uses
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            const size_t nbytes = ggml_nbytes(t_meta);
            LLAMA_LOG_WARN("model has unused tensor %s (size = %zu bytes) -- ignoring\n", tn.str().c_str(), nbytes);

            size_data -= nbytes;
            n_created++;

            return nullptr;
        }

        const bool is_matmul = info.op == GGML_OP_MUL_MAT || info.op == GGML_OP_MUL_MAT_ID;
        const bool is_matmul_weight = is_matmul && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 && !(flags & TENSOR_NO_SCALE);
        const bool is_matmul_scale  = is_matmul && tn.suffix != nullptr &&
            (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0);

        if ((flags & TENSOR_NO_SCALE) && ggml_needs_scale(t_meta->type)) {
            throw std::runtime_error(format("tensor '%s' takes no weight scale, so type %s is not supported; re-convert the model",
                tn.str().c_str(), ggml_type_name(t_meta->type)));
        }

        // the scale is a source of the matmul, so it goes where the weight is
        if (is_matmul_scale) {
            const auto it = matmul_weight_bufts.find(LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str());
            if (it != matmul_weight_bufts.end()) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(it->second);
                // CPU extra buffers (repack, AMX, KleidiAI) only hold the layouts of their weights
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(it->second)) {
                    return ggml_backend_dev_buffer_type(dev);
                }
                return it->second;
            }
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (is_matmul_scale) {
            // scale without a weight
            op = GGML_OP_MUL;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        const ggml_tensor * scale_meta = nullptr;
        ggml_tensor user_scale_meta = {};
        if (is_matmul_weight && (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID)) {
            const std::string scale_name = LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str();
            scale_meta = get_tensor_meta(scale_name.c_str());
            if (!scale_meta && files.empty()) {
                const int64_t tid = gguf_find_tensor(metadata, scale_name.c_str());
                if (tid != -1) {
                    user_scale_meta.type = gguf_get_tensor_type(metadata, tid);
                    memcpy(user_scale_meta.ne, gguf_get_tensor_ne(metadata, tid), sizeof(user_scale_meta.ne));
                    scale_meta = &user_scale_meta;
                }
            }
            if (!scale_meta && ggml_needs_scale(t_meta->type)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing; re-convert the model",
                    tn.str().c_str(), ggml_type_name(t_meta->type), scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[1])) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar or have one value per output channel", scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT_ID && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[2]) &&
                    !(scale_meta->ne[0] == t_meta->ne[1] && scale_meta->ne[1] == t_meta->ne[2] && scale_meta->ne[2] == 1 && scale_meta->ne[3] == 1)) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar, per expert or per output channel and expert", scale_name.c_str()));
            }
        }

        if (is_lazy) {
            if (is_matmul_weight) {
                matmul_weight_bufts[tn.str()] = lazy_read::buft();
            }
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        // check overrides
        if (tensor_buft_overrides) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
                std::regex pattern(overrides->pattern);
                if (std::regex_search(tensor_name, pattern)) {
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // when overriding to a CPU buffer, consider the extra buffer types
                        buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list_cpu);
                        if (use_mmap) {
                            static std::once_flag once;
                            std::call_once(once, [] {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                            });
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            buft ? ggml_backend_buft_name(buft) : "none");
                    break;
                }
            }
        }

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list);
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        // fork (user 2026-11-16: "pinning memory that will never go to vram is slow and useless"): a table read by rows (GET_ROWS: the token embeddings, Engram,
        // PLE) never reaches a GPU, no backend offloads GET_ROWS; in plain RAM it costs no pin time and no page tables on every card. Pinned stays what is uploaded
        if (op == GGML_OP_GET_ROWS || (flags & TENSOR_READ_LAZY)) {
            auto * bd = ggml_backend_buft_get_device(buft);
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (bd && cpu_dev && buft == ggml_backend_dev_host_buffer_type(bd)) {
                buft = ggml_backend_dev_buffer_type(cpu_dev);
            }
        }

        // avoid using a host buffer when using mmap, except for as much as the pin budget allows (fork): a model that does not fit pinned RAM is pinned as far as
        // the RAM and the huge-page pool reach, in tensor order, and the rest is mapped (--moe pin-budget=BYTES, set by common_init_from_params)
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        // fork: no card for the layers (CPU only): the CPU's own buffer type takes the same rule, the experts past the budget go to the RAM pool and the dense past it
        // stream from the file (ggml-cpu.c ws_stage); without this the whole model was one CPU buffer (Ergo 263 GiB refused on 28 GB RAM, 2026-12-06)
        const bool cpu_only_layers = [&] {
            if (!buft_list_layer) { return false; }
            for (const auto & c : *buft_list_layer) { auto * d = ggml_backend_buft_get_device(c.second); if (d && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) { return false; } }
            return true;
        }();
        auto * cpu_dev0 = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        // any CPU buffer type (a repack one too: the pool and the stream hand the kernels plain file bytes, so such a weight loses its repack)
        // or a card without a host buffer (no_host: an iGPU, whose memory is RAM, user 2026-12-06 "no need to pin in igpu"): plain RAM takes the pinned buffer's rule
        const bool no_host_list = buft_list_cpu && std::none_of(buft_list_cpu->begin(), buft_list_cpu->end(), [](const auto & c) {
            return c.first && ggml_backend_dev_type(c.first) != GGML_BACKEND_DEVICE_TYPE_CPU && c.second == ggml_backend_dev_host_buffer_type(c.first); });
        const bool cpu_pool = (cpu_only_layers || no_host_list) && cpu_dev0 && buft_dev == cpu_dev0;
        bool budget_counted = false;   // the rule below must not count it twice
        if ((use_mmap || g_pool_nomap) && buft_dev && (buft == ggml_backend_dev_host_buffer_type(buft_dev) || (g_pool_nomap && cpu_pool))) {
            // a table read by rows on demand is never pinned, whatever the budget: a token touches a few hundred of its bytes (DeepSeek's Engram table: 103 GiB, 144 bytes
            // a row, 48 rows a token), and it comes first in tensor order, so pinning it would eat the budget of the experts, which are read whole in every pass
            // --moe rampool=1 on a model over the budget: no expert tensor is pinned in tensor order, the RAM pool (llama-moecache-fork.cpp) pins expert slices by heat from what is left
            const bool rampool = llama_live_opt([]() -> bool { const char * v = llama_moe_get_opt("rampool"); return v && atoi(v) != 0; });
            const bool pool_exps = pin_plan_fork_pool_tensor(ggml_get_name(t_meta), rampool && n_bytes > pin_budget, pin_used + ggml_nbytes(t_meta) <= pin_budget);   // a fused gate_up that fits is pinned (src/llama-pinplan-fork.h)
            if (pool_exps && g_pool_nomap && !(flags & TENSOR_READ_LAZY)) {
                buft = noaccess_buft();   // the pool's: address space only
            } else if (!(flags & TENSOR_READ_LAZY) && !pool_exps && pin_used + ggml_nbytes(t_meta) <= pin_budget) {
                budget_counted = true;
                pin_used += ggml_nbytes(t_meta);   // this tensor is read into pinned memory
                if (rampool) { llama_moe_set_opt("pin-used", std::to_string(pin_used).c_str()); }   // the pool's share is the budget minus this
            } else {
                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error("no CPU backend found");
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);
            }
        }
        // fork: no mapping (the RAM pool owns the experts): a weight in host memory past the budget (pinned or plain RAM alike) has no RAM to land in. Without
        // this it was read into plain RAM anyway: Ergo on 8 GB VRAM / 20 GiB commit read 16.4 GiB of spilled dense past a 5 GiB budget and every later
        // allocation was refused (user 2026-12-05: "rest of dense in ram guaranteed never ssd ... if fitting that is", overflow from SSD). It goes to the
        // no-access space; the scheduler reads it from the file into the card that computes with it (ggml-backend.cpp, "a dense weight streamed from its file").
        // A table read by rows (GET_ROWS) is read by the CPU and stays in RAM.
        // Plain RAM counts against the same budget as the pinned weights (pin_used): dense before experts, the pool gets what is left ("pin-used").
        // fork: --moe dense-vram=MIB: dense weights (every token reads them all) take that much VRAM before the expert pool sizes itself, in tensor order (layer
        // order). A token reads a VRAM dense byte instead of a drive byte for sure; the pool's last blocks save only their hit rate (W10 Ergo: 6.4 GB of expert
        // blocks saved 2.7 GB of drive reads a token). A/B first (-ot rows eb-dv*/ex-dv*), the planner's measured share after.
        const size_t dv_budget = llama_live_opt([]() -> size_t { const char * e = llama_moe_get_opt("dense-vram"); return e ? (size_t) atoll(e) << 20 : (size_t) 0; });
        static size_t dv_used = 0;
        if (dv_budget > 0 && t_meta->ne[2] <= 1 && op != GGML_OP_GET_ROWS && !(flags & TENSOR_READ_LAZY) && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) &&
                buft == ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) && dv_used + ggml_nbytes(t_meta) <= dv_budget) {
            if (ggml_backend_dev_t gd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
                buft = ggml_backend_dev_buffer_type(gd);
                dv_used += ggml_nbytes(t_meta);
                budget_counted = true;   // not the RAM budget's
            }
        }
        // a table with a row per expert (Ergo's ffn_post_exp_norm [n_embd, n_expert]) is read by GET_ROWS of the picked experts whatever op its tensor info names
        // (MUL): it stays in RAM. Streamed it sat in the no-access space and the CPU's get_rows faulted at the load probe (Ergo 2 x 8 GB / 24 GB RAM, k31ds4 2026-12-06)
        const bool per_expert_table = op != GGML_OP_MUL_MAT && hparams.n_expert > 1 && t_meta->ne[2] <= 1 && t_meta->ne[1] == (int64_t) hparams.n_expert;   // not the router (a matmul on the card)
        if (g_pool_nomap && !budget_counted && !per_expert_table && t_meta->ne[2] <= 1 && op != GGML_OP_GET_ROWS && !(flags & TENSOR_READ_LAZY) && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) &&
                buft == ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))) {
            // CPU only: a weight under 1 MiB (norms, biases) stays in RAM past the budget; streamed, each was a read of its own before its node
            if (pin_used + ggml_nbytes(t_meta) <= pin_budget || (cpu_only_layers && ggml_nbytes(t_meta) < ((size_t) 1 << 20))) {
                pin_used += ggml_nbytes(t_meta);
                llama_moe_set_opt("pin-used", std::to_string(pin_used).c_str());
            } else {
                // every dense weight past the budget streams (a small one in RAM made its op a CPU split: r1s_w10 Ergo's walk 28.8 -> 40 ms a token with 432 norms
                // and biases in RAM). K3.1's ssm_a faulted on this path at the load probe (2026-12-06): open, the stream path must take it (see todo)
                buft = noaccess_buft();
                LLAMA_LOG_DEBUG("%s: %s (%zu MiB) past the RAM budget: read from its file when a card computes with it\n", __func__, t_meta->name, ggml_nbytes(t_meta) >> 20);
            }
        }

        // fork: the token embedding past the RAM budget: a decode token reads one row of it (Ergo: 2.1 GiB in RAM for ~7 KB a token, 12-06), so its rows are read
        // from the file on demand (ggml-cpu GET_ROWS row hook, llama_moe_rows_fork). Only with a separate output weight: a tied one is a matmul over the whole table
        if (g_pool_nomap && op == GGML_OP_GET_ROWS && !(flags & TENSOR_READ_LAZY) && strcmp(ggml_get_name(t_meta), "token_embd.weight") == 0 &&
                weights_map.find("output.weight") != weights_map.end() && ggml_backend_buft_is_host(buft)) {
            if (budget_counted) { pin_used -= std::min(pin_used, ggml_nbytes(t_meta)); llama_moe_set_opt("pin-used", std::to_string(pin_used).c_str()); }
            buft = noaccess_buft();
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        if (is_matmul_weight) {
            matmul_weight_bufts[tn.str()] = buft;
        }

        return buft;
    };

    if (files.empty()) {
        if (flags & TENSOR_SKIP_IF_VIRTUAL) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
        if (tid != -1) {
            type = gguf_get_tensor_type(metadata, tid);
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        GGML_ASSERT(buft != nullptr);
        ggml_context * ctx = ctx_for_buft(buft);
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        return ret;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    if (flags & TENSOR_READ_LAZY) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    const ggml_tensor t_file = t_meta;
    const bool widen = !is_lazy && llama_bf16_vector_wanted_fork(&t_file, false, use_mmap);   // fork: load_all_data converts the file's bytes
    if (widen) {
        t_meta.type  = GGML_TYPE_F32;
        t_meta.nb[0] = sizeof(float);
        for (int d = 1; d < GGML_MAX_DIMS; ++d) { t_meta.nb[d] = t_meta.nb[d-1]*t_meta.ne[d-1]; }
    }
    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (widen && buft && !llama_bf16_vector_wanted_fork(&t_file, ggml_backend_buft_is_host(buft), use_mmap)) {
        t_meta = t_file;
        buft   = buft_for_tensor(&t_meta);
    }
    if (buft == nullptr) {
        return nullptr;
    }
    {   // fork: --moe hc-q8=1 (llama-hcq8-fork.h): this BF16 matrix becomes Q8_0 in its device buffer; load_all_data converts the file's bytes
        const bool hc_on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("hc-q8"); return !e || atoi(e) != 0; });   // on unless --moe hc-q8=0 (2026-11-19)
        const bool dense_on = llama_live_opt([]() -> bool { const char * e = llama_moe_get_opt("dense-q8"); return !e || atoi(e) != 0; });   // on unless --moe dense-q8=0 (2026-11-29)
        static const char * dense_opt = llama_moe_get_opt("dense-type");   // --moe dense-type=q6_k (default), q8_0, q5_k, q4_k, off
        const bool bf16 = t_meta.type == GGML_TYPE_BF16, host = ggml_backend_buft_is_host(buft);
        ggml_type to = GGML_TYPE_COUNT;
        if (llama_hcq8_wanted_fork(hc_on, tn.str().c_str(), bf16, t_meta.ne[0], host)) { to = GGML_TYPE_Q8_0; }
        else if (llama_denseq8_wanted_fork(dense_on, tn.str().c_str(), bf16, t_meta.ne[0], host)) { to = llama_dense_type_fork(dense_opt, t_meta.ne[0]); }
        if (to != GGML_TYPE_COUNT) {
            t_meta.type  = to;
            t_meta.nb[0] = ggml_type_size(to);
            t_meta.nb[1] = ggml_row_size(to, t_meta.ne[0]);
            for (int d = 2; d < GGML_MAX_DIMS; ++d) { t_meta.nb[d] = t_meta.nb[d-1]*t_meta.ne[d-1]; }
            buft = buft_for_tensor(&t_meta);
            if (buft == nullptr) { return nullptr; }
        }
    }
    // fork: a model without experts: its weights in RAM belong to the RAM pool (llama_dense_ram_fill_fork reads them from the file right after the load)
    if (g_dense_ram && dense_ram_takes_fork(ggml_backend_buft_is_host(buft), is_lazy || (flags & TENSOR_READ_LAZY), t_meta.type == t_file.type, no_alloc)) { buft = noaccess_buft(); }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    std::unordered_set<std::string> created;
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            created.insert(ggml_get_name(t));
        }
    }
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            if (!ggml_needs_scale(t->type)) {
                continue;
            }
            std::string scale_name = ggml_get_name(t);
            if (scale_name.size() > 7 && scale_name.compare(scale_name.size() - 7, 7, ".weight") == 0) {
                scale_name.resize(scale_name.size() - 7);
            }
            scale_name += ".scale";
            // fork: a row-read (GET_ROWS) table with no scale in the file reads as scale 1, as before the scale check
            // (Hy4 IQ2_AH per_layer_token_embd f8_e4m3); only matmul weights and stored scales must be created
            if (!created.count(scale_name) && !matmul_weight_bufts.count(ggml_get_name(t)) && !get_tensor_meta(scale_name.c_str())) {
                LLAMA_LOG_WARN("%s: %s (%s) has no weight scale and is not a matmul weight: read with scale 1\n",
                    __func__, ggml_get_name(t), ggml_type_name(t->type));
                continue;
            }
            if (!created.count(scale_name)) {
                throw std::runtime_error(format("tensor '%s' of type %s requires a weight scale, but '%s' is missing or not used by this architecture; re-convert the model",
                    ggml_get_name(t), ggml_type_name(t->type), scale_name.c_str()));
            }
        }
    }

    if (n_created > n_tensors) {
        throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
    }
    if (n_created < n_tensors) {
        if (!partial) {
            throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
        }
        LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                __func__, n_created, n_tensors);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

bool llama_model_loader::pin_lazy() {
    const char * pl = llama_moe_get_opt("pin-lazy");
    return pl && atoi(pl) != 0;
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    // note: read_lazy also requires mmap; this condition make sure it's usable even when --load-mode is not set to mmap
    if (use_mmap || lazy.any()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    is_numa = is_numa_fn();
                }
            }

            const char * pb = llama_moe_get_opt("pin-budget");
            const bool lazy_pin = pin_lazy() && pb && strtoull(pb, nullptr, 10) > 0;   // pin-lazy zeroed pin_budget above, but it too must not populate the mapping: its thread pins and drops the pages
            const size_t prefetch_size = prefetch && use_mmap && pin_budget == 0 && !lazy_pin ? -1 : 0;   // fork: a pin budget means the pinned part is pread into pinned memory; populating the whole mapping first read the file into the page cache before anything was pinned

            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa,
                    lazy.for_file(idx));
            mmaps_used.emplace_back(mapping->size(), 0);
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    // compute the total size of all tensors for progress reporting
    for (const auto & it : weights_map) {
        size_data += ggml_nbytes(it.second.tensor);
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            set_tensor_data(t, set_tensor_data_ud);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // weights cache (GGML_CUDA_HUGEFS): a host buffer that is a complete cache file already holds the weights (skip reading), a fresh one is committed when filled
    int (*host_cache)(int, void *) = nullptr;
    std::set<ggml_backend_buffer_t> cache_warm, cache_cold;
    if (getenv("GGML_CUDA_HUGEFS") && (!use_mmap || pin_budget > 0) && !check_tensors) {   // the same gate as llama-model.cpp: with mmap and a pin budget the pinned part is a cache buffer too, read here (pinned_read)
        host_cache = (int (*)(int, void *)) llama_fork_proc("ggml_backend_fork_host_cache");
        if (host_cache) {
            for (auto buf : bufs) {   // upstream keeps the buffers in a vector now (it was a map from the file index)
                const int st = host_cache(1, buf);
                if (st == 2) { cache_warm.insert(buf); } else if (st == 1) { cache_cold.insert(buf); }
            }
            if (!cache_warm.empty()) { LLAMA_LOG_INFO("%s: weights are in the hugetlbfs cache, not reading them\n", __func__); }
        }
    }

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    constexpr size_t n_buffers = 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    // fork: with the phase layout the GPU weights are read like the host ones, O_DIRECT at the drive's depth into 64 MiB staging buffers (GLM 3.0: 9 GB of GPU weights
    // took ~4 s through the page cache in 1 MiB reads, one at a time, ~2.5 GB/s, and left 9 GB of page cache that kswapd reclaimed after the load)
#if defined(__linux__)
    const bool stage_direct = phase_layout && !use_direct_io;
#else
    const bool stage_direct = false;
#endif
    const size_t buffer_size = alignment != 1 || stage_direct ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * std::max<size_t>(alignment, 4096) : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        if (use_mmap || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

#if defined(__linux__)
    // Weights that land in host memory (with a GPU: the pinned buffer) are read by a pool of threads in 64 MB chunks with pread: one thread reading tensor after tensor
    // reached ~1.5 GB/s of a 3+ GB/s NVMe. The pages just read are given back to the page cache right away (as the single-threaded path does), so the file copy never
    // competes with the weights for RAM. LLAMA_LOAD_THREADS=1 (or direct IO, mmap, tensor validation) keeps the sequential path.
    // left: bytes of its buffer not read yet (pr_left), base: the buffer's start
    struct par_read { int fd; size_t off; void * dst; size_t n; int dfd; size_t fsize; std::atomic<size_t> * left = nullptr; void * base = nullptr; };
    // fork: a host buffer the GPU backend handed out unpinned (ggml_backend_cuda_pin_defer) is pinned the moment its last read lands, while the others still read (GLM 3.0:
    // 100.5 GiB pinned in 6.3 s after the reads otherwise). Counted per buffer: the bytes of all its tensors, a superset of what is read, so a tensor never read here
    // only leaves its buffer to the pin after the load; a buffer is never pinned while a read into it runs (a page that must leave a CMA block then cannot move).
    void (*pin_one)(void *) = (void (*)(void *)) llama_fork_proc("ggml_backend_fork_pin_deferred_one");
    std::map<ggml_backend_buffer_t, std::unique_ptr<std::atomic<size_t>>> pr_left;
    if (pin_one) {
        for (ggml_tensor * t : tensors) {
            if (!t->buffer || !t->data || !ggml_backend_buffer_is_host(t->buffer) || llama_loader_noaccess_fork(t->data)) { continue; }
            auto & a = pr_left[t->buffer];
            if (!a) { a = std::make_unique<std::atomic<size_t>>(0); }
            *a += ggml_nbytes(t);
        }
    }
    // the pins run on two threads of their own, fed as the buffers fill: a read thread that pinned the buffer it finished stopped reading for the ~0.9 s of the pin (GLM 3.0:
    // the reads took 32.5-34.0 s instead of 28.8-30.0); one pin thread (1.1 buffers/s against 1.3 read) left 4 of 28 to the end (2.3-3.1 s). What they have not reached when
    // the reads end is left to the pin after the load (4 threads, ggml_backend_cuda_pin_defer).
    std::mutex               pin_mtx;
    std::condition_variable  pin_cv;
    std::deque<void *>       pin_q;
    bool                     pin_stop = false;
    std::vector<std::thread> pin_th;
    auto pin_later = [&](void * p) {
        { std::lock_guard<std::mutex> lk(pin_mtx); pin_q.push_back(p); }
        pin_cv.notify_one();
    };
    // fork: with the phase layout (llama-model.cpp) a host tensor's address and file offset share the 4096 grid, so its chunks are read with O_DIRECT (kernel AIO, the drive's probed
    // shape) straight into pinned memory: one DMA from the SSD, no page cache copy and no DONTNEED. The chunk edges are 4096 multiples of the FILE offset, so the head block of a
    // chunk is only the first chunk's (it lands in the gap in front of the tensor) and the tail block only the last one's (the next tensor starts past the next 4096 boundary).
    std::map<int, int>    pr_dfd;      // buffered fd -> O_DIRECT fd
    std::map<int, size_t> pr_fsize;
    auto pr_direct = [&](int fd) -> int {
        auto it = pr_dfd.find(fd);
        if (it != pr_dfd.end()) { return it->second; }
        struct stat st;
        int d = -1;
        if (fstat(fd, &st) == 0) {
            d = open_direct_fd(fd);
            if (d >= 0) { pr_fsize[fd] = (size_t) st.st_size; }
        }
        pr_dfd[fd] = d;
        return d;
    };
    std::atomic<size_t> pr_direct_bytes{0}, pr_buffered_bytes{0};
    size_t pr_queued_bytes = 0;   // handed to the pool so far: size_done counts them at once, the progress callback must not (a bar at 100% before the reads started, no cancel while they ran)
    std::mutex              pr_mtx;
    std::condition_variable pr_cv;
    std::deque<par_read>    pr_q;
    bool                    pr_stop = false;
    std::atomic<bool>       pr_fail{false};
    std::vector<std::thread> pr_threads;
    size_t n_load_threads = std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency() / 2));
    if (const char * e = moe_opt("load-threads")) { n_load_threads = std::max(1, atoi(e)); }
    else if (const char * e2 = getenv("LLAMA_LOAD_THREADS")) { n_load_threads = std::max(1, atoi(e2)); }   // the documented environment form (fork-knobs.md): =1 keeps the sequential reader
    const bool par_load = !use_direct_io && !check_tensors && n_load_threads > 1;
    auto pr_worker = [&]() {
#if defined(__linux__)
        if (const char * hc = getenv("LLAMA_HELPER_CPUS")) { // a user CPU mask (-C): the loader threads stay on those cores and their siblings, so the pages are first touched on their die
            cpu_set_t cs; CPU_ZERO(&cs);
            for (const char * p = hc; *p; ) {
                char * end = nullptr; const long a = strtol(p, &end, 10); if (end == p) { break; }
                long b = a; if (*end == '-') { p = end + 1; b = strtol(p, &end, 10); }
                for (long i = a; i <= b && i < CPU_SETSIZE; ++i) { CPU_SET((int) i, &cs); }
                p = *end == ',' ? end + 1 : end; if (end == p && *end != ',') { break; }
            }
            if (CPU_COUNT(&cs) > 0) { pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs); }
        }
#endif
        for (;;) {
            par_read t;
            {
                std::unique_lock<std::mutex> lk(pr_mtx);
                pr_cv.wait(lk, [&] { return pr_stop || !pr_q.empty(); });
                if (pr_q.empty()) { return; }
                t = pr_q.front();
                pr_q.pop_front();
            }
            if (t.dfd >= 0 && (((uintptr_t) t.dst - t.off) & (direct_align() - 1)) == 0) {
                const size_t a = direct_align(), beg = t.off & ~(a - 1), end = (t.off + t.n + a - 1) & ~(a - 1);
                const size_t total = end - beg, need = std::min(total, t.fsize - beg);
                if (async_read_range(t.dfd, (uint8_t *) t.dst - (t.off - beg), beg, total, need)) {
                    pr_direct_bytes += t.n;
                    if (t.left && t.left->fetch_sub(t.n) == t.n) { pin_later(t.base); }   // the buffer's last read: to the pin thread
                    continue;
                }
            }
            pr_buffered_bytes += t.n;
            for (const sr_piece & p : sr_pieces(t.n)) {   // blocks with gaps, then the gaps (llama-spaced-read-fork.h): no two neighbouring reads in a row
                size_t done = 0;
                while (done < p.n && !pr_fail) {
                    const ssize_t r = pread(t.fd, (char *) t.dst + p.off + done, p.n - done, (off_t) (t.off + p.off + done));
                    if (r < 0 && errno == EINTR) { continue; }
                    if (r <= 0) { pr_fail = true; break; }
                    done += (size_t) r;
                }
                if (pr_fail) { break; }
            }
            if (pin_budget > 0) { posix_fadvise(t.fd, (off_t) t.off, (off_t) t.n, POSIX_FADV_DONTNEED); }   // the pinned hybrid: the file copy must not compete with the pinned part; a plain --no-mmap load keeps its page cache for the next start
            if (!pr_fail && t.left && t.left->fetch_sub(t.n) == t.n) { pin_later(t.base); }
        }
    };
    auto pr_finish = [&]() {
        {
            std::lock_guard<std::mutex> lk(pr_mtx);
            pr_stop = true;
        }
        pr_cv.notify_all();
        for (auto & t : pr_threads) { t.join(); }
        pr_threads.clear();
        { std::lock_guard<std::mutex> lk(pin_mtx); pin_stop = true; }   // the pins running end, the queued ones stay deferred
        pin_cv.notify_all();
        for (auto & t : pin_th) { t.join(); }
        pin_th.clear();
        for (auto & kv : pr_dfd) { if (kv.second >= 0) { close(kv.second); } }
        pr_dfd.clear();
        if (pr_direct_bytes.load() || pr_buffered_bytes.load()) {
            LLAMA_LOG_WARN("%s: host weights read with O_DIRECT straight into place: %.1f GiB, buffered: %.1f GiB\n", __func__, pr_direct_bytes.load() / 1073741824.0, pr_buffered_bytes.load() / 1073741824.0);
        }
    };
    // the threads end on every way out of this function (cancelled loading, an exception)
    // a way out before the normal end (cancelled, an exception) drops what is still queued: the caller frees the buffers next, reading them all first only delays that
    struct pr_guard_t { std::function<void()> f; ~pr_guard_t() { f(); } } pr_guard{[&]() { { std::lock_guard<std::mutex> lk(pr_mtx); pr_q.clear(); } pr_finish(); }};
    for (int i = 0; pin_one && !pr_left.empty() && i < 2; ++i) {   // started after the guard, which ends them on every way out
        pin_th.emplace_back([&] {
            std::unique_lock<std::mutex> lk(pin_mtx);
            for (;;) {
                pin_cv.wait(lk, [&] { return pin_stop || !pin_q.empty(); });
                if (pin_stop) { return; }
                void * p = pin_q.front();
                pin_q.pop_front();
                lk.unlock();
                pin_one(p);
                llama_moe_host_pending_fork(p, false);   // read and pinned: the expert cache may upload from it (llama-moecache-fork.cpp)
                lk.lock();
            }
        });
    }
#endif
#if defined(_WIN32)
    // fork: Windows read pool: the host weights are read by a few threads, each tensor in 64 MiB chunks on the file's 64 MiB grid (as the Linux pool), every chunk by the overlapped
    // reader at the drive's stored shape (2-4 buffered readers reached 2.4-2.9 GB/s against 1.4 for one on the test laptop). LLAMA_LOAD_THREADS=1 keeps the read inside the tensor.
    struct win_job { int fd; char * dst; size_t beg, len, need; };
    // buffered fd -> (no-buffering fd, file size), for this load only: a program-wide table handed a later file with the same fd number (the draft model's) the
    // handle of an earlier one, and its weights were read from the wrong file (W10 2026-12-01: 1.5% of draft guesses accepted)
    struct win_fds_t { std::map<int, std::pair<int, size_t>> m; ~win_fds_t() { for (auto & x : m) { if (x.second.first >= 0) { _close(x.second.first); } } } } wdfd;
    std::deque<win_job> wq; std::mutex wmtx; std::condition_variable wcv; std::vector<std::thread> wth; bool wstop = false; std::atomic<bool> wfail{false};
    std::atomic<size_t> wpending{0};
    int n_win_threads = 3;
    if (const char * e = getenv("LLAMA_LOAD_THREADS")) { n_win_threads = std::max(1, atoi(e)); }
    auto win_worker = [&]() {
        for (;;) {
            win_job j;
            { std::unique_lock<std::mutex> lk(wmtx); wcv.wait(lk, [&] { return wstop || !wq.empty(); }); if (wq.empty()) { return; } j = wq.front(); wq.pop_front(); }
            if (!sr_read(j.fd, j.dst, j.beg, j.len, j.need)) { wfail = true; }
            wpending--;
        }
    };
    auto win_finish = [&]() {   // waits for every queued chunk, ends the threads
        while (wpending.load() > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
        { std::lock_guard<std::mutex> lk(wmtx); wstop = true; }
        wcv.notify_all();
        for (auto & t : wth) { t.join(); }
        wth.clear();
    };
    struct win_guard_t { std::function<void()> f; ~win_guard_t() { f(); } } win_guard{[&]() { { std::lock_guard<std::mutex> lk(wmtx); wq.clear(); wpending = 0; } win_finish(); }};
#endif
    auto progress_now = [&]() -> float {
#if defined(__linux__)
        return (float) (size_done - (pr_queued_bytes - pr_direct_bytes.load() - pr_buffered_bytes.load())) / size_data;
#else
        return (float) size_done / size_data;
#endif
    };

    // staging buffer for non-host buffers without async uploads, reused because a fresh allocation per tensor page faults on every load
    // allocated from the CPU buffer type, which uses vm_allocate on Apple platforms, so freeing it returns its pages to the OS right away
    ggml_backend_buffer_ptr read_buf;
    // fork: --moe hc-q8 / dense-type: a matrix the file holds as BF16 and the model quantized is converted at load. Two read buffers, reused
    // (fresh pages per tensor fault in on the reading thread): the next such tensor is read while the current one converts.
    const auto conv_wanted = [&](ggml_tensor * t) {
        const auto * w = get_weight(ggml_get_name(t));
        return w && t->type != GGML_TYPE_BF16 && w->tensor->type == GGML_TYPE_BF16 && ggml_is_quantized(t->type) && t->data;
    };
    std::vector<ggml_tensor *> conv_list;
    for (struct ggml_tensor * t : tensors) { if (conv_wanted(t)) { conv_list.push_back(t); } }
    llama_dense_cache_writer_fork dcw;   // fork (--moe dense-cache): the converted tensors also go to the cache file, in this order
    // the cache file holds each tensor in the model FILE's shape (the side-file check compares with it): a tensor the model reshapes on load (TENSOR_ALLOW_RESHAPE,
    // ERNIE 5.5 attn_output_a: file [4096, 8192], model [4096, 1024, 8]) was written in the model's shape and the next start refused the cache, 2026-11-30
    std::vector<ggml_tensor> dc_shape_copy(conv_list.size());
    std::vector<const ggml_tensor *> dc_file_shapes;
    for (size_t i = 0; i < conv_list.size(); ++i) {
        dc_shape_copy[i] = llama_dense_cache_file_shape_fork(*conv_list[i], get_tensor_meta(conv_list[i]->name));
        dc_file_shapes.push_back(&dc_shape_copy[i]);
    }
    if (!g_dense_cache_out.empty() && !conv_list.empty()) {
        size_t need = 0;
        for (const ggml_tensor * t : conv_list) { need += ggml_nbytes(t) + GGUF_DEFAULT_ALIGNMENT; }
        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::path(g_dense_cache_out).parent_path();
        std::filesystem::create_directories(dir, ec);
        const auto sp = std::filesystem::space(dir, ec);
        if (ec || sp.available < need + ((size_t) 4 << 30)) {   // never fill the disk: 4 GiB stay free beside it
            LLAMA_LOG_WARN("%s: dense cache: not written (%.2f GiB needed, %.2f GiB free in %s)\n", __func__, need / 1073741824.0, ec ? 0.0 : sp.available / 1073741824.0, dir.string().c_str());
        } else if (!dcw.begin(g_dense_cache_out, dc_file_shapes, llama_moe_get_opt("dense-cache-model"))) {
            LLAMA_LOG_WARN("%s: dense cache: cannot write %s\n", __func__, g_dense_cache_out.c_str());
        }
    }
    std::unique_ptr<ggml_bf16_t[]> conv_buf[2];
    size_t conv_cap[2] = { 0, 0 }, conv_next = 0;
    int    conv_slot = 0;
    ggml_tensor * conv_ahead = nullptr;   // already read into the other buffer
    const auto conv_load = [&](ggml_tensor * t, int slot) {   // only on this thread: the file handles are not shared
        const auto * w = get_weight(ggml_get_name(t));
        const size_t n = (size_t) ggml_nelements(t);
        if (conv_cap[slot] < n) { conv_cap[slot] = n; conv_buf[slot].reset(new ggml_bf16_t[n]); }   // not zero-filled: one thread spent ~15 s on that for ERNIE 5.5
        const auto & f = files.at(w->idx);
        f->seek(w->offs, SEEK_SET);
        f->read_raw(conv_buf[slot].get(), n*sizeof(ggml_bf16_t));
    };
    for (struct ggml_tensor * cur : tensors) {
        if (cur->data && llama_loader_noaccess_fork(cur->data)) { size_done += ggml_nbytes(cur); continue; }   // the RAM pool's: read from the file when asked (g_pool_nomap)
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        if (progress_callback) {
            if (!progress_callback(progress_now(), progress_callback_user_data)) {
                return false;
            }
        }

        size_t n_size = ggml_nbytes(cur);

        if (cur->type == GGML_TYPE_F32 && weight->tensor->type == GGML_TYPE_BF16 && cur->data) {   // fork: a BF16 vector (llama_bf16_vector_wanted_fork)
            std::vector<ggml_bf16_t> half((size_t) ggml_nelements(cur));
            std::vector<float>       full(half.size());
            const auto & f = files.at(weight->idx);
            f->seek(weight->offs, SEEK_SET);
            f->read_raw(half.data(), half.size()*sizeof(ggml_bf16_t));
            ggml_bf16_to_fp32_row(half.data(), full.data(), (int64_t) half.size());
            ggml_backend_tensor_set(cur, full.data(), 0, n_size);
            size_done += ggml_nbytes(weight->tensor);
            continue;
        }

        if (conv_wanted(cur)) {   // read, converted, set; none of the paths below
            const int64_t n_el = ggml_nelements(cur);
            while (conv_next < conv_list.size() && conv_list[conv_next] != cur) { ++conv_next; }
            if (conv_ahead == cur) { conv_slot ^= 1; } else { conv_load(cur, conv_slot); }
            const ggml_bf16_t * src = conv_buf[conv_slot].get();
            std::unique_ptr<uint8_t[]> q(new uint8_t[n_size]);
            {   // on every CPU thread, each through its own small F32 buffer: one thread took 37 s for ERNIE 5.5's 16.5 GiB (load 45 -> 82 s, 2026-11-29)
                const int64_t ne0 = cur->ne[0], n_rows = n_el / ne0, step = 32;
                const size_t  row_size = ggml_row_size(cur->type, ne0);
                const int64_t n_thr = llama_dense_threads_fork(std::thread::hardware_concurrency(), n_rows);
                std::vector<std::thread> th;
                struct join_all { std::vector<std::thread> & v; ~join_all() { for (auto & t : v) { if (t.joinable()) { t.join(); } } } } joined { th };   // a failed read-ahead throws
                for (int64_t k = 0; k < n_thr; ++k) {
                    th.emplace_back([&, k] {
                        const int64_t r0 = n_rows * k / n_thr, r1 = n_rows * (k + 1) / n_thr;
                        std::unique_ptr<float[]> f(new float[(size_t) (step*ne0)]);
                        for (int64_t r = r0; r < r1; r += step) {
                            const int64_t n = std::min<int64_t>(step, r1 - r);
                            ggml_bf16_to_fp32_row(src + r*ne0, f.get(), n*ne0);
                            ggml_quantize_chunk(cur->type, f.get(), q.get() + (size_t) r*row_size, 0, n, ne0, nullptr);
                        }
                    });
                }
                conv_ahead = nullptr;   // the next one is read on this thread while the workers convert this one
                if (conv_next + 1 < conv_list.size()) { conv_load(conv_list[conv_next + 1], conv_slot ^ 1); conv_ahead = conv_list[conv_next + 1]; }
            }
            ggml_backend_tensor_set(cur, q.get(), 0, n_size);
            if (dcw.ok && dcw.put(q.get(), n_size) && dcw.n_done == conv_list.size()) {
                const size_t nb = dcw.bytes;
                LLAMA_LOG_INFO("%s: dense cache %s: %zu converted tensors, %.2f GiB, %s\n", __func__, g_dense_cache_out.c_str(), conv_list.size(), nb / 1073741824.0,
                        dcw.finish() ? "written (the next start reads them, no conversion)" : "NOT written");
            }
            size_done += ggml_nbytes(weight->tensor);
            continue;
        }

        // fork: with a pin budget, tensors that already own pinned host memory are read by the pread pool, not copied from the mapping (the copy grew the page cache first and doubled the footprint)
        const bool pinned_read = use_mmap && !lazy.has(cur) && cur->data && cur->buffer && ggml_backend_buffer_is_host(cur->buffer) && !mappings.empty() && !(
            (uint8_t *) cur->data >= (uint8_t *) mappings.at(weight->idx)->addr() && (uint8_t *) cur->data < (uint8_t *) mappings.at(weight->idx)->addr() + mappings.at(weight->idx)->size());
        const bool from_mapping = (use_mmap || lazy.has(cur)) && !pinned_read;

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            uint8_t * place = data;
            for (const auto & buf : bufs) {
                const auto it = host_origin.find(buf);
                const uint8_t * base = it != host_origin.end() ? it->second : (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    if (it != host_origin.end()) { place = (uint8_t *) ggml_backend_buffer_get_base(buf) + (data - base); }
                    break;
                }
            }

            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, ggml_validate_row_data(cur->type, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            // fork: a lazy tensor the async load placed in the mapping before its reads (llama-model.cpp): nothing to copy, its range stays in use
            const bool placed = buf_mmap && cur->data == place && lazy.has(cur);
            if (buf_mmap && (cur->data == nullptr || placed)) {
                if (!placed) { ggml_backend_tensor_alloc(buf_mmap, cur, place); }

                // locking a lazy tensor would fault all of it in, which is what lazy avoids
                if (lmlocks && !lazy.has(cur)) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    lmlock->grow_to(weight->offs + n_size);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            const auto & file = files.at(weight->idx);

            if (ggml_backend_buffer_is_host(cur->buffer)) {
                if (cache_warm.count(cur->buffer)) {
                    size_done += n_size;
                    continue;
                }
#if defined(__linux__)
                if (par_load) {
                    constexpr size_t chunk = 64u << 20;
                    {
                        std::lock_guard<std::mutex> lk(pr_mtx);
                        const int dfd = phase_layout ? pr_direct(file->file_id()) : -1;
                        const size_t fsize = dfd >= 0 ? pr_fsize[file->file_id()] : 0;
                        const auto lit = pr_left.find(cur->buffer);
                        std::atomic<size_t> * left = lit == pr_left.end() ? nullptr : lit->second.get();
                        void * base = ggml_backend_buffer_get_base(cur->buffer);
                        for (size_t o = 0; o < n_size; ) {   // chunk edges on the file's 64 MiB grid (see par_read)
                            const size_t pos = (size_t) weight->offs + o, len = std::min((pos / chunk + 1) * chunk - pos, n_size - o);
                            pr_q.push_back({ file->file_id(), pos, (char *) cur->data + o, len, dfd, fsize, left, base });
                            o += len;
                        }
                    }
                    while (pr_threads.size() < n_load_threads) { pr_threads.emplace_back(pr_worker); }
                    pr_cv.notify_all();
                    size_done += n_size;
                    pr_queued_bytes += n_size;
                    continue;
                }
#endif
#if defined(_WIN32)
                // fork: Windows has no pool yet, but the universal reader (overlapped, the drive's stored depth/block) works inside one tensor: the experts are hundreds of MB each
                if (phase_layout) {
                    auto it = wdfd.m.find(file->file_id());
                    if (it == wdfd.m.end()) { const int d = open_direct_fd(file->file_id()); it = wdfd.m.emplace(file->file_id(), std::make_pair(d, d >= 0 ? file->size() : (size_t) 0)).first; }
                    const int wd = it->second.first;
                    if (wd >= 0) {
                        // only the whole sectors inside the tensor go to the direct reader; the two edges are read buffered, so no byte lands outside the tensor
                        size_t head = 0, body = 0;
                        sr_inner_range((size_t) weight->offs, n_size, direct_align(), &head, &body);
                        const size_t beg = (size_t) weight->offs + head, tail = n_size - head - body;
                        if (head > 0) { file->seek(weight->offs, SEEK_SET); file->read_raw(cur->data, head); }
                        if (tail > 0) { file->seek(beg + body, SEEK_SET); file->read_raw((char *) cur->data + head + body, tail); }
                        char * dst = (char *) cur->data + head;
                        bool done = body == 0;
                        if (!done && n_win_threads > 1 && !check_tensors) {
                            constexpr size_t chunk = 64u << 20;
                            {
                                std::lock_guard<std::mutex> lk(wmtx);
                                for (size_t o = 0; o < body; ) {
                                    const size_t pos = beg + o, cl = std::min((pos / chunk + 1) * chunk - pos, body - o);
                                    wq.push_back({ wd, dst + o, pos, cl, cl });
                                    wpending++;
                                    o += cl;
                                }
                            }
                            while ((int) wth.size() < n_win_threads) { wth.emplace_back(win_worker); }
                            wcv.notify_all();
                            done = true;
                        } else if (!done) {
                            done = sr_read(wd, dst, beg, body, body);
                        }
                        if (done) {
                            if (check_tensors) {
                                validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                                    return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                                }));
                            }
                            size_done += n_size;
                            continue;
                        }
                    }
                }
#endif
                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);
#if defined(__linux__)
                // the copy now lives in RAM: with a pin budget, drop the file's cached pages so the two don't compete for memory
                if (pin_budget > 0) { posix_fadvise(file->file_id(), weight->offs, n_size, POSIX_FADV_DONTNEED); }
#endif
                if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, ggml_validate_row_data(cur->type, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
#if defined(__linux__)
                    const int    sdfd   = stage_direct ? pr_direct(file->file_id()) : -1;   // see buffer_size
                    const size_t sfsize = sdfd >= 0 ? pr_fsize[file->file_id()] : 0;
                    if (sdfd >= 0) { alignment = direct_align(); }
#endif
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(buffer_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
#if defined(__linux__)
                        const size_t pos = aligned_offset + bytes_read;
                        if (sdfd < 0) {
                            file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);
                        } else if (!sr_read(sdfd, reinterpret_cast<char *>(ptr_dest_aligned), pos, read_size, std::min(read_size, sfsize - pos))) {
                            file->seek(pos, SEEK_SET);   // the buffered way; the aligned tail of the file's last tensor can pass its end
                            file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), std::min(read_size, file->size() - pos));
                        }
#else
                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);
#endif

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // with direct IO read the aligned range around the tensor and use the data inside it, so no bounce buffer is needed
#if defined(__linux__)
                    // fork: the universal reader here too (Vulkan and every GPU buffer without async uploads): O_DIRECT at the drive's depth into the staging buffer, not one buffered read
                    const int    vdfd   = use_direct_io ? -1 : pr_direct(file->file_id());
                    const size_t vfsize = vdfd >= 0 ? pr_fsize[file->file_id()] : 0;
#else
                    const int    vdfd   = -1;
                    const size_t vfsize = 0;
#endif
                    const size_t align          = vdfd >= 0 ? direct_align() : file->read_alignment();
                    const size_t aligned_offset = weight->offs & ~(align - 1);
                    const size_t pad            = weight->offs - aligned_offset;
                    const size_t read_size      = (pad + n_size + align - 1) & ~(align - 1);
                    const size_t buf_size       = read_size + align - 1;

                    // tensors come biggest-first: shrink the buffer when it gets too large, so peak memory stays close to one tensor
                    const size_t read_buf_size = read_buf ? ggml_backend_buffer_get_size(read_buf.get()) : 0;
                    if (!read_buf || read_buf_size < buf_size || read_buf_size > 2*buf_size) {
                        // free the old buffer first, so only one is alive
                        read_buf.reset();
                        read_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_size));
                        if (!read_buf) {
                            throw std::runtime_error(format("failed to allocate a %zu-byte staging buffer", buf_size));
                        }
                    }
                    uint8_t * read_dst = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(read_buf.get()), align);
                    if (vdfd < 0 || !sr_read(vdfd, (char *) read_dst, aligned_offset, read_size, std::min(read_size, vfsize - aligned_offset))) {
                        file->seek(aligned_offset, SEEK_SET);
                        file->read_raw_unsafe(read_dst, vdfd >= 0 ? std::min(read_size, file->size() - aligned_offset) : read_size);
                    }

                    const uint8_t * data = read_dst + pad;
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (check_tensors && !ggml_validate_row_data(cur->type, data, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        size_done += n_size;
    }

#if defined(_WIN32)
    win_finish();
    if (wfail) { throw std::runtime_error("failed to read tensor data from the model file"); }
#endif
#if defined(__linux__)
    while (progress_callback) {   // the reads run now: the bar moves with them and a cancel is honoured, as on the sequential path
        { std::lock_guard<std::mutex> lk(pr_mtx); if (pr_q.empty()) { break; } }
        if (!progress_callback(progress_now(), progress_callback_user_data)) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    pr_finish();
    if (pr_fail) {
        throw std::runtime_error("failed to read tensor data from the model file");
    }
#endif

    for (auto * b : cache_cold) { host_cache(2, b); } // the buffer is complete: make it a cache file

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
        // unmap offloaded tensors and metadata
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        n_bytes*8.0/n_elements);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, n_bytes*8.0/n_elements);
    }
}
