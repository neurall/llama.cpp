#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml-fork-api.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <set>
#include <string>
#include <utility>
#include <vector>


// set (value) or remove (nullptr) an environment variable: POSIX setenv / unsetenv, _putenv_s on Windows ("" removes)
static void test_setenv(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
}

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --quant-k                Check a q8_0 K cache (rotated and not) against f32 K (CPU only)\n");
    LOG("  --rot-decode             The same over single-token decodes after a prompt\n");
    LOG("  --rot-blocks             The same over a prompt of several query blocks\n");
    LOG("  --window-blocks          Sliding-window layers: a long pass in blocks of queries against short passes\n");
    LOG("  --token-ranges           Two GPUs: a prompt pass split by tokens over the cards against short passes\n");
    LOG("  --kv-file                One GPU: K/V of the sparse attention layers in a file against K/V on the card\n");
    LOG("  --matrix-parts           Two GPUs: an answer on the parts of every matrix against whole layers\n");
    LOG("  --matrix-parts-ram       the same with the weights of some layers in RAM: each card is sent its part of them (--moe dense-ram=cut)\n");
    LOG("  --rot-draft              The same over decode steps with rejected drafts\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// a CPU buffer type that is not host memory, e.g. experts read from a file on demand
// the base cannot be dereferenced, so a read through tensor->data crashes; the data is only accessible with set_tensor/get_tensor
static constexpr uintptr_t NON_HOST_BASE = 0x1000;

static uint8_t * non_host_data(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset) {
    return (uint8_t *) buffer->context + ((uintptr_t) tensor->data - NON_HOST_BASE) + offset;
}

static ggml_backend_buffer_type_t non_host_buffer_type() {
    static ggml_backend_buffer_i buffer_iface = {
        /* .free_buffer   = */ [](ggml_backend_buffer_t buffer) { free(buffer->context); },
        /* .get_base      = */ [](ggml_backend_buffer_t) { return (void *) NON_HOST_BASE; },
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
            memset(non_host_data(buffer, tensor, offset), value, size);
        },
        /* .set_tensor    = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
            memcpy(non_host_data(buffer, tensor, offset), data, size);
        },
        /* .get_tensor    = */ [](ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
            memcpy(data, non_host_data(buffer, tensor, offset), size);
        },
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ [](ggml_backend_buffer_t buffer, uint8_t value) { memset(buffer->context, value, buffer->size); },
        /* .reset         = */ nullptr,
        /* .set_tensor_n  = */ nullptr,
        /* .get_tensor_n  = */ nullptr,
        /* .cpy_tensor_n  = */ nullptr,
    };
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "NonHost"; },
            /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t buft, size_t size) {
                return ggml_backend_buffer_init(buft, buffer_iface, calloc(1, size), size);
            },
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return (size_t) 64; },
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
        /* .context = */ nullptr,
    };
    return &buft;
}

static bool supports_moe_cache(ggml_backend_dev_t dev) {
    ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * bank    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 128, 5);
    ggml_tensor * experts = ggml_view_3d(ctx.get(), bank, 192, 128, 4, bank->nb[1], bank->nb[2], 0);
    ggml_tensor * cur     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 2, 2);
    ggml_tensor * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 2);

    return ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx.get(), experts, cur, ids));
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_INKLING2_LOOP:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    bool one_latent_key = false;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_ERNIE5_5) {
        // fork: dense lead layer, then HCA (ratio 128) and MLA (ratio 0) layers, latent MoE
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE) {
        n_layer = 3; // with full_attention_interval 2 the last layer is linear, so its output crop is covered
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_AION) {
        n_head  = 6;
        n_layer = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_HY_V4_NEXT_DFLY
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        one_latent_key = true;
        n_head = 4; // fork: many query heads share the one latent key, as in the real models: with one head no CUDA kernel takes the 576 wide rows and the CPU ran them
        n_ff   = 192;
        if (arch == LLM_ARCH_GLM_LOOP) {
            n_layer = 5;
        }
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 2; // heads of 64: no card has a kernel for 32
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = one_latent_key ? 1 : n_head; // as the files of these models say
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_AION) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = arch == LLM_ARCH_AION
        ? 64
        : (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            // plamo2: the first layer is recurrent, like in the released models
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == (arch == LLM_ARCH_PLAMO2 ? 0u : 1u) ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            if (one_latent_key) { for (uint32_t & n : n_head_per_layer) { n = std::min(n, uint32_t(1)); } }
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_ERNIE5_5) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_ERNIE5_5) {
        // fork: the full (MLA) layers' cache row is [kv latent | rope], the HCA layers have their own head size (llama-gguf-compat-fork.h's layout)
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, uint32_t(128));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
    } else if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head);
    } else if (arch == LLM_ARCH_PLAMO2) {
        // no heads on the first layer, the head size comes from the metadata
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
    } else if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_HY_V4_NEXT_DFLY
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_ERNIE5_5) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    if (arch == LLM_ARCH_GLM_LOOP) {
        ms.add_kv(LLM_KV_LOOP_START, uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_END,   uint32_t(4));
        ms.add_kv(LLM_KV_LOOP_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>({1, 0, 1, 0, 0}));
    }
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0, 1, 1});
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                  32000.0f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_TYPE,               "yarn");
        ms.add_kv(LLM_KV_ROPE_SCALING_FACTOR,             16.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,       uint32_t(16));
    } else if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else if (arch == LLM_ARCH_QUARK) {
        // three local layers, then a global one
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({1, 1, 1, 0}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4) {
        // text-only hy_v4 files carry no sections, keep the normal rope path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({0, 0, 0, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(4));   // 16 of 128 in the published files: 2 of 96 no card has a kernel for, the CPU ran it
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_HY_V4_NEXT_DFLY) {
        // a draft layer for each sparse layer of the hy_v4_flash fixture, it attends to the MLA rows of that layer
        const std::vector<uint32_t> target_layers = {0, 2};
        GGML_ASSERT(n_layer == target_layers.size());
        ms.add_kv(LLM_KV_DFLY_SCHEMA_VERSION,           uint32_t(1));
        ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,             uint32_t(8));
        ms.add_kv(LLM_KV_DFLY_TARGET_KV_LAYERS,         target_layers);
        ms.add_kv(LLM_KV_DFLY_TARGET_INDEX_LAYERS,      target_layers);
        ms.add_kv(LLM_KV_DFLY_TARGET_INDEX_TOP_K,       uint32_t(131072)); // the top-k of the target fixture
        ms.add_kv(LLM_KV_DFLY_HIDDEN_CORRECTION_LENGTH, n_embd);
        ms.add_kv(LLM_KV_DFLY_HAS_CONFIDENCE_HEAD,      true);
        ms.add_kv(LLM_KV_DFLY_MTP_FUSION,               "slot0");
        ms.add_kv(LLM_KV_DFLY_ROPE_LAYOUT,              "norm_adjacent");
        ms.add_kv(LLM_KV_DFLY_SOURCE_MROPE_SECTIONS,    std::vector<uint32_t>({12, 10, 10}));
        ms.add_kv(LLM_KV_ATTENTION_CAUSAL,              true);
        // several query heads over the one latent KV head
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_TOKENIZER_MASK_ID,             n_vocab - 1);
    }

    if (arch == LLM_ARCH_LLAMA4) {
        // NoPE layer in the middle instead of the default "every 4th layer", to exercise loading and the K-shift path with a non-default pattern
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, std::vector<uint32_t>({1, 0, 1, 1}));
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_ERNIE5_5) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({128, 0, 128, 0}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,                  4.0f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,           25.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(arch == LLM_ARCH_MAMBA || arch == LLM_ARCH_JAMBA ? 16 : 128)); // as the published files of the first Mamba: another size has no kernel
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(std::random_device{}()) + "-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false, const float * tensor_split = nullptr) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;
    model_params.tensor_split = tensor_split;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0, const float moe_cache_cpu_share = 0.0f) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.moe_cache_cpu_share = moe_cache_cpu_share;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

// the archs whose test runs llama_encode (encoder-decoder or non-causal): the context keeps its default ubatch, a sequence fits in one
static bool arch_encodes(const llm_arch arch) {
    return arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
}

// some (fork): logits for the second half and two of three rows before it, never the first. With every row wanted the output rows are the numbers 0 to n - 1, and rows taken
// twice, or from the wrong place, look right: a perplexity of 18 million passed this test
static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false, bool some = false) {
    const auto wants = [&](uint32_t i) { return !some || i % 3 != 0 || i >= tokens.size() / 2; };
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, wants(pos));
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (!wants(i)) { continue; }
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret, ggml_backend_dev_t dev = nullptr) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            if (dev && i == i_embd_0 + 1) {
                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
                auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, i_embd_1 - i_embd_0);
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
                GGML_ASSERT(buf);
                ggml_backend_tensor_set(src, embd.data(), 0, ggml_nbytes(src));

                const int32_t n = i_embd_1 - i - 1;
                GGML_ASSERT(llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n + 2) < 0);
                const int32_t first = llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n);
                GGML_ASSERT(first == (int32_t) (i - bounds[c]));
                for (int32_t j = 0; j < n; ++j) {
                    const llama_pos p = i + j;
                    const llama_pos pos[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(batch.get(), first + j, pos);
                    llama_batch_ext_set_output_logits(batch.get(), first + j, true);
                }
                i += n - 1;
                continue;
            }
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref, const uint32_t n_draft_max = 2) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = std::max<uint32_t>(16, n_draft_max + 2); // fork: several long passes, those after the first leave the pending rows out (llama_rs_plain_pass_fork)
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        // fork: two long passes in a row after drafts: the first replays the pending tokens, the second has none
        const uint32_t n_long = 8;
        if (pos == n_tokens/2 + 3 - (n_tokens/2)%3 && pos + 2*n_long <= n_tokens) {
            for (int rep = 0; rep < 2; rep++, pos += n_long) {
                batch.clear();
                for (uint32_t i = 0; i < n_long; i++) {
                    batch.add(tokens[pos + i], pos + i, 0, true);
                }
                if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    throw std::runtime_error("failed to decode batch");
                }
                const float * logits_all = llama_get_logits(lctx.get());
                logits.insert(logits.end(), logits_all, logits_all + (size_t) n_long*n_vocab);
                ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + n_long)*n_vocab);
            }
            pos--;
            continue;
        }
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            return -1.0;   // fork: this memory takes no rows back; the server then gives it no drafts
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLEF2:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_ERNIE5_5:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_CLEF2 || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_KOLIBRI1) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        const llama_model_tensor_buft_override * experts; // where to keep the experts instead of the devices, see host_experts_test
        size_t                          moe_cache_size;
        float                           moe_cache_cpu_share;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, const llama_model_tensor_buft_override * experts = nullptr, size_t moe_cache_size = 0,
                float moe_cache_cpu_share = 0.0f)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), experts(experts), moe_cache_size(moe_cache_size),
              moe_cache_cpu_share(moe_cache_cpu_share) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    const llama_model_tensor_buft_override non_host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, non_host_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // room for all the experts that are used, so after the first tokens every lookup is a hit
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, no eviction", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 4096*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // fork: no "MoE cache, non-host" config: upstream's cache is off in the fork (build_moe_cache_slots), a context with such experts is refused
                GGML_UNUSED(non_host_experts_overrides);
                // each GPU caches the layers assigned to it, the budget is split between the GPUs
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024*devices_meta.size());
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) {
            continue;
        }

        const bool encode = arch_encodes(arch);
        // hy_v4 also runs as the VL text model, with rope sections and the IMROPE path
        struct arch_config { bool moe; bool vl; };
        std::vector<arch_config> configs = {{false, false}, {true, false}};
        if (arch == LLM_ARCH_HY_V4) {
            configs.push_back({true, true});
        }
        for (const auto & [moe, vl] : configs) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? (vl ? "MoE-VL" : "MoE") : "Dense";
            // the router picks the same experts for every token (see fill_exp_probs_b) and the layers share the MoE cache:
            // the experts of 3 MoE layers do not fit, so the cache fills and evicts
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, moe && host_experts_test(arch) ? 4 : 0);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            if (vl) {
                // sums to n_rot / 2, unequal so that a swapped section is caught
                const std::vector<uint32_t> sections = {12, 10, 10, 0};
                gguf_set_arr_data(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_DIMENSION_SECTIONS).c_str(), GGUF_TYPE_UINT32, sections.data(), sections.size());
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.experts;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty()) ||
                    (dc.experts == non_host_experts_overrides && !supports_moe_cache(dc.devs[0]));
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        if (arch == LLM_ARCH_GLM_LOOP) {
                            GGML_ASSERT(llama_model_n_layer(model_and_ctx_cpu.first.get()) == 7);
                            GGML_ASSERT(llama_model_n_layer_offload(model_and_ctx_cpu.first.get()) == 5);
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                if ((arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN3VL || arch == LLM_ARCH_GEMMA4) && dc.split_mode == LLAMA_SPLIT_MODE_LAYER) {
                                    for (bool mixed : {false, true}) {
                                        if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, mixed, logits_mixed, dc.devs[0]) != 0) {
                                            throw std::runtime_error("failed to decode tensor embeddings");
                                        }
                                        nmse_mixed = std::max(nmse_mixed, nmse(logits_chunks, logits_mixed));
                                    }
                                }
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        // fork: every architecture, with a model draft's few guesses and with the 16 of a copied text (a sliding window
                        // must keep the cells it reaches again when the guesses are taken back)
                        if (!encode && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            for (const uint32_t n_draft : { 2u, 16u }) {
                                const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev, n_draft);
                                const bool   must = arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_GLM_LOOP || arch == LLM_ARCH_NEMOCHONK;
                                if (!(nmse_rollback <= nmse_max) || (must && nmse_rollback < 0)) { // the model's own limit: without drafts it is as far off
                                    // the same steps without a draft: as far off, so the rejected drafts are not what moves the numbers
                                    LOG_ERR("%s: %u rejected drafts a step: nmse %.3e, the same steps without drafts %.3e\n", llm_arch_name(arch), n_draft, nmse_rollback,
                                            check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev, 0));
                                    if (test_ok) {
                                        status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                    }
                                    test_ok = false;
                                }
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) {
            continue;
        }
        const bool encode = arch_encodes(arch);
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the hidden states of the prefix depend on the absolute position:
            // hunyuan/maincoder apply q/k norm weights after RoPE
            // mistral-large4 SSMax is made constant via pos_invariant, so it uses the strict threshold
            const bool pos_dependent = arch == LLM_ARCH_HUNYUAN_MOE || arch == LLM_ARCH_HUNYUAN_DENSE || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// LLAMA4 reads the per-layer RoPE pattern from the GGUF: all-RoPE layouts (BOOL array as written by the converter,
// scalar UINT32 as written by llama-model-saver) must differ from the default "every 4th layer is NoPE", and the two encodings must agree
// fork: no architecture may size its compute graph by the context. Llama 4 reserved 64.5 GB for a 16384-token pass and a 67.5 GB host KV buffer at its
// 10M-token context, Clef-2 asked 27 GB for 324 tokens: each new architecture found a new place. The same 8-token graph is reserved at a small
// and a large context; the compute buffers may grow only by what attention needs per cell (the mask and, without flash attention, KQ), never by a tensor
// as wide as the hidden state per cell.
static size_t graph_compute_bytes(llama_context * lctx) {
    size_t b = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(lctx)) { b += mb.compute; }
    return b;
}

// fork: a quantized K cache, on the CPU: the logits with q8_0 K against f32 K, with the Hadamard rotation (the default for a quantized K whose head is a
// multiple of 64) and without it (LLAMA_ATTN_ROT_DISABLE). The rotation only spreads each row's values before rounding, so done right its error stays near
// the unrotated one; a step in the wrong order (v_mla multiplied into the still rotated output, Hy4 window layers) is an O(1) error. The bound
// is the unrotated error of the same model times kq_rot_ratio, plus the f32 run-to-run floor.
// The same rule over the paths where a cache stores its rows rotated (each a gate test of its own, so a failure names its path):
//   quant-k     one prompt pass
//   rot-decode  a prompt, then single-token decodes (the decode graph, built once and reused)
//   rot-blocks  a prompt of several query blocks in one ubatch (Inkling 2's relative-bias blocks; sliding-window layers in blocks of 64, --moe swa-block):
//               the blocks' outputs are joined before the one turn back (an Inkling 8 GB run aborted on the pair check here)
//   rot-draft   decode steps with 0 to 2 drafts that are rejected after each step (the draft rollback), compared on the token's logits
// A cache converted mid-request (kv-fit, the CUDA pool's kv-tail) is read by the same graphs as one built quantized (get_k_rot / get_v_rot, the same tag);
// its row conversion is test-kvrot-fork's and the kv-convert-check run list's. Every mode also fails an arch on a "rotation trace: graph N:" error line:
// the scheduler's pair check of each computed graph (ggml-rotpair-fork.h) logs it and goes on.
enum quant_k_mode { QK_PROMPT, QK_DECODE, QK_BLOCKS, QK_DRAFT };

static std::vector<float> quant_k_logits(quant_k_mode mode, llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode) {
    if (mode == QK_PROMPT || mode == QK_BLOCKS || encode) {
        return get_logits(model, lctx, tokens, encode);
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens = tokens.size(), n_prompt = n_tokens / 2, n_draft_max = 2;
    common_batch batch(lctx);
    for (uint32_t pos = 0; pos < n_prompt; pos++) {
        batch.add(tokens[pos], pos, 0, pos + 1 == n_prompt);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode the prompt");
    }
    std::vector<float> ret;
    for (uint32_t pos = n_prompt; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = mode == QK_DRAFT ? pos % (n_draft_max + 1) : 0;
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode a step");
        }
        const float * l = llama_get_logits_ith(lctx, 0);
        ret.insert(ret.end(), l, l + n_vocab);
        if (n_draft && !llama_memory_seq_rm(llama_get_memory(lctx), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }
    return ret;
}

extern "C" void llama_moe_set_opt(const char * key, const char * value);   // fork: --moe settings (llama-moestate-fork.cpp, exported)

static int test_quant_k(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, quant_k_mode mode = QK_PROMPT) {
    struct user_data_t { ggml_log_callback cb; void * ud; int verbosity; int n_rot_err; };
    user_data_t ud { nullptr, nullptr, verbosity, 0 };
    llama_log_get(&ud.cb, &ud.ud);
    llama_log_set([](ggml_log_level level, const char * text, void * p) {
        user_data_t * u = (user_data_t *) p;
        if (level == GGML_LOG_LEVEL_ERROR && strncmp(text, "rotation trace: graph ", 22) == 0) { u->n_rot_err++; }
        if (common_log_get_verbosity(level) <= u->verbosity) { u->cb(level, text, u->ud); }
    }, &ud);
    const char * mode_name = mode == QK_PROMPT ? "quant-k" : mode == QK_DECODE ? "rot-decode" : mode == QK_BLOCKS ? "rot-blocks" : "rot-draft";
    if (mode == QK_BLOCKS) { llama_moe_set_opt("swa-block", "64"); }   // read once per process: this mode runs alone

    // q8_0 rounds each value to 1/127 of its block's largest: a rotation that is undone right moves the error by about the ratio of block maxima.
    // Measured rotated / unrotated on the 147 archs with a q8_0 context: 0.25 (mistral-large4) to 2.04 (cohere_asr_v2), and 5.27 for olmo
    // (its clamped Q/K/V, the same before the rotation fixes): the bound is 1.5 times the largest measured. A rotation that is not undone is caught
    // by the scheduler's rotation pair check (its error line, counted below) before this ratio.
    const double kq_rot_ratio = 8.0;
    const std::vector<llama_token> tokens = get_tokens(mode == QK_BLOCKS ? 200 : mode == QK_PROMPT ? 64 : 48, 128, seed);
    int n_fail = 0, n_ok = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) { continue; }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) { continue; }
        const bool moe = moe_mandatory(arch);
        if (verbosity >= LOG_LEVEL_INFO) { LOG_INF("test_quant_k %s: arch %d ...\n", mode_name, (int) arch); }   // names the arch before an abort inside it
        ud.n_rot_err = 0;
        std::vector<float> l[3];   // f32 K, q8_0 K rotated, q8_0 K unrotated
        bool made = true;
        try {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            for (int k = 0; k < 3 && made; ++k) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 0; cp.n_threads = 4; cp.n_threads_batch = 4;
                if (!arch_encodes(arch)) { cp.n_ubatch = mode == QK_BLOCKS ? 256 : 64; }
                if (mode == QK_BLOCKS) { cp.n_batch = 256; }
                if (mode == QK_DRAFT) { cp.n_rs_seq = 2; }
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;   // an MLA cache reads V from the (quantized) K rows
                cp.type_k = k == 0 ? GGML_TYPE_F32 : GGML_TYPE_Q8_0;
                cp.type_v = cp.type_k;   // an MLA cache refuses a V type other than its K type (it reads V from the K rows)
                if (k == 2) { test_setenv("LLAMA_ATTN_ROT_DISABLE", "1"); }
                ud.verbosity = LOG_LEVEL_OUTPUT;
                llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                ud.verbosity = verbosity;
                if (k == 2) { test_setenv("LLAMA_ATTN_ROT_DISABLE", nullptr); }
                if (!lctx) { made = false; break; }
                l[k] = quant_k_logits(mode, model.get(), lctx.get(), tokens, arch_encodes(arch));
            }
        } catch (const std::exception &) {
            made = false;
        }
        if (!made) {   // an arch without a quantizable cache (recurrent, encoder) has nothing to test here; printed, so a refused context is seen, not skipped unseen
            if (verbosity >= LOG_LEVEL_INFO) { fprintf(stderr, "%s: %-16s no q8_0 context, not tested\n", __func__, llama_arch_name(arch)); }
            continue;
        }
        const double e_rot = nmse(l[0], l[1]), e_raw = nmse(l[0], l[2]);
        int n_nan[3] = { 0, 0, 0 };   // which run went non-finite, when one did (a NaN in the f32 run is not the rotation's)
        for (int k = 0; k < 3; ++k) { for (float x : l[k]) { n_nan[k] += !std::isfinite(x); } }
        if (n_nan[0] || n_nan[1] || n_nan[2]) {
            fprintf(stderr, "%s %s: %-16s non-finite logits: f32 %d, q8_0 rotated %d, q8_0 unrotated %d of %zu\n", __func__, mode_name, llama_arch_name(arch), n_nan[0], n_nan[1], n_nan[2], l[0].size());
        }
        if (e_rot == 0.0 && e_raw == 0.0) {   // both q8_0 contexts equal the f32 one: the cache kept its own type (ERNIE 5.5 stays f16), nothing quantized
            if (verbosity >= LOG_LEVEL_INFO) { fprintf(stderr, "%s: %-16s cache not quantized (kept its type), not tested\n", __func__, llama_arch_name(arch)); }
            continue;
        }
        const double limit = kq_rot_ratio * e_raw + 1e-6;
        const bool ok = std::isfinite(e_rot) && e_rot <= limit && ud.n_rot_err == 0;
        (ok ? n_ok : n_fail)++;
        if (!ok || verbosity >= LOG_LEVEL_INFO) {
            fprintf(stderr, "%s %s: %-16s q8_0 K: nmse rotated %.2e, unrotated %.2e (bound %.2e), rotation pair errors %d  %s\n", __func__, mode_name, llama_arch_name(arch),
                    e_rot, e_raw, limit, ud.n_rot_err, ok ? "ok" : "FAIL");
        }
    }
    fprintf(stderr, "%s %s: %d ok, %d failed\n", __func__, mode_name, n_ok, n_fail);
    return n_fail == 0 ? 0 : 1;
}

void llama_kv_block_last_fork(int64_t * read, int64_t * of);   // llama-graph.cpp
// fork: a long pass of a sliding-window layer attends in blocks of queries, each over the cells its window can reach (--moe swa-block, llama_kv_block_cells_fork):
// 1100 tokens in one pass, in blocks of 64, against the same tokens in passes of 64, which attend whole. The cells a block leaves out are masked for all its
// queries, so only the order of the float sums differs; a block that reads too few cells or a wrong part of the mask is an O(1) error. The architectures that
// keep their window in the raw cache of DeepSeek V4 (llama_model_deepseek4::graph::build_window_attention) must say that they cut their pass
static int test_window_blocks(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t { ggml_log_callback cb; void * ud; int verbosity; };
    user_data_t ud { nullptr, nullptr, verbosity };
    llama_log_get(&ud.cb, &ud.ud);
    llama_log_set([](ggml_log_level level, const char * text, void * p) {
        user_data_t * u = (user_data_t *) p;
        if (common_log_get_verbosity(level) <= u->verbosity) { u->cb(level, text, u->ud); }
    }, &ud);
    llama_moe_set_opt("swa-block", "64");   // read once per process: this mode runs alone

    const uint32_t n_long = 1100;
    const std::vector<llama_token> tokens = get_tokens(n_long, 128, seed);
    int n_fail = 0, n_ok = 0;
    std::string whole;   // the architectures whose window layers do not attend in blocks
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch) || arch_encodes(arch)) { continue; }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) { continue; }
        std::vector<float> l[2];   // passes of 64 tokens, one pass
        bool made = true, long_window = false;
        int64_t read = 0, of = 0;   // the long pass's last block read `read` of `of` cells; 0 of 0: no blocks
        const bool raw = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_ERNIE5_5;   // llama_model_n_swa says 0 for them, their window layers are there
        try {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch));
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            if (!raw && llama_model_n_swa(model.get()) <= 0) { continue; }
            long_window = llama_model_n_swa(model.get()) >= (int32_t) n_long;   // the window is longer than the pass: its last query sees every cell
            for (int k = 0; k < 2 && made; ++k) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 2048; cp.n_batch = n_long; cp.n_ubatch = k == 0 ? 64 : n_long; cp.n_threads = 4; cp.n_threads_batch = 4;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;   // the blocks are flash attention's
                llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                if (!lctx) { made = false; break; }
                llama_kv_block_last_fork(&read, &of);   // forget the context's reserve, whose blocks read all cells
                l[k] = get_logits(model.get(), lctx.get(), tokens, false, true);
                llama_kv_block_last_fork(&read, &of);
            }
        } catch (const std::exception &) {
            made = false;
        }
        if (!made) {
            if (raw) { n_fail++; }
            if (raw || verbosity >= LOG_LEVEL_INFO) { fprintf(stderr, "%s: %-16s no context%s\n", __func__, llama_arch_name(arch), raw ? "  FAIL" : ", not tested"); }
            continue;
        }
        const double e = nmse(l[0], l[1]);
        // these attend whole: another kind of window, or a graph without the blocks. Any other that does lost them (20 did, all said ok)
        static const std::set<std::string> no_blocks = { "llama4", "glm-loop", "dots3note", "lfm2", "lfm3", "quark", "moshi" };
        const bool ok = std::isfinite(e) && e <= 1e-6 && (of > 0 || no_blocks.count(llama_arch_name(arch))) && (of == 0 || read < of || long_window);   // the last window lies in the lowest cells
        (ok ? n_ok : n_fail)++;
        if (of == 0) { whole += std::string(" ") + llama_arch_name(arch); }
        if (!ok || raw || verbosity >= LOG_LEVEL_INFO) {
            fprintf(stderr, "%s: %-16s nmse %.2e, %s, the last block reads %lld of %lld cells  %s\n", __func__, llama_arch_name(arch), e, of ? "in blocks" : "whole", (long long) read, (long long) of, ok ? "ok" : "FAIL");
        }
    }
    llama_log_set(ud.cb, ud.ud);
    fprintf(stderr, "%s: %d ok, %d failed; not in blocks:%s\n", __func__, n_ok, n_fail, whole.empty() ? " none" : whole.c_str());
    return n_fail == 0 ? 0 : 1;
}

// fork: padding behind a prompt, as the text encoder of FLUX.2 reads it (llama_kv_hide_from_fork): a padding row sees the prompt and no other padding, so the row of
// the last one does not change with the first one. Without the hiding it does. The setting ends with its call. On the GPU when there is one
LLAMA_API void llama_kv_hide_from_fork(llama_memory_t mem, llama_pos from, llama_pos turned_as = -1);   // llama-kv-cache.cpp
static int test_kv_hide(const size_t seed, const float stdev) {
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN3, false);
    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, gpu ? std::vector<ggml_backend_dev_t>{ gpu } : std::vector<ggml_backend_dev_t>{});
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 64; cp.n_threads = 4; cp.n_threads_batch = 4;   // the prompt and its padding in two passes
    llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
    const uint32_t n_prompt = 40, n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    llama_memory_t mem = llama_get_memory(lctx.get());
    auto last = [&](llama_token first_pad, bool hide, llama_pos turned_as = -1, uint32_t n_all = 100) {
        std::vector<llama_token> tokens = get_tokens(n_prompt, 128, seed);
        tokens.resize(n_all, 7);
        tokens[n_prompt] = first_pad;
        llama_memory_seq_rm(mem, 0, -1, -1);
        llama_kv_hide_from_fork(mem, hide ? (llama_pos) n_prompt : -1, turned_as);
        decode_range(lctx.get(), tokens.data(), n_all, 0, 0, false);
        llama_kv_hide_from_fork(mem, -1);
        const float * lo = llama_get_logits_ith(lctx.get(), -1);
        return std::vector<float>(lo, lo + n_vocab);
    };
    const auto hidden = last(3, true), other = last(4, true), seen = last(3, false), seen_other = last(4, false), again = last(3, true);
    // padding that all turns as the row at place 1: each of its rows is alike, wherever it stands
    const auto at_one = last(3, true, 1), at_one_near = last(3, true, 1, 60);
    const bool one_place = nmse(at_one, at_one_near) <= 1e-9 && nmse(at_one, hidden) > 1e-7;
    fprintf(stderr, "%s: padding at one place, row 99 against row 59 nmse %.2e, against its own place %.2e  %s\n", __func__, nmse(at_one, at_one_near), nmse(at_one, hidden), one_place ? "ok" : "FAIL");
    const bool ok = one_place && nmse(hidden, other) <= 1e-9 && nmse(hidden, again) <= 1e-9 && nmse(seen, seen_other) > 1e-7 && nmse(hidden, seen) > 1e-7;
    fprintf(stderr, "%s: another first padding token changes the last row by nmse %.2e, not hidden by %.2e; hidden against not hidden %.2e, the setting used again %.2e  %s\n", __func__,
            nmse(hidden, other), nmse(seen, seen_other), nmse(hidden, seen), nmse(hidden, again), ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

uint64_t llama_kv_file_gathers_fork();   // llama-graph.cpp
// fork: K/V of the sparse attention layers in a file (--kv-offload-dir) against the same K/V on the card: a prompt in one pass, which reads the whole window, then
// single tokens, whose picked rows are gathered on the CPU. Every architecture whose memory keeps layers in the file, and each of them must have gathered. The
// indexer picks 16 cells here (the other modes pick all of them). One GPU, Linux or macOS, or it tests nothing
static int test_kv_file(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t { ggml_log_callback cb; void * ud; int verbosity; };
    user_data_t ud { nullptr, nullptr, verbosity };
    llama_log_get(&ud.cb, &ud.ud);
    llama_log_set([](ggml_log_level level, const char * text, void * p) {
        user_data_t * u = (user_data_t *) p;
        if (common_log_get_verbosity(level) <= u->verbosity) { u->cb(level, text, u->ud); }
    }, &ud);
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) {
        fprintf(stderr, "%s: no GPU: nothing tested\n", __func__);
        return 0;
    }
    const uint32_t n_prompt = 400, n_one = 24;
    const std::string dir = std::filesystem::temp_directory_path().string();
    const std::vector<llama_token> tokens = get_tokens(n_prompt + n_one, 128, seed);
    int n_fail = 0, n_ok = 0;
    std::string none;   // the architectures that keep no layer in the file
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch) || arch_encodes(arch)) { continue; }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) { continue; }
        // twice: with 256 of up to 424 cells picked, and with room for all. Where two cells score nearly alike rounding decides which is picked, and the numbers move by 1e-6 to
        // 1e-3 with nothing wrong: there the card against itself (the prompt in four passes) says how much. Without picks the numbers must agree
        double e[2] = {}, own = 0;
        uint64_t gathers = 0;
        std::string error;
        bool none_here = false;
        for (const bool all : { false, true }) {
        std::vector<float> l[3];   // K/V in the file, on the card, on the card with the prompt in four passes
        try {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch));
            gguf_set_val_u32(gguf_ctx.get(), LLM_KV(arch)(LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), all ? 512 : 256); // the kernel for wide heads takes cells by 256, the published files say 2048
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            for (int k = 0; k < 3; ++k) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 512; cp.n_batch = n_prompt; cp.n_ubatch = n_prompt; cp.n_threads = 4; cp.n_threads_batch = 4;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;   // the gather is flash attention's
                cp.kv_offload_dir  = k == 0 ? dir.c_str() : nullptr;
                llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                if (!lctx) { if (k >= 1) { error = "no context"; } break; }
                const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                const uint64_t g0 = llama_kv_file_gathers_fork();
                for (uint32_t a = 0, n = k == 2 ? n_prompt / 4 : n_prompt; a < n_prompt; a += n) { decode_range(lctx.get(), tokens.data() + a, n, a, 0, false); }
                for (uint32_t i = 0; i < n_one; ++i) {
                    decode_range(lctx.get(), tokens.data() + n_prompt + i, 1, n_prompt + i, 0, true);
                    const float * lo = llama_get_logits_ith(lctx.get(), -1);
                    l[k].insert(l[k].end(), lo, lo + n_vocab);
                }
                if (k == 0 && !all) { gathers = llama_kv_file_gathers_fork() - g0; }
            }
        } catch (const std::exception & e) {
            error = e.what();
        }
        if (l[0].empty() && error.empty()) { none_here = true; break; }
        e[all] = l[0].size() == l[1].size() && !l[0].empty() ? nmse(l[1], l[0]) : INFINITY;
        if (!all && l[2].size() == l[1].size()) { own = nmse(l[1], l[2]); }
        }
        if (none_here) { none += std::string(" ") + llama_arch_name(arch); continue; }
        // shortcut: Kimi K3.1 reads the whole window from the file for every token, as upstream does; gather its picked cells when someone runs it with the file
        const bool reads_all = arch == LLM_ARCH_KIMI_K31;
        const bool ok = error.empty() && std::isfinite(e[0]) && std::isfinite(e[1]) && e[0] <= std::max(1e-6, 10 * own) && e[1] <= 5e-6 && (gathers > 0 || reads_all);
        (ok ? n_ok : n_fail)++;
        fprintf(stderr, "%s: %-16s nmse %.2e (card against itself %.2e), without picks %.2e, %llu gathers built  %s%s\n", __func__, llama_arch_name(arch), e[0], own, e[1], (unsigned long long) gathers, ok ? "ok" : "FAIL ", error.c_str());
    }
    llama_log_set(ud.cb, ud.ud);
    if (verbosity >= LOG_LEVEL_INFO) { fprintf(stderr, "%s: no layer in the file:%s\n", __func__, none.c_str()); }
    fprintf(stderr, "%s: %d ok, %d failed\n", __func__, n_ok, n_fail);
    return n_fail == 0 && (n_ok > 0 || !arch_filter.empty()) ? 0 : 1;
}

// fork: does every kernel name all the memory it touches (ggml/src/ggml-cuda/touch-check-fork.h)? The plan that runs launches of a recorded graph side by side goes by those names.
// Measured for each launch of a prompt pass, a short pass and two single tokens, for every architecture. A file for the context parts the graph as a small card does
static std::atomic<int> g_launch_memory_bad{0};
static int test_launch_memory(const std::string & arch_filter, const size_t seed, const float stdev) {
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) {
        fprintf(stderr, "%s: no GPU: nothing tested\n", __func__);
        return 0;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (!strstr(text, "launch memory: ") && level != GGML_LOG_LEVEL_ERROR) { return; }
        if (strstr(text, "does not say so")) { g_launch_memory_bad++; }
        fputs(text, stderr);
    }, nullptr);
    const std::vector<llama_token> tokens = get_tokens(64, 128, seed);
    const std::string dir = std::filesystem::temp_directory_path().string();
    int n_ok = 0, n_fail = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch) || arch_encodes(arch)) { continue; }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) { continue; }
        for (const bool moe : { false, true }) {
            if (moe ? !moe_implemented(arch) : moe_mandatory(arch)) { continue; }
            const int was = g_launch_memory_bad;
            const int64_t t0 = ggml_time_ms();
            std::string error;
            try {
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
                llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
                for (const bool file : { false, true }) {
                    llama_context_params cp = llama_context_default_params();
                    cp.n_ctx = 128; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 4; cp.n_threads_batch = 4;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp.kv_offload_dir  = file ? dir.c_str() : nullptr;
                    llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                    if (!lctx) { if (!file) { error = "no context"; } break; }
                    decode_range(lctx.get(), tokens.data(), 40, 0, 0, false);
                    decode_range(lctx.get(), tokens.data() + 40, 3, 40, 0, true);
                    for (int i = 43; i < 47; i++) {   // one by one, warm-up, recorded, replayed
                        decode_range(lctx.get(), tokens.data() + i, 1, i, 0, true); }
                }
            } catch (const std::exception & e) { error = e.what(); }
            const int bad = g_launch_memory_bad - was;
            if (ggml_time_ms() - t0 > 10000) { fprintf(stderr, "%s: %s%s: %.0f s\n", __func__, llama_arch_name(arch), moe ? " (experts)" : "", (ggml_time_ms() - t0) / 1000.0); }
            (bad || (!error.empty() && error.find("kv_offload_dir") == std::string::npos) ? n_fail : n_ok)++;
            if (bad) { fprintf(stderr, "%s: %s%s: %d launches touch memory they do not name  FAIL\n", __func__, llama_arch_name(arch), moe ? " (experts)" : "", bad); }
            else if (!error.empty() && error.find("kv_offload_dir") == std::string::npos) { fprintf(stderr, "%s: %s%s: %s  FAIL\n", __func__, llama_arch_name(arch), moe ? " (experts)" : "", error.c_str()); }
        }
    }
    fprintf(stderr, "%s: %d ok, %d failed\n", __func__, n_ok, n_fail);
    return n_fail == 0 && n_ok > 0 ? 0 : 1;
}

// fork: a prompt pass cut into token ranges, one per card (--moe dense-split, the ds_plan loops of src/models): 1100 tokens in two split passes against the same
// tokens in passes of 48, which are not split. Every architecture whose graph has ranges (llm_arch_caps_fork), with its cache as f16 and as q8_0. The rows of a
// q8_0 cache are rotated, and a rotation belongs on the card of its range: DeepSeek V4 Flash's ran on the other card (right numbers, three times the
// time), so what crosses between the cards is counted too: q8_0 rows are half as large, so no more than with f16 may cross. Two GPUs or it tests nothing
int64_t  llama_ds_refused_fork();             // llama-graph.cpp
int64_t  llama_ds_graphs_fork();              // llama-graph.cpp
void     llama_ds_experts_fork(int64_t out[2]);   // llama-graph.cpp: layers whose planned shares run on several cards, on one
GGML_FORK_API void ggml_backend_sched_late_note_fork(bool on);                        // ggml-backend.cpp: results a card keeps back behind its own attention
GGML_FORK_API int  ggml_backend_sched_late_fork(const char ** names, int64_t out[3]);
GGML_FORK_API void ggml_xstage_stats_fork(uint64_t out[6], int reset);   // ggml-backend.cpp: [3] = bytes copied from card to card
double   llama_moe_link_gbs_fork(ggml_backend_dev_t d);   // llama-moecache-fork.cpp: measured once per process, no split without it
uint32_t llm_arch_caps_fork(llm_arch arch);   // llama-arch.cpp
static int test_token_ranges(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    std::string one_card;   // models with layers whose attention takes all tokens of the pass on one card
    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU && gpus.size() < 2) { gpus.push_back(ggml_backend_dev_get(i)); }
    }
    if (gpus.size() < 2) {
        fprintf(stderr, "%s: %zu GPUs, two are needed: nothing tested\n", __func__, gpus.size());
        return 0;
    }
    struct user_data_t { ggml_log_callback cb; void * ud; int verbosity; };
    user_data_t ud { nullptr, nullptr, verbosity };
    llama_log_get(&ud.cb, &ud.ud);
    llama_log_set([](ggml_log_level level, const char * text, void * p) {
        user_data_t * u = (user_data_t *) p;
        if (common_log_get_verbosity(level) <= u->verbosity) { u->cb(level, text, u->ud); }
    }, &ud);
    // read once per process: this mode runs alone. No pipeline (it overlaps whole passes over the cards), the copies in buffers of their own (there is no pool
    // without an expert cache), every pass from 64 tokens cut, always at the same place: 101 of 550 tokens for the helper leave the other card 449, whose last block
    // of 64 has one query (its mask is a single row cut out of a wider one: CUDA read it at the wrong place, zeros or NaN)
    for (const auto & kv : { std::make_pair("pipeline", "0"), std::make_pair("dense-split", "1"), std::make_pair("mirror-pool", "0"), std::make_pair("resident-exit", "0"),
                             std::make_pair("dense-split-min", "64"), std::make_pair("dense-split-share", "0.18364"), std::make_pair("swa-block", "64") }) { llama_moe_set_opt(kv.first, kv.second); }

    for (ggml_backend_dev_t d : gpus) { if (d) { llama_moe_link_gbs_fork(d); } }
    const uint32_t n_long = 1100;
    const std::vector<llama_token> tokens = get_tokens(n_long, 128, seed);
    int n_fail = 0, n_ok = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch) || arch_encodes(arch)) { continue; }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY || !(llm_arch_caps_fork(arch) & 1)) { continue; }
        double cross_f16 = 0;
        for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            std::vector<float> l[7];   // passes of 48 tokens, two split passes, the same with rollback states, then layer by layer with them, then behind 6 tokens a rollback kept (copying is on by default; Kimi K3.1 and GLM 5 ran whole with it)
            int64_t n[7] = { 0, 0, 0, 0, 0, 0, 0 }, n_walk = 0;   // graphs in ranges
            int64_t refused = 0;   // split passes built whole: Hy 4.1's reserved graphs were in ranges, every real pass was not
            int64_t x_shared = 0, x_lost = 0;   // layers whose experts the plan shares over the cards: built so, built on one card
            uint64_t xs[6] = {};
            int64_t read = 0, of = 0;  // the cells the last block of a split pass read (0 of 0: no blocks)
            int late = 0;   // results a card kept back behind its own attention: the other card waited for all of it
            int64_t att[3] = { 0, 0, 0 };   // the attentions of each card, the most queries of one: a whole pass = the other card stands still meanwhile
            std::string late_of;
            bool made = true;
            size_t n_vocab = 0;
            const bool has_experts = moe_mandatory(arch);
            try {
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, has_experts);
                llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, gpus);
                n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                for (int k = 0; k < 7 && made; ++k) {   // 5: as 1, with the rows an MTP draft reads from its target; 6: as 1, half of every layer's experts planned for the other card
                    llama_moe_set_opt("split-experts-share", k == 6 ? "0.5" : "-1");
                    int64_t x0[2] = { 0, 0 }, x1[2] = { 0, 0 };
                    llama_ds_experts_fork(x0);
                    llama_moe_set_opt("layer-major", k == 3 ? "1" : "0");   // an architecture it does not know stays in split passes: as arm 2
                    llama_context_params cp = llama_context_default_params();
                    cp.n_ctx = 2048; cp.n_batch = n_long; cp.n_ubatch = k == 0 ? 48 : n_long / 2; cp.n_threads = 4; cp.n_threads_batch = 4;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp.type_k = cp.type_v = type;
                    cp.n_rs_seq = k >= 2 && k < 5 ? 16 : 0;
                    llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                    if (!lctx) { made = false; break; }
                    if (k == 5) { llama_set_embeddings_nextn(lctx.get(), true, false); }
                    if (k < 2) { ggml_xstage_stats_fork(xs, 1); llama_kv_block_last_fork(&read, &of); }
                    ggml_backend_sched_late_note_fork(k == 1);
                    const int64_t n1 = llama_ds_graphs_fork(), f0 = llama_ds_refused_fork();
                    if (k == 4) {   // 10 tokens, the last 4 taken back: the first split pass replays the 6 kept ones. The second half's logits are compared
                        decode_range(lctx.get(), tokens.data(), 10, 0, 0, false);
                        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, 6, -1)) { continue; }
                        decode_range(lctx.get(), tokens.data() + 6, n_long - 6, 6, 0, true);
                        for (uint32_t i = n_long / 2; i < n_long; ++i) { const float * row = llama_get_logits_ith(lctx.get(), i - 6); l[k].insert(l[k].end(), row, row + n_vocab); }
                    } else {
                        l[k] = get_logits(model.get(), lctx.get(), tokens, false, true);
                    }
                    if (k == 3) { n_walk = llama_ds_graphs_fork() - n1; }
                    if (k == 1) { const char * nm = ""; late = ggml_backend_sched_late_fork(&nm, att); late_of = nm; }
                    ggml_backend_sched_late_note_fork(false);
                    if (k < 2) { ggml_xstage_stats_fork(xs, 1); llama_kv_block_last_fork(&read, &of); }
                    n[k] = llama_ds_graphs_fork() - n1;
                    if (k == 1) { refused = llama_ds_refused_fork() - f0; }
                    if (k == 6) { llama_ds_experts_fork(x1); x_shared = x1[0] - x0[0]; x_lost = x1[1] - x0[1]; }
                }
            } catch (const std::exception &) {
                made = false;
            }
            const double e_rs = made ? nmse(l[0], l[2]) : NAN, e_lm = made ? nmse(l[0], l[3]) : NAN;
            // one token's part of the squared error. A window or state handed over wrong spoils the few tokens behind a cut or a pass and hides in the mean: Qwen4's
            // first three tokens of each split pass read an overwritten window, 35 % of the error on one of 917 tokens at 6e-6 in all
            double one = 0;
            for (int k = 1; k < 7 && made; ++k) {
                const size_t row = n_vocab, off = l[0].size() - l[k].size();
                double all = 0, most = 0;
                for (size_t i = 0; i < l[k].size(); i += row) {
                    double e2 = 0;
                    for (size_t j = i; j < i + row; ++j) { const double d = l[k][j] - l[0][off + j]; e2 += d * d; }
                    all += e2; most = std::max(most, e2);
                }
                if (all > 0) { one = std::max(one, most / all); }
            }
            // 0: the memory takes no tokens back
            const double e_kept = made && !l[4].empty() ? nmse(std::vector<float>(l[0].end() - l[4].size(), l[0].end()), l[4]) : 0;
            const double e = made ? nmse(l[0], l[1]) : NAN, cross = xs[3] / 1048576.0;
            if (type == GGML_TYPE_F16) { cross_f16 = cross; }
            // these two test models have a part the ranges do not support (a classifier head, per-layer embeddings): their passes stay whole
            const bool none = arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_GEMMA4;
            // their window layers attend in blocks in a split pass too (MiMo V2.6's read every cell before a query there)
            const bool win = arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_ERNIE5_5;
            const double e_max = type == GGML_TYPE_F16 ? 1e-5 : 1e-4;
            // GLM 5.3 ran every prompt whole as soon as its draft was loaded: 593 against 1012 i/s. These four have no draft that reads such rows
            const bool no_mtp = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_ERNIE5_5 || arch == LLM_ARCH_HY_V4_FLASH;
            const double e_mtp = made ? nmse(l[0], l[5]) : NAN;
            const bool mtp_ok = std::isfinite(e_mtp) && e_mtp <= e_max && (no_mtp || n[5] == n[1]);
            if (!mtp_ok) { fprintf(stderr, "%s: %s: with the rows of an MTP draft: nmse %.2e, %lld graphs in ranges against %lld without\n", __func__, llama_arch_name(arch), e_mtp, (long long) n[5], (long long) n[1]); }
            // Hy 4.1, ERNIE 5.5 and Kimi K3.1 hand in their router's logits: their planned shares were dropped and the second card computed no expert, 0 ms beside a planned 52 %
            const double e_x = made ? nmse(l[0], l[6]) : NAN;
            const bool x_ok = std::isfinite(e_x) && e_x <= e_max && x_lost == 0 && (x_shared > 0 || n[6] == 0 || !has_experts);
            if (!x_ok) { fprintf(stderr, "%s: %s: half the experts planned for the other card: nmse %.2e, %lld layers computed on both cards, %lld on one\n", __func__, llama_arch_name(arch), e_x, (long long) x_shared, (long long) x_lost); }
            const bool ok = mtp_ok && x_ok && one <= 0.1 && std::isfinite(e) && e <= e_max && std::isfinite(e_rs) && e_rs <= e_max && n[2] == n[1] && std::isfinite(e_lm) && e_lm <= e_max && std::isfinite(e_kept) && e_kept <= e_max && (l[4].empty() || (n[4] > 0) == (n[1] > 0)) && n[0] == 0 && (none || (n[1] > 0 && refused == 0)) && (!win || (of > 0 && read < of)) && late == 0 &&
                cross <= cross_f16 + 0.25;   // the rotations' constants, 64 KiB each
            (ok ? n_ok : n_fail)++;
            if (n[1] > 0 && att[2] >= n_long / 2 && type == GGML_TYPE_F16) { one_card += std::string(one_card.empty() ? "" : " ") + llama_arch_name(arch); }
            if (refused > 0) { fprintf(stderr, "%s: %s: %lld passes planned as a split were built whole\n", __func__, llama_arch_name(arch), (long long) refused); }
            if (late > 0) { fprintf(stderr, "%s: %s: %d results wait behind the own attention of the card that made them: %s\n", __func__, llama_arch_name(arch), late, late_of.c_str()); }
            fprintf(stderr, "%s: %-16s %-4s cache: nmse %.2e, with rollback states %.2e (%lld graphs), layer by layer %.2e (%lld graphs), behind kept tokens %.2e (%lld graphs), one token at most %.0f %% of it, %lld graphs in ranges against %lld, %.1f MiB between the cards, the last block reads %lld of %lld cells, attention %lld + %lld of up to %lld tokens  %s\n", __func__,
                    llama_arch_name(arch), ggml_type_name(type), e, e_rs, (long long) n[2], e_lm, (long long) n_walk, e_kept, (long long) n[4], 100 * one, (long long) n[1], (long long) n[0], cross, (long long) read, (long long) of, (long long) att[0], (long long) att[1], (long long) att[2], ok ? "ok" : made ? "FAIL" : "FAIL: no context");
        }
    }
    llama_log_set(ud.cb, ud.ud);
    fprintf(stderr, "%s: %d ok, %d failed; a layer's attention whole on one card, the other waits: %s\n", __func__, n_ok, n_fail, one_card.empty() ? "none" : one_card.c_str());
    return n_fail == 0 ? 0 : 1;
}

// fork: an answer on the parts of every matrix, all cards at once (--moe split-by-pass, llama-matrix-split-fork.h), against whole layers: a prompt of 40 tokens, then 24 tokens
// one by one. Every architecture, dense and with experts. The expert cache's slot table was taken for the same on every card and led the cut into the experts' chain:
// "ggml op not implemented: MOE_BELL" with Qwen3.6 35B and Qwen4 35B, on two cards only. An architecture the split leaves whole is listed, not failed.
// Two GPUs or it tests nothing
bool matrix_split_on_fork(const void * key);   // llama-matrix-split-fork.cpp
static int g_ram_units_cut = 0;   // the attentions, feed-forwards and recurrent layers in RAM that the split says it cuts
static int test_matrix_parts(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const bool ram) {
    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU && gpus.size() < 2) { gpus.push_back(ggml_backend_dev_get(i)); }
    }
    if (gpus.size() < 2) {
        fprintf(stderr, "%s: %zu GPUs, two are needed: nothing tested\n", __func__, gpus.size());
        return 0;
    }
    struct user_data_t { ggml_log_callback cb; void * ud; int verbosity; };
    user_data_t ud { nullptr, nullptr, verbosity };
    llama_log_get(&ud.cb, &ud.ud);
    llama_log_set([](ggml_log_level level, const char * text, void * p) {
        user_data_t * u = (user_data_t *) p;
        if (const char * n = strstr(text, " MiB of them ("); n && strstr(text, "matrix split:")) { g_ram_units_cut = std::max(g_ram_units_cut, atoi(n + 14)); }
        if (common_log_get_verbosity(level) <= u->verbosity) { u->cb(level, text, u->ud); }
    }, &ud);
    const uint32_t n_prompt = 40, n_answer = 24;
    const std::vector<llama_token> tokens = get_tokens(n_prompt + n_answer, 128, seed);
    int n_fail = 0, n_ok = 0, n_case = 0;
    std::string whole;
    // ram: the cards hold layers 0 to 3 and 4 to 7; 0, 1, 4 and 5 are cut, 2 has no twin in RAM and goes whole to its card
    const llama_model_tensor_buft_override in_ram[2] = { { "^blk\\.(0|1|2|4|5)\\.", ggml_backend_dev_host_buffer_type(gpus[0]) }, { nullptr, nullptr } };
    // the layers' split is no share of a matrix: 34 and 31 layers of a 27B on two cards cut 3 % of the weights in RAM
    std::vector<float> uneven(llama_max_devices(), 0.0f);
    uneven[0] = 0.4f; uneven[1] = 0.6f;
    std::string uncut;
    llama_moe_set_opt("dense-ram", ram ? "cut" : "");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch) || arch_encodes(arch)) { continue; }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) { continue; }
        for (const bool moe : { false, true }) {
            if (moe ? !moe_implemented(arch) || ram : moe_mandatory(arch)) { continue; }
            // named before it runs: an op a card does not have aborts
            fprintf(stderr, "%s: %-16s %-5s ", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
            std::vector<float> l[2];   // whole layers, the matrices' parts
            g_ram_units_cut = 0;
            bool made = true, parts = false;
            llama_moe_set_opt("offload-dev", ggml_backend_dev_name(gpus[n_case++ % 2]));   // the context has this card first: either may have the faster link
            try {
                // a layer swaps its halves with one of its kind on the other card: eight layers, or what the model's own lists are made for
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, 8);
                const std::string ff = std::string(llama_arch_name(arch)) + ".feed_forward_length";
                if (const int64_t id = gguf_find_key(gguf_ctx.get(), ff.c_str()); id >= 0 && gguf_get_kv_type(gguf_ctx.get(), id) == GGUF_TYPE_UINT32 && gguf_get_val_u32(gguf_ctx.get(), id) % 256 != 0) {
                    gguf_set_val_u32(gguf_ctx.get(), ff.c_str(), 512);   // halves of a whole number of steps of 128 rows
                }
                llama_model_ptr model;
                try {
                    model = get_model(gguf_ctx.get(), nullptr, seed, stdev, gpus, LLAMA_SPLIT_MODE_LAYER, ram ? in_ram : nullptr, false, ram ? uneven.data() : nullptr);
                } catch (const std::exception &) {
                    gguf_ctx = get_gguf_ctx(arch, moe);
                    model    = get_model(gguf_ctx.get(), nullptr, seed, stdev, gpus, LLAMA_SPLIT_MODE_LAYER, ram ? in_ram : nullptr, false, ram ? uneven.data() : nullptr);
                }
                const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                for (int k = 0; k < 2 && made; ++k) {
                    llama_moe_set_opt("split-by-pass", k == 0 ? "0" : "1");
                    llama_context_params cp = llama_context_default_params();
                    cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 4; cp.n_threads_batch = 4;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                    if (!lctx) { made = false; break; }
                    common_batch batch(lctx.get());
                    for (uint32_t i = 0; i < n_prompt; ++i) { batch.add(tokens[i], i, 0, i + 1 == n_prompt); }
                    for (uint32_t i = n_prompt; ; ++i) {
                        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) { made = false; break; }
                        const float * row = llama_get_logits_ith(lctx.get(), -1);
                        l[k].insert(l[k].end(), row, row + n_vocab);
                        parts = parts || (k == 1 && matrix_split_on_fork(lctx.get()));
                        if (i == n_prompt + n_answer) { break; }
                        batch.clear();
                        batch.add(tokens[i], i, 0, true);
                    }
                }
            } catch (const std::exception &) {
                made = false;
            }
            llama_moe_set_opt("split-by-pass", "0");
            if (!made && l[0].empty()) { fprintf(stderr, "no context on whole layers either, not tested\n"); continue; }
            const double e = made ? nmse(l[0], l[1]) : NAN;
            const bool ok = std::isfinite(e) && e <= 1e-4;
            (ok ? n_ok : n_fail)++;
            if (ok && !parts) { whole += std::string(" ") + llama_arch_name(arch) + (moe ? "(MoE)" : ""); }
            if (ram && ok && parts && g_ram_units_cut == 0) { uncut += std::string(" ") + llama_arch_name(arch); }
            fprintf(stderr, "nmse %.2e, %s  %s\n", e, parts ? "on the parts" : "whole layers", ok ? "ok" : made ? "FAIL" : "FAIL: a call failed");
        }
    }
    llama_log_set(ud.cb, ud.ud);
    llama_moe_set_opt("dense-ram", "");
    fprintf(stderr, "%s: %d ok, %d failed; left whole:%s\n", __func__, n_ok, n_fail, whole.empty() ? " none" : whole.c_str());
    if (ram) { fprintf(stderr, "%s: nothing in RAM was cut for:%s\n", __func__, uncut.empty() ? " none" : uncut.c_str()); }
    return n_fail == 0 ? 0 : 1;
}

static int test_graph_size(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t { ggml_log_callback cb; void * ud; int verbosity; };
    user_data_t ud { nullptr, nullptr, verbosity };
    llama_log_get(&ud.cb, &ud.ud);
    llama_log_set([](ggml_log_level level, const char * text, void * p) {
        const user_data_t * u = (const user_data_t *) p;
        if (common_log_get_verbosity(level) <= u->verbosity) { u->cb(level, text, u->ud); }
    }, &ud);

    // growth per cell g(t) at two pass sizes: g = c + t * a, where a is attention's per-token-per-cell work (mask, KQ, a sparse indexer's scores: legit)
    // and c a part sized by the cells alone (a tensor as wide as the context): c must stay near 0
    const uint32_t t_lo = 8, t_hi = 32, c_small = 256, c_big = 8192;
    int n_fail = 0, n_ok = 0, n_skip = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) { continue; }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT || arch == LLM_ARCH_HY_V4_NEXT_DFLY) { continue; }
        for (bool moe : {false, true}) {
            if ((moe && !moe_implemented(arch)) || (!moe && moe_mandatory(arch))) { continue; }
            double g[2] = { 0, 0 };   // growth per cell at t_lo, t_hi
            bool made = true;
            int32_t n_embd = 1;
            try {
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
                llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
                n_embd = std::max<int32_t>(1, llama_model_n_embd(model.get()));
                const uint32_t toks[2] = { t_lo, t_hi }, cells[2] = { c_small, c_big };
                for (int ti = 0; ti < 2 && made; ++ti) {
                    size_t b[2] = { 0, 0 };
                    for (int k = 0; k < 2 && made; ++k) {
                        llama_context_params cp = llama_context_default_params();
                        cp.n_ctx = cells[k]; cp.n_batch = toks[ti]; cp.n_ubatch = toks[ti]; cp.n_seq_max = 1;
                        cp.n_threads = 4; cp.n_threads_batch = 4;
                        llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                        if (!lctx) { made = false; break; }
                        b[k] = graph_compute_bytes(lctx.get());
                    }
                    g[ti] = ((double) b[1] - (double) b[0]) / (c_big - c_small);
                }
            } catch (const std::exception &) {
                made = false;
            }
            const char * kind = moe ? "MoE" : "dense";
            // fork: a supported arch whose test model does not load is a failure, not a skip (ernie5_5 had no fixture and passed unseen)
            if (!made) { n_fail++; LOG_ERR("%s: %s (%s): no context (fixture keys missing?)  FAIL\n", __func__, llama_arch_name(arch), kind); continue; }
            const double a = (g[1] - g[0]) / (t_hi - t_lo), c = g[0] - t_lo * a;
            // a quarter of a hidden-state row per cell: the smallest context-wide tensor (f32 [n_embd, n_ctx]) is 4 * n_embd bytes a cell
            // known per-cell parts of an architecture's own graph (measured on these test models, rounded up by 5%): a value above its record fails
            // too, so a regression in a known architecture is caught as well as a new one
            static const std::map<llm_arch, std::pair<double, const char *>> known = {
                { LLM_ARCH_T5,          {  468, "without flash attention: the V cache copied transposed and the position bias over every cell" } },
                // shortcut: 1.1 KiB a cell of compute memory and a copy of it per loop layer and token; gather the picked cells instead when GLM-5.4 runs at long contexts
                { LLM_ARCH_GLM_LOOP,    { 2485, "the loop's second visit joins the first visit's K of every cell with its own window for one softmax" } },
            };
            const auto kn = known.find(arch);
            const double limit = kn != known.end() ? kn->second.first : (double) n_embd;
            if (kn != known.end() && c > (double) n_embd && c <= limit && verbosity >= LOG_LEVEL_INFO) {
                fprintf(stderr, "%s: %s (%s): %.0f B a cell alone, recorded: %s\n", __func__, llama_arch_name(arch), kind, c, kn->second.second);
            }
            const bool ok = c <= limit;
            (ok ? n_ok : n_fail)++;
            if (!ok) {   // name the nodes with a dimension as wide as the context (at c_big cells, >= c_big / 4: pooled cells too), largest first
                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
                llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = c_big; cp.n_batch = t_lo; cp.n_ubatch = t_lo; cp.n_seq_max = 1; cp.n_threads = 4; cp.n_threads_batch = 4;
                llama_context_ptr lctx(llama_init_from_model(model.get(), cp));
                ggml_cgraph * gf = lctx ? llama_graph_reserve(lctx.get(), t_lo, 1, t_lo) : nullptr;
                std::vector<std::pair<size_t, std::string>> wide;
                for (int k = 0; gf && k < ggml_graph_n_nodes(gf); ++k) {
                    ggml_tensor * t = ggml_graph_node(gf, k);
                    if (t->view_src != nullptr) { continue; }
                    bool w = false;
                    for (int d = 0; d < GGML_MAX_DIMS; ++d) { w = w || t->ne[d] >= (int64_t) c_big / 4; }
                    if (w) { wide.push_back({ ggml_nbytes(t), string_format("%s %s [%lld,%lld,%lld,%lld]", t->name, ggml_op_desc(t), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]) }); }
                }
                std::sort(wide.rbegin(), wide.rend());
                for (size_t k = 0; k < std::min<size_t>(6, wide.size()); ++k) { fprintf(stderr, "%s:     %s %.1f KiB\n", __func__, wide[k].second.c_str(), wide[k].first / 1024.0); }
            }
            if (!ok || verbosity >= LOG_LEVEL_INFO) {
                fprintf(stderr, "%s: %-20s %-5s grows %.0f / %.0f B a cell at %u / %u tokens: %.1f B a token a cell, %.0f B a cell alone (limit %.0f)  %s\n", __func__,
                        llama_arch_name(arch), kind, g[0], g[1], t_lo, t_hi, a, c, limit, ok ? "OK" : "FAIL: a graph tensor is sized by the context");
            }
        }
    }
    llama_log_set(ud.cb, ud.ud);
    fprintf(stderr, "%s: %d ok, %d failed, %d skipped\n", __func__, n_ok, n_fail, n_skip);
    return n_fail == 0 ? 0 : 1;
}

static int test_llama4_rope_pattern(const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(16, 128, seed);
    const std::string key = llama_arch_kv_name(LLM_ARCH_LLAMA4, LLM_KV_ATTENTION_ROPE_PATTERN);

    auto run = [&](const char * name, const std::function<void(gguf_context *)> & set_pattern) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA4, true);
        gguf_remove_key(gguf_ctx.get(), key.c_str());
        set_pattern(gguf_ctx.get());
        auto mc = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        std::vector<float> logits = get_logits(mc.first.get(), mc.second.get(), tokens);
        LOG_INF("%s: %s\n", __func__, name);
        return logits;
    };

    const uint8_t all_rope[4] = {1, 1, 1, 1};
    const std::vector<float> l_default = run("default", [](gguf_context *) {});
    const std::vector<float> l_bool    = run("BOOL array 1,1,1,1", [&](gguf_context * g) {
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_BOOL, all_rope, 4);
    });
    const std::vector<float> l_u32     = run("UINT32 scalar 1", [&](gguf_context * g) {
        gguf_set_val_u32(g, key.c_str(), 1);
    });
    const std::vector<float> l_mixed   = run("UINT32 array 1,0,1,1", [&](gguf_context * g) {
        const uint32_t v[4] = {1, 0, 1, 1};
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, v, 4);
    });

    const double nmse_enc     = nmse(l_bool, l_u32);
    const double nmse_default = nmse(l_default, l_bool);
    const double nmse_mixed   = nmse(l_mixed, l_bool);
    LOG("llama4 rope_pattern: nmse(BOOL, scalar) = %.2e, nmse(default, all-RoPE) = %.2e, nmse(1,0,1,1, all-RoPE) = %.2e\n",
        nmse_enc, nmse_default, nmse_mixed);

    size_t n_failed = 0;
    if (!(nmse_enc < 1e-10)) {
        LOG("FAIL: BOOL array and scalar UINT32 all-RoPE patterns disagree\n");
        n_failed++;
    }
    if (!(nmse_default > 1e-6)) {
        LOG("FAIL: all-RoPE pattern behaves like the default pattern (rope_pattern ignored?)\n");
        n_failed++;
    }
    if (!(nmse_mixed > 1e-6)) {
        LOG("FAIL: pattern 1,0,1,1 behaves like all-RoPE\n");
        n_failed++;
    }
    LOG(n_failed == 0 ? "Summary: llama4 rope_pattern test passed\n" : "Summary: llama4 rope_pattern test failed\n");

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// hy_v4_next_dfly has no KV cache: its block attends to the MLA rows of an hy_v4_flash target and starts from the
// hidden state of the last accepted token. Two sequences hold the same tokens, sequence 0 also decodes tokens that
// it then rejects. While the whole sequence is visible their proposals must match, and must not depend on the batch
// that decoded the last token. Above the top-k of the indexer the pool scores of the fixture tie and each selection
// breaks the tie in its own way: the rows that the target exports have to belong to the sequence, the proposals
// can differ. With h_all the target keeps the hidden state of every token, not only of its outputs.
// With v2 the draft is a DFly2.1 one.
static int test_hy_v4_flash_dfly(
        const size_t seed, const float stdev, const int verbosity, const char * target_backend, const bool h_all, const bool v2) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const uint32_t n_vocab  = 128;
    const uint32_t top_k    = 16;
    const int32_t  n_draft  = 5;
    const int32_t  n_accept = 2;

    std::vector<ggml_backend_dev_t> devs;
    if (target_backend != nullptr) {
        devs.push_back(ggml_backend_dev_by_name(target_backend));
    }

    // with a small top-k the indexer selects the rows of the block after a few tokens
    gguf_context_ptr gguf_tgt = get_gguf_ctx(LLM_ARCH_HY_V4_FLASH, true);
    gguf_context_ptr gguf_dft = get_gguf_ctx(LLM_ARCH_HY_V4_NEXT_DFLY, false);
    gguf_set_val_u32(gguf_tgt.get(), llama_arch_kv_name(LLM_ARCH_HY_V4_FLASH,     LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), top_k);
    gguf_set_val_u32(gguf_dft.get(), llama_arch_kv_name(LLM_ARCH_HY_V4_NEXT_DFLY, LLM_KV_DFLY_TARGET_INDEX_TOP_K).c_str(), top_k);
    if (v2) {
        gguf_set_val_u32(gguf_dft.get(), llama_arch_kv_name(LLM_ARCH_HY_V4_NEXT_DFLY, LLM_KV_DFLY_SCHEMA_VERSION).c_str(),        2);
        gguf_set_val_str(gguf_dft.get(), llama_arch_kv_name(LLM_ARCH_HY_V4_NEXT_DFLY, LLM_KV_DFLY_MTP_FUSION).c_str(),            "fuse012");
        gguf_set_val_u32(gguf_dft.get(), llama_arch_kv_name(LLM_ARCH_HY_V4_NEXT_DFLY, LLM_KV_DFLY_LOGIT_CORRECTION_RANK).c_str(), 32);
    }

    llama_model_ptr model_tgt = get_model(gguf_tgt.get(), nullptr, seed, stdev, devs);
    llama_model_ptr model_dft = get_model(gguf_dft.get(), nullptr, seed, stdev, devs);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_seq_max       = 2;
    ctx_params.kv_unified      = true;

    // the draft is freed first, it detaches from its target
    llama_context_ptr ctx_ref(llama_init_from_model(model_tgt.get(), ctx_params));
    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), ctx_params));
    ctx_params.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx_dft(ctx_tgt ? llama_init_from_model(model_dft.get(), ctx_params) : nullptr);
    if (!ctx_ref || !ctx_tgt || !ctx_dft) {
        throw std::runtime_error("failed to create llama context");
    }
    if (h_all) {
        llama_set_embeddings_nextn(ctx_ref.get(), true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_tgt.get(), true, /*masked*/ false);
    }

    const std::vector<llama_token> tokens = get_tokens(64, n_vocab, seed);

    // the sequences hold the same n_past tokens
    llama_pos n_past = 0;

    size_t n_failed = 0;
    auto check = [&](bool ok, const char * what) {
        if (!ok) {
            LOG("FAIL: %s, %d tokens in the sequences\n", what, n_past);
            n_failed++;
        }
    };

    // the next n0 tokens go to sequence 0, the next n1 to sequence 1
    // a prompt outputs its first and last token, a block that the target verifies outputs every token
    auto decode = [&](llama_context * lctx, int32_t n0, int32_t n1, bool verify = false) {
        common_batch batch(lctx);
        for (llama_seq_id seq_id = 0; seq_id < 2; seq_id++) {
            const int32_t n = seq_id == 0 ? n0 : n1;
            for (int32_t i = 0; i < n; i++) {
                batch.add(tokens[n_past + i], n_past + i, seq_id, verify || i == 0 || i == n - 1);
            }
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
    };

    // drops the tokens of the sequence from n_past on
    auto rollback = [&](llama_seq_id seq_id) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), seq_id, n_past, -1)) {
            throw std::runtime_error("failed to remove tokens");
        }
    };

    // a block for each sequence, shift moves its start off the end of the sequence
    std::vector<llama_dfly_request> requests;
    auto draft = [&](llama_pos shift = 0) {
        requests = {
            { 0, tokens[n_past], n_past + shift, {}, {} },
            { 1, tokens[n_past], n_past + shift, {}, {} },
        };
        return llama_dfly_draft(ctx_dft.get(), requests, n_draft);
    };

    // a constant token can win every position of the fixture, the confidence follows the state of the block
    // on a device the last bits of a result depend on where the rows of its sequence are in the batch
    const float conf_eps = target_backend == nullptr ? 5e-6f : 2e-4f;
    auto same = [&](const llama_dfly_request & a, const llama_dfly_request & b) {
        if (a.tokens != b.tokens) {
            return false;
        }
        for (size_t i = 0; i < a.confidence.size(); i++) {
            if (std::fabs(a.confidence[i] - b.confidence[i]) > conf_eps) {
                return false;
            }
        }
        return true;
    };

    auto proposed = [&]() {
        for (const auto & r : requests) {
            if (r.tokens.size() != (size_t) n_draft || r.confidence.size() != (size_t) n_draft) {
                return false;
            }
            for (int32_t i = 0; i < n_draft; i++) {
                if (r.tokens[i] < 0 || r.tokens[i] >= (llama_token) n_vocab || !(r.confidence[i] >= 0.0f && r.confidence[i] <= 1.0f)) {
                    return false;
                }
            }
        }
        // see above
        return n_past > (llama_pos) top_k || same(requests[0], requests[1]);
    };
    auto proposed_none = [&]() {
        return requests[0].tokens.empty() && requests[1].tokens.empty();
    };

    // sequences of 13 and 16 tokens are visible in full, from 17 on the indexer selects
    for (const int32_t n_prompt : { 13, 1, 21 }) {
        if (n_past == 0) {
            // the rows that the target exports for the draft do not change its logits
            decode(ctx_ref.get(), n_prompt, n_prompt);
            decode(ctx_tgt.get(), n_prompt, n_prompt);
            const float * l_ref = llama_get_logits_ith(ctx_ref.get(), n_prompt - 1);
            const float * l_tgt = llama_get_logits_ith(ctx_tgt.get(), n_prompt - 1);
            const double err = nmse(std::vector<float>(l_ref, l_ref + n_vocab), std::vector<float>(l_tgt, l_tgt + n_vocab));
            check(err < 1e-10, "the target logits change with a draft attached");
        } else {
            decode(ctx_tgt.get(), n_prompt, n_prompt);
        }
        n_past += n_prompt;

        check(draft() && proposed(),      "no or different proposals after the prompt");
        const llama_dfly_request expected = requests[0];
        check(draft() && proposed_none(), "proposals without new target rows");

        // the last token again, in a batch of its own: the same state comes from other rows
        n_past -= 1;
        rollback(0);
        rollback(1);
        decode(ctx_tgt.get(), 1, 1);
        n_past += 1;
        check(draft() && proposed() && (n_past > (llama_pos) top_k || same(requests[0], expected)),
              "the proposals depend on the batch of the last token");

        // sequence 0 verifies a whole block and keeps a part of it, sequence 1 decodes only that part
        decode(ctx_tgt.get(), 1 + n_draft, 1 + n_accept, true);
        n_past += 1 + n_accept;
        rollback(0);

        check(draft() && proposed(), "no or different proposals after the rollback");
    }

    // a block has to start right after the last token of its sequence
    decode(ctx_tgt.get(), 1, 1);
    n_past += 1;
    check(draft(1) && proposed_none(), "proposals for a block that does not follow its sequence");

    // one position of the block belongs to the token that it starts from
    decode(ctx_tgt.get(), 1, 1);
    n_past += 1;
    requests = { { 0, tokens[n_past], n_past, {}, {} } };
    check(!llama_dfly_draft(ctx_dft.get(), requests, 8), "more proposals than the block holds");

    LOG("Summary: hy_v4_next_dfly schema %d test %s (hidden state of %s)\n", v2 ? 2 : 1, n_failed == 0 ? "passed" : "failed", h_all ? "all tokens" : "the outputs");

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool graph_size = false;
    bool launch_memory = false;   // fork: every kernel against the memory it names (test_launch_memory)
    bool kv_file = false;         // fork: K/V of the sparse layers in a file against K/V on the card (test_kv_file)
    bool window_blocks = false;   // fork: a long pass in blocks of queries vs short passes (test_window_blocks)
    bool matrix_parts_ram = false;
    bool matrix_parts  = false;   // fork: an answer on every matrix's parts over two cards vs whole layers (test_matrix_parts)
    bool token_ranges  = false;   // fork: a pass split by tokens over two cards vs short passes (test_token_ranges)
    bool quant_k    = false;   // fork: quantized K cache vs f32 K (test_quant_k)
    quant_k_mode qk_mode = QK_PROMPT;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--graph-size") == 0) {
            graph_size = true;
        } else if (strcmp(argv[i], "--window-blocks") == 0) {
            window_blocks = true;
        } else if (strcmp(argv[i], "--kv-file") == 0) {
            kv_file = true;
        } else if (strcmp(argv[i], "--launch-memory") == 0) {
            launch_memory = true;
#ifdef _WIN32
            _putenv_s("GGML_CUDA_TOUCH_CHECK", "1");
#else
            setenv("GGML_CUDA_TOUCH_CHECK", "1", 0);   // 2 = notes cut to the first node: the test must fail
#endif
        } else if (strcmp(argv[i], "--matrix-parts") == 0 || strcmp(argv[i], "--matrix-parts-ram") == 0) {
            matrix_parts     = true;
            matrix_parts_ram = strcmp(argv[i], "--matrix-parts-ram") == 0;
        } else if (strcmp(argv[i], "--token-ranges") == 0) {
            token_ranges = true;
        } else if (strcmp(argv[i], "--quant-k") == 0) {
            quant_k = true;
        } else if (strcmp(argv[i], "--rot-decode") == 0 || strcmp(argv[i], "--rot-blocks") == 0 || strcmp(argv[i], "--rot-draft") == 0) {
            quant_k = true;
            qk_mode = strcmp(argv[i], "--rot-decode") == 0 ? QK_DECODE : strcmp(argv[i], "--rot-blocks") == 0 ? QK_BLOCKS : QK_DRAFT;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (graph_size) {
            return test_graph_size(arch_filter, seed, stdev, verbosity);
        }
        if (matrix_parts) {
            return test_matrix_parts(arch_filter, seed, stdev, verbosity, matrix_parts_ram);
        }
        if (token_ranges) {
            return test_token_ranges(arch_filter, seed, stdev, verbosity);
        }
        if (window_blocks) {
            return test_window_blocks(arch_filter, seed, stdev, verbosity);
        }
        if (launch_memory) { return test_launch_memory(arch_filter, seed, stdev); }
        if (kv_file) {
            return test_kv_hide(seed, stdev) | test_kv_file(arch_filter, seed, stdev, verbosity);
        }
        if (quant_k) {
            return test_quant_k(arch_filter, seed, stdev, verbosity, qk_mode);
        }
        int ret = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        if (ret == 0 && arch_matches(arch_filter, LLM_ARCH_LLAMA4) && target_backend == nullptr) {
            ret = test_llama4_rope_pattern(seed, stdev, verbosity);
        }
        for (const bool v2 : { false, true }) {
            for (const bool h_all : { false, true }) {
                if (ret == 0 && arch_matches(arch_filter, LLM_ARCH_HY_V4_NEXT_DFLY)) {
                    ret = test_hy_v4_flash_dfly(seed, stdev, verbosity, target_backend, h_all, v2);
                }
            }
        }
        return ret;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
