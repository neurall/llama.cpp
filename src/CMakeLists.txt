llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-kv-cache-kpool.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-idx-iswa.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-moecache-fork.cpp
    llama-belldots-avx2-fork.cpp
    llama-belldots-avx2-unrolled-fork.cpp
    llama-belldots-avx512-fork.cpp
    llama-belllut-avx512-fork.cpp
    llama-gpu-probe-fork.cpp
    llama-dsplit-fork.cpp
    llama-matrix-split-fork.cpp
    llama-moestate-fork.cpp
    llama-devpick-fork.cpp
    llama-rowread-fork.cpp
    llama-nextlayer-pred-fork.cpp
    llama-qwen2-merges-fork.cpp
    llama-tokenizer-json-fork.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

# fork: the bell pool's own dot kernels are built with AVX2, FMA and F16C on x86 whatever the library targets; the code asks the CPU before it hands them out
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    if (MSVC)
        set_source_files_properties(llama-belldots-avx2-fork.cpp llama-belldots-avx2-unrolled-fork.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(llama-belldots-avx512-fork.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")   # no VNNI switch in cl: the file's own check leaves its kernels out
        set_source_files_properties(llama-belllut-avx512-fork.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")    # the same: no VBMI or VNNI macro, no kernel
    else()
        set_source_files_properties(llama-belldots-avx2-fork.cpp llama-belldots-avx2-unrolled-fork.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
        set_source_files_properties(llama-belldots-avx512-fork.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx2;-mfma;-mf16c")
        set_source_files_properties(llama-belllut-avx512-fork.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx2;-mfma;-mf16c")
    endif()
endif()

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR} ../vendor)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
