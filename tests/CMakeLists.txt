find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    if (WIN32)   # a test that calls Linux itself (fork, popen, unistd.h) and has no Windows way: Windows runs the others
        file(READ ${source} text)
        if ("${text}" MATCHES "<(unistd|sys/wait|sys/mman|dirent)\\.h>|popen\\(|P_tmpdir" AND NOT "${text}" MATCHES "_WIN32")
            return()
        endif()
    endif()
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    # the fork's expert pool rules (header-only, no GPU, no model): src/llama-poolalloc-fork.h, src/llama-kvzone-fork.h
    llama_build_and_test(test-pool-fork.cpp)
    llama_build_and_test(test-layerlist-fork.cpp)   # the layers of a network as a list: src/llama-layerlist-fork.h
    llama_build_and_test(test-row-end-fork.cpp)   # bytes behind the last row of a weight do not change a product (ggml-cuda/mmq.cuh)
    llama_build_and_test(test-spec-types-fork.cpp)   # draft auto-pick: an mmproj beside the model has no block_count (common/speculative.cpp)
    llama_build_and_test(test-kfile-neutral-fork.cpp)   # kernel names: a Windows host library matches the Linux kernel files (ggml-cuda/kfile-neutral-fork.h)
    llama_build_and_test(test-kfile-archive-fork.cpp ../ggml/src/ggml-cuda/kfile-archive-fork.cpp)   # a release's solid kernel archives, unpacked at a card's first start
    llama_build_and_test(test-draft-arch-fork.cpp)   # a draft model given with -m: one clear error, not out of memory (common/draft-arch-fork.h)
    llama_build_and_test(test-spec-mtp-fork.cpp)     # an asked MTP draft on a model without MTP layers leaves the types before the target context (common/spec-mtp-fork.h)
    llama_build_and_test(test-splithead-fork.cpp)   # a split named by its cut node, not by its first node after a reorder (NaN class)
    llama_build_and_test(test-poolv2-fork.cpp)    # pool v2: one byte heap in heat order, no size classes (src/llama-poolv2-fork.h); --sim replays recorded heat
    llama_build_and_test(test-mapsync-fork.cpp)   # pool v2: expert-table entries to the card through a mapped ring (src/llama-mapsync-fork.h)
    llama_build_and_test(test-classtail-fork.cpp) # gapless classes: tail blocks given to KV, work, a neighbour class (src/llama-poolalloc-fork.h)
    llama_build_and_test(test-classpick-fork.cpp) # class set and block size picks by padding (src/llama-classpick-fork.h)
    llama_build_and_test(test-poolmap-cuda-fork.cpp)   # pool v2: the card's pool-map alloc kernel against pv2_alloc_do (skips without CUDA)
    if (GGML_CUDA)   # the same kernel with a delay behind every barrier: a missing one fails in every run. Its source is compiled in
        enable_language(CUDA)
        add_executable(test-poolmap-race-fork test-poolmap-race-fork.cu)
        set_target_properties(test-poolmap-race-fork PROPERTIES CUDA_STANDARD 17)   # architecture: the build's, else the compiler's default, which newer cards run too
        target_include_directories(test-poolmap-race-fork PRIVATE ${PROJECT_SOURCE_DIR}/src)
        add_test(NAME test-poolmap-race-fork COMMAND test-poolmap-race-fork)
        set_property(TEST test-poolmap-race-fork PROPERTY LABELS main)
    endif()
    llama_build_and_test(test-rowread-fork.cpp)   # lazy row tables: a pass's rows from the read-ahead (src/llama-rowread-fork.h), no GPU
    llama_build_and_test(test-readruns-fork.cpp)   # cstream: the slices of one expert tensor that form one SSD read (src/llama-readruns-fork.h), no GPU
    llama_build_and_test(test-hist-fork.cpp)      # three last-10 histories + admission, thrash sim (ggml/src/ggml-hist-fork.h), no GPU
    llama_build_and_test(test-rampool-fork.cpp)   # the RAM pool's resize between requests (ggml/src/ggml-rampool-fork.cpp), no GPU
    llama_build_and_test(test-tokdbg-fork.cpp)    # the token debugger: where a call stops, the server call's cut, a segment's figures (src/llama-tokdbg-fork.h), no GPU
    llama_build_and_test(test-decision-pos-fork.cpp)   # the token position on the planner's log lines (common/log.cpp)
    llama_build_and_test(test-tokdbg-tokenpass-fork.cpp)    # the token debugger: a request's options hold for its own token pass, no GPU
    llama_build_and_test(test-planmod-fork.cpp)   # the planner module: the attention type of a position (ppx_phase), the interface's lookups (src/llama-planmod-fork.h), no GPU
    llama_build_and_test(test-var-fork.cpp)       # every variable by its name: the text of numbers and lists, what a variable refuses (src/llama-var-fork.h), no GPU
    llama_build_and_test(test-rampool-walk-fork.cpp)   # the RAM pool under a layer-by-layer prompt: bytes read a walk (ggml_rampool_walk_fork), no GPU
    llama_build_and_test(test-rampool-answer-fork.cpp) # the RAM pool in the answer: reads ahead take waiting blocks, a demand without the wait, no GPU
    llama_build_and_test(test-densecache-fork.cpp)   # the dense cache writer (src/llama-densecache-fork.h): converted tensors kept as a side GGUF
    llama_build_and_test(test-fit-retry-fork.cpp)   # fit's retry of a draft's memory measure against a dry target (common/fit-retry-fork.h), no GPU
    llama_build_and_test(test-draft-ubatch-fork.cpp)   # the draft context's ubatch, shared by the runtime and fit (common/draft-ubatch-fork.h), no GPU
    llama_build_and_test(test-vk-staging-split-fork.cpp) # Vulkan host copies land in a staging buffer of at most 32 MiB (ggml/src/ggml-vulkan/vk-staging-split-fork.h), no GPU
    llama_build_and_test(test-rows-copy-fork.cpp)       # the CUDA rows copy pitch of a single-row view (ggml/src/ggml-cuda/rows-copy-fork.h), no GPU
    llama_build_and_test(test-chunk-ramp-fork.cpp)      # the first CUDA-graph chunks of a graph are short: the card starts sooner (ggml/src/ggml-cuda/chunk-ramp-fork.h), no GPU
    llama_build_and_test(test-merge-slots-fork.cpp)     # the merges of two cards inside a recorded token: every order of their steps, and the cut of its chunks (ggml/src/ggml-cuda/merge-slots-fork.h), no GPU
    llama_build_and_test(test-fuse-deps-fork.cpp)       # fork fusions that read inputs of skipped nodes: what graph_optimize keeps alive (ggml/src/ggml-cuda/mix-match-fork.h), no GPU
    llama_build_and_test(test-opoffload-fork.cpp)       # op offload off when the graph's fixed part does not fit, the micro-batch without it (src/llama-opoffload-fork.h), no GPU
    llama_build_and_test(test-fa-set-fork.cpp)          # the flash-attention instances a run can call, for CUDA's tail area (ggml/src/ggml-cuda/fa-set-fork.h), no GPU
    llama_build_and_test(test-cacheskip-fork.cpp)       # the expert cache says why it leaves layers out, a WARN when it is left with none (src/llama-cacheskip-fork.h), no GPU
    llama_build_and_test(test-hotship-fork.cpp)         # where the shipped hot map is read: beside the program, or --moe hot-ship=FILE|DIR|0 (src/llama-hotship-fork.h), no GPU
    llama_build_and_test(test-room-fork.cpp)            # CUDA's room grows before a lend's scratch plan loads kernels (src/llama-room-fork.h), no GPU
    llama_build_and_test(test-spec-start-text-fork.cpp)   # the draft start check asks through the chat template (common/spec-start-text-fork.h), no GPU
    llama_build_and_test(test-spec-window-fork.cpp)     # the lookup draft's verify window per round (common/spec-depth-fork.h, spec_window_fork), a simulated slot, no GPU
    llama_build_and_test(test-draft-health-fork.cpp)    # kept words of a draft by place, the 16-bit limit of its attention (src/llama-drafthealth-fork.h), no GPU
    llama_build_and_test(test-spec-pad-fork.cpp)        # joint draft rounds: when a shorter draft is filled up (common/spec-pad-fork.h), no GPU
    llama_build_and_test(test-spec-joint-fork.cpp)      # several users and a model draft: weighed by whole rounds (common/spec-joint-fork.h), no GPU
    llama_build_and_test(test-sparky-fork.cpp)          # one program: chat or server by its options (app/sparky-fork.h), no GPU
    llama_build_and_test(test-spec-rest-fork.cpp)       # a resting draft keeps the rows it has not read and catches up in one call (common/spec-rest-fork.h), no GPU
    set_source_files_properties(test-gguf-compat-fork.cpp PROPERTIES COMPILE_DEFINITIONS "VOCAB_QWEN2=\"${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf\"")
    llama_build_and_test(test-gguf-compat-fork.cpp)     # a draft file without a tokenizer takes its target's (src/llama-gguf-compat-fork.h), no GPU
    llama_build_and_test(test-spec-trigram-fork.cpp)    # the lookup draft on/off: right guesses from the trigram before each generated token vs the spec path cost (common/spec-trigram-fork.h), no GPU
    llama_build_and_test(test-ctx-grow-fork.cpp)       # the context sizes tried for a request longer than the context (common/ctx-grow-fork.h), no GPU
    llama_build_and_test(test-spec-nprev-fork.cpp)     # the nprev lookup draft (common/spec-nprev-fork.h) against a search of the whole history, no GPU
    if (NOT GGML_BACKEND_DL)   # it computes a graph with the CPU backend directly (ggml_graph_compute_with_ctx): not linkable when the CPU backends load at run time
    llama_build_and_test(test-msa-gather-fork.cpp)       # the MSA decode gather reads cells by their own stride (src/llama-msa-gather-fork.h), CPU only
    endif()
    llama_build_and_test(test-spec-auto-fork.cpp)       # the draft a start uses: draft files beside the target and the measured pick (common/spec-auto-fork.h), no GPU
    llama_build_and_test(test-dsv41-prune-fork.cpp)     # DeepSeek 4.1 prompt pruning: which passes stop after the last KV-source layer (src/llama-dsv41-prune-fork.h), no GPU
    llama_build_and_test(test-park-fork.cpp)            # target park start rule: no call of a run without a draft starts it (src/llama-park-fork.h), no GPU
    llama_build_and_test(test-sched-reuse-fork.cpp)     # a re-reserve keeps the scheduler and its pinned buffers when its shape holds (src/llama-schedreuse-fork.h), no GPU
    llama_build_and_test(test-sched-grow-fork.cpp)      # the scheduler table grows in place with its entries (ggml-backend.cpp set_graph_size), CPU only
    llama_build_and_test(test-fa-tiled-quant-fork.cpp)  # CPU flash attention over a quantized cache: tiled path against the vec path (ggml-cpu/ops.cpp), CPU only
    llama_build_and_test(test-kvrot-fork.cpp)           # KV conversion round trip over every cache kind (src/llama-kvrot-fork.h), no GPU
    llama_build_and_test(test-kvpad-fork.cpp)           # the growing KV: cells, zone, windows of several users (src/llama-kvzone-fork.h, llama-kvpad-fork.h), no GPU
    llama_build_and_test(test-run2d-fork.cpp)           # 2D copy runs: pitch at least the width (bug-log 28, class strided-copy), no GPU
    llama_build_and_test(test-io-queued-fork.cpp)       # a state saved inside a prompt: a tensor's rows are one copy, not one each (33.5 s, Glimmer), no GPU
    llama_build_and_test(test-xstage-piece-fork.cpp)    # cross-card staging piece within the RAM over the floor (bug-log #470), no GPU
    llama_build_and_test(test-spec-depth-fork.cpp)      # the server's draft depth from the rounds' own estimates, a simulated slot with rebuild costs (common/spec-depth-fork.h), no GPU
    llama_build_and_test(test-bellsize-fork.cpp)        # the decode bell's pool size beside a spinning decode team (src/llama-bellsize-fork.h), no GPU
    llama_build_and_test(test-hotpath-fork.cpp)         # a slow OS call inside a decode layer's host work is counted, an exempt one and another thread's are not (src/llama-hotpath-fork.h), no GPU
    llama_build_and_test(test-bellfetch-fork.cpp)       # a bell layer whose misses are all read in place fetches without copies (src/llama-bellfetch-fork.h), no GPU
    llama_build_and_test(test-hostroom-fork.cpp)        # host room: free RAM, commit left and a job's room, less what the devices commit (src/llama-hostroom-fork.h), no GPU
    llama_build_and_test(test-gate-up-split-fork.cpp)   # a fused gate_up expert tensor de-interleaved into gate then up halves (src/llama-gate-up-split-fork.h), no GPU
    llama_build_and_test(test-pinplan-fork.cpp)         # a fused gate_up expert tensor that fits the pin budget is pinned, not left to the RAM pool (src/llama-pinplan-fork.h), no GPU
    llama_build_and_test(test-moe-loop-fork.cpp)       # one expert-cache layer per expert tensor: looped models share tensors across slots (src/llama-moe-loop-fork.h), no GPU
    llama_build_and_test(test-moe-scale-fork.cpp)      # a cache chain's per-expert scales follow the expert ids, not the blocks (src/llama-moe-scale-fork.h), CPU backend
    llama_build_and_test(test-misssplit-fork.cpp)      # the expert cache's miss split: upload or compute on the CPU (src/llama-misssplit-fork.h)
    llama_build_and_test(test-estimate-replay-fork.cpp)  # the prompt planner's estimators replayed on PPTRACE lines (src/llama-estimate-fork.h)
    llama_build_and_test(test-router-fork.cpp)          # the router behind a selection the model computed itself: its layer's home card for the bell (src/llama-router-fork.h), CPU backend
    llama_build_and_test(test-moetopic-fork.cpp)
    llama_build_and_test(test-pass-fork.cpp)
    llama_build_and_test(test-passbalance-fork.cpp)      # the shared pass planner: the lengths of a prompt's passes and their price (src/llama-passbalance-fork.h)
    llama_build_and_test(test-passprice-fork.cpp)        # one price of a prompt pass, by the way it ran (src/llama-passprice-fork.h)
    llama_build_and_test(test-passcalc-fork.cpp)         # recorded passes calculated again without the cards (src/llama-passcalc-fork.h)
    llama_build_and_test(test-nextnrows-fork.cpp)
    llama_build_and_test(test-spec-cum-fork.cpp)   # the cumulative draft-length rule (common/spec-cum-fork.h), no GPU
    llama_build_and_test(test-layermajor-fork.cpp)   # the layer-major prompt plan: groups, chunks, time against the passes (src/llama-layermajor-fork.h), no GPU
    llama_build_and_test(test-lmhalf-fork.cpp)   # layer-major half dense: which matrices split in row halves, the slots (src/llama-lmhalf-fork.h), no GPU
    llama_build_and_test(test-read-fork.cpp)   # the read wrapper's several drives (--multissd): holders, issue order as a schedule, no I/O
    llama_build_and_test(test-span-fork.cpp)   # get_n / set_n: close parts of one allocation as one span (ggml/src/ggml-span-fork.h), no GPU
    llama_build_and_test(test-spare-fork.cpp)   # the prompt cache's spare buffer: when to prepare one, when a save takes it (tools/server/server-spare-fork.h), no GPU
    llama_build_and_test(test-server-call-fork.cpp)   # several users: a long prompt is a decode call of its own (tools/server/server-call-fork.h), no GPU
    llama_build_and_test(test-server-parts-fork.cpp)  # stored prompts in parts: cut, shared start, what goes first (tools/server/server-parts-fork.h), no GPU
    llama_build_and_test(test-sampler-kept-graphs-fork.cpp)  # several kept graphs and one sampler: each graph writes into its own inputs, no GPU
    llama_build_and_test(test-server-pause-fork.cpp)  # several users: the pieces of a long prompt while answers run (tools/server/server-pause-fork.h), no GPU
    llama_build_and_test(test-gpu-fork.cpp LINK llama)
    llama_build_and_test(test-split-fork.cpp)
    llama_build_and_test(test-denseram-fork.cpp)   # which dense weights the RAM pool owns (src/llama-denseram-fork.h), no GPU
    llama_build_and_test(test-layerinp-fork.cpp)   # the layer-input buffer's touched rows the RAM pool is asked for (src/llama-layerinp-fork.h), no GPU
    llama_build_and_test(test-rls-fork.cpp)   # the planner's estimator (src/llama-rls-fork.h)
    llama_build_and_test(test-featbid-fork.cpp)   # the planner's feature bids (src/llama-featbid-fork.h)
    llama_build_and_test(test-bugreplay-fork.cpp)   # the known bad splits, passes and paths of fork/docs/bug-log.md replayed (a known failure stays printed), no GPU
    llama_build_and_test(test-planner-replay-fork.cpp)   # the planner's replay gate (built-in GLM 12k medians; fork/planner_events.py for the logs)
    llama_build_and_test(test-planner-ppdi-fork.cpp)     # the planner replay on the live decision code: PPDI records of every known model (tools/planner_fixtures.py)
    llama_build_and_test(test-estimate-fork.cpp)         # the planner's strategy estimators, each alone (src/llama-estimate-fork.h)
    llama_build_and_test(test-attention-fork.cpp)        # attention cost per type against recorded passes, types and faults read from a graph
    llama_build_and_test(test-pp-decide-fork.cpp)        # the prompt planner's real decision (pp_decide) over synthetic machines: picks and crossovers against the estimators
    llama_build_and_test(test-crossover-fork.cpp)        # the planner's crossover picks in closed loop on measured times (fork/docs/planner-crossovers.md X2-X5), no GPU
    if (NOT GGML_BACKEND_DL)   # it calls the CPU backend's ggml_graph_plan/compute directly: no such symbols to link when the CPU backends load at run time (release recipe)
        llama_build_and_test(test-cpuplan-fork.cpp)      # the CPU plan of a decode layer's host steps: no thread team when nothing is computed (ggml-cpu.c)
    endif()
    llama_build_and_test(test-bell-fork.cpp)             # the decode bell: card and host meet once per MoE layer without a driver call (ggml/src/ggml-bell-fork.h), no GPU
    llama_build_and_test(test-sim-shared-fork.cpp)       # several simulated machines on one: each sees only its own use (ggml/src/ggml-sim-fork.h), no GPU
    llama_build_and_test(test-lmcarry-fork.cpp)          # layer-major carry: rows a later layer group reads from an earlier one (src/llama-lmcarry-fork.h), no GPU
    llama_build_and_test(test-outside-fork.cpp)          # the ledger of memory outside the RAM pool (ggml/src/ggml-outside-fork.h): sites, frees, partial unmaps
    if (NOT WIN32)
        llama_build_and_test(test-slab-fork.cpp)       # the slabs of the pool heap: per-thread pages, foreign frees, adoption, class table at compile time (ggml/src/ggml-slab-fork.h)
    endif()
    llama_build_and_test(test-idring-fork.cpp)          # the MoE cache window of expert ids: counts equal a plain window through wraparound, changes, reset (src/llama-idring-fork.h)
    llama_build_and_test(test-ring-wide-fork.cpp)       # the ring reserve on ds at 8 GB: no cut of 1..8 chunks fits, 12 and 16 do (cs_cand_wide, src/llama-passplan-fork.h ppx_ring_floor)
    llama_build_and_test(test-kvborder-fork.cpp)        # --moe kv-border: a KV row changed outside its graph's cells, between graphs, a dirty pad row (src/llama-kvborder-fork.h)
    llama_build_and_test(test-outside-hooks-fork.cpp)    # its hooks in a real process: mmap, partial munmap, mremap, memfd, driver notes, asked-first (ggml-malloc-track-fork.cpp)
    llama_build_and_test(test-fence-ledger-fork.cpp)     # the fence ledger: a graph waits for another scheduler's last graph on bytes they share (ggml/src/ggml-fence-ledger-fork.h), no GPU
    llama_build_and_test(test-order-check-fork.cpp)      # two queues over the same bytes with no fence between them are named, whatever the timing (ggml/src/ggml-order-check-fork.h), no GPU
    llama_build_and_test(test-hazard-fork.cpp)           # the host hazard map: an async copy and whoever touches its host bytes before it ran (ggml/src/ggml-hazard-fork.h), no GPU
    llama_build_and_test(test-sched-fence-fork.cpp)      # the 2-card MTP crash without a model: B's host-copied input over A's running graph in one buffer (needs a GPU, skips without)
    llama_build_and_test(test-bellwait-fork.cpp)         # the host's wait for a bell ends when the graph's launch failed, each node waits for its own ring (src/llama-bellwait-fork.h), no GPU
    llama_build_and_test(test-relaxed-fork.cpp)          # statistics read without their writers' lock: counters lose nothing, rates are never torn (src/llama-relaxed-fork.h)
    llama_build_and_test(test-oomretry-fork.cpp)         # a kernel-load guard trip is run again also with CUDA's room at its most (src/llama-oomretry-fork.h), no GPU
    llama_build_and_test(test-recr-takeback-fork.cpp)   # a pass taken back before its graph ran restores the replay counters (src/llama-recr-takeback-fork.h), no GPU
    llama_build_and_test(test-matrix-split-fork.cpp)     # matrix split of our own against the whole graph: 1 to 4 CPU backends as cards, unequal rows (ggml/src/ggml-matrix-split-fork.cpp), no GPU
    llama_build_and_test(test-matvec-groups-fork.cpp)    # which matvecs of one input may share a launch: Q, K, V side by side, a gate stays alone (upstream #34307, --moe matvec-groups)
    llama_build_and_test(test-bell-ops-fork.cpp)         # the bell's two ops on the CPU backend and every GPU found (ggml_moe_bell, ggml_moe_rows)
    llama_build_and_test(test-kernels-vs-stock-fork.cpp) # every kernel of a layer against stock's on the same card, fails when ours is slower (STOCK_DIR, OURS_DIR; skipped without)
    llama_build_and_test(test-queue-order-fork.cpp)      # uploads keep stream order with kernels and copies, every GPU (Vulkan transfer queue forced)
    llama_build_and_test(test-sched-mixed-fork.cpp)      # a graph split between GPUs of two backends (CUDA + Vulkan): cross-card copies, no copy events
    llama_build_and_test(test-sched-offload-fork.cpp)    # one token's query norm of a layer in RAM stays on the CPU, a prompt pass goes to the card
    llama_build_and_test(test-sched-views-fork.cpp)      # what every layer reads crosses to a card once, though each layer cuts its own view of it, no GPU
    llama_build_and_test(test-bw-probe-fork.cpp LINK llama)   # the bandwidth probes (PCIe upload, VRAM, RAM read) against the machine's maximum on the same path
    llama_build_and_test(test-fuse-miss-fork.cpp)        # kernels for several nodes that were not used are found (ggml/src/ggml-cuda/fuse-miss-fork.h), no GPU
add_test(NAME test-kernel-stamp-fork COMMAND ${CMAKE_COMMAND} -DROOT=${PROJECT_SOURCE_DIR} -DTMP=${CMAKE_CURRENT_BINARY_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/test-kernel-stamp-fork.cmake)   # kernel files of other device code have another stamp
    llama_build_and_test(test-gpu-shape-fork.cpp)        # the processor in the order of the card (--moe gpu-shape=1): equal bits in every format the switch knows
    llama_build_and_test(test-card-refuses-fork.cpp)     # every quantization and every weight operation: does the card compute it (needs a GPU, else it passes)
    llama_build_and_test(test-slowkernel-fork.cpp)       # when a prompt pass on a slow kernel is worth a line in the log (ggml/src/ggml-cuda/slow-kernel-fork.h), no GPU
    llama_build_and_test(test-graphcheck-fork.cpp)       # graph tensors that live too long: unread at the end (ggml-alloc.c), probe far above the first reserve
    llama_build_and_test(test-galloc-spread-fork.cpp)   # frees held back in graphs a backend runs on several streams (ggml-alloc.c)
    llama_build_and_test(test-lockrank-fork.cpp)         # the planner mutexes in rising rank: a relock aborts, a falling order fails the row (src/llama-lockrank-fork.h)
    llama_build_and_test(test-fetchlist-fork.cpp)        # the predictor's ordered fetch list (src/llama-moe-fetchlist-fork.h)
    llama_build_and_test(test-moestate-route-fork.cpp)    # the state file split: heat keys in a shared file, the rest per hardware (src/llama-moestate-route-fork.h)
    llama_build_and_test(test-kvtier-fork.cpp)
    llama_build_and_test(test-attshape-fork.cpp)   # one attention probe per distinct shape of the layers
    llama_build_and_test(test-hcmix-pick-fork.cpp)
    llama_build_and_test(test-sparsegate-fork.cpp)      # the sparse attention gate from the probe and the measured lists (src/llama-sparsegate-fork.h)
    llama_build_and_test(test-tbq-fork.cpp)            # TBQ3_0 3-bit KV format (ggml/src/ggml-tbq-fork.h): error against a uniform grid, cells, int8 levels
    llama_build_and_test(test-fork-off.cpp)
    # the CUDA scratch the expert pool lends a graph, against what the real op takes (needs a CUDA card, skipped without one)
    llama_build_and_test(test-scratch-fork.cpp)
    llama_build_and_test(test-weight-view-fork.cpp)   # a weight only in its file, read in parts: each part from its own place in the file (GLM 5.3 crash on a small PC; needs a GPU, skips without)
    llama_build_and_test(test-hooks-fork.cpp)   # every scheduler hook call behind its NULL test (bug-log 52: mode=stock null call), source lint, no GPU
    llama_build_and_test(test-scratch-lint-fork.cpp)   # every CUDA source taking pool memory has a scratch mirror the lend calls (bug-log 53), source lint, no GPU
    llama_build_and_test(test-cuda-device-fork.cpp)   # every CUDA backend entry point makes its card current before its stream (bug-log 54), source lint, no GPU
    llama_build_and_test(test-launch-queue-fork.cpp)  # the driver holds the launches of a long graph: the launching thread never waits for the card (CUDA cards only)
    llama_build_and_test(test-input-direct-fork.cpp)  # a graph's inputs do not wait behind the uploads a card has queued, and are the bytes of the call (CUDA cards only)
    llama_build_and_test(test-liveopt-fork.cpp)       # a switch read once is read again after a live change, and only then
    llama_build_and_test(test-backend-dry-fork.cpp)   # the preheat's dry switch: a CPU backend computes nothing while it is on
    # a fused gate/up/GLU MMQ gives gate and up no memory of their own (views of the GLU, ggml-cuda/fusion.cu); needs a CUDA card, skipped without one
    llama_build_and_test(test-fuse-alias-cuda-fork.cpp)
    # the stream plan of a decode graph and the q8_1 copy a norm writes for its matvecs (ggml-cuda.cu, ggml_cuda_stream_unit_fork); needs a CUDA card, skipped without one
    llama_build_and_test(test-streams-cuda-fork.cpp)
    # Vulkan's temporaries in a region of a lent buffer (needs a Vulkan card, skipped without one)
    llama_build_and_test(test-vk-scratch-fork.cpp)
    # Vulkan copies a gappy view (a layer's K or V in the token-major KV record) row by row into a compact tensor, as CUDA does (skipped without a card)
    llama_build_and_test(test-vk-gappy-copy-fork.cpp)
    # a KV state saved to a file and loaded back costs about what it costs in memory, not a transfer per cell (needs a model: built, not run)
    llama_build(test-state-file-fork.cpp)
    # Vulkan flash attention over K/V views of the token-major KV record past 4 GiB, against the CPU (about 10 GiB of VRAM, skipped without a card)
    llama_build_and_test(test-vk-fa-span-fork.cpp)
    # a pinned Vulkan host buffer still allocated at exit (the engine keeps some for the process's life) must not crash the process (skipped without a card)
    llama_build_and_test(test-vk-host-exit-fork.cpp)
    # one Vulkan buffer holds what the driver takes in one allocation (not ggml-vulkan's 1 GiB suballocation block): a 1.5 GiB graph in one buffer
    llama_build_and_test(test-vk-max-size-fork.cpp)
    # the op_params slots the fork gives a meaning of its own (ggml/src/ggml-op-slots-fork.h): upstream's accessors still read their defaults (CPU, no model)
    if (NOT GGML_BACKEND_DL)   # it computes a graph with the CPU backend directly (ggml_graph_compute_with_ctx): not linkable when the CPU backends load at run time (release recipe)
        llama_build_and_test(test-op-slots-fork.cpp)
    endif()
    # the rotation pair check (ggml/src/ggml-rotpair-fork.h) on hand-built graphs: right orders pass, each rotation bug fails (no compute, no model)
    llama_build_and_test(test-rotpair-fork.cpp)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)

    llama_build_and_test(test-server-pictures-fork.cpp  LABEL behavior)
    target_include_directories(test-server-pictures-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-pictures-fork PRIVATE server-context mtmd)

    llama_build_and_test(test-body-motion-fork.cpp      LABEL behavior) # GEM-X
    target_include_directories(test-body-motion-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/vendor)
    llama_build_and_test(test-mesh-skin-fork.cpp        LABEL behavior) # UniRig
    target_include_directories(test-mesh-skin-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/vendor)
    llama_build_and_test(test-sentence-motion-fork.cpp  LABEL behavior) # HY-Motion
    target_include_directories(test-sentence-motion-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/vendor)

    llama_build_and_test(test-mtmd-picture-mask.cpp        LABEL behavior) # inpainting
    target_include_directories(test-mtmd-picture-mask PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)

    llama_build_and_test(test-server-place-fork.cpp        LABEL behavior) # several models of a chat server at once
    target_include_directories(test-server-place-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(test-server-tray-fork.cpp         LABEL behavior) # the text at the icon beside the clock
    target_include_directories(test-server-tray-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

    llama_build_and_test(test-server-models-list-fork.cpp  LABEL behavior) # short names of the models in a chat
    target_include_directories(test-server-models-list-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-models-list-fork PRIVATE server-context mtmd)
    target_compile_definitions(test-server-models-list-fork PRIVATE KNOWN_MODELS_FILE="${PROJECT_SOURCE_DIR}/tools/server/models.ini")

    llama_build_and_test(test-splat-file-fork.cpp  LABEL behavior) # .ply of Gaussians to .spz

    llama_build_and_test(test-server-commands-fork.cpp  LABEL behavior) # options inside a chat message, -sint
    target_include_directories(test-server-commands-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/tools/cli)
    target_link_libraries(test-server-commands-fork PRIVATE server-context mtmd)
    target_compile_definitions(test-server-commands-fork PRIVATE TEACH_RULES_FILE="${PROJECT_SOURCE_DIR}/tools/server/rules.ini")
    llama_build_and_test(test-syntax-forms-fork.cpp LABEL behavior) # every form of a command, in a terminal and in a chat
    target_include_directories(test-syntax-forms-fork PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/tools/cli)
    target_link_libraries(test-syntax-forms-fork PRIVATE server-context mtmd)
    target_compile_definitions(test-syntax-forms-fork PRIVATE KNOWN_MODELS_FILE="${PROJECT_SOURCE_DIR}/tools/server/models.ini" README_FILE="${PROJECT_SOURCE_DIR}/README.md")
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (WIN32 AND BUILD_SHARED_LIBS)
    set_target_properties(test-llama-archs PROPERTIES EXCLUDE_FROM_ALL TRUE)   # fork: it calls internal functions the DLL does not export
endif()
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(test-log-drain-fork.cpp)   # an abort keeps the log lines queued before it (bug-log 52: CUDA error detail lost)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL quantize  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops NAME test-backend-ops-groups ARGS --check-groups)
unset(LLAMA_TEST_NAME)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-ptq1_0-element-map.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

llama_build_and_test(test-mtmd-gen-image.cpp  LABEL behavior  LINK mtmd)
llama_build_and_test(test-convrot-fork.cpp  LABEL main)
llama_build_and_test(test-upscale-window-fork.cpp  LABEL main)
llama_build_and_test(test-upscale-frames-fork.cpp  LABEL main)
llama_build_and_test(test-voxel-mesh-fork.cpp  LABEL main)
llama_build_and_test(test-panorama-fork.cpp  LABEL main)
llama_build_and_test(test-torch-file-fork.cpp  LABEL main)
llama_build_and_test(test-mesh-bones-fork.cpp  LABEL main)
llama_build_and_test(test-mesh-move-fork.cpp   LABEL main)
llama_build_and_test(test-mesh-follow-fork.cpp LABEL main)
llama_build_and_test(test-voxel-lattice-fork.cpp LABEL main)
llama_build_and_test(test-mesh-views-fork.cpp LABEL main)
llama_build_and_test(test-latent-look-fork.cpp  LABEL main)
llama_build_and_test(test-mtmd-stage.cpp  LABEL behavior  LINK mtmd)
llama_build_and_test(test-mtmd-split.cpp  LABEL behavior  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# lookup-table matvec kernels against ggml's dots (exactness and timing per type and variant, any machine: the 8 GB laptop sweep)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(LUT_TEST_DOTS)
    set(LUT_TEST_STANDALONE_ON OFF)
    if (WIN32 OR GGML_BACKEND_DL)   # the CPU backend DLL exports none of the dots, and a CPU backend module cannot be linked: they are compiled into the test (LUT_TEST_STANDALONE)
        set(LUT_TEST_STANDALONE_ON ON)
    endif()
    if (LUT_TEST_STANDALONE_ON)
        set(LUT_TEST_DOTS ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu/quants.c ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu/arch/x86/quants.c
                          ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu/arch/x86/quants-avx2-form.c ${PROJECT_SOURCE_DIR}/src/llama-belldots-avx2-fork.cpp
                          ${PROJECT_SOURCE_DIR}/src/llama-belllut-avx512-fork.cpp)
        # as in ggml/src/ggml-cpu/CMakeLists.txt (source file properties do not leave their directory)
        set_source_files_properties(${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu/arch/x86/quants-avx2-form.c PROPERTIES
            COMPILE_OPTIONS "-mno-avx512f;-mno-avxvnni;-mno-bmi2" COMPILE_DEFINITIONS "GGML_CPU_AVX2_FORM")
        # as in src/CMakeLists.txt: the AVX-512 tables' own flags (the file hands its kernels out only on a CPU that has them)
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            set_source_files_properties(${PROJECT_SOURCE_DIR}/src/llama-belllut-avx512-fork.cpp PROPERTIES
                COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx2;-mfma;-mf16c")
        else()
            set_source_files_properties(${PROJECT_SOURCE_DIR}/src/llama-belllut-avx512-fork.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
        endif()
    endif()
    llama_build(test-lut-matvec-fork.cpp ${LUT_TEST_DOTS})
    target_include_directories(test-lut-matvec-fork PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/src)
    if (LUT_TEST_STANDALONE_ON)
        target_compile_definitions(test-lut-matvec-fork PRIVATE LUT_TEST_STANDALONE)
    endif()
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(test-lut-matvec-fork PRIVATE -mavx2 -mfma -mf16c -mbmi2)
    else()
        target_compile_options(test-lut-matvec-fork PRIVATE /arch:AVX2)
    endif()
endif()

# every CPU dot kernel's clock cycles a row against the last stored ones of this CPU type (tests/kernel-speed-fork.csv)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set(KSPEED_AVX2 ${PROJECT_SOURCE_DIR}/src/llama-belldots-avx2-fork.cpp ${PROJECT_SOURCE_DIR}/src/llama-belldots-avx2-unrolled-fork.cpp)
    set(KSPEED_AVX512 ${PROJECT_SOURCE_DIR}/src/llama-belldots-avx512-fork.cpp)
    set_source_files_properties(${KSPEED_AVX2} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")   # as in src/CMakeLists.txt
    set_source_files_properties(${KSPEED_AVX512} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx2;-mfma;-mf16c")
    set(KSPEED_LUT512 ${PROJECT_SOURCE_DIR}/src/llama-belllut-avx512-fork.cpp)   # llama-belldots-avx2-fork.cpp refers to it
    set_source_files_properties(${KSPEED_LUT512} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx2;-mfma;-mf16c")
    llama_build(test-kernel-speed-fork.cpp ${KSPEED_AVX2} ${KSPEED_AVX512} ${KSPEED_LUT512})
    target_include_directories(test-kernel-speed-fork PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu ${PROJECT_SOURCE_DIR}/src)
    target_compile_definitions(test-kernel-speed-fork PRIVATE KERNEL_SPEED_TABLE="${CMAKE_CURRENT_SOURCE_DIR}/kernel-speed-fork.csv")
endif()
