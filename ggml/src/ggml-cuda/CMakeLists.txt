cmake_minimum_required(VERSION 3.18)  # for CMAKE_CUDA_ARCHITECTURES

# ARM64EC uses the x64 ABI, so it needs the x64 import libraries. The arm64 ones
# hold native ARM64 symbols and cannot satisfy EC references at link time.
# FindCUDAToolkit picks the library dir from the host arch, not the target, so
# anchor its search at lib/x64 here. It derives everything else from CUDA_CUDART.
string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" GGML_CUDA_PLATFORM_LWR)
if (MSVC AND GGML_CUDA_PLATFORM_LWR STREQUAL "arm64ec")
    find_library(CUDA_CUDART
        NAMES cudart
        HINTS ${CUDAToolkit_ROOT} ENV CUDA_PATH
        PATH_SUFFIXES lib/x64
    )
endif()

find_package(CUDAToolkit)

if (CUDAToolkit_FOUND)
    message(STATUS "CUDA Toolkit found")

    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # native == GPUs available at build time
        # 50     == Maxwell, lowest CUDA 12 standard
        # 60     == P100, FP16 CUDA intrinsics
        # 61     == Pascal, __dp4a instruction (per-byte integer dot product)
        # 70     == V100, FP16 tensor cores
        # 75     == Turing, int8 tensor cores
        # 80     == Ampere, asynchronous data loading, faster tensor core instructions
        # 86     == RTX 3000, needs CUDA v11.1
        # 89     == RTX 4000, needs CUDA v11.8
        # 90     == Hopper H100/200, needs CUDA v11.8
        # 103    == Blackwell GB300, needs CUDA v12.9
        # 120    == Blackwell, needs CUDA v12.8, FP4 tensor cores
        #
        # XX-virtual == compile CUDA code as PTX, do JIT compilation to binary code on first run
        # XX-real    == compile CUDA code as device code for this specific architecture
        # no suffix  == compile as both PTX and device code
        #
        # The default behavior for a non-native is to build virtual architectures as needed to cover all features needed
        #     for best performance and to also build real architectures for the most commonly used GPUs.
        if (GGML_NATIVE AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.6" AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES "native")
        else()
            if (CUDAToolkit_VERSION VERSION_LESS "13")
                list(APPEND CMAKE_CUDA_ARCHITECTURES 50-virtual 61-virtual 70-virtual)
            endif ()

            list(APPEND CMAKE_CUDA_ARCHITECTURES 75-virtual 80-virtual 86-real)

            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.8")
                list(APPEND CMAKE_CUDA_ARCHITECTURES 89-real 90-virtual)
            endif()

            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
                # The CUDA architecture 120f-virtual would in principle work for Blackwell support
                #     but the newly added "f" suffix conflicted with a preexising regex for validating CUDA architectures in CMake.
                # So either a recent CMake version or one with the backported fix is needed.
                # The following versions should work:
                #   - CMake >= v3.31.8 && CMake < v4.0.0
                #   - CMake >= v4.0.2
                # This is NOT documented in the CMake release notes,
                #     check Modules/Internal/CMakeCUDAArchitecturesValidate.cmake in the CMake git repository instead.
                # However, the architectures 120a-real and 121a-real should work with basically any CMake version and
                #     until the release of e.g. Rubin there is no benefit to shipping virtual architectures for Blackwell.
                list(APPEND CMAKE_CUDA_ARCHITECTURES 120a-real)
            endif()
            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9")
                list(APPEND CMAKE_CUDA_ARCHITECTURES 103-real 121a-real)
            endif()
        endif()
    endif()

    enable_language(CUDA)

    if (GGML_CUDA_CCCL_VERSION)
        include(FetchContent)

        FetchContent_Declare(
            CCCL
            GIT_REPOSITORY https://github.com/nvidia/cccl.git
            GIT_TAG        "${GGML_CUDA_CCCL_VERSION}"
            GIT_SHALLOW    TRUE
        )

        FetchContent_MakeAvailable(CCCL)
    endif()

    # Replace any plain 12X CUDA architectures with their "architecture-specific" equivalents 12Xa.
    # 12X is forwards-compatible, 12Xa is not.
    # Notably the Blackwell FP4 tensor core instructions are not forwards compatible and therefore need 12Xa.
    # But while 12X vs. 12Xa can be checked in device code there is (to my knowledge) no easy way to do the same check in host code.
    # So for now just replace all instances of 12X with 12Xa, this should be fine until Rubin is released.
    foreach(ARCHS IN ITEMS CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_ARCHITECTURES_NATIVE)
        set(FIXED_ARCHS "")
        foreach(ARCH IN LISTS ${ARCHS})
            if (ARCH MATCHES "^12[0-9](-real|-virtual)?$")
                string(REGEX REPLACE "^(12[0-9])((-real|-virtual)?)$" "\\1a\\2" FIXED_ARCH ${ARCH})
                message(STATUS "Replacing ${ARCH} in ${ARCHS} with ${FIXED_ARCH}")
                list(APPEND FIXED_ARCHS "${FIXED_ARCH}")
            else()
                list(APPEND FIXED_ARCHS "${ARCH}")
            endif()
        endforeach()
        set(${ARCHS} ${FIXED_ARCHS})
    endforeach()

    # If we try to compile a "native" build it will use the 12X architectures and fail.
    # So we should instead use the native architectures as determined by CMake after replacing 12X with 12Xa.
    # But if at the time of the build no GPUs are connected at all CMAKE_CUDA_ARCHITECTURES will contain garbage that we should not use.
    if (CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "^[0-9]+(a|f)?(-real|-virtual)?(;[0-9]+(a|f)?(-real|-virtual)?|;)*$")
        set(CMAKE_CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    endif()
    message(STATUS "Using CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} CMAKE_CUDA_ARCHITECTURES_NATIVE=${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    if (GGML_SHARED_KERNELS)   # fork: the architectures become kernel files (ggml-cuda-kernel-files); the module itself gets the small fallback only
        set(GGML_CUDA_KF_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
        if (GGML_CUDA_KF_ARCHS STREQUAL "all")
            set(GGML_CUDA_KF_ARCHS "${CMAKE_CUDA_ARCHITECTURES_ALL}")         # every architecture this nvcc builds (CMake 3.23+)
        elseif (GGML_CUDA_KF_ARCHS STREQUAL "all-major")
            set(GGML_CUDA_KF_ARCHS "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
        endif()
        string(REGEX REPLACE "-(real|virtual)" "" GGML_CUDA_KF_ARCHS "${GGML_CUDA_KF_ARCHS}")
        set(GGML_KF_ARCHS_nv "${GGML_CUDA_KF_ARCHS}" CACHE INTERNAL "the CUDA architectures of the kernel files (scripts/kernel-files.py)")
        set(CMAKE_CUDA_ARCHITECTURES 75-virtual)
        message(STATUS "Kernel files for ${GGML_CUDA_KF_ARCHS}; the module embeds compute_75 PTX at -O1 as the fallback")
    endif()

    file(GLOB   GGML_HEADERS_CUDA "*.cuh")
    list(APPEND GGML_HEADERS_CUDA "../../include/ggml-cuda.h")

    file(GLOB   GGML_SOURCES_CUDA "*.cu")
    file(GLOB   SRCS "template-instances/mmq*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})
    file(GLOB   SRCS "template-instances/mmvq-instance-*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})
    file(GLOB   SRCS "template-instances/mmf*.cu")
    list(APPEND GGML_SOURCES_CUDA ${SRCS})

    ggml_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR} SRCS)
    list(APPEND GGML_SOURCES_CUDA ${SRCS})

    ggml_add_backend_library(ggml-cuda
                             ${GGML_HEADERS_CUDA}
                             ${GGML_SOURCES_CUDA}
                             kfile-fork.cpp   # fork: kernels from nv/<arch>/<source>.fatbin beside the module
                             kfile-archive-fork.cpp   # fork: a card's folder out of kernels.zst at its first start
                            )

    target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(ggml-cuda PROPERTIES LINKER_LANGUAGE CUDA)   # fork: kfile-fork.cpp would make it a C++ link (no CUDA library folder on the 8 GB laptop)
    # fork: every .cu file's generated registration calls go to kfile-fork.cpp, which calls the runtime's own (kernels from kernels/nv/<arch>/*.fatbin).
    # To the host compiler directly: nvcc drops -D of names starting with __cuda
    set(GGML_KF_RENAMES __cudaRegisterFatBinary=ggml_kf_register_fatbin __cudaRegisterFatBinaryEnd=ggml_kf_register_fatbin_end
              __cudaUnregisterFatBinary=ggml_kf_unregister_fatbin __cudaRegisterFunction=ggml_kf_register_function __cudaRegisterVar=ggml_kf_register_var)
    foreach(r ${GGML_KF_RENAMES})
        target_compile_options(ggml-cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -D${r}>")
    endforeach()
    if (GGML_SHARED_KERNELS)
        set_target_properties(ggml-cuda PROPERTIES GGML_KF_ARCHS "${GGML_CUDA_KF_ARCHS}")   # fork: read by ggml-cuda-kernel-files (ggml/src/CMakeLists.txt)
        set_source_files_properties(kfile-fork.cpp PROPERTIES COMPILE_DEFINITIONS GGML_KF_SHARED)   # fork: the module's own code is the slow fallback only (kfile-fork.cpp)
    endif()
    include(kf-stamp.cmake)   # fork: GGML_KF_REV on kfile-fork.cpp, kf-stamp.txt
    # fork: ccache keys on the preprocessed .cu, which does not contain the generated stub, so objects cached before the renames would come back without them.
    # The rename list goes into every object's hash as an extra file (CCACHE_EXTRAFILES: ccache 3.x of the release image has no namespace setting, 4.x has both)
    if (GGML_CCACHE_VARIANT STREQUAL "ccache")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/kf-renames.txt "${GGML_KF_RENAMES}\n")
        set_property(TARGET ggml-cuda PROPERTY RULE_LAUNCH_COMPILE "\"${CMAKE_COMMAND}\" -E env CCACHE_EXTRAFILES=${CMAKE_CURRENT_BINARY_DIR}/kf-renames.txt ccache")
    endif()

    # fork: the module's own architecture list for its ggml_backend_score (cuda-score-fork.cu), on that file only: a per-architecture
    # module (libggml-cuda-sm86.so) is picked by the cards it runs natively
    string(REPLACE ";" "," GGML_CUDA_ARCHS_FORK "${CMAKE_CUDA_ARCHITECTURES}")
    set_source_files_properties(cuda-score-fork.cu PROPERTIES COMPILE_DEFINITIONS "GGML_CUDA_ARCHS_FORK=\"${GGML_CUDA_ARCHS_FORK}\"")

    if (GGML_CUDA_GRAPHS)
        add_compile_definitions(GGML_CUDA_USE_GRAPHS)
    endif()

    if (GGML_CUDA_FORCE_MMQ)
        add_compile_definitions(GGML_CUDA_FORCE_MMQ)
    endif()

    if (GGML_CUDA_FORCE_CUBLAS)
        add_compile_definitions(GGML_CUDA_FORCE_CUBLAS)
    endif()

    if (GGML_CUDA_NO_VMM)
        add_compile_definitions(GGML_CUDA_NO_VMM)
    endif()

    if (NOT GGML_CUDA_FA)
        add_compile_definitions(GGML_CUDA_NO_FA)
    endif()

    if (GGML_CUDA_NO_PEER_COPY)
        add_compile_definitions(GGML_CUDA_NO_PEER_COPY)
    endif()

    if (GGML_CUDA_CCCL_VERSION)
        target_link_libraries(ggml-cuda PRIVATE CCCL::CCCL)
    endif()

    if (GGML_STATIC)
        if (WIN32)
            # As of 12.3.1 CUDA Toolkit for Windows does not offer a static cublas library
            target_link_libraries(ggml-cuda PRIVATE CUDA::cudart_static CUDA::cublas CUDA::cublasLt)
        else ()
            if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "10.1")
                target_link_libraries(ggml-cuda PRIVATE  CUDA::cudart_static CUDA::cublas_static CUDA::cublasLt_static)
            else()
                target_link_libraries(ggml-cuda PRIVATE  CUDA::cudart_static CUDA::cublas_static)
            endif()
        endif()
    else()
        target_link_libraries(ggml-cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
    endif()

    if (GGML_CUDA_NO_VMM)
        # No VMM requested, no need to link directly with the cuda driver lib (libcuda.so)
    else()
        target_link_libraries(ggml-cuda PRIVATE CUDA::cuda_driver)
    endif()

    if (GGML_CUDA_NCCL)
        find_package(NCCL)
        if (NCCL_FOUND)
            add_compile_definitions(GGML_USE_NCCL)
            target_link_libraries(ggml-cuda PRIVATE NCCL::NCCL)
        else()
            message(STATUS "Warning: NCCL not found, performance for multiple CUDA GPUs will be suboptimal")
        endif()
    endif()

    set(CUDA_CXX_FLAGS "")

    set(CUDA_FLAGS -use_fast_math -extended-lambda)
    if (GGML_SHARED_KERNELS)
        # the module sees the architecture list of a build that embeds every kernel-file architecture (a forced include):
        # CUB's host dispatch accepts only a device code version in __CUDA_ARCH_LIST__ (an sm86 file under the PTX's 750: invalid device function),
        # and ggml_cuda_highest_compiled_arch tunes launches by it (common.cuh: the embedded list when no kernel file serves the card).
        # The list is redefined in the device pass too: CUB's namespace is named after it, and nvcc's host stub names the device pass's
        # namespace (host-only list: "'_V_300403_SM_750' is not a member of 'cub'")
        set(_kf_list "")
        foreach (_a ${GGML_CUDA_KF_ARCHS})
            string(REGEX MATCH "^[0-9]+" _n "${_a}")
            math(EXPR _n "${_n} * 10")
            list(APPEND _kf_list ${_n})
        endforeach()
        list(REMOVE_DUPLICATES _kf_list)
        list(SORT _kf_list COMPARE NATURAL)
        string(REPLACE ";" "," _kf_list "${_kf_list}")
        string(REGEX MATCHALL "[0-9]+" _kf_embed "${CMAKE_CUDA_ARCHITECTURES}")
        list(TRANSFORM _kf_embed APPEND 0)
        string(REPLACE ";" "," _kf_embed "${_kf_embed}")
        set(_kf_hdr ${CMAKE_CURRENT_BINARY_DIR}/kf-host-archs.h)
        file(CONFIGURE OUTPUT ${_kf_hdr} CONTENT "// generated (ggml-cuda/CMakeLists.txt, GGML_SHARED_KERNELS): the module sees the kernel files' architectures\n#ifndef __CUDA_ARCH__\n#define GGML_KF_HOST_ARCH\n#define GGML_KF_EMBED_ARCH_LIST ${_kf_embed}\n#endif\n#undef __CUDA_ARCH_LIST__\n#define __CUDA_ARCH_LIST__ ${_kf_list}\n")
        file(MD5 ${_kf_hdr} _kf_hdr_md5)
        list(APPEND CUDA_FLAGS -DGGML_KF_HDR=${_kf_hdr_md5})   # the header's content on the command line: ccache does not see a header forced in through -Xcompiler
        if (MSVC)
            list(APPEND CUDA_FLAGS -Xcompiler=/FIkf-host-archs.h)   # one token: CMake drops a repeated -Xcompiler, the next host flag would stand alone
        else()
            list(APPEND CUDA_FLAGS -Xcompiler=-include,kf-host-archs.h)   # by name, found through -I: a full path kept every new worktree from the compiler cache
        endif()
    endif()
    if (GGML_SHARED_KERNELS AND NOT CMAKE_CUDA_FLAGS MATCHES "-Xcicc")   # libnvvm rejects an option given twice
        list(APPEND CUDA_FLAGS -Xcicc -O1)   # fork: the fallback compiles about 6x faster; -O0 breaks __dp4a (unsupported operation)
    endif()

    if (GGML_CUDA_DEBUG)
        list(APPEND CUDA_FLAGS -lineinfo)
        add_compile_definitions(GGML_CUDA_DEBUG)
    endif()

    if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        # Options are:
        # - none (not recommended)
        # - speed (nvcc's default)
        # - balance
        # - size
        list(APPEND CUDA_FLAGS -compress-mode=${GGML_CUDA_COMPRESSION_MODE})
    endif()

    if (GGML_FATAL_WARNINGS)
        list(APPEND CUDA_FLAGS -Werror all-warnings)
    endif()

    if (GGML_ALL_WARNINGS AND NOT MSVC)
        set(NVCC_CMD ${CMAKE_CUDA_COMPILER} .c)
        if (NOT CMAKE_CUDA_HOST_COMPILER STREQUAL "")
            list(APPEND NVCC_CMD -ccbin ${CMAKE_CUDA_HOST_COMPILER})
        endif()

        execute_process(
            COMMAND ${NVCC_CMD} -Xcompiler --version
            OUTPUT_VARIABLE CUDA_CCFULLVER
            ERROR_QUIET
        )

        if (NOT CUDA_CCFULLVER MATCHES clang)
            set(CUDA_CCID "GNU")
            execute_process(
                COMMAND ${NVCC_CMD} -Xcompiler "-dumpfullversion -dumpversion"
                OUTPUT_VARIABLE CUDA_CCVER
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
        else()
            if (CUDA_CCFULLVER MATCHES Apple)
                set(CUDA_CCID "AppleClang")
            else()
                set(CUDA_CCID "Clang")
            endif()
            string(REGEX REPLACE "^.* version ([0-9.]*).*$" "\\1" CUDA_CCVER ${CUDA_CCFULLVER})
        endif()

        message(STATUS "CUDA host compiler is ${CUDA_CCID} ${CUDA_CCVER}")

        ggml_get_flags(${CUDA_CCID} ${CUDA_CCVER})
        list(APPEND CUDA_CXX_FLAGS ${CXX_FLAGS} ${GF_CXX_FLAGS})  # This is passed to -Xcompiler later
    endif()

    if (NOT MSVC)
        list(APPEND CUDA_CXX_FLAGS -Wno-pedantic)
    else()
        # CCCL 3.2 onwards will require a cpp-standard-compliant preprocessor for MSVC
        # https://github.com/NVIDIA/cccl/pull/6827
        list(APPEND CUDA_CXX_FLAGS /Zc:preprocessor)
    endif()

    list(JOIN   CUDA_CXX_FLAGS " " CUDA_CXX_FLAGS_JOINED)  # pass host compiler flags as a single argument

    if (NOT CUDA_CXX_FLAGS_JOINED STREQUAL "")
        list(APPEND CUDA_FLAGS -Xcompiler ${CUDA_CXX_FLAGS_JOINED})
    endif()

    target_compile_options(ggml-cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${CUDA_FLAGS}>")
else()
    message(FATAL_ERROR "CUDA Toolkit not found")
endif()
