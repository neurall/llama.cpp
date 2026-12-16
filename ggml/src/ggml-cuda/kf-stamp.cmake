# fork: included by ggml-cuda and ggml-hip (both compile kfile-fork.cpp)
# fork: the device code's stamp, the last commit that changed it; kernels.idx carries the stamp of the files (line "rev <commit>", run.py nvbuild takes it from
# kf-stamp.txt of the build tree whose commands compiled them) and kfile-fork.cpp loads no kernel files of other device code. Configured again when HEAD moves
set(GGML_KF_ROOT ${CMAKE_CURRENT_LIST_DIR}/../../..)
execute_process(COMMAND git log -1 --format=%H -- ggml/src/ggml-cuda ggml/src/ggml-common.h ggml/src/ggml-impl.h ggml/include ":(exclude)ggml/src/ggml-cuda/*.cpp"
                WORKING_DIRECTORY ${GGML_KF_ROOT} OUTPUT_VARIABLE GGML_KF_REV OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git rev-parse --path-format=absolute --git-path logs/HEAD
                WORKING_DIRECTORY ${GGML_KF_ROOT} OUTPUT_VARIABLE GGML_KF_HEAD OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if (EXISTS "${GGML_KF_HEAD}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GGML_KF_HEAD}")
endif()
# the options the device code itself reads (#if in the kernels: GGML_CUDA_NO_FA, GGML_HIP_NO_MMQ_MFMA, QK_TBQ3_FORK); the others (FORCE_MMQ, graphs,
# VMM, peer copy, NCCL) only steer host code, and FA_QUANTS picks sources, which kernels.idx covers
if (GGML_KF_REV)
    set(GGML_KF_REV "${GGML_KF_REV}-fa${GGML_CUDA_FA}-mfma${GGML_HIP_MMQ_MFMA}-tbq${GGML_TBQ3_QK}")
endif()
if (NOT GGML_KF_REV)
    message(WARNING "${CMAKE_CURRENT_SOURCE_DIR}: no device code stamp (git log failed in ${GGML_KF_ROOT}): kernel files load only with GGML_CUDA_KERNEL_FILES=any")
endif()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/kf-stamp.txt "${GGML_KF_REV}\n")
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/kfile-fork.cpp PROPERTIES COMPILE_DEFINITIONS "GGML_KF_REV=\"${GGML_KF_REV}\"")
