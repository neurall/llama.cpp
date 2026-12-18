# fork: included by ggml-cuda and ggml-hip (both compile kfile-fork.cpp)
# fork: the device code's stamp (kf-stamp-gen.cmake: a hash of the kernel sources' contents and the options the device code reads); kernels.idx carries
# the stamp of its files (line "rev <stamp>", from kf-stamp.txt of the tree that compiled them) and kfile-fork.cpp loads no kernel files of other device code.
# Written at configure (a tree only configured, as the Windows host-only build's) and checked again at every build.
# The options: those the device code itself reads (#if in the kernels: GGML_CUDA_NO_FA, GGML_HIP_NO_MMQ_MFMA, QK_TBQ3_FORK); the others (FORCE_MMQ, graphs,
# VMM, peer copy, NCCL) only steer host code, and FA_QUANTS picks sources, which kernels.idx covers
get_filename_component(_ggml_kf_mod ${CMAKE_CURRENT_SOURCE_DIR} NAME)
set(_ggml_kf_args -DROOT=${CMAKE_CURRENT_LIST_DIR}/../../.. -DOUT=${CMAKE_CURRENT_BINARY_DIR} "-DFLAGS=fa${GGML_CUDA_FA}-mfma${GGML_HIP_MMQ_MFMA}-tbq${GGML_TBQ3_QK}"
                  -P ${CMAKE_CURRENT_LIST_DIR}/kf-stamp-gen.cmake)
execute_process(COMMAND ${CMAKE_COMMAND} ${_ggml_kf_args})
add_custom_target(${_ggml_kf_mod}-kf-stamp COMMAND ${CMAKE_COMMAND} ${_ggml_kf_args} BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/kf-stamp.h VERBATIM)
add_dependencies(${_ggml_kf_mod} ${_ggml_kf_mod}-kf-stamp)
target_include_directories(${_ggml_kf_mod} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
