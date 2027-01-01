# fork: cmake -DROOT=<source root> -DOUT=<dir> -DFLAGS=<device options> -P kf-stamp-gen.cmake
# The device code stamp: a hash of the CONTENTS of every file the kernels are compiled from (ggml-cuda's .cu/.cuh/.h, ggml-common.h, ggml-impl.h,
# ggml/include), so a commit that does not touch them keeps it and an uncommitted edit changes it. Line ends are normalized (a Windows checkout
# has CRLF): Linux and Windows trees of the same code have the same stamp. Writes OUT/kf-stamp.h and OUT/kf-stamp.txt only when the stamp changed,
# so kfile-fork.cpp is compiled again only then.
file(GLOB_RECURSE _f RELATIVE ${ROOT} ${ROOT}/ggml/src/ggml-cuda/*.cu ${ROOT}/ggml/src/ggml-cuda/*.cuh ${ROOT}/ggml/src/ggml-cuda/*.h ${ROOT}/ggml/include/*.h)
list(APPEND _f ggml/src/ggml-common.h ggml/src/ggml-impl.h)
list(FILTER _f EXCLUDE REGEX "ggml-cuda/(kfile-[^/]*|fuse-miss)-fork\\.h$")   # headers of the host alone (the loader, what complains of missed kernels): no kernel includes them
list(SORT _f)
set(_all "")
foreach (x ${_f})
    file(READ ${ROOT}/${x} c)
    string(REPLACE "\r" "" c "${c}")
    if (x MATCHES "\\.cu$")   # what the host prints is no device code: such a line changes no kernel
        string(REGEX REPLACE "[^\n]*(GGML_LOG_[A-Z]+|fprintf)[ ]*\\([^\n]*\n" "" c "${c}")
    endif()
    string(SHA256 h "${c}")
    string(APPEND _all "${x} ${h}\n")
endforeach()
string(SHA256 h "${_all}")
string(SUBSTRING ${h} 0 16 h)
set(stamp "${h}-${FLAGS}")
set(old "")
if (EXISTS ${OUT}/kf-stamp.txt)
    file(STRINGS ${OUT}/kf-stamp.txt old LIMIT_COUNT 1)
endif()
if (NOT old STREQUAL stamp OR NOT EXISTS ${OUT}/kf-stamp.h)
    file(WRITE ${OUT}/kf-stamp.h "#define GGML_KF_REV \"${stamp}\"\n")
    file(WRITE ${OUT}/kf-stamp.txt "${stamp}\n")
endif()
