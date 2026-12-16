# Cross build for Windows x64 on Linux (run.py xwin): clang/clang++ with the MSVC target (as W10's own cmake/x64-windows-llvm.cmake, so ggml's CPU variants get
# GNU-style -m flags) and lld, against the MSVC, Windows SDK and Vulkan files run.py fetches from W10 into $XWIN_ROOT
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(X $ENV{XWIN_ROOT})
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_C_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_CXX_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_AR llvm-ar)
set(CMAKE_RC_COMPILER llvm-rc)
set(CMAKE_MT ${CMAKE_CURRENT_LIST_DIR}/mt)
# after clang's own headers (intrin.h), like the system headers they are on Windows
set(INC "-idirafter ${X}/msvc/include -idirafter ${X}/sdk/Include/ucrt -idirafter ${X}/sdk/Include/um -idirafter ${X}/sdk/Include/shared")
set(CMAKE_C_FLAGS_INIT "${INC}")
set(CMAKE_CXX_FLAGS_INIT "${INC}")
set(CMAKE_RC_FLAGS_INIT "-I ${X}/sdk/Include/um -I ${X}/sdk/Include/shared")
set(LIBS "-fuse-ld=lld -L${X}/msvc/lib/x64 -L${X}/sdk/Lib/ucrt/x64 -L${X}/sdk/Lib/um/x64")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${LIBS}")   # CMake embeds the app manifest (common/win-app.manifest) itself
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${LIBS}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${LIBS}")
set(CMAKE_FIND_ROOT_PATH ${X})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
