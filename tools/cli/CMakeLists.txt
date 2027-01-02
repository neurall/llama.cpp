# llama-cli-impl: CLI logic, reusable by app

set(TARGET llama-cli-impl)

add_library(${TARGET} cli.cpp
                      cli-client.cpp
                      cli-context.cpp
                      cli-download-fork.cpp
                      ../mtmd/debug/mtmd-gen-image.cpp
                      ../tts/tts.cpp)
# fork: pictures, clips and speech from the same program: -m with the model's files, -p, -o
set_source_files_properties(../mtmd/debug/mtmd-gen-image.cpp ../tts/tts.cpp PROPERTIES COMPILE_DEFINITIONS LLAMA_PART_OF_CLI SKIP_UNITY_BUILD_INCLUSION ON)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ../server ../mtmd)
target_link_libraries(${TARGET} PUBLIC llama-server-impl llama-common ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE mtmd vendor::sheredom)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-cli executable

set(TARGET llama-cli)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE llama-cli-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
