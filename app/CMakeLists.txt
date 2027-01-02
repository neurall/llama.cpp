set(TARGET llama-app)

add_executable(${TARGET} llama.cpp download.cpp service.cpp)
set_target_properties(${TARGET} PROPERTIES
    OUTPUT_NAME llama
    PDB_NAME ${TARGET}
)

target_link_libraries(${TARGET} PRIVATE
    llama-server-impl
    llama-cli-impl
    llama-completion-impl
    llama-bench-impl
    llama-batched-bench-impl
    llama-fit-params-impl
    llama-quantize-impl
    llama-perplexity-impl
)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# Automatically add all files from the 'licenses' directory
file(GLOB EXTRA_LICENSES "${PROJECT_SOURCE_DIR}/licenses/LICENSE-*")

foreach(FILE_PATH ${EXTRA_LICENSES})
    get_filename_component(FILE_NAME "${FILE_PATH}" NAME)
    string(REGEX REPLACE "^LICENSE-" "" NAME "${FILE_NAME}")
    license_add_file("${NAME}" "${FILE_PATH}")
endforeach()

license_generate(${TARGET})

# fork: the same program under its own name
add_executable(sparky llama.cpp download.cpp service.cpp ${CMAKE_BINARY_DIR}/license.cpp)
get_target_property(APP_LIBS ${TARGET} LINK_LIBRARIES)
target_link_libraries(sparky PRIVATE ${APP_LIBS})
target_compile_features(sparky PRIVATE cxx_std_17)
set_target_properties(sparky PROPERTIES OUTPUT_NAME sp)
if(WIN32)
    enable_language(RC)
    target_sources(sparky PRIVATE sparky.rc)
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} sparky RUNTIME)
endif()
