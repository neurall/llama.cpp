include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-storage.cpp
    server-storage.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
    server-models-list-fork.cpp
    server-models-list-fork.h
    server-hear-fork.cpp
    server-hear-fork.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Haiku")
    target_link_libraries(${TARGET} PUBLIC network)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-pictures-fork.cpp
    server-pictures-fork.h
    server-picture-request-fork.h
    server-service.cpp
    server-service.h
    server-tray-fork.cpp
    server-tray-fork.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

# fork: what a text model is told about the commands of a chat: a plain file beside the program, and a copy of it in the program for when that is gone
file(READ rules.ini TEACH_RULES)
configure_file(server-teach-rules-fork.h.in ${CMAKE_CURRENT_BINARY_DIR}/server-teach-rules-fork.h @ONLY)
# fork: the chat page
file(READ chat-fork.html CHAT_PAGE)
configure_file(server-chat-page-fork.h.in ${CMAKE_CURRENT_BINARY_DIR}/server-chat-page-fork.h @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS chat-fork.html)
configure_file(rules.ini ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/rules.ini COPYONLY)
configure_file(models.ini ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/models.ini COPYONLY)
install(FILES rules.ini models.ini DESTINATION ${CMAKE_INSTALL_BINDIR})

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

if(WIN32)
    target_link_libraries(${TARGET} PRIVATE user32 shell32)
endif()

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
