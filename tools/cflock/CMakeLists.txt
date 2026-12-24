add_executable(cflock
    src/main.c
    src/lock.c
)
target_include_directories(cflock PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cflock PRIVATE agentic_common)
agentic_configure_target(cflock)
target_compile_options(cflock PRIVATE
    $<$<AND:$<CONFIG:Release>,$<C_COMPILER_ID:Clang,AppleClang>>:-Oz>
    $<$<AND:$<CONFIG:Release>,$<NOT:$<C_COMPILER_ID:Clang,AppleClang>>>:-Os>
    $<$<CONFIG:Release>:-fno-unwind-tables>
    $<$<CONFIG:Release>:-fno-asynchronous-unwind-tables>
)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(cflock PRIVATE $<$<CONFIG:Release>:-moutline>)
endif()

add_executable(cflock_tests
    tests/test_cflock.c
    src/lock.c
)
target_include_directories(cflock_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cflock_tests PRIVATE agentic_common)
agentic_configure_target(cflock_tests)
target_compile_definitions(cflock_tests PRIVATE
    CFLOCK_BIN_PATH="$<TARGET_FILE:cflock>"
)
add_dependencies(cflock_tests cflock)

enable_testing()
add_test(NAME cflock_unit_tests COMMAND cflock_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cflock_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py $<TARGET_FILE:cflock>
    )
endif()
