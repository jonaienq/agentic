set(CFD_SOURCES
    src/main.c
    src/cli.c
    src/simd.c
    src/matcher.c
    src/ignore.c
    src/walk.c
    src/output.c
    src/git_index.c
)

add_executable(cfd ${CFD_SOURCES})
target_include_directories(cfd PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cfd NEEDS_PCRE2 PCRE2_PREFIX CFD)
if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(cfd PRIVATE -Wno-gnu-zero-variadic-macro-arguments)
endif()

add_executable(cfd_tests
    tests/test_unit.c
    src/simd.c
    src/matcher.c
    src/ignore.c
    src/cli.c
    src/output.c
    src/git_index.c
)
target_include_directories(cfd_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cfd_tests NEEDS_PCRE2 PCRE2_PREFIX CFD)
if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(cfd_tests PRIVATE -Wno-gnu-zero-variadic-macro-arguments)
endif()
add_test(NAME cfd_unit_tests COMMAND cfd_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cfd_integration_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_integration.py --cfd $<TARGET_FILE:cfd>
    )
endif()
