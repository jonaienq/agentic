add_executable(crg
    src/main.c
    src/cli.c
    src/simd.c
    src/pattern.c
    src/ignore.c
    src/output.c
    src/search.c
    src/decompress.c
    src/cache.c
    src/walk.c
)
target_include_directories(crg PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(crg NEEDS_PCRE2 PCRE2_PREFIX CRG)

add_executable(crg_tests
    tests/test_unit.c
    src/simd.c
    src/pattern.c
    src/ignore.c
    src/cli.c
    src/output.c
    src/search.c
    src/decompress.c
    src/cache.c
)
target_include_directories(crg_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(crg_tests NEEDS_PCRE2 PCRE2_PREFIX CRG)
add_test(NAME crg_unit_tests COMMAND crg_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME crg_integration_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_integration.py $<TARGET_FILE:crg>
    )
endif()
