set(CAWK_CORE_SRCS
    src/simd.c
    src/val.c
    src/regex.c
    src/parse.c
    src/compile.c
    src/vm.c
    src/cli.c
)

add_executable(cawk src/main.c ${CAWK_CORE_SRCS})
target_include_directories(cawk PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cawk NEEDS_PCRE2 NEEDS_MATH PCRE2_PREFIX CAWK)

add_executable(cawk_tests tests/test_unit.c ${CAWK_CORE_SRCS})
target_include_directories(cawk_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cawk_tests NEEDS_PCRE2 NEEDS_MATH PCRE2_PREFIX CAWK)
add_test(NAME cawk_unit_tests COMMAND cawk_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cawk_integration_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_integration.py $<TARGET_FILE:cawk>
    )
endif()
