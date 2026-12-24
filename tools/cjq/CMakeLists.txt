set(CJQ_CORE_SRCS
    src/simd.c
    src/val.c
    src/json_parse.c
    src/jq_parse.c
    src/jq_eval.c
    src/fast_path.c
    src/cli.c
)

add_executable(cjq src/main.c ${CJQ_CORE_SRCS})
target_include_directories(cjq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cjq NEEDS_PCRE2 NEEDS_MATH PCRE2_PREFIX CJQ)

add_executable(cjq_tests tests/test_unit.c ${CJQ_CORE_SRCS})
target_include_directories(cjq_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cjq_tests NEEDS_PCRE2 NEEDS_MATH PCRE2_PREFIX CJQ)
add_test(NAME cjq_unit_tests COMMAND cjq_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cjq_integration_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_integration.py $<TARGET_FILE:cjq>
    )
endif()
