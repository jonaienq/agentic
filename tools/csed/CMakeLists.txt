add_executable(csed
    src/main.c
    src/parse.c
    src/regex.c
    src/exec.c
    src/fast.c
    src/simd.c
)
target_include_directories(csed PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/common
)
target_link_libraries(csed PRIVATE agentic_common)
agentic_configure_target(csed NEEDS_PCRE2)

add_executable(csed_tests
    tests/test_csed.c
    src/parse.c
    src/regex.c
    src/exec.c
    src/fast.c
    src/simd.c
)
target_include_directories(csed_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/common
)
target_link_libraries(csed_tests PRIVATE agentic_common)
agentic_configure_target(csed_tests NEEDS_PCRE2)

add_test(NAME csed_unit_tests COMMAND csed_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME csed_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py
            --csed $<TARGET_FILE:csed>
    )
endif()
