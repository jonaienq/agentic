add_executable(csort
    src/main.c
    src/key.c
    src/radix.c
    src/merge.c
)
target_include_directories(csort PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(csort PRIVATE agentic_common)
agentic_configure_target(csort NEEDS_MATH)

add_executable(csort_tests
    tests/test_csort.c
    src/key.c
    src/radix.c
    src/merge.c
)
target_include_directories(csort_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(csort_tests PRIVATE agentic_common)
agentic_configure_target(csort_tests NEEDS_MATH)

add_test(NAME csort_unit_tests COMMAND csort_tests)
