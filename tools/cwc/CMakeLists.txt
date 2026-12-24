add_executable(cwc
    src/main.c
    src/simd_wc.c
    src/engine.c
)
target_include_directories(cwc PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cwc PRIVATE agentic_common)
agentic_configure_target(cwc)

add_executable(cwc_tests
    tests/test_cwc.c
    src/simd_wc.c
    src/engine.c
)
target_include_directories(cwc_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cwc_tests PRIVATE agentic_common)
agentic_configure_target(cwc_tests)

add_test(NAME cwc_unit_tests COMMAND cwc_tests)
