add_executable(csd
    src/main.c
    src/engine.c
    src/diff.c
)
target_include_directories(csd PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/common
)
target_link_libraries(csd PRIVATE agentic_common)
agentic_configure_target(csd NEEDS_PCRE2)

add_executable(csd_tests
    tests/test_csd.c
    src/engine.c
    src/diff.c
)
target_include_directories(csd_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/common
)
target_link_libraries(csd_tests PRIVATE agentic_common)
agentic_configure_target(csd_tests NEEDS_PCRE2)

add_test(NAME csd_unit_tests COMMAND csd_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME csd_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py
            --csd $<TARGET_FILE:csd>
    )
endif()
