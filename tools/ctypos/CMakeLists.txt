add_library(ctypos_lib OBJECT
    src/dict.c
    src/config.c
    src/scan.c
)
target_include_directories(ctypos_lib PUBLIC
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(ctypos_lib PUBLIC agentic_common)
agentic_configure_target(ctypos_lib NEEDS_PCRE2)

add_executable(ctypos src/main.c)
target_include_directories(ctypos PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(ctypos PRIVATE ctypos_lib agentic_common)
agentic_configure_target(ctypos NEEDS_PCRE2)

add_executable(ctypos_tests tests/test_ctypos.c)
target_include_directories(ctypos_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(ctypos_tests PRIVATE ctypos_lib agentic_common)
target_compile_definitions(ctypos_tests PRIVATE CTYPOS_BIN_PATH="$<TARGET_FILE:ctypos>")
agentic_configure_target(ctypos_tests NEEDS_PCRE2)

enable_testing()
add_test(NAME ctypos_unit_tests COMMAND ctypos_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME ctypos_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py $<TARGET_FILE:ctypos>
    )
endif()
