add_library(cyq_core OBJECT
    src/val.c
    src/parse_json.c
    src/parse_toml.c
    src/parse_yaml.c
    src/emit.c
    src/query.c
    src/fast_path.c
)
target_include_directories(cyq_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/common
)
target_link_libraries(cyq_core PUBLIC agentic_common Threads::Threads)
agentic_configure_target(cyq_core NEEDS_MATH)

add_executable(cyq src/main.c)
target_include_directories(cyq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/common
)
target_link_libraries(cyq PRIVATE cyq_core agentic_common)
agentic_configure_target(cyq NEEDS_MATH)

add_executable(cyq_tests tests/test_cyq.c)
target_include_directories(cyq_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/common
)
target_link_libraries(cyq_tests PRIVATE cyq_core agentic_common)
agentic_configure_target(cyq_tests NEEDS_MATH)

add_test(NAME cyq_unit_tests COMMAND cyq_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cyq_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py $<TARGET_FILE:cyq>
    )
endif()
