add_executable(cwt
    src/main.c
    src/git_fast.c
    src/scan.c
)
target_include_directories(cwt PRIVATE
    ${PROJECT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cwt PRIVATE agentic_common)
agentic_configure_target(cwt)

add_executable(cwt_tests
    tests/test_cwt.c
    src/git_fast.c
    src/scan.c
)
target_include_directories(cwt_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cwt_tests PRIVATE agentic_common)
agentic_configure_target(cwt_tests)

add_test(NAME cwt_unit_tests COMMAND cwt_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cwt_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py $<TARGET_FILE:cwt>
    )
endif()
