set(CDU_CORE_SRCS
    src/cli.c
    src/model.c
    src/scan.c
    src/report.c
    src/ncdu.c
    src/tui.c
)

add_executable(cdu src/main.c ${CDU_CORE_SRCS})
target_include_directories(cdu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cdu)

add_executable(cdu_tests tests/test_unit.c ${CDU_CORE_SRCS})
target_include_directories(cdu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
agentic_configure_target(cdu_tests)
add_test(NAME cdu_unit_tests COMMAND cdu_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cdu_integration_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_integration.py $<TARGET_FILE:cdu>
    )
endif()
