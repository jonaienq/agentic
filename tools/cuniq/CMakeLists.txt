add_executable(cuniq
    src/main.c
    src/hash.c
    src/engine.c
)
target_include_directories(cuniq PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cuniq PRIVATE agentic_common)
agentic_configure_target(cuniq)

add_executable(cuniq_tests
    tests/test_cuniq.c
    src/hash.c
    src/engine.c
)
target_include_directories(cuniq_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cuniq_tests PRIVATE agentic_common)
agentic_configure_target(cuniq_tests)

add_test(NAME cuniq_unit_tests COMMAND cuniq_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cuniq_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py $<TARGET_FILE:cuniq>
    )
endif()
