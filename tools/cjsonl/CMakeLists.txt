add_executable(cjsonl
    src/main.c
    src/extract.c
    src/stats.c
    src/engine.c
    src/decompress.c
)
target_include_directories(cjsonl PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cjsonl PRIVATE agentic_common)
if(NOT AGENTIC_STATIC)
    target_link_libraries(cjsonl PRIVATE ${CMAKE_DL_LIBS})
endif()
agentic_configure_target(cjsonl NEEDS_MATH NEEDS_PCRE2)

add_executable(cjsonl_tests
    tests/test_cjsonl.c
    src/extract.c
    src/stats.c
    src/engine.c
    src/decompress.c
)
target_include_directories(cjsonl_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(cjsonl_tests PRIVATE agentic_common)
if(NOT AGENTIC_STATIC)
    target_link_libraries(cjsonl_tests PRIVATE ${CMAKE_DL_LIBS})
endif()
agentic_configure_target(cjsonl_tests NEEDS_MATH NEEDS_PCRE2)

add_test(NAME cjsonl_unit_tests COMMAND cjsonl_tests)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME cjsonl_parity_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity.py $<TARGET_FILE:cjsonl>
    )
endif()
