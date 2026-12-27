cmake_minimum_required(VERSION 3.25)
project(agentic VERSION 0.4.2 LANGUAGES C)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

option(AGENTIC_NATIVE_ARCH "Build with -march=native / -mcpu=native" ON)
option(AGENTIC_ENABLE_LTO "Enable Link-Time Optimization in Release" ON)
option(AGENTIC_ENABLE_PCRE2 "Use PCRE2 JIT if installed (lazy dlopen by default)" ON)
option(AGENTIC_STATIC "Build statically linked executables" OFF)
option(AGENTIC_PGO_GENERATE "Build with PGO profile generation" OFF)
set(AGENTIC_PGO_DIR "${CMAKE_BINARY_DIR}/pgo-data" CACHE PATH "Directory for GCC PGO profile data")
set(AGENTIC_PGO_USE "" CACHE STRING "Path to merged PGO profdata file (Clang) or profile directory (GCC)")

if(AGENTIC_PGO_GENERATE AND NOT AGENTIC_PGO_USE STREQUAL "")
    message(FATAL_ERROR "AGENTIC_PGO_GENERATE and AGENTIC_PGO_USE cannot both be set")
endif()

set(AGENTIC_IS_SANITIZER OFF)
if(CMAKE_C_FLAGS MATCHES "-fsanitize"
   OR CMAKE_C_FLAGS_RELEASE MATCHES "-fsanitize"
   OR CMAKE_C_FLAGS_RELWITHDEBINFO MATCHES "-fsanitize")
    set(AGENTIC_IS_SANITIZER ON)
endif()

if((CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo") AND NOT AGENTIC_IS_SANITIZER)
    if(AGENTIC_PGO_GENERATE)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang")
            message(STATUS "PGO: Clang IR instrumentation enabled (-fprofile-instr-generate)")
        elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
            message(STATUS "PGO: GCC instrumentation enabled (${AGENTIC_PGO_DIR})")
        endif()
    elseif(NOT AGENTIC_PGO_USE STREQUAL "")
        message(STATUS "PGO: profile-guided optimization enabled (${AGENTIC_PGO_USE})")
    endif()
endif()

include(CheckCCompilerFlag)
find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter)

add_compile_definitions(
    AGENTIC_VERSION="${PROJECT_VERSION}"
    CFD_VERSION="${PROJECT_VERSION}"
    CRG_VERSION="${PROJECT_VERSION}"
    CJQ_VERSION="${PROJECT_VERSION}"
    CAWK_VERSION="${PROJECT_VERSION}"
    CDU_VERSION="${PROJECT_VERSION}"
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_compile_definitions(_GNU_SOURCE)
endif()

set(AGENTIC_PCRE2_MODE "NONE")
if(AGENTIC_ENABLE_PCRE2)
    find_path(PCRE2_INCLUDE_DIR pcre2.h
        HINTS /opt/homebrew/include /usr/local/include /usr/include)
    if(AGENTIC_STATIC)
        find_library(PCRE2_STATIC_LIBRARY NAMES libpcre2-8.a
            HINTS /opt/homebrew/lib /usr/local/lib /usr/lib /usr/lib64)
        if(PCRE2_INCLUDE_DIR AND PCRE2_STATIC_LIBRARY)
            set(AGENTIC_PCRE2_MODE "STATIC")
            message(STATUS "PCRE2 found (static): ${PCRE2_STATIC_LIBRARY}")
        endif()
    else()
        find_library(PCRE2_LIBRARY NAMES pcre2-8
            HINTS /opt/homebrew/lib /usr/local/lib /usr/lib /usr/lib64)
        if(PCRE2_INCLUDE_DIR AND PCRE2_LIBRARY)
            set(AGENTIC_PCRE2_MODE "DLOPEN")
            message(STATUS "PCRE2 found (lazy dlopen): ${PCRE2_LIBRARY}")
        endif()
    endif()
endif()

set(AGENTIC_HAS_FNO_PLT OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT AGENTIC_STATIC
   AND NOT CMAKE_C_FLAGS MATCHES "-fsanitize")
    set(_saved "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} -Werror")
    check_c_compiler_flag("-fno-plt" AGENTIC_HAS_FNO_PLT)
    set(CMAKE_REQUIRED_FLAGS "${_saved}")
endif()

function(agentic_configure_target tgt)
    cmake_parse_arguments(ARG "NEEDS_PCRE2;NEEDS_MATH" "PCRE2_PREFIX" "" ${ARGN})
    if(NOT ARG_PCRE2_PREFIX)
        set(ARG_PCRE2_PREFIX "AGENTIC")
    endif()
    target_include_directories(${tgt} AFTER PRIVATE ${CMAKE_SOURCE_DIR}/common)
    target_link_libraries(${tgt} PRIVATE Threads::Threads)
    if(ARG_NEEDS_MATH)
        target_link_libraries(${tgt} PRIVATE m)
    endif()
    if(ARG_NEEDS_PCRE2)
        if(AGENTIC_PCRE2_MODE STREQUAL "STATIC")
            target_compile_definitions(${tgt} PRIVATE
                ${ARG_PCRE2_PREFIX}_HAVE_PCRE2=1
                PCRE2_CODE_UNIT_WIDTH=8
            )
            target_include_directories(${tgt} PRIVATE ${PCRE2_INCLUDE_DIR})
            target_link_libraries(${tgt} PRIVATE ${PCRE2_STATIC_LIBRARY})
        elseif(AGENTIC_PCRE2_MODE STREQUAL "DLOPEN")
            target_compile_definitions(${tgt} PRIVATE
                ${ARG_PCRE2_PREFIX}_HAVE_PCRE2=1
                ${ARG_PCRE2_PREFIX}_PCRE2_DLOPEN=1
                ${ARG_PCRE2_PREFIX}_PCRE2_LIB_PATH="${PCRE2_LIBRARY}"
                PCRE2_CODE_UNIT_WIDTH=8
            )
            target_include_directories(${tgt} PRIVATE ${PCRE2_INCLUDE_DIR})
            target_link_libraries(${tgt} PRIVATE ${CMAKE_DL_LIBS})
        endif()
    endif()
    if(AGENTIC_STATIC)
        target_link_options(${tgt} PRIVATE -static)
    endif()
    target_compile_options(${tgt} PRIVATE
        -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes -Wmissing-prototypes -Wundef
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release>:-fno-math-errno>
        $<$<CONFIG:Release>:-fomit-frame-pointer>
    )
    if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
        if(AGENTIC_NATIVE_ARCH)
            if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
                target_compile_options(${tgt} PRIVATE -mcpu=native)
            else()
                target_compile_options(${tgt} PRIVATE -march=native)
            endif()
        endif()
        if(AGENTIC_ENABLE_LTO)
            if(CMAKE_C_COMPILER_ID MATCHES "Clang")
                target_compile_options(${tgt} PRIVATE -flto=full)
                target_link_options(${tgt} PRIVATE -flto=full)
            else()
                target_compile_options(${tgt} PRIVATE -flto=auto)
                target_link_options(${tgt} PRIVATE -flto=auto)
            endif()
        endif()
        if(NOT AGENTIC_IS_SANITIZER)
            if(AGENTIC_PGO_GENERATE)
                # Disable fast _exit() paths during instrumentation so runtime
                # atexit() handlers flush .profraw / .gcda profile counters.
                target_compile_definitions(${tgt} PRIVATE
                    AGENTIC_PGO_GENERATE=1
                    CFD_PGO_GENERATE=1
                    CRG_PGO_GENERATE=1
                    CJQ_PGO_GENERATE=1
                    CAWK_PGO_GENERATE=1
                    CDU_PGO_GENERATE=1
                )
                if(CMAKE_C_COMPILER_ID MATCHES "Clang")
                    target_compile_options(${tgt} PRIVATE -fprofile-instr-generate)
                    target_link_options(${tgt} PRIVATE -fprofile-instr-generate)
                elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
                    target_compile_options(${tgt} PRIVATE
                        -fprofile-generate=${AGENTIC_PGO_DIR}
                        -fprofile-prefix-path=${CMAKE_BINARY_DIR}
                        -fprofile-update=atomic
                    )
                    target_link_options(${tgt} PRIVATE
                        -fprofile-generate=${AGENTIC_PGO_DIR}
                        -fprofile-update=atomic
                    )
                endif()
            elseif(NOT AGENTIC_PGO_USE STREQUAL "")
                if(CMAKE_C_COMPILER_ID MATCHES "Clang")
                    target_compile_options(${tgt} PRIVATE
                        -fprofile-instr-use=${AGENTIC_PGO_USE}
                        -Wno-profile-instr-out-of-date
                        -Wno-profile-instr-unprofiled
                    )
                elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
                    target_compile_options(${tgt} PRIVATE
                        -fprofile-use=${AGENTIC_PGO_USE}
                        -fprofile-prefix-path=${CMAKE_BINARY_DIR}
                        -fprofile-correction
                        -Wno-missing-profile
                        -Wno-coverage-mismatch
                    )
                    target_link_options(${tgt} PRIVATE
                        -fprofile-use=${AGENTIC_PGO_USE}
                        -fprofile-correction
                        -Wno-missing-profile
                        -Wno-coverage-mismatch
                    )
                endif()
            endif()
        endif()
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_compile_options(${tgt} PRIVATE -fvisibility=hidden -ffunction-sections -fdata-sections)
            if(CMAKE_BUILD_TYPE STREQUAL "Release")
                target_link_options(${tgt} PRIVATE -Wl,--gc-sections)
                if(AGENTIC_HAS_FNO_PLT)
                    target_compile_options(${tgt} PRIVATE -fno-plt)
                endif()
            endif()
        elseif(APPLE AND CMAKE_BUILD_TYPE STREQUAL "Release")
            target_link_options(${tgt} PRIVATE -Wl,-dead_strip)
        endif()
    endif()
endfunction()

# Shared C23 runtime utilities object library (LTO/toolchain-agnostic)
add_library(agentic_common OBJECT common/common.c)
agentic_configure_target(agentic_common)

enable_testing()

# Core filesystem, search & structured-data tools
add_subdirectory(cfd)
add_subdirectory(crg)
add_subdirectory(cjq)
add_subdirectory(cawk)
add_subdirectory(cdu)

# Agentic workflow tools
add_subdirectory(cyq)
add_subdirectory(cflock)
add_subdirectory(csd)
add_subdirectory(cjsonl)
add_subdirectory(ctypos)
add_subdirectory(cwt)

# Streaming text & pipeline tools
add_subdirectory(csed)
add_subdirectory(csort)
add_subdirectory(cuniq)
add_subdirectory(cwc)

if(Python3_Interpreter_FOUND)
    add_test(
        NAME agentic_integration_tests
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_integration.py
            --cyq $<TARGET_FILE:cyq>
            --cflock $<TARGET_FILE:cflock>
            --csd $<TARGET_FILE:csd>
            --cjsonl $<TARGET_FILE:cjsonl>
            --ctypos $<TARGET_FILE:ctypos>
            --cwt $<TARGET_FILE:cwt>
            --csed $<TARGET_FILE:csed>
            --csort $<TARGET_FILE:csort>
            --cuniq $<TARGET_FILE:cuniq>
            --cwc $<TARGET_FILE:cwc>
    )
endif()
