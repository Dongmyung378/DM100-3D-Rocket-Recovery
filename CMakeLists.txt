cmake_minimum_required(VERSION 3.18...3.30)
project(dm100_3d_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(
    DM100_BUILD_STANDALONE_FSW
    "Build standalone C++20 dm100_fsw library, sanitizer tests, and UDP SIL daemon without Python or MuJoCo"
    OFF
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Target 1: Pure C++20 Flight Software (FSW) Static Library — ZERO MuJoCo/Python deps!
# ---------------------------------------------------------------------------
add_library(dm100_fsw STATIC cpp/src/fsw_lib.cpp)
set_target_properties(dm100_fsw PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(dm100_fsw PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include")
target_compile_features(dm100_fsw PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(dm100_fsw PRIVATE /O2 /fp:precise /Zc:__cplusplus /W3 /EHsc /utf-8)
else()
    target_compile_options(dm100_fsw PRIVATE -O3 -fno-fast-math -fno-math-errno -ffp-contract=off -Wall -Wextra)
endif()

# ---------------------------------------------------------------------------
# Optional Target: Standalone Native Binary UDP SIL FSW Daemon (ZERO Python/MuJoCo)
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/fsw_sil_daemon.cpp")
    add_executable(dm100_fsw_daemon cpp/src/fsw_sil_daemon.cpp)
    target_link_libraries(dm100_fsw_daemon PRIVATE dm100_fsw)
    target_compile_features(dm100_fsw_daemon PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(dm100_fsw_daemon PRIVATE /O2 /fp:precise /Zc:__cplusplus /W3 /EHsc /utf-8)
        target_link_libraries(dm100_fsw_daemon PRIVATE ws2_32)
    else()
        target_compile_options(dm100_fsw_daemon PRIVATE -O3 -fno-fast-math -fno-math-errno -ffp-contract=off -Wall -Wextra)
        if(WIN32)
            target_link_libraries(dm100_fsw_daemon PRIVATE ws2_32)
        endif()
    endif()
endif()

if(DM100_BUILD_STANDALONE_FSW)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(fsw_sanitizer_test cpp/tests/fsw_sanitizer_test.cpp)
        target_link_libraries(fsw_sanitizer_test PRIVATE dm100_fsw)
        target_compile_features(fsw_sanitizer_test PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_options(fsw_sanitizer_test PRIVATE /O2 /fp:precise /Zc:__cplusplus /W3 /EHsc /utf-8)
        else()
            target_compile_options(fsw_sanitizer_test PRIVATE -O1 -g -fno-omit-frame-pointer -ffp-contract=off -Wall -Wextra -Werror)
        endif()
        add_test(NAME fsw_sanitizer_test COMMAND fsw_sanitizer_test)
    endif()
    return()
endif()

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE _nb_res
)
if(NOT _nb_res EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind cmake_dir via ${Python_EXECUTABLE}")
endif()
find_package(nanobind CONFIG REQUIRED)

# Auto-detect MuJoCo C headers from the active Python mujoco wheel (Plant-only!)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import mujoco, pathlib; print((pathlib.Path(mujoco.__file__).parent / 'include').as_posix())"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE MUJOCO_INCLUDE_DIR
    RESULT_VARIABLE _mj_res
)
if(NOT _mj_res EQUAL 0 OR NOT EXISTS "${MUJOCO_INCLUDE_DIR}/mujoco/mujoco.h")
    message(FATAL_ERROR "Failed to locate mujoco/mujoco.h via ${Python_EXECUTABLE} (got '${MUJOCO_INCLUDE_DIR}')")
endif()

# ---------------------------------------------------------------------------
# Target 2: nanobind Python Extension (Plant + MuJoCo C Bridge + FSW bindings)
# ---------------------------------------------------------------------------
nanobind_add_module(
    _dm100_cpp
    STABLE_ABI
    NB_STATIC
    cpp/src/bindings.cpp
    cpp/src/bindings_v22.cpp
)
target_link_libraries(_dm100_cpp PRIVATE dm100_fsw)
target_include_directories(_dm100_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
    "${MUJOCO_INCLUDE_DIR}"
)
target_compile_features(_dm100_cpp PRIVATE cxx_std_20)

if(MSVC)
    # Strict IEEE-754 float64 semantics matching Python/NumPy Golden Reference
    target_compile_options(_dm100_cpp PRIVATE /O2 /fp:precise /Zc:__cplusplus /W3 /EHsc /utf-8)
else()
    target_compile_options(_dm100_cpp PRIVATE -O3 -fno-fast-math -fno-math-errno -ffp-contract=off -Wall -Wextra)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(_dm100_cpp PRIVATE -flto=auto)
        target_link_options(_dm100_cpp PRIVATE -flto=auto)
    endif()
    target_link_libraries(_dm100_cpp PRIVATE ${CMAKE_DL_LIBS})
endif()

install(TARGETS _dm100_cpp LIBRARY DESTINATION dm100_3d RUNTIME DESTINATION dm100_3d)
if(TARGET dm100_fsw_daemon)
    install(TARGETS dm100_fsw_daemon RUNTIME DESTINATION dm100_3d)
endif()
