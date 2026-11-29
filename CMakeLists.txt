cmake_minimum_required(VERSION 3.18...3.30)
project(dm100_3d_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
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

nanobind_add_module(
    _dm100_cpp
    STABLE_ABI
    NB_STATIC
    cpp/src/bindings.cpp
)

target_include_directories(_dm100_cpp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include")
target_compile_features(_dm100_cpp PRIVATE cxx_std_20)

if(MSVC)
    # Strict IEEE-754 float64 semantics matching Python/NumPy Golden Reference
    target_compile_options(_dm100_cpp PRIVATE /O2 /fp:precise /Zc:__cplusplus /W3 /EHsc)
else()
    target_compile_options(_dm100_cpp PRIVATE -O3 -fno-fast-math -Wall -Wextra)
endif()

install(TARGETS _dm100_cpp LIBRARY DESTINATION dm100_3d RUNTIME DESTINATION dm100_3d)
