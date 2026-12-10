cmake_minimum_required(VERSION 3.28)
project(edgeexit VERSION 0.1.0 LANGUAGES CXX)

# NanoInfer needs CUDA; exitrules and edgeexit-replay do not (ADR-0004).
# CI builds with -DEDGEEXIT_ENABLE_CUDA=OFF because it has no GPU.
option(EDGEEXIT_ENABLE_CUDA "Build NanoInfer (requires the CUDA toolkit)" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall$<SEMICOLON>-Wextra$<SEMICOLON>-Wpedantic>)

include(CTest)
if(BUILD_TESTING)
  include(FetchContent)
  # Pinned by version and archive hash; license copied to third_party/googletest/LICENSE.
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)
endif()

add_subdirectory(nanoinfer/exitrules)

if(EDGEEXIT_ENABLE_CUDA)
  # sm_89 only, SASS only: no PTX that could be JIT-compiled differently on another
  # architecture. Bitwise determinism depends on this (ADR-0003).
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "89-real")
    message(FATAL_ERROR
      "NanoInfer supports sm_89 only (ADR-0003); do not set CMAKE_CUDA_ARCHITECTURES "
      "(got '${CMAKE_CUDA_ARCHITECTURES}').")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES 89-real)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit 12.9 REQUIRED)
  add_subdirectory(nanoinfer)
endif()
