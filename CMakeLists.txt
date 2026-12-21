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
add_compile_definitions(EDGEEXIT_VERSION="${PROJECT_VERSION}")

include(CTest)
include(FetchContent)

# JSON reader and writer for run specs, manifests, and traces (C, MIT). Pinned by version and
# archive hash; license copied to third_party/yyjson/LICENSE.
FetchContent_Declare(
  yyjson
  URL https://github.com/ibireme/yyjson/archive/refs/tags/0.13.0.tar.gz
  URL_HASH SHA256=34e0f62a2bc11ab20d601e8ca1cc2b2079503aa45119a19133d89d19b94a0fae
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(YYJSON_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(yyjson)

if(BUILD_TESTING)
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

# The golden set tests read unless EDGEEXIT_GOLDEN_DIR is set in the environment (SPEC §6.8).
set(EDGEEXIT_DEFAULT_GOLDEN_DIR
  "${PROJECT_SOURCE_DIR}/data/golden/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B")
# The same model's quantized models, one directory per precision, unless EDGEEXIT_QUANTIZED_DIR is
# set in the environment (SPEC §4.2).
set(EDGEEXIT_DEFAULT_QUANTIZED_DIR "${PROJECT_SOURCE_DIR}/data/quantized/r1-distill-qwen-1.5b")

add_subdirectory(nanoinfer/exitrules)
add_subdirectory(nanoinfer/testing)  # golden-file reader for tests; CUDA-free

if(EDGEEXIT_ENABLE_CUDA)
  # sm_89 only, SASS only: no PTX that could be JIT-compiled differently on another
  # architecture. Bitwise determinism depends on this (ADR-0003).
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "89-real")
    message(FATAL_ERROR
      "NanoInfer builds SASS for sm_89 only (ADR-0003): leave CMAKE_CUDA_ARCHITECTURES "
      "unset or set it to 89-real (got '${CMAKE_CUDA_ARCHITECTURES}').")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES 89-real)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # Pin the toolkit minor version: a different ptxas may emit different SASS, which
  # would break bitwise identity between machines (ADR-0003).
  find_package(CUDAToolkit REQUIRED)
  if(NOT CUDAToolkit_VERSION_MAJOR EQUAL 12 OR NOT CUDAToolkit_VERSION_MINOR EQUAL 9)
    message(FATAL_ERROR "NanoInfer requires CUDA 12.9.x (found ${CUDAToolkit_VERSION}).")
  endif()
endif()

# Always added: nanoinfer_core (I/O and model config) is CUDA-free and built by CI; the CUDA
# targets inside are guarded by EDGEEXIT_ENABLE_CUDA.
add_subdirectory(nanoinfer)
