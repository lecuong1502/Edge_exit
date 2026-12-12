# Test support: reads golden files written by edgeexit.oracle (docs/SPEC.md §6.8).
# Pure C++, no CUDA, so CI builds and tests it too. Never linked into the engine itself.
add_library(nanoinfer_testing src/golden.cpp)
target_include_directories(nanoinfer_testing PUBLIC include)

if(BUILD_TESTING)
  add_executable(nanoinfer_testing_tests tests/golden_test.cpp)
  target_link_libraries(nanoinfer_testing_tests PRIVATE nanoinfer_testing GTest::gtest_main)
  target_compile_definitions(nanoinfer_testing_tests PRIVATE
    EDGEEXIT_GOLDEN_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  gtest_discover_tests(nanoinfer_testing_tests)

  # Checks real golden files when they exist (they live in git-ignored data/); skips otherwise.
  add_executable(nanoinfer_golden_model_tests tests/golden_model_test.cpp)
  target_link_libraries(nanoinfer_golden_model_tests PRIVATE nanoinfer_testing GTest::gtest_main)
  target_compile_definitions(nanoinfer_golden_model_tests PRIVATE
    EDGEEXIT_DEFAULT_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/data/golden/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B")
  gtest_discover_tests(nanoinfer_golden_model_tests)
endif()
