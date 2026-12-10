# Stopping rules: the single source of truth for online runs and replay (ADR-0004).
# Pure C++; must never depend on CUDA.
add_library(exitrules src/version.cpp)
add_library(edgeexit::exitrules ALIAS exitrules)
target_include_directories(exitrules PUBLIC include)
target_compile_definitions(exitrules PRIVATE EDGEEXIT_VERSION="${PROJECT_VERSION}")

if(BUILD_TESTING)
  add_executable(exitrules_tests tests/version_test.cpp)
  target_link_libraries(exitrules_tests PRIVATE exitrules GTest::gtest_main)
  target_compile_definitions(exitrules_tests
    PRIVATE EDGEEXIT_TEST_EXPECTED_VERSION="${PROJECT_VERSION}")
  gtest_discover_tests(exitrules_tests)
endif()
