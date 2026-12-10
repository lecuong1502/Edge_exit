# Stopping rules: the single source of truth for online runs and replay (ADR-0004).
# Pure C++; must never depend on CUDA.
add_library(exitrules src/version.cpp)
target_include_directories(exitrules PUBLIC include)

if(BUILD_TESTING)
  add_executable(exitrules_tests tests/version_test.cpp)
  target_link_libraries(exitrules_tests PRIVATE exitrules GTest::gtest_main)
  gtest_discover_tests(exitrules_tests)
endif()
