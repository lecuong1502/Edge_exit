# Stopping rules: the single source of truth for online runs and replay (ADR-0004).
# Pure C++; must never depend on CUDA.
add_library(exitrules src/rules.cpp src/version.cpp)
target_include_directories(exitrules PUBLIC include)
# A rule must decide the same on every machine: no fused multiply-add where one has it.
target_compile_options(exitrules PRIVATE -ffp-contract=off)

if(BUILD_TESTING)
  add_executable(exitrules_tests tests/rules_test.cpp tests/version_test.cpp)
  target_link_libraries(exitrules_tests PRIVATE exitrules GTest::gtest_main)
  gtest_discover_tests(exitrules_tests)
endif()
