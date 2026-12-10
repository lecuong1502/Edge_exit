# NanoInfer: the C++/CUDA engine (ADR-0001). sm_89 only (ADR-0003).
add_library(nanoinfer src/device.cu src/device_check.cpp)
add_library(edgeexit::nanoinfer ALIAS nanoinfer)
target_include_directories(nanoinfer PUBLIC include)
target_link_libraries(nanoinfer PUBLIC CUDA::cudart)
target_compile_definitions(nanoinfer PRIVATE EDGEEXIT_VERSION="${PROJECT_VERSION}")

add_executable(nanoinfer_cli tools/nanoinfer_main.cpp)
set_target_properties(nanoinfer_cli PROPERTIES OUTPUT_NAME nanoinfer)
target_link_libraries(nanoinfer_cli PRIVATE nanoinfer)

if(BUILD_TESTING)
  add_executable(nanoinfer_tests tests/device_check_test.cpp)
  target_link_libraries(nanoinfer_tests PRIVATE nanoinfer GTest::gtest_main)
  gtest_discover_tests(nanoinfer_tests)

  # Tests that need an sm_89 GPU carry the "gpu" label: ctest -LE gpu skips them.
  add_executable(nanoinfer_gpu_tests tests/device_query_test.cpp)
  target_link_libraries(nanoinfer_gpu_tests PRIVATE nanoinfer GTest::gtest_main)
  gtest_discover_tests(nanoinfer_gpu_tests PROPERTIES LABELS gpu)

  add_test(NAME nanoinfer_cli.version COMMAND nanoinfer_cli --version)
  set_tests_properties(nanoinfer_cli.version PROPERTIES
    PASS_REGULAR_EXPRESSION "^nanoinfer ${PROJECT_VERSION}")
  add_test(NAME nanoinfer_cli.device COMMAND nanoinfer_cli device)
  set_tests_properties(nanoinfer_cli.device PROPERTIES LABELS gpu
    PASS_REGULAR_EXPRESSION "sm_89")
  add_test(NAME nanoinfer_cli.unknown_command COMMAND nanoinfer_cli frobnicate)
  set_tests_properties(nanoinfer_cli.unknown_command PROPERTIES WILL_FAIL TRUE)
endif()
