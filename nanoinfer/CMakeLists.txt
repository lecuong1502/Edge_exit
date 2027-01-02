# NanoInfer: the C++/CUDA engine (ADR-0001). sm_89 only (ADR-0003).

# The commit the engine was built from, regenerated at every build (cmake/nanoinfer_commit.cmake).
set(NANOINFER_COMMIT_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/generated/commit.cpp")
add_custom_target(nanoinfer_commit_source ALL
  COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -DOUT=${NANOINFER_COMMIT_SOURCE}
          -P ${PROJECT_SOURCE_DIR}/cmake/nanoinfer_commit.cmake
  BYPRODUCTS ${NANOINFER_COMMIT_SOURCE}
  COMMENT "Recording the commit the engine is built from")

# nanoinfer_core: the CUDA-free part of the engine (JSON, hashing, safetensors, model config and
# tensor layout, run specs, traces and their manifests). CI builds and tests it with
# -DEDGEEXIT_ENABLE_CUDA=OFF.
add_library(nanoinfer_core
  ${NANOINFER_COMMIT_SOURCE}
  src/io/answers.cpp
  src/io/json.cpp
  src/io/manifest.cpp
  src/io/mapped_file.cpp
  src/io/output_dir.cpp
  src/io/partial_files.cpp
  src/io/records.cpp
  src/io/run_spec.cpp
  src/io/safetensors.cpp
  src/io/sha256.cpp
  src/io/trace.cpp
  src/measure/measurement.cpp
  src/model/config.cpp
  src/model/weight_specs.cpp
  src/signals/boxed_answer.cpp
  src/signals/stop_strings.cpp
  src/signals/trial_confidence.cpp
  src/signals/checkpoints.cpp
  src/signals/signal_file.cpp
)
target_include_directories(nanoinfer_core PUBLIC include)
add_dependencies(nanoinfer_core nanoinfer_commit_source)
target_link_libraries(nanoinfer_core PRIVATE yyjson)

# Replay of stopping rules over stored signals (docs/SPEC.md §6.5). CUDA-free (ADR-0004).
add_library(nanoinfer_replay
  src/replay/replay.cpp
  src/replay/signal_dir.cpp
  src/replay/sweep.cpp
)
target_link_libraries(nanoinfer_replay PUBLIC nanoinfer_core exitrules)
add_executable(edgeexit_replay tools/edgeexit_replay_main.cpp)
set_target_properties(edgeexit_replay PROPERTIES OUTPUT_NAME edgeexit-replay)
target_link_libraries(edgeexit_replay PRIVATE nanoinfer_replay)

if(BUILD_TESTING)
  add_executable(nanoinfer_core_tests
    tests/answers_test.cpp
    tests/bf16_test.cpp
    tests/boxed_answer_test.cpp
    tests/stop_strings_test.cpp
    tests/trial_confidence_test.cpp
    tests/checkpoints_test.cpp
    tests/fp8_test.cpp
    tests/json_test.cpp
    tests/measurement_test.cpp
    tests/model_config_test.cpp
    tests/philox_test.cpp
    tests/weight_specs_test.cpp
    tests/output_dir_test.cpp
    tests/run_spec_test.cpp
    tests/safetensors_test.cpp
    tests/sha256_test.cpp
    tests/signal_file_test.cpp
    tests/trace_test.cpp
  )
  target_include_directories(nanoinfer_core_tests PRIVATE tests)
  target_link_libraries(nanoinfer_core_tests PRIVATE nanoinfer_core GTest::gtest_main)
  target_compile_definitions(nanoinfer_core_tests PRIVATE
    EDGEEXIT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  gtest_discover_tests(nanoinfer_core_tests)

  add_executable(nanoinfer_replay_tests tests/replay_test.cpp)
  target_link_libraries(nanoinfer_replay_tests PRIVATE nanoinfer_replay GTest::gtest_main)
  target_compile_definitions(nanoinfer_replay_tests PRIVATE
    EDGEEXIT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  gtest_discover_tests(nanoinfer_replay_tests)

  add_test(NAME edgeexit_replay.version COMMAND edgeexit_replay --version)
  set_tests_properties(edgeexit_replay.version PROPERTIES
    PASS_REGULAR_EXPRESSION "^edgeexit-replay ${PROJECT_VERSION}")
  add_test(NAME edgeexit_replay.needs_rules COMMAND edgeexit_replay --signals x --out y)
  set_tests_properties(edgeexit_replay.needs_rules PROPERTIES
    PASS_REGULAR_EXPRESSION "--rules is needed")
  add_test(NAME edgeexit_replay.unknown_option COMMAND edgeexit_replay --signal x)
  set_tests_properties(edgeexit_replay.unknown_option PROPERTIES
    PASS_REGULAR_EXPRESSION "unknown option --signal")

  # Loads the real main-matrix weights from the HF cache and checks them against their golden
  # sets in git-ignored data/; skips when either is absent, as on CI.
  add_executable(nanoinfer_real_weights_tests tests/real_weights_test.cpp)
  target_include_directories(nanoinfer_real_weights_tests PRIVATE tests)
  target_link_libraries(nanoinfer_real_weights_tests PRIVATE
    nanoinfer_core nanoinfer_testing GTest::gtest_main)
  target_compile_definitions(nanoinfer_real_weights_tests PRIVATE
    EDGEEXIT_DEFAULT_DATA_DIR="${EDGEEXIT_DEFAULT_DATA_DIR}")
  gtest_discover_tests(nanoinfer_real_weights_tests)
endif()

if(NOT EDGEEXIT_ENABLE_CUDA)
  return()
endif()

add_library(nanoinfer
  src/device.cu
  src/device_check.cpp
  src/kernels/argmax.cu
  src/kernels/attention.cu
  src/kernels/embedding.cu
  src/kernels/fp8_input.cu
  src/kernels/gemv.cu
  src/kernels/gemv_fp8.cu
  src/kernels/gemv_w3.cu
  src/kernels/gemv_w4.cu
  src/kernels/kv_store.cu
  src/kernels/logit_hash.cu
  src/kernels/mlp.cu
  src/kernels/residual_add.cu
  src/kernels/rmsnorm.cu
  src/kernels/rope.cu
  src/kernels/sample.cu
  src/kernels/softmax_entropy.cu
  src/measure/meter.cpp
  src/measure/nvml.cpp
  src/measure/phase_timer.cpp
  src/model/device_weights.cpp
  src/model/causal_lm.cpp
  src/runtime/answers.cpp
  src/runtime/generate.cpp
  src/runtime/run_setup.cpp
  src/runtime/side_branches.cpp
  src/runtime/signals.cpp
  src/runtime/cuda_graph.cpp
  src/runtime/decode.cpp
  src/runtime/kv_cache.cpp
  src/signals/extractor.cpp
  src/version.cpp
)
target_include_directories(nanoinfer PUBLIC include)
target_link_libraries(nanoinfer PUBLIC nanoinfer_core CUDA::cudart PRIVATE CUDA::nvml)
# Bitwise determinism (ADR-0003, docs/SPEC.md §4.7): the compiler must not decide where to fuse a
# multiply and an add, because it could decide differently in two instantiations of one kernel (for
# example for batch 1 and batch 4). Kernels write fmaf() where they want a fused operation.
# The other flags are nvcc's defaults, pinned: IEEE division and square root, denormals kept.
target_compile_options(nanoinfer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false -ftz=false -prec-div=true -prec-sqrt=true>)

add_executable(nanoinfer_cli tools/nanoinfer_main.cpp)
set_target_properties(nanoinfer_cli PROPERTIES OUTPUT_NAME nanoinfer)
target_link_libraries(nanoinfer_cli PRIVATE nanoinfer)

if(BUILD_TESTING)
  add_executable(nanoinfer_tests tests/device_check_test.cpp)
  target_link_libraries(nanoinfer_tests PRIVATE nanoinfer GTest::gtest_main)
  gtest_discover_tests(nanoinfer_tests)

  # Tests that need an sm_89 GPU carry the "gpu" label: ctest -LE gpu skips them.
  add_executable(nanoinfer_gpu_tests
    tests/device_query_test.cpp
    tests/device_weights_test.cpp
    tests/engine_answers_test.cpp
    tests/engine_signals_test.cpp
    tests/generate_test.cpp
    tests/hidden_states_test.cpp
    tests/cuda_graphs_test.cpp
    tests/decode_test.cpp
    tests/kv_cache_test.cpp
    tests/kv_fork_test.cpp
    tests/measure_test.cpp
    tests/side_branches_test.cpp
  )
  target_include_directories(nanoinfer_gpu_tests PRIVATE tests)
  target_link_libraries(nanoinfer_gpu_tests PRIVATE nanoinfer GTest::gtest_main)
  target_compile_definitions(nanoinfer_gpu_tests PRIVATE
    EDGEEXIT_DEFAULT_DATA_DIR="${EDGEEXIT_DEFAULT_DATA_DIR}"
    EDGEEXIT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  gtest_discover_tests(nanoinfer_gpu_tests PROPERTIES LABELS gpu)

  # T1 (docs/SPEC.md §9): every kernel against the golden set in git-ignored data/ (skipped when
  # absent), plus bitwise batch-invariance and edge cases on synthetic inputs.
  add_executable(nanoinfer_kernel_tests
    tests/kernels/argmax_test.cpp
    tests/kernels/attention_test.cpp
    tests/kernels/embedding_test.cpp
    tests/kernels/gemv_test.cpp
    tests/kernels/fp8_input_test.cpp
    tests/kernels/gemv_quantized_test.cpp
    tests/kernels/quantized_layers_test.cpp
    tests/kernels/kv_store_test.cpp
    tests/kernels/logit_hash_test.cpp
    tests/kernels/mlp_test.cpp
    tests/kernels/residual_add_test.cpp
    tests/kernels/rmsnorm_test.cpp
    tests/kernels/rope_test.cpp
    tests/kernels/sample_test.cpp
    tests/kernels/softmax_entropy_test.cpp
  )
  target_include_directories(nanoinfer_kernel_tests PRIVATE tests)
  target_link_libraries(nanoinfer_kernel_tests PRIVATE
    nanoinfer nanoinfer_testing GTest::gtest_main)
  target_compile_definitions(nanoinfer_kernel_tests PRIVATE
    EDGEEXIT_DEFAULT_DATA_DIR="${EDGEEXIT_DEFAULT_DATA_DIR}")
  gtest_discover_tests(nanoinfer_kernel_tests PROPERTIES LABELS gpu)

  # T2 (docs/SPEC.md §9): the whole model against the golden set and the real weights (skipped when
  # either is absent).
  add_executable(nanoinfer_model_tests tests/causal_lm_test.cpp tests/quantized_model_test.cpp)
  target_include_directories(nanoinfer_model_tests PRIVATE tests)
  target_link_libraries(nanoinfer_model_tests PRIVATE
    nanoinfer nanoinfer_testing GTest::gtest_main)
  target_compile_definitions(nanoinfer_model_tests PRIVATE
    EDGEEXIT_DEFAULT_DATA_DIR="${EDGEEXIT_DEFAULT_DATA_DIR}")
  gtest_discover_tests(nanoinfer_model_tests PROPERTIES LABELS gpu)

  add_test(NAME nanoinfer_cli.version COMMAND nanoinfer_cli --version)
  set_tests_properties(nanoinfer_cli.version PROPERTIES
    PASS_REGULAR_EXPRESSION "^nanoinfer ${PROJECT_VERSION}")
  add_test(NAME nanoinfer_cli.device COMMAND nanoinfer_cli device)
  set_tests_properties(nanoinfer_cli.device PROPERTIES LABELS gpu
    PASS_REGULAR_EXPRESSION "sm_89")
  add_test(NAME nanoinfer_cli.unknown_command COMMAND nanoinfer_cli frobnicate)
  set_tests_properties(nanoinfer_cli.unknown_command PROPERTIES WILL_FAIL TRUE)
  add_test(NAME nanoinfer_cli.generate_needs_a_spec COMMAND nanoinfer_cli generate --out x --model y)
  set_tests_properties(nanoinfer_cli.generate_needs_a_spec PROPERTIES
    PASS_REGULAR_EXPRESSION "generate needs --spec")
  add_test(NAME nanoinfer_cli.generate_unknown_option COMMAND nanoinfer_cli generate --sped x)
  set_tests_properties(nanoinfer_cli.generate_unknown_option PROPERTIES
    PASS_REGULAR_EXPRESSION "unknown option '--sped'")
  add_test(NAME nanoinfer_cli.generate_bad_batch COMMAND nanoinfer_cli generate --batch 17)
  set_tests_properties(nanoinfer_cli.generate_bad_batch PROPERTIES
    PASS_REGULAR_EXPRESSION "--batch needs 1 to 16, not 17")
  # Taken as an option: the command goes on to the next problem.
  add_test(NAME nanoinfer_cli.generate_no_cuda_graphs
    COMMAND nanoinfer_cli generate --no-cuda-graphs --out x --model y)
  set_tests_properties(nanoinfer_cli.generate_no_cuda_graphs PROPERTIES
    PASS_REGULAR_EXPRESSION "generate needs --spec")
  add_test(NAME nanoinfer_cli.generate_precision
    COMMAND nanoinfer_cli generate --precision bf16 --out x --model y)
  set_tests_properties(nanoinfer_cli.generate_precision PROPERTIES
    PASS_REGULAR_EXPRESSION "generate needs --spec")
  add_test(NAME nanoinfer_cli.generate_measure
    COMMAND nanoinfer_cli generate --measure --idle-seconds 3 --out x --model y)
  set_tests_properties(nanoinfer_cli.generate_measure PROPERTIES
    PASS_REGULAR_EXPRESSION "generate needs --spec")
  add_test(NAME nanoinfer_cli.generate_bad_idle_seconds COMMAND nanoinfer_cli generate --idle-seconds 0)
  set_tests_properties(nanoinfer_cli.generate_bad_idle_seconds PROPERTIES
    PASS_REGULAR_EXPRESSION "--idle-seconds needs 1 to 3600, not 0")
  add_test(NAME nanoinfer_cli.generate_bad_seed COMMAND nanoinfer_cli generate --seed -1)
  set_tests_properties(nanoinfer_cli.generate_bad_seed PROPERTIES
    PASS_REGULAR_EXPRESSION "--seed needs an unsigned 64-bit integer, not '-1'")
  add_test(NAME nanoinfer_cli.signals_needs_traces COMMAND nanoinfer_cli signals --model y --out x)
  set_tests_properties(nanoinfer_cli.signals_needs_traces PROPERTIES
    PASS_REGULAR_EXPRESSION "signals needs --traces")
  add_test(NAME nanoinfer_cli.signals_needs_work COMMAND nanoinfer_cli signals --traces z --model y --out x)
  set_tests_properties(nanoinfer_cli.signals_needs_work PROPERTIES
    PASS_REGULAR_EXPRESSION "signals needs --extractors or --hidden-layers")
  add_test(NAME nanoinfer_cli.signals_unknown_option COMMAND nanoinfer_cli signals --extractor x)
  set_tests_properties(nanoinfer_cli.signals_unknown_option PROPERTIES
    PASS_REGULAR_EXPRESSION "unknown option '--extractor'")
  add_test(NAME nanoinfer_cli.answers_needs_requests COMMAND nanoinfer_cli answers --traces z --model y --out x)
  set_tests_properties(nanoinfer_cli.answers_needs_requests PROPERTIES
    PASS_REGULAR_EXPRESSION "answers needs one of --requests and --step-stride")
  add_test(NAME nanoinfer_cli.answers_bad_batch COMMAND nanoinfer_cli answers --batch 0)
  set_tests_properties(nanoinfer_cli.answers_bad_batch PROPERTIES
    PASS_REGULAR_EXPRESSION "--batch needs 1 to 16, not 0")
endif()
