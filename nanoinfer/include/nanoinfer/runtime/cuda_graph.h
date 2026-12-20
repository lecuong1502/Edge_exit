#pragma once

// An owned CUDA stream, and CUDA graphs captured on one (docs/SPEC.md §4.3).

#include <cuda_runtime.h>

#include <functional>
#include <utility>

// Work on a Stream is ordered with work on stream 0 only because stream 0 is the legacy default
// stream, which synchronizes with every blocking stream (runtime/decode.cpp relies on it).
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
#error "nanoinfer needs the legacy default stream; do not build with --default-stream per-thread"
#endif

namespace nanoinfer::runtime {

// A stream created with default flags, so it synchronizes with the legacy default stream: work
// on it is ordered with cudaMemcpy() and with launches on stream 0, both ways. Unlike stream 0,
// it can be captured into a CUDA graph. Capture assumes no other thread uses stream 0 meanwhile.
class Stream {
 public:
  Stream();  // Throws std::runtime_error if CUDA cannot create a stream.
  ~Stream();
  Stream(Stream&& other) noexcept : stream_(std::exchange(other.stream_, nullptr)) {}
  Stream& operator=(Stream&& other) noexcept {
    std::swap(stream_, other.stream_);
    return *this;
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

// An instantiated CUDA graph. Each launch runs the captured kernels with the arguments they were
// captured with, so everything that changes between launches must be read from device memory.
class CudaGraph {
 public:
  CudaGraph() = default;
  // Records the work `enqueue` puts on `stream`, without running it, and uploads the graph to the
  // device, so that its first launch allocates nothing. Throws std::runtime_error if capture,
  // instantiation, or the upload fails (as when the device lacks memory), and passes on what
  // `enqueue` throws; the stream is left out of capture either way.
  static CudaGraph capture(cudaStream_t stream, const std::function<void()>& enqueue);

  ~CudaGraph();
  CudaGraph(CudaGraph&& other) noexcept : exec_(std::exchange(other.exec_, nullptr)) {}
  CudaGraph& operator=(CudaGraph&& other) noexcept {
    std::swap(exec_, other.exec_);
    return *this;
  }
  CudaGraph(const CudaGraph&) = delete;
  CudaGraph& operator=(const CudaGraph&) = delete;

  // Queues one run of the graph on `stream` and returns without waiting.
  void launch(cudaStream_t stream) const;

 private:
  cudaGraphExec_t exec_ = nullptr;
};

}  // namespace nanoinfer::runtime
