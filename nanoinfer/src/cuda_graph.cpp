#include "nanoinfer/cuda_graph.h"

#include "nanoinfer/device_array.h"

namespace nanoinfer {

Stream::Stream() { check_cuda(cudaStreamCreate(&stream_), "creating a CUDA stream"); }

Stream::~Stream() {
  if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

CudaGraph CudaGraph::capture(cudaStream_t stream, const std::function<void()>& launch) {
  // Thread-local mode: only calls from this thread that are unsafe during capture fail it.
  check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
             "starting a CUDA graph capture");
  cudaGraph_t graph = nullptr;
  try {
    launch();
  } catch (...) {
    cudaStreamEndCapture(stream, &graph);
    if (graph != nullptr) cudaGraphDestroy(graph);
    cudaGetLastError();
    throw;
  }
  check_cuda(cudaStreamEndCapture(stream, &graph), "capturing a CUDA graph");
  CudaGraph out;
  const cudaError_t err = cudaGraphInstantiate(&out.exec_, graph, 0);
  cudaGraphDestroy(graph);
  check_cuda(err, "instantiating a CUDA graph");
  return out;
}

CudaGraph::~CudaGraph() {
  if (exec_ != nullptr) cudaGraphExecDestroy(exec_);
}

void CudaGraph::launch(cudaStream_t stream) const {
  check_cuda(cudaGraphLaunch(exec_, stream), "launching a CUDA graph");
}

}  // namespace nanoinfer
