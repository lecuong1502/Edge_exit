#include "nanoinfer/measure/nvml.h"

#include <cuda_runtime.h>
#include <nvml.h>

#include <stdexcept>
#include <string>

#include "nanoinfer/device_array.h"

namespace nanoinfer::measure {

// clocks_event_reason_names() writes bit i under the name of NVML's value 1 << i.
static_assert(nvmlClocksEventReasonGpuIdle == 1 << 0);
static_assert(nvmlClocksEventReasonApplicationsClocksSetting == 1 << 1);
static_assert(nvmlClocksEventReasonSwPowerCap == 1 << 2);
static_assert(nvmlClocksThrottleReasonHwSlowdown == 1 << 3);
static_assert(nvmlClocksEventReasonSyncBoost == 1 << 4);
static_assert(nvmlClocksEventReasonSwThermalSlowdown == 1 << 5);
static_assert(nvmlClocksThrottleReasonHwThermalSlowdown == 1 << 6);
static_assert(nvmlClocksThrottleReasonHwPowerBrakeSlowdown == 1 << 7);
static_assert(nvmlClocksEventReasonDisplayClockSetting == 1 << 8);

namespace {

void check_nvml(nvmlReturn_t r, const std::string& what) {
  if (r != NVML_SUCCESS) throw std::runtime_error(what + " failed: " + nvmlErrorString(r));
}

}  // namespace

Nvml::Nvml() {
  int cuda_device = 0;
  check_cuda(cudaGetDevice(&cuda_device), "cudaGetDevice");
  char bus_id[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE] = {};
  check_cuda(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, cuda_device),
             "reading the PCI bus ID of CUDA device " + std::to_string(cuda_device));
  check_nvml(nvmlInit_v2(), "nvmlInit");
  nvmlDevice_t device = nullptr;
  const nvmlReturn_t r = nvmlDeviceGetHandleByPciBusId_v2(bus_id, &device);
  if (r != NVML_SUCCESS) {
    nvmlShutdown();
    check_nvml(r, std::string("finding the device at PCI bus ") + bus_id + " in NVML");
  }
  device_ = device;
}

Nvml::~Nvml() { nvmlShutdown(); }

std::string Nvml::device_name() const {
  char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE] = {};
  check_nvml(nvmlDeviceGetName(device_, name, sizeof name), "nvmlDeviceGetName");
  return name;
}

std::string Nvml::driver_version() const {
  char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = {};
  check_nvml(nvmlSystemGetDriverVersion(version, sizeof version), "nvmlSystemGetDriverVersion");
  return version;
}

std::uint64_t Nvml::energy_mj() const {
  unsigned long long mj = 0;
  check_nvml(nvmlDeviceGetTotalEnergyConsumption(device_, &mj), "reading the total energy counter");
  return mj;
}

GpuSample Nvml::sample() const {
  GpuSample s;
  check_nvml(nvmlDeviceGetTemperature(device_, NVML_TEMPERATURE_GPU, &s.temperature_c),
             "reading the GPU temperature");
  check_nvml(nvmlDeviceGetClockInfo(device_, NVML_CLOCK_SM, &s.sm_clock_mhz),
             "reading the SM clock");
  check_nvml(nvmlDeviceGetClockInfo(device_, NVML_CLOCK_MEM, &s.memory_clock_mhz),
             "reading the memory clock");
  unsigned limit = 0;
  const nvmlReturn_t r = nvmlDeviceGetEnforcedPowerLimit(device_, &limit);
  if (r == NVML_SUCCESS) {
    s.power_limit_mw = limit;
  } else if (r != NVML_ERROR_NOT_SUPPORTED) {
    check_nvml(r, "reading the power limit");
  }
  unsigned long long reasons = 0;
  check_nvml(nvmlDeviceGetCurrentClocksEventReasons(device_, &reasons),
             "reading the clocks event reasons");
  s.clocks_event_reasons = reasons;
  nvmlMemory_t memory{};
  check_nvml(nvmlDeviceGetMemoryInfo(device_, &memory), "reading the memory in use");
  s.memory_used_bytes = memory.used;
  return s;
}

}  // namespace nanoinfer::measure
