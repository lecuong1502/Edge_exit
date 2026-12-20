#pragma once

// Readings of the GPU in use through NVML: the total energy counter, clocks, temperature, power
// limit, and clocks event (throttle) reasons (docs/SPEC.md §6.7, §11). Read only: nothing here
// changes a setting, and none of it needs root.

#include <cstdint>
#include <string>

#include "nanoinfer/measure/measurement.h"

struct nvmlDevice_st;  // nvml.h's device handle is a pointer to it.

namespace nanoinfer::measure {

// NVML, initialized for as long as this lives, for the current CUDA device. The device is found
// by its PCI bus ID, since NVML's and CUDA's device indices need not agree.
class Nvml {
 public:
  Nvml();  // Throws std::runtime_error if NVML or the device is not available.
  ~Nvml();
  Nvml(const Nvml&) = delete;
  Nvml& operator=(const Nvml&) = delete;

  std::string device_name() const;
  std::string driver_version() const;
  // NVML's total energy counter (nvmlDeviceGetTotalEnergyConsumption), in mJ since the driver
  // was loaded. A query's energy is the difference of two readings.
  std::uint64_t energy_mj() const;
  GpuSample sample() const;

 private:
  nvmlDevice_st* device_ = nullptr;  // nvmlDevice_t
};

}  // namespace nanoinfer::measure
