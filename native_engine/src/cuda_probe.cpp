// CUDA device facts without PyTorch, a CUDA toolkit, or a live CUDA context.
//
// NVML ships with the display driver, so every machine that can run the native
// services can answer "is there a GPU, how much memory is free". The server
// reports the same facts through `/api/health`, so both read one module.
//
// usage: cuda_probe            (key=value lines on stdout)
#include <cstdio>

#include "gpu.h"

int main() {
    const gpu::Info info = gpu::query();
    if (!info.available) {
        std::printf("probe=1\nerror=%s\ncount=0\n", info.error.c_str());
        return 1;
    }
    std::printf("probe=1\n");
    if (!info.driver.empty()) std::printf("driver=%s\n", info.driver.c_str());
    std::printf("count=%zu\n", info.devices.size());
    for (size_t index = 0; index < info.devices.size(); ++index) {
        const gpu::Device& device = info.devices[index];
        std::printf("device.%zu.name=%s\n", index, device.name.c_str());
        std::printf("device.%zu.total=%llu\n", index, device.total_bytes);
        std::printf("device.%zu.free=%llu\n", index, device.free_bytes);
        std::printf("device.%zu.cc=%d.%d\n", index, device.cc_major, device.cc_minor);
    }
    return info.devices.empty() ? 2 : 0;
}
