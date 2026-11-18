// GPU facts through NVML, which ships with the display driver.
//
// No CUDA toolkit and no live context: enough to tell the page how much memory is
// free before a run, and to answer "is there a GPU at all" on a clean machine.
#pragma once

#include <string>
#include <vector>

namespace gpu {

struct Device {
    std::string name;
    unsigned long long total_bytes = 0;
    unsigned long long free_bytes = 0;
    int cc_major = 0;
    int cc_minor = 0;
};

struct Info {
    bool available = false;  // nvml.dll loaded and answered
    std::string error;       // why it did not, when it did not
    std::string driver;
    std::vector<Device> devices;
};

Info query();

}  // namespace gpu
