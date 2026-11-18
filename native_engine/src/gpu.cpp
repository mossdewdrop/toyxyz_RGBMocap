#include "gpu.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cstring>

namespace gpu {
namespace {

typedef void* nvmlDevice;
struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

constexpr int kNvmlSuccess = 0;

using InitFn = int (*)();
using ShutdownFn = int (*)();
using CountFn = int (*)(unsigned int*);
using HandleFn = int (*)(unsigned int, nvmlDevice*);
using NameFn = int (*)(nvmlDevice, char*, unsigned int);
using MemoryFn = int (*)(nvmlDevice, NvmlMemory*);
using CapabilityFn = int (*)(nvmlDevice, int*, int*);
using DriverFn = int (*)(char*, unsigned int);

#ifdef _WIN32
using Library = HMODULE;
Library open_library() { return LoadLibraryW(L"nvml.dll"); }
void close_library(Library library) { FreeLibrary(library); }
template <typename Function>
Function resolve(Library library, const char* name) {
    return reinterpret_cast<Function>(GetProcAddress(library, name));
}
constexpr const char* kMissingLibrary = "nvml.dll is not installed";
constexpr const char* kMissingEntries = "nvml.dll is missing required entry points";
#else
// The driver installs its own copy of the library and keeps it registered with
// the loader, so the versioned name is what a process may open.
using Library = void*;
Library open_library() { return dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL); }
void close_library(Library library) { dlclose(library); }
template <typename Function>
Function resolve(Library library, const char* name) {
    return reinterpret_cast<Function>(dlsym(library, name));
}
constexpr const char* kMissingLibrary = "libnvidia-ml.so.1 is not installed";
constexpr const char* kMissingEntries = "libnvidia-ml.so.1 is missing required entry points";
#endif

}  // namespace

Info query() {
    Info info;
    const Library library = open_library();
    if (library == nullptr) {
        info.error = kMissingLibrary;
        return info;
    }
    const InitFn init = resolve<InitFn>(library, "nvmlInit_v2");
    const ShutdownFn shutdown = resolve<ShutdownFn>(library, "nvmlShutdown");
    const CountFn count_devices = resolve<CountFn>(library, "nvmlDeviceGetCount_v2");
    const HandleFn device_handle = resolve<HandleFn>(library, "nvmlDeviceGetHandleByIndex_v2");
    const NameFn device_name = resolve<NameFn>(library, "nvmlDeviceGetName");
    const MemoryFn device_memory = resolve<MemoryFn>(library, "nvmlDeviceGetMemoryInfo");
    const CapabilityFn device_cc =
        resolve<CapabilityFn>(library, "nvmlDeviceGetCudaComputeCapability");
    if (init == nullptr || shutdown == nullptr || count_devices == nullptr ||
        device_handle == nullptr || device_name == nullptr || device_memory == nullptr ||
        device_cc == nullptr) {
        close_library(library);
        info.error = kMissingEntries;
        return info;
    }
    if (init() != kNvmlSuccess) {
        close_library(library);
        info.error = "nvmlInit failed";
        return info;
    }
    info.available = true;
    if (const DriverFn driver_version = resolve<DriverFn>(library, "nvmlSystemGetDriverVersion")) {
        char driver[80] = {0};
        if (driver_version(driver, sizeof(driver)) == kNvmlSuccess) info.driver = driver;
    }
    unsigned int count = 0;
    if (count_devices(&count) != kNvmlSuccess) count = 0;
    for (unsigned int index = 0; index < count; ++index) {
        nvmlDevice device = nullptr;
        if (device_handle(index, &device) != kNvmlSuccess) continue;
        Device record;
        char name[96] = {0};
        if (device_name(device, name, sizeof(name)) != kNvmlSuccess) std::strcpy(name, "unknown");
        // Device names are the only user-visible text; keep them on one line.
        for (char* character = name; *character != '\0'; ++character)
            if (*character == '\n' || *character == '\r') *character = ' ';
        record.name = name;
        NvmlMemory memory = {0, 0, 0};
        if (device_memory(device, &memory) == kNvmlSuccess) {
            record.total_bytes = memory.total;
            record.free_bytes = memory.free;
        }
        if (device_cc(device, &record.cc_major, &record.cc_minor) != kNvmlSuccess) {
            record.cc_major = 0;
            record.cc_minor = 0;
        }
        info.devices.push_back(std::move(record));
    }
    shutdown();
    close_library(library);
    return info;
}

}  // namespace gpu
