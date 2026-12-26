#include "gpu.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cstring>
#include <memory>
#include <mutex>
#include <string>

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

struct NvmlApi {
    Library library = nullptr;
    InitFn init = nullptr;
    ShutdownFn shutdown = nullptr;
    CountFn count_devices = nullptr;
    HandleFn device_handle = nullptr;
    NameFn device_name = nullptr;
    MemoryFn device_memory = nullptr;
    CapabilityFn device_cc = nullptr;
    DriverFn driver_version = nullptr;
    bool tried = false;
    bool ready = false;
    std::string error;
};

// Opening and initialising NVML once per process: every dlopen + nvmlInit leaks
// an eventfd on Linux, and the stage poller calls query() every 400 ms, which
// exhausts the process file-descriptor limit on a long stage.
NvmlApi& nvml_api() {
    static std::mutex mutex;
    static NvmlApi api;
    std::lock_guard<std::mutex> lock(mutex);
    if (api.tried) return api;
    api.tried = true;
    api.library = open_library();
    if (api.library == nullptr) {
        api.error = kMissingLibrary;
        return api;
    }
    api.init = resolve<InitFn>(api.library, "nvmlInit_v2");
    api.shutdown = resolve<ShutdownFn>(api.library, "nvmlShutdown");
    api.count_devices = resolve<CountFn>(api.library, "nvmlDeviceGetCount_v2");
    api.device_handle = resolve<HandleFn>(api.library, "nvmlDeviceGetHandleByIndex_v2");
    api.device_name = resolve<NameFn>(api.library, "nvmlDeviceGetName");
    api.device_memory = resolve<MemoryFn>(api.library, "nvmlDeviceGetMemoryInfo");
    api.device_cc = resolve<CapabilityFn>(api.library, "nvmlDeviceGetCudaComputeCapability");
    api.driver_version = resolve<DriverFn>(api.library, "nvmlSystemGetDriverVersion");
    if (api.init == nullptr || api.shutdown == nullptr || api.count_devices == nullptr ||
        api.device_handle == nullptr || api.device_name == nullptr ||
        api.device_memory == nullptr || api.device_cc == nullptr) {
        close_library(api.library);
        api.library = nullptr;
        api.error = kMissingEntries;
        return api;
    }
    if (api.init() != kNvmlSuccess) {
        close_library(api.library);
        api.library = nullptr;
        api.error = "nvmlInit failed";
        return api;
    }
    api.ready = true;
    return api;
}

Info query() {
    Info info;
    NvmlApi& api = nvml_api();
    if (!api.ready) {
        info.error = api.error;
        return info;
    }
    info.available = true;
    if (api.driver_version != nullptr) {
        char driver[80] = {0};
        if (api.driver_version(driver, sizeof(driver)) == kNvmlSuccess) info.driver = driver;
    }
    unsigned int count = 0;
    if (api.count_devices(&count) != kNvmlSuccess) count = 0;
    for (unsigned int index = 0; index < count; ++index) {
        nvmlDevice device = nullptr;
        if (api.device_handle(index, &device) != kNvmlSuccess) continue;
        Device record;
        char name[96] = {0};
        if (api.device_name(device, name, sizeof(name)) != kNvmlSuccess)
            std::strcpy(name, "unknown");
        // Device names are the only user-visible text; keep them on one line.
        for (char* character = name; *character != '\0'; ++character)
            if (*character == '\n' || *character == '\r') *character = ' ';
        record.name = name;
        NvmlMemory memory = {0, 0, 0};
        if (api.device_memory(device, &memory) == kNvmlSuccess) {
            record.total_bytes = memory.total;
            record.free_bytes = memory.free;
        }
        if (api.device_cc(device, &record.cc_major, &record.cc_minor) != kNvmlSuccess) {
            record.cc_major = 0;
            record.cc_minor = 0;
        }
        info.devices.push_back(std::move(record));
    }
    return info;
}

}  // namespace gpu
