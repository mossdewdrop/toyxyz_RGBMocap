// The allocator cap Resource Safety applies to a CUDA session.
//
// The server measures free VRAM before a run and exports the budget it wants
// left for the rest of the desktop; a service that finds the variable caps its
// arena with it. No variable means no cap, which is what an unguarded run wants.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace gpu_limit {

inline size_t from_environment() {
    const char* text = std::getenv("RGB_MOCAP_GPU_MEM_LIMIT");
    if (text == nullptr || *text == '\0') return std::numeric_limits<size_t>::max();
    const unsigned long long value = std::strtoull(text, nullptr, 10);
    return value == 0 ? std::numeric_limits<size_t>::max()
                      : static_cast<size_t>(value);
}

// Low Memory keeps the GPU and hands out exactly what each step asks for instead
// of rounding every block up to a power of two, which is where the waste is.
inline bool low_memory() {
    const char* text = std::getenv("RGB_MOCAP_COMPUTE_MODE");
    return text != nullptr && std::strcmp(text, "low_memory") == 0;
}

}  // namespace gpu_limit
