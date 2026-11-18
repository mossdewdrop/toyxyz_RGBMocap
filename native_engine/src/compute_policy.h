// CPU thread budgets for the model services.
//
// Mirrors `mocap/compute_policy.py`: hands and refinement stay small, the foot
// refinement may use more, everything else takes half the machine, and an
// operator override is still clamped so the desktop keeps cores to itself.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <thread>

namespace compute_policy {

inline int logical_cpus() {
    const unsigned count = std::thread::hardware_concurrency();
    return count == 0 ? 4 : static_cast<int>(count);
}

inline int worker_threads(const std::string& stage, int logical = 0) {
    const int cpus = logical > 0 ? logical : logical_cpus();
    const int cap = (stage == "refine" || stage == "handflow") ? 4
                  : stage == "footmr"                            ? 16
                                                                 : 8;
    const int fallback = stage == "correct" ? 2 : std::min(cap, std::max(1, cpus / 2));
    int requested = fallback;
    if (const char* value = std::getenv("RGB_MOCAP_WORKER_THREADS")) {
        const int parsed = std::atoi(value);
        if (parsed > 0) requested = parsed;
    }
    return std::max(1, std::min(requested, std::max(1, cpus - 2)));
}

}  // namespace compute_policy
