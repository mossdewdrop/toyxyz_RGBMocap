// Source-relative temporal contact planning: the root-height warm start.
//
// Mirrors `mocap/contact_temporal_root.py`. Only the root plan moves; contact
// goals and the anatomical leg solve stay untouched.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace temporal_root {

// Two sole patches per foot, two feet per frame.
using SoleSamples = std::array<std::array<std::array<double, 3>, 2>, 2>;

struct Request {
    std::vector<std::array<double, 3>> rest;                    // 22 joints
    std::vector<float> roots;                                   // frames * 3
    std::vector<float> quats;                                   // frames * 22 * 4, w first
    std::vector<SoleSamples> probes;                            // frames, foot, patch
    std::vector<std::array<double, 3>> shift;                   // frames
    std::vector<std::array<double, 3>> target_shift;            // frames
    std::vector<std::array<std::array<double, 3>, 2>> offsets;  // frames, foot
    std::vector<std::array<bool, 2>> active;
    std::vector<std::array<bool, 2>> transition;
    std::vector<bool> flight;
    double floor = 0.0;
    double fps = 30.0;
    bool flat = true;  // mode == 'flat'
};

struct Report {
    double cost_before = 0.0;
    double cost_after = 0.0;
    int iterations = 0;
    bool converged = false;
    double extra_max = 0.0;  // metres the plan moved the root beyond the shift
    int frozen = 0;          // frames whose bounds collapsed onto the warm start
};

// Writes the planned root shift; other components of `shift` are preserved.
bool optimise(const Request& request, std::vector<std::array<double, 3>>& shift, Report& report,
              std::string& error);

}  // namespace temporal_root
