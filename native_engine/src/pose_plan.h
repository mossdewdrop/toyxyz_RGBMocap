// Contact pose planning: bounded root height and transition-target extras.
//
// Mirrors `mocap/contact_pose_plan.py`. The native anatomical solver stays the
// only publisher of leg rotations; this stage predicts its response while
// planning the root height and the swing-target correction.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace pose_plan {

// Two sole patches per foot, two feet per frame.
using SoleSamples = std::array<std::array<std::array<double, 3>, 2>, 2>;

struct Request {
    std::vector<std::array<double, 3>> rest;                    // 22 joints
    std::vector<float> roots;                                   // frames * 3
    std::vector<float> quats;                                   // frames * 22 * 4, w first
    std::vector<SoleSamples> probes;                            // frames, foot, patch
    std::vector<std::array<double, 3>> shift;                   // frames, in and out
    std::vector<std::array<double, 3>> target_shift;            // frames
    std::vector<std::array<std::array<double, 3>, 2>> offsets;  // frames, foot, in and out
    std::vector<std::array<bool, 2>> active;
    std::vector<std::array<bool, 2>> transition;                // in and out
    std::vector<bool> flight;
    double floor = 0.0;
    double fps = 30.0;
    bool flat = true;  // mode == 'flat'
    // Diagnostics: the per-frame root bounds the solver used.
    std::vector<double> debug_lower;
    std::vector<double> debug_upper;
    std::vector<int> debug_frozen;
    std::vector<double> debug_x0_root;   // frames
    std::vector<double> debug_x0_extra;  // extras
    std::vector<double> debug_state;     // frames * 8 at the start
    std::vector<double> debug_world;     // frames * 22 * 9
};

struct Report {
    double cost_before = 0.0;
    double cost_after = 0.0;
    int iterations = 0;
    int transition_variables = 0;
    int frozen = 0;                 // frames whose root bound collapsed
    int clearance_frames = 0;       // free frames admitted by the guard
    double extra_max = 0.0;         // metres of transition-target adjustment
    double root_extra_max = 0.0;    // metres the plan moved beyond the shift
};

// Solves the whole take, windowing internally exactly as the reference does.
bool optimise(Request& request, Report& report, std::string& error);

}  // namespace pose_plan
