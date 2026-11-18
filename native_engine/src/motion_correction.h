// Glue around the Kimodo motion-correction solver.
//
// The solver itself is upstream C++ (`third_party/KimodoMotionCorrection`), linked
// here as a static library. This file reproduces only what the Python bindings
// did: build the default pose and the masks, let the trajectory pass smooth the
// root, then run the anatomical leg solve on the untouched source rotations.
// Mirrors `_motion_correction.correct_motion` as `mocap/correction.py` calls it.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace motion_correction {

struct Request {
    int frames = 0;
    std::vector<int> parents;                      // joints, topologically ordered
    std::vector<std::array<double, 3>> reference;  // rest offset from the parent
    std::vector<float> rotations;                  // frames * joints * 4, wxyz, source
    std::vector<float> roots;                      // frames * 3
    std::vector<float> targets;                    // frames * 6: left xyz, right xyz
    std::vector<float> contacts;                   // frames * 4: left, left toe, right, right toe
    std::array<double, 6> axes{};                  // two calibrated anatomical knee axes
    int left_hand = 20;
    int right_hand = 21;
    int left_foot = 7;
    int right_foot = 8;
    double contact_threshold = 0.5;
    double root_margin = 0.04;
};

struct Result {
    double max_delta = 0.0;  // radians, added knee increment
    double max_flex = 0.0;   // radians, corrected knee flexion
};

// Solves in place: `roots` and `rotations` come back corrected. Returns false and
// fills `error` when the solver rejects the input.
bool solve(Request& request, Result& result, std::string& error);

}  // namespace motion_correction
