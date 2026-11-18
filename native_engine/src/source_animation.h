// Source-faithful animation stage.
//
// The inferred rotation frames are transported through the fitted rig unchanged;
// only each outgoing limb segment is allowed a small, temporally regularised roll
// so the hinge stays readable. Positions, root/trunk animation and every distal
// world frame stay exact. Mirrors `mocap/source_animation.py` (fit version 17).
#pragma once

#include <array>
#include <string>
#include <vector>

#include "mixamo.h"

namespace source_animation {

constexpr int kFitVersion = 17;

// Frames of temporal support one chunk needs on each side: the sum of the exact
// finite radii along the longest dependency path in the roll stabilisation.
int temporal_halo(double fps);

struct Result {
    std::vector<double> local;                  // frames * 52 * 9, row-major
    std::vector<std::array<double, 3>> points;  // frames * 52 world positions
    std::vector<double> world;                  // frames * 52 * 9
};

// `roots` is frames * 3, `source_world` the inferred body rotations
// (frames * 22 * 9) and `goals` the source joint positions (frames * 22 * 3) the
// fixed-length rig must reproduce. `surface_endpoints` (frames * 8 * 4 samples,
// may be empty) runs the approved paired surface roll; without it only the
// filtered per-segment roll stabilisation runs. Returns false when the input is
// not a valid rotation sequence or the rig cannot hold the source shape.
bool fit(const mixamo::Rig& rig, const std::vector<double>& alignment,
         const std::vector<double>& roots, const std::vector<double>& source_world,
         const std::vector<double>& goals, int frames, double fps, Result& out,
         std::string& error, const std::vector<std::array<double, 3>>& surface_endpoints = {});

}  // namespace source_animation
