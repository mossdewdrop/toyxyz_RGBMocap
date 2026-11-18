// SMPL-X forward kinematics for the contact stage.
//
// Mirrors `mocap.correction.fk`: local rotations come from the stored quaternions
// and the world chain is accumulated from the root. Kept separate from the Mixamo
// rig because the contact stage works in the 22-joint source skeleton.
#pragma once

#include <array>
#include <vector>

namespace smpl_pose {

constexpr int kJoints = 22;

// The 22-joint SMPL-X body tree, root first.
extern const int kParents[kJoints];

// `rest` holds the 22 joint rest positions, `roots` is frames * 3 and `quats` is
// frames * 22 * 4 with w first. `positions` (frames * 22) and `world`
// (frames * 22 * 9, row-major) are world-space results.
void forward(const std::vector<std::array<double, 3>>& rest, const float* roots,
             const float* quats, int frames, std::vector<std::array<double, 3>>& positions,
             std::vector<double>& world);

// Quaternion (x, y, z, w) to a row-major rotation matrix, normalised first.
void rotation_of(double x, double y, double z, double w, double* matrix);

}  // namespace smpl_pose
