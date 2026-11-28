// Bone display frames and leaf tips for the binary FBX writer.
//
// The stored rotation of a bone is its world frame; what a node needs is a
// constant basis whose local Y points along the bone, so an importer rebuilds the
// skeleton instead of drawing vertical sticks. That basis is what `bone_frames`
// computes, and it is shared by the source export and the character retarget so the
// two never drift.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace fbx_frames {

// Zero-roll +Y bone frame for one direction. Columns are the bone's axes, so
// `frame^T @ v` is `v` in the bone's own frame. `delta` must be non-zero.
void reference_frame(const std::array<double, 3>& delta, double* out);

// Display basis (joints * 9, row-major) and the leaf tips expressed in it.
// A bone points at the mean of its children; a leaf has no child to point at, so
// its own end offset stands in for the direction.
void bone_frames(const std::vector<int>& parents,
                 const std::vector<std::array<double, 3>>& rest,
                 const std::vector<std::array<double, 3>>& ends,
                 std::vector<double>& display,
                 std::vector<std::array<double, 3>>& tips);

}  // namespace fbx_frames
