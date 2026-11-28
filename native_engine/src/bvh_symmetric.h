// Symmetric rest pose for an exported take.
//
// Ports `mocap/export_options.symmetric_rest`: paired limbs get the averaged
// length and mirrored direction of both sides, the central chain is straightened
// onto the vertical axis, and the feet are dropped to y = 0. The reference applies
// this to both deliverables — the BVH through `read_header(symmetric=True)` and the
// FBX through `fbx_writer.write(symmetric_bind=...)` — so the rules live here once:
// `apply` rewrites a BVH's hierarchy offsets, `rest_pose` hands the same positions
// and tips to the FBX writer.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace bvh_symmetric {

using Position = std::array<double, 3>;

// Applies the mirroring rules to one 52-bone rest pose. `local` holds the
// parent-relative offsets and `ends` the leaf tips, both in the skeleton's own
// order — the shape the BVH header and the export skeleton already have. The
// outputs are world positions and mirrored tips: paired limbs averaged, the
// central chain vertical, the whole pose dropped so the toe joints sit at y = 0.
// Returns false with the reason when the skeleton is not the expected anatomical
// 52 with paired Left/Right names.
bool rest_pose(const std::vector<std::string>& names, const std::vector<int>& parents,
               const std::vector<Position>& local, const std::vector<Position>& ends,
               std::vector<Position>& rest, std::vector<Position>& tips, std::string& error);

// Rewrites `path` in place. The file must be the complete 52-bone export.
bool apply(const std::string& path, std::string& error);

}  // namespace bvh_symmetric
