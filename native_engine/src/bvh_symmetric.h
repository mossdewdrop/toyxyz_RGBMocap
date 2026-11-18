// Symmetric rest pose for an exported BVH.
//
// Ports `mocap/export_options.symmetric_rest`: paired limbs get the averaged
// length and mirrored direction of both sides, the central chain is straightened
// onto the vertical axis, and the feet are dropped to y = 0. Only the hierarchy
// offsets change; the keyed motion is untouched.
#pragma once

#include <string>

namespace bvh_symmetric {

// Rewrites `path` in place. The file must be the complete 52-bone export.
bool apply(const std::string& path, std::string& error);

}  // namespace bvh_symmetric
