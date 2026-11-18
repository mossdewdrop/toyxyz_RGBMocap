// Edits applied to an exported BVH copy.
//
// Ports the `prepend_tpose` branch of `mocap/scene_export.transform_motion`: the
// export skeleton is a canonical T-pose, so a frame of zero rotations in front of
// the motion is the rest pose that some importers want as a lead-in.
#pragma once

#include <string>

namespace bvh_edit {

// Rewrites `path` in place with one extra frame in front. The added frame keeps
// the first frame's root position and carries no rotation; the motion frames are
// copied unchanged.
bool prepend_rest_frame(const std::string& path, std::string& error);

// Moves the whole take so the first root position sits at x = z = 0, keeping the
// height. Roots keep their relative motion, so only the offset changes.
bool place_at_origin(const std::string& path, std::string& error);

}  // namespace bvh_edit
