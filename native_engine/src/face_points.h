// Driver points: the face parameter layer's second sink.
//
// Some rigs already own their facial controls (AdvancedSkeleton, Faceit, a hand-built
// controller rig) and have no room for twenty more bones. The same drives are therefore
// offered as *points*: one named position per expression, in the head's own frame, in
// interocular distances. A rig binds them however it likes — Copy Location, a distance
// driver, a shape-key driver curve — and needs to agree with nothing about pivots.
//
// The data is `face_bones`'s own drive table, so a project can switch sinks between runs
// without recapturing: same names, same neutral frame, same held semantics.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "face_bones.h"

namespace face_points {

inline constexpr const char* kSchema = "rgbmocap.facepoints/1";
// The parent every point is reported under. Points are offsets from the head joint, in the
// same frame the parameters are expressed in (x right, y down, z towards the camera).
inline constexpr const char* kParent = "Head";

// `values` holds `frames` rows of `face::names().size()` values in wire order, `valid` the
// artifact's three-state mask (1 tracked, 2 held, 0 missing), and `head` — when present —
// `frames` row-major 3x3 head bases to report as each frame's rotation. A held frame keeps
// the previous frame's points; a missing one reports the neutral rest.
std::string document(double fps, const std::vector<double>& values, int64_t count,
                     const std::vector<uint8_t>& valid, const std::vector<float>& head);

}  // namespace face_points
