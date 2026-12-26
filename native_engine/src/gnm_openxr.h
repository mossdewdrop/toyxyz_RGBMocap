// GNM's OpenXR-68 expression channels as the project's face sinks understand them.
//
// GNM's `gnm_openxr_head.npz` carries a semantic expression basis named after
// the 68 XR_ANDROID_face_tracking blendshapes (63 facial + 5 tongue), and the
// OpenXR expression mapper outputs the same 68 weights in [0, 1]. The face
// pipeline's sinks speak two other vocabularies:
//   - ARKit 52 (`face_arkit::canonical()`), for blendshape heads and PMX morphs;
//   - 24 named parameters (`face::Params`), which drive the 20 expression bones
//     (`face_bones`), the driver points (`face_points`) and the rig document.
// This module converts the 68 weights into either. The 68 -> 24 map is the
// linear bridge fitted on the GNM semantic mesh in `tools/map_analysis.py`
// (character `A` in U:\GNM\out\openxr68_to_params.json) so the bone rig moves
// the way the same expression moves the GNM face.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "face_params.h"

namespace gnm_openxr {

inline constexpr int kCount = 68;
inline constexpr int kArkitCount = 52;

// The 68 channel names in `gnm_openxr_head.npz` expression order.
const std::vector<std::string>& names();
int index_of(const std::string& name);

// 68 OpenXR weights -> the 52 ARKit weights in `face_arkit::canonical()` order.
// OpenXR splits several ARKit channels (a side pair where ARKit has one, four
// funnel corners, four lip-suck corners); those merge by mean. The 8 channels
// with no ARKit name (cheek_suck_l/r, lip_tightener_l/r, tongue_left/right/up/down)
// are dropped, and must be driven from `face_params`' own tongue bone/OpenXR head
// directly if a sink can show them.
std::vector<float> to_arkit(const float* openxr);

// The ARKit <- OpenXR table `to_arkit` applies, for mapping documents: each ARKit
// name and the OpenXR channels it is built from with their weights (an empty source
// list for a name this path leaves at zero).
struct ArkitSource {
    std::string openxr;
    double weight = 0.0;
};
struct ArkitEntry {
    std::string arkit;
    std::vector<ArkitSource> sources;
};
const std::vector<ArkitEntry>& arkit_table();

// 68 OpenXR weights -> the 24 `face::Params` channels. gaze_x/gaze_y and
// head_yaw/pitch/roll are left at zero: GNM carries gaze in the two eye joint
// rotations and head pose in the neck/head joints, not in the expression basis.
face::Params to_params(const float* openxr);

// Fills the eyes_look_* and eyes_closed_* channels from the GNM eye joint
// rotations (axis-angle radians, two 3-vectors), the equivalent of the
// reference `EyeLookConverter` (extrinsic XYZ Euler angles, damping under a
// closed eyelid). `openxr` is modified in place.
void fill_eye_look(float* openxr, const float* left_rotation, const float* right_rotation);

}  // namespace gnm_openxr
