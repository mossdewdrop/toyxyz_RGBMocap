// The face rig a control point drives: one bone per expression, bound to the point that moves it.
//
// Two sinks already exist for the same drives — twenty bones (`face_bones`) and twenty points
// (`face_points`). This is the *binding* between them, as data: for each bone, where it sits, and
// whether it is translated by its point (lids, brows, mouth, cheeks) or aimed at it (jaw, eyes).
// A Blender script reads the document and builds the armature, the empties and one constraint per
// bone; a DCC's own constraint system then makes a moved point move a bone, which is what a facial
// rigger expects and what a baked blendshape export cannot offer.
//
// Everything is in interocular distances in the face frame (x subject's right, y down, z towards
// the camera), exactly as `face_bones::rest()` reports it, so the importer's one scale parameter
// is the target's own interocular distance.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace face_rig {

inline constexpr const char* kSchema = "rgbmocap.facerig/1";
// The joint the rig hangs from. Every `at` is an offset from this joint's head.
inline constexpr const char* kParent = "Head";

struct Binding {
    std::string name;                 // the bone, and the point that drives it
    std::array<double, 3> at{};       // interocular distances, face frame
    // "translate": the bone copies its point's location. "track": the bone aims at its point,
    // which is how a jaw hinge or an eyeball is driven by one target.
    std::string drive;
};

const std::vector<Binding>& bindings();

// The document the importer reads: schema, parent, units, and the bindings.
std::string document();

}  // namespace face_rig
