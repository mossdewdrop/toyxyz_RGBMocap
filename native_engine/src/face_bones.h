// The 20 expression bones a face take drives, in the face's own frame.
//
// These are the default sink for `face::Params`: every value the parameter layer
// produces becomes either a rotation with a real pivot (jaw, eyes, nose) or a
// translation of a bindable point (lids, brows, mouth, cheeks). Translation is the
// default because a point binds cheaply in any rig — Copy Location, a distance driver,
// a shape-key driver curve — and needs no agreement about pivot conventions; only the
// jaw and the eyes have a pivot a rigger would expect animated.
//
// Two things this layer does **not** decide, because they belong to the target:
//   - the target's scale. Every position and offset is a fraction of the interocular
//     distance, which is the same measurement `face::compute` normalises by, so the
//     caller multiplies by the character's own interocular distance (or head width)
//     before writing keys.
//   - the bones' rest orientation. The rotations here are vectors in the face's frame,
//     not per-bone Euler angles; the writer that owns a bone's rest basis converts.
//
// The face frame is the one `face::compute` takes as input: x to the subject's right,
// y **down**, z towards the camera, which is right-handed. A rotation about +y is
// therefore the subject's left turn, and "the upper lid closes" is +y.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "face_params.h"

namespace face_bones {

inline constexpr int kCount = 20;

// Order is the wire order: the exported hierarchy, the Blender driver script and the
// checks all walk this list, so a bone cannot be added in one place and forgotten in
// another. Left and right are the **subject's**, matching `face::Params`.
const std::vector<std::string>& names();

// Rest position of each bone's head, in interocular distances from the face's centre
// (the midpoint of the two eyes), in the face frame. Appending the bones to a
// skeleton places each one at the body's head joint plus this offset, scaled.
struct Rest {
    std::array<double, 3> at{};      // x right, y down, z towards the camera
    // Degrees of freedom the sinks may key: a point is translated, a joint rotated.
    bool rotates = false;
    bool translates = false;
};
const std::vector<Rest>& rest();

// One frame of the expression, in the same frame and units as `rest()`.
struct Pose {
    std::array<std::array<double, 3>, kCount> rotate{};   // degrees
    std::array<std::array<double, 3>, kCount> shift{};    // interocular distances
    // A third state beside "tracked" and "held": whether the parameters driving this
    // pose were trusted. Gaze is the one that can be unavailable.
    bool gaze_driven = false;
};

// The pose `values` describes. A neutral parameter set gives every bone its rest
// place: nothing moves unless a value moves.
Pose pose(const face::Params& values);

// The largest offset each bone can reach, in interocular distances and degrees. The
// checks and the writers use it to reject a bone whose range drifted out of
// anthropometry; the ranges themselves are the design (see docs).
struct Range {
    double shift = 0.0;     // interocular distances
    double rotate = 0.0;    // degrees
};
const std::vector<Range>& limits();

}  // namespace face_bones
