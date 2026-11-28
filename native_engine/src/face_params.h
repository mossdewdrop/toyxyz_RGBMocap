// Face parameters from a MediaPipe landmark set.
//
// The capture stage produces 478 landmarks per frame; this turns them into the
// named quantities the sinks drive (jaw, lids, brows, corners, gaze, head pose).
// Every value is a ratio, an angle or a distance normalised by a stable face
// measurement, computed in a **head-local frame**: raw landmark depth is far too
// noisy to differentiate, and a value that moves with the camera is not a facial
// parameter.
//
// The indices are MediaPipe's canonical 478-point mesh. They are the contract with
// the model, so they live here and nowhere else.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace face {

inline constexpr int kLandmarks = 478;

// The quantities the sinks use. A value of 0 is neutral; sign conventions are
// documented beside each formula in the implementation.
struct Params {
    double jaw_open = 0.0;
    double jaw_side = 0.0;
    double jaw_forward = 0.0;
    double blink_left = 0.0;
    double blink_right = 0.0;
    double squint_left = 0.0;
    double squint_right = 0.0;
    double brow_up_left = 0.0;
    double brow_up_right = 0.0;
    double brow_inner_left = 0.0;
    double brow_inner_right = 0.0;
    double mouth_corner_up_left = 0.0;
    double mouth_corner_up_right = 0.0;
    double mouth_wide = 0.0;
    double lip_pucker = 0.0;
    double lip_roll_upper = 0.0;
    double lip_roll_lower = 0.0;
    double cheek_up_left = 0.0;
    double cheek_up_right = 0.0;
    double gaze_x = 0.0;
    double gaze_y = 0.0;
    double head_yaw = 0.0;      // degrees
    double head_pitch = 0.0;    // degrees
    double head_roll = 0.0;     // degrees
};

// Ordered names, matching the fields above. The sinks and the checks both walk
// this list, so a new parameter cannot be added without appearing everywhere.
const std::vector<std::string>& names();

// The head frame the parameters are expressed in: columns are the head's right,
// up and forward axes, built from the eyes, the chin and the forehead. Returns an
// identity frame with `ok = false` when the landmarks cannot define one.
struct Frame {
    std::array<double, 9> basis{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    std::array<double, 3> origin{0.0, 0.0, 0.0};
    double scale = 1.0;   // interocular distance, the normaliser
    bool ok = false;
};

Frame head_frame(const float* points, int count);

// `points` is count * 3, xyz per landmark, in any consistent unit (the ratios are
// scale free). Returns false only when the frame cannot be built.
bool compute(const float* points, int count, Params& out, Frame& frame, std::string& error);

// Fills `out` from `count` values in `names()` order — the row an artifact holds —
// leaving any value the caller did not supply neutral. Returns false only when
// `values` is null.
bool from_values(const double* values, int count, Params& out);

// The parameters as the document the sinks and the stage write.
std::string to_json(const Params& values);

}  // namespace face
