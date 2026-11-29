#include "face_params.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>

namespace face {
namespace {

// MediaPipe canonical mesh indices. Two eyes are named by geometry (the one at the
// larger image x is the subject's left when they face the camera) instead of by an
// index convention, because the conventions in the docs disagree.
struct Eye {
    int outer, inner, upper, lower, iris;
    int brow_peak, brow_inner;
    int cheek;
};
// The two eye groups, resolved into left/right at run time.
constexpr Eye kEyes[2] = {
    {33, 133, 159, 145, 468, 105, 107, 234},
    {263, 362, 386, 374, 473, 334, 336, 454},
};
constexpr int kNoseTip = 1;
constexpr int kChin = 152;
constexpr int kForehead = 10;
constexpr int kMouthCornerA = 61;
constexpr int kMouthCornerB = 291;
constexpr int kOuterLipUpper = 0;
constexpr int kOuterLipLower = 17;
constexpr int kInnerLipUpper = 13;
constexpr int kInnerLipLower = 14;

std::array<double, 3> point(const float* points, int index) {
    return {points[index * 3], points[index * 3 + 1], points[index * 3 + 2]};
}

std::array<double, 3> subtract(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

std::array<double, 3> add(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

std::array<double, 3> scaled(const std::array<double, 3>& a, double factor) {
    return {a[0] * factor, a[1] * factor, a[2] * factor};
}

double dot(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

std::array<double, 3> cross(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

double length(const std::array<double, 3>& a) { return std::sqrt(dot(a, a)); }

std::array<double, 3> unit(const std::array<double, 3>& a) {
    const double norm = length(a);
    if (!(norm > 1e-12)) return {0.0, 1.0, 0.0};
    return {a[0] / norm, a[1] / norm, a[2] / norm};
}

std::array<double, 3> eye_centre(const float* points, const Eye& eye) {
    std::array<double, 3> sum{0.0, 0.0, 0.0};
    for (const int index : {eye.outer, eye.inner, eye.upper, eye.lower})
        sum = add(sum, point(points, index));
    return scaled(sum, 0.25);
}

std::array<double, 3> in_frame(const Frame& frame, const std::array<double, 3>& value) {
    return {dot(value, {frame.basis[0], frame.basis[1], frame.basis[2]}),
            dot(value, {frame.basis[3], frame.basis[4], frame.basis[5]}),
            dot(value, {frame.basis[6], frame.basis[7], frame.basis[8]})};
}

double clamp(double value, double low, double high) {
    return std::max(low, std::min(high, value));
}

}  // namespace

const std::vector<std::string>& names() {
    static const std::vector<std::string> list = {
        "jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right",
        "squint_left", "squint_right", "brow_up_left", "brow_up_right",
        "brow_inner_left", "brow_inner_right", "mouth_corner_up_left",
        "mouth_corner_up_right", "mouth_wide", "lip_pucker", "lip_roll_upper",
        "lip_roll_lower", "cheek_up_left", "cheek_up_right", "gaze_x", "gaze_y",
        "head_yaw", "head_pitch", "head_roll"};
    return list;
}

Frame head_frame(const float* points, int count) {
    Frame frame;
    if (points == nullptr || count < kLandmarks) return frame;
    const std::array<double, 3> centreA = eye_centre(points, kEyes[0]);
    const std::array<double, 3> centreB = eye_centre(points, kEyes[1]);
    std::array<double, 3> across = subtract(centreA, centreB);
    // Which of the two eye groups is the subject's left depends on the image, not on the
    // order the indices happen to be listed in — `compute` resolves that by x, and the
    // frame has to agree with it. Left unresolved, the basis came out mirrored (right
    // pointing to -x, forward away from the camera) and a frontal face read as turned 180
    // degrees with its roll flipped.
    if (across[0] < 0.0)
        for (double& value : across) value = -value;
    const double scale = length(across);
    if (!(scale > 1e-9)) return frame;
    frame.scale = scale;
    // Columns: right (towards the eye at larger x), up (chin to forehead), forward
    // (out of the face). `cross(up, right)` gives +z for a frontal face, so a head
    // looking at the camera reads as zero yaw instead of 180 degrees.
    std::array<double, 3> right = unit(across);
    std::array<double, 3> up = unit(subtract(point(points, kForehead), point(points, kChin)));
    if (length(cross(up, right)) < 1e-6) return frame;
    const std::array<double, 3> forward = unit(cross(up, right));
    right = unit(cross(forward, up));
    for (int axis = 0; axis < 3; ++axis) {
        frame.basis[static_cast<size_t>(axis)] = right[static_cast<size_t>(axis)];
        frame.basis[static_cast<size_t>(3 + axis)] = up[static_cast<size_t>(axis)];
        frame.basis[static_cast<size_t>(6 + axis)] = forward[static_cast<size_t>(axis)];
    }
    frame.origin = point(points, (kEyes[0].outer + kEyes[1].outer) / 2);
    frame.ok = true;
    return frame;
}

bool compute(const float* points, int count, Params& out, Frame& frame, std::string& error) {
    out = Params{};
    frame = head_frame(points, count);
    if (!frame.ok) {
        error = "the landmarks cannot define a head frame (missing or coincident eyes)";
        return false;
    }
    // Resolve the two eye groups into left and right by image x: facing the camera,
    // the subject's left eye is the one further to the right of the image.
    const bool first_is_left = eye_centre(points, kEyes[0])[0] >= eye_centre(points, kEyes[1])[0];
    const Eye& left = first_is_left ? kEyes[0] : kEyes[1];
    const Eye& right = first_is_left ? kEyes[1] : kEyes[0];
    const double scale = frame.scale;

    const auto local = [&](int index) { return in_frame(frame, subtract(point(points, index), frame.origin)); };
    const auto gap = [&](int first, int second) { return length(subtract(local(first), local(second))); };

    // Eye opening: the lid gap over the eye's own width. 0 is open, 1 is closed.
    const auto eye_width = [&](const Eye& eye) { return gap(eye.outer, eye.inner); };
    const auto eye_open = [&](const Eye& eye) {
        const double width = std::max(eye_width(eye), 1e-6);
        const double aperture = std::fabs(local(eye.upper)[1] - local(eye.lower)[1]);
        return clamp(aperture / width, 0.0, 2.0);
    };
    const double open_left = eye_open(left);
    const double open_right = eye_open(right);
    // A resting eye sits near 0.45 of its width; below 0.3 reads as a blink.
    out.blink_left = clamp((0.45 - open_left) / 0.35, 0.0, 1.0);
    out.blink_right = clamp((0.45 - open_right) / 0.35, 0.0, 1.0);
    // The eye-narrowing channel: how far the opening has come down from the resting 0.45 of
    // the eye's width, times the part of that narrowing which is not a blink. With 478
    // landmarks a squint and a blink are the same measurement, so the only honest separation
    // is by degree: a half-shut eye scores here, a shut one does not. The shipped formula
    // took the lower lid's *signed* offset from the lid centre line, which is zero or
    // negative in a frame whose y points up — measurably constant on the close-up's left eye.
    const auto squint = [&](const Eye& eye, double blink) {
        const double narrowed = clamp((0.45 - eye_open(eye)) / 0.25, 0.0, 1.0);
        return narrowed * (1.0 - blink);
    };
    out.squint_left = squint(left, out.blink_left);
    out.squint_right = squint(right, out.blink_right);

    // Jaw: the inner lips separate, the chin drops and moves back.
    const std::array<double, 3> lip_upper = local(kInnerLipUpper);
    const std::array<double, 3> lip_lower = local(kInnerLipLower);
    out.jaw_open = clamp(gap(kInnerLipUpper, kInnerLipLower) / (0.45 * scale), 0.0, 1.5);
    out.jaw_side = clamp((local(kChin)[0] - local(kNoseTip)[0]) / (0.30 * scale), -1.0, 1.0);
    out.jaw_forward = clamp((local(kChin)[2] - local(kNoseTip)[2]) / (0.30 * scale), -1.0, 1.0);

    // Brows: the peak above the eye centre, and the inner end towards the nose. In the
    // head frame the up axis grows upwards, so a raised brow is a positive difference.
    const auto brow_up = [&](const Eye& eye) {
        const double eye_up = in_frame(frame, subtract(eye_centre(points, eye), frame.origin))[1];
        return clamp((local(eye.brow_peak)[1] - eye_up) / (0.35 * scale), -1.0, 1.5);
    };
    const auto brow_inner = [&](const Eye& eye) {
        const std::array<double, 3> eye_mid = eye_centre(points, eye);
        const double sign = in_frame(frame, subtract(eye_mid, frame.origin))[0] >= 0.0 ? -1.0 : 1.0;
        return clamp(sign * (local(eye.brow_inner)[0] -
                             in_frame(frame, subtract(eye_mid, frame.origin))[0]) / (0.4 * scale),
                     -1.0, 1.0);
    };
    out.brow_up_left = brow_up(left);
    out.brow_up_right = brow_up(right);
    out.brow_inner_left = brow_inner(left);
    out.brow_inner_right = brow_inner(right);

    // Mouth: corners against the lip line, and the width against the interocular one.
    const std::array<double, 3> corner_a = local(kMouthCornerA);
    const std::array<double, 3> corner_b = local(kMouthCornerB);
    const std::array<double, 3> mouth_mid = scaled(add(corner_a, corner_b), 0.5);
    const bool a_is_left = corner_a[0] >= corner_b[0];
    const double left_up = (a_is_left ? corner_a[1] : corner_b[1]) - mouth_mid[1];
    const double right_up = (a_is_left ? corner_b[1] : corner_a[1]) - mouth_mid[1];
    out.mouth_corner_up_left = clamp(left_up / (0.4 * scale), -1.0, 1.0);
    out.mouth_corner_up_right = clamp(right_up / (0.4 * scale), -1.0, 1.0);
    const double mouth_width = std::max(length(subtract(corner_a, corner_b)), 1e-6);
    out.mouth_wide = clamp((mouth_width / scale - 1.0) / 0.5, -1.0, 1.5);
    out.lip_pucker = clamp((mouth_width / scale - 1.0) / -0.5, -1.0, 1.0);
    out.lip_roll_upper = clamp(std::fabs(local(kOuterLipUpper)[1] - lip_upper[1]) /
                                   (0.3 * scale), 0.0, 1.5);
    out.lip_roll_lower = clamp(std::fabs(local(kOuterLipLower)[1] - lip_lower[1]) /
                                   (0.3 * scale), 0.0, 1.5);

    // Cheeks: the cheek point above the mouth corner it follows.
    const auto cheek_up = [&](const Eye& eye, const std::array<double, 3>& corner) {
        return clamp((local(eye.cheek)[1] - corner[1]) / (0.5 * scale), -1.0, 1.0);
    };
    out.cheek_up_left = cheek_up(left, a_is_left ? corner_a : corner_b);
    out.cheek_up_right = cheek_up(right, a_is_left ? corner_b : corner_a);

    // Gaze: the iris offset from the eye centre, in the eye's own width. The shipped
    // conversion's last ten landmarks are the two irises, but they do not land inside
    // the eye rings it emits — a pupil outside its own eye is not a gaze direction, so
    // an iris that is not within one eye width of the centre reads as neutral rather
    // than as a direction the sinks would drive.
    const auto gaze = [&](const Eye& eye) -> std::array<double, 2> {
        const std::array<double, 3> centre = in_frame(frame, subtract(eye_centre(points, eye), frame.origin));
        const std::array<double, 3> iris = local(eye.iris);
        const double width = std::max(eye_width(eye), 1e-6);
        const double across = (iris[0] - centre[0]) / (0.5 * width);
        const double down = (iris[1] - centre[1]) / (0.5 * width);
        if (std::fabs(across) > 1.0 || std::fabs(down) > 1.0) return {0.0, 0.0};
        return {clamp(across, -1.0, 1.0), clamp(down, -1.0, 1.0)};
    };
    const std::array<double, 2> gaze_left = gaze(left);
    const std::array<double, 2> gaze_right = gaze(right);
    out.gaze_x = (gaze_left[0] + gaze_right[0]) * 0.5;
    out.gaze_y = (gaze_left[1] + gaze_right[1]) * 0.5;

    // Head pose: how far the head frame's axes have turned away from the crop's.
    constexpr double kDegrees = 180.0 / 3.14159265358979323846;
    const std::array<double, 3>& right_axis = {frame.basis[0], frame.basis[1], frame.basis[2]};
    const std::array<double, 3>& forward_axis = {frame.basis[6], frame.basis[7], frame.basis[8]};
    out.head_yaw = std::atan2(forward_axis[0], forward_axis[2]) * kDegrees;
    out.head_pitch = -std::atan2(forward_axis[1], std::sqrt(forward_axis[0] * forward_axis[0] +
                                                           forward_axis[2] * forward_axis[2])) *
                     kDegrees;
    out.head_roll = std::atan2(right_axis[1], right_axis[0]) * kDegrees;
    return true;
}

bool from_values(const double* values, int count, Params& out) {
    if (values == nullptr) return false;
    using Field = double Params::*;
    static constexpr Field kFields[] = {
        &Params::jaw_open,        &Params::jaw_side,         &Params::jaw_forward,
        &Params::blink_left,      &Params::blink_right,      &Params::squint_left,
        &Params::squint_right,    &Params::brow_up_left,     &Params::brow_up_right,
        &Params::brow_inner_left, &Params::brow_inner_right, &Params::mouth_corner_up_left,
        &Params::mouth_corner_up_right, &Params::mouth_wide, &Params::lip_pucker,
        &Params::lip_roll_upper,  &Params::lip_roll_lower,   &Params::cheek_up_left,
        &Params::cheek_up_right,  &Params::gaze_x,           &Params::gaze_y,
        &Params::head_yaw,        &Params::head_pitch,       &Params::head_roll};
    out = Params{};
    const int total = std::min(count, static_cast<int>(std::size(kFields)));
    for (int index = 0; index < total; ++index) out.*(kFields[index]) = values[index];
    return true;
}

std::string to_json(const Params& values) {    const double table[] = {
        values.jaw_open,         values.jaw_side,          values.jaw_forward,
        values.blink_left,       values.blink_right,       values.squint_left,
        values.squint_right,     values.brow_up_left,      values.brow_up_right,
        values.brow_inner_left,  values.brow_inner_right,  values.mouth_corner_up_left,
        values.mouth_corner_up_right, values.mouth_wide,   values.lip_pucker,
        values.lip_roll_upper,   values.lip_roll_lower,    values.cheek_up_left,
        values.cheek_up_right,   values.gaze_x,            values.gaze_y,
        values.head_yaw,         values.head_pitch,        values.head_roll};
    std::string out = "{";
    const std::vector<std::string>& keys = names();
    for (size_t index = 0; index < keys.size(); ++index) {
        char value[64];
        std::snprintf(value, sizeof(value), index == 0 ? "\"%s\":%.6f" : ",\"%s\":%.6f",
                      keys[index].c_str(), table[index]);
        out += value;
    }
    out += "}";
    return out;
}

}  // namespace face
