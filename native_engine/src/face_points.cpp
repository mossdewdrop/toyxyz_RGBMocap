#include "face_points.h"

#include <cmath>

#include "json.h"

namespace face_points {
namespace {

using Positions = std::array<std::array<double, 3>, face_bones::kCount>;

// A rotation matrix to (x, y, z, w), the order the schema's `q` lists. The matrix is the
// head's own basis, so this is the whole head channel: no Euler angles to disambiguate and
// no gimbal case to get wrong.
std::array<double, 4> quaternion(const float* basis) {
    const double m00 = basis[0];
    const double m01 = basis[1];
    const double m02 = basis[2];
    const double m10 = basis[3];
    const double m11 = basis[4];
    const double m12 = basis[5];
    const double m20 = basis[6];
    const double m21 = basis[7];
    const double m22 = basis[8];
    const double trace = m00 + m11 + m22;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
    if (trace > 0.0) {
        const double scale = std::sqrt(trace + 1.0) * 2.0;
        w = 0.25 * scale;
        x = (m21 - m12) / scale;
        y = (m02 - m20) / scale;
        z = (m10 - m01) / scale;
    } else if (m00 > m11 && m00 > m22) {
        const double scale = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        w = (m21 - m12) / scale;
        x = 0.25 * scale;
        y = (m01 + m10) / scale;
        z = (m02 + m20) / scale;
    } else if (m11 > m22) {
        const double scale = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        w = (m02 - m20) / scale;
        x = (m01 + m10) / scale;
        y = 0.25 * scale;
        z = (m12 + m21) / scale;
    } else {
        const double scale = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        w = (m10 - m01) / scale;
        x = (m02 + m20) / scale;
        y = (m12 + m21) / scale;
        z = 0.25 * scale;
    }
    const double length = std::sqrt(x * x + y * y + z * z + w * w);
    if (!(length > 1e-12)) return {0.0, 0.0, 0.0, 1.0};
    return {x / length, y / length, z / length, w / length};
}

jsonlite::Value array_of(const std::array<double, 3>& values) {
    jsonlite::Value out = jsonlite::Value::array();
    for (double value : values) out.push(jsonlite::Value(value));
    return out;
}

}  // namespace

std::string document(double fps, const std::vector<double>& values, int64_t count,
                     const std::vector<uint8_t>& valid, const std::vector<float>& head) {
    const std::vector<face_bones::Rest>& rest = face_bones::rest();
    const std::vector<std::string>& names = face_bones::names();
    const int64_t frames =
        count > 0 ? static_cast<int64_t>(values.size()) / count : 0;

    jsonlite::Value root = jsonlite::Value::object();
    root.set("schema", jsonlite::Value(kSchema));
    root.set("fps", jsonlite::Value(fps));
    root.set("space", jsonlite::Value("head_local"));
    root.set("parent", jsonlite::Value(kParent));

    jsonlite::Value points = jsonlite::Value::array();
    for (int index = 0; index < face_bones::kCount; ++index) {
        jsonlite::Value point = jsonlite::Value::object();
        point.set("name", jsonlite::Value(names[static_cast<size_t>(index)]));
        point.set("rest", array_of(rest[static_cast<size_t>(index)].at));
        // A joint has no translation to key, so its point is an *aim target*: the spot the
        // bone would look at if its rotation were applied to the face's forward axis. That is
        // what lets one control point drive a hinge — the rig aims the bone at the point,
        // and moving the point is rotating the bone.
        point.set("kind", jsonlite::Value(rest[static_cast<size_t>(index)].rotates ? "track"
                                                                                  : "translate"));
        points.push(std::move(point));
    }
    root.set("points", std::move(points));

    jsonlite::Value frames_value = jsonlite::Value::array();
    jsonlite::Value state = jsonlite::Value::array();
    Positions previous{};
    bool have_previous = false;
    for (int64_t frame = 0; frame < frames; ++frame) {
        face::Params parameters;
        face::from_values(values.data() + frame * count, static_cast<int>(count), parameters);
        const face_bones::Pose pose = face_bones::pose(parameters);
        Positions at{};
        const uint8_t status = frame < static_cast<int64_t>(valid.size())
                                   ? valid[static_cast<size_t>(frame)]
                                   : static_cast<uint8_t>(0);
        for (int index = 0; index < face_bones::kCount; ++index) {
            for (int axis = 0; axis < 3; ++axis) {
                at[static_cast<size_t>(index)][static_cast<size_t>(axis)] =
                    rest[static_cast<size_t>(index)].at[static_cast<size_t>(axis)] +
                    pose.shift[static_cast<size_t>(index)][static_cast<size_t>(axis)];
            }
            if (!rest[static_cast<size_t>(index)].rotates) continue;
            // The aim target: the pivot plus the rotated forward axis, one aim distance out.
            // `kAim` is in interocular distances — long enough that a degree of rotation moves
            // the point by a measurable amount, short enough to stay inside the face.
            constexpr double kAim = 0.2;
            const double* degrees = pose.rotate[static_cast<size_t>(index)].data();
            const double radians[3] = {degrees[0] * 3.14159265358979323846 / 180.0,
                                       degrees[1] * 3.14159265358979323846 / 180.0,
                                       degrees[2] * 3.14159265358979323846 / 180.0};
            const double cx = std::cos(radians[0]), sx = std::sin(radians[0]);
            const double cy = std::cos(radians[1]), sy = std::sin(radians[1]);
            const double cz = std::cos(radians[2]), sz = std::sin(radians[2]);
            // R = Rz * Ry * Rx, the same extrinsic xyz the rest of the engine uses.
            const double matrix[9] = {
                cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
                sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
                -sy, cy * sx, cy * cx};
            // The displacement of the rotated forward axis, not the axis itself: a neutral
            // frame must leave every point exactly on its rest, and a point 0.2 out would not.
            // Aiming at where the axis went is the same direction, and its length is the chord.
            const double forward[3] = {0.0, 0.0, -1.0};
            for (int axis = 0; axis < 3; ++axis) {
                const double turned = matrix[axis * 3 + 0] * forward[0] +
                                      matrix[axis * 3 + 1] * forward[1] +
                                      matrix[axis * 3 + 2] * forward[2];
                at[static_cast<size_t>(index)][static_cast<size_t>(axis)] =
                    rest[static_cast<size_t>(index)].at[static_cast<size_t>(axis)] +
                    (turned - forward[axis]) * kAim;
            }
        }
        const char* label = "missing";
        if (status == 1) {
            label = "tracked";
            previous = at;
            have_previous = true;
        } else if (status == 2 && have_previous) {
            // A held frame repeats the last tracked sample rather than inventing one.
            label = "held";
            at = previous;
        } else {
            // A missing frame stays neutral, and so does a held frame with nothing behind
            // it: the parameters of an untracked frame are not evidence of an expression.
            for (int index = 0; index < face_bones::kCount; ++index)
                at[static_cast<size_t>(index)] = rest[static_cast<size_t>(index)].at;
        }
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("frame", jsonlite::Value(static_cast<double>(frame)));
        jsonlite::Value t = jsonlite::Value::array();
        for (const std::array<double, 3>& point : at) t.push(array_of(point));
        entry.set("t", std::move(t));
        std::array<double, 4> q{0.0, 0.0, 0.0, 1.0};
        const size_t offset = static_cast<size_t>(frame) * 9;
        if (head.size() >= offset + 9) q = quaternion(head.data() + offset);
        jsonlite::Value rotation = jsonlite::Value::array();
        for (double value : q) rotation.push(jsonlite::Value(value));
        entry.set("q", std::move(rotation));
        frames_value.push(std::move(entry));
        state.push(jsonlite::Value(label));
    }
    root.set("frames", std::move(frames_value));
    root.set("state", std::move(state));
    return root.dump();
}

}  // namespace face_points
