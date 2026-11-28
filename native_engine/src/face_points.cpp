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
        // A point is translated by definition; the bones that rotate are *also* reported as
        // points here, at the position their pivot sits, so the two sinks name the same
        // things and a project can switch between them.
        point.set("kind", jsonlite::Value("translate"));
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
