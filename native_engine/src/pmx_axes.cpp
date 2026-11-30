#include "pmx_axes.h"

#include <cmath>

namespace pmx {
namespace {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;

double length_of(const Vec3& value) {
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

Vec3 scaled(const Vec3& value, double factor) {
    return {value[0] * factor, value[1] * factor, value[2] * factor};
}

Vec3 cross_of(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec3 normalized(const Vec3& value, const Vec3& fallback) {
    const double size = length_of(value);
    return size > 1e-9 ? scaled(value, 1.0 / size) : fallback;
}

// Row-major matrix from three column vectors.
Mat3 columns(const Vec3& x, const Vec3& y, const Vec3& z) {
    return {x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]};
}

Mat3 multiply(const Mat3& a, const Mat3& b) {
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int step = 0; step < 3; ++step) sum += a[row * 3 + step] * b[step * 3 + column];
            out[row * 3 + column] = sum;
        }
    return out;
}

}  // namespace

std::vector<Mat3> rest_frames(const Model& model, std::string& error) {
    const Mat3 identity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    std::vector<Mat3> frames(model.bones.size(), identity);
    for (size_t index = 0; index < model.bones.size(); ++index) {
        const Bone& bone = model.bones[index];
        Vec3 axis{0.0, 1.0, 0.0};
        if (bone.has_fixed_axis) {
            axis = bone.fixed_axis;
        } else if (bone.tail_is_bone && bone.tail_bone >= 0 &&
                   static_cast<size_t>(bone.tail_bone) < model.bones.size()) {
            const Vec3& tail = model.bones[static_cast<size_t>(bone.tail_bone)].position;
            axis = {tail[0] - bone.position[0], tail[1] - bone.position[1],
                    tail[2] - bone.position[2]};
        } else {
            axis = bone.tail_offset;
            // A body bone often carries no tail at all; MMD then points its Y at the first child,
            // which is why `センター` runs towards `上半身` and not downwards from a zero offset.
            if (length_of(axis) < 1e-6) {
                for (size_t child = 0; child < model.bones.size(); ++child) {
                    if (model.bones[child].parent != static_cast<int>(index)) continue;
                    const Vec3& where = model.bones[child].position;
                    axis = {where[0] - bone.position[0], where[1] - bone.position[1],
                            where[2] - bone.position[2]};
                    if (length_of(axis) > 1e-6) break;
                }
            }
        }
        Vec3 y = normalized(axis, {0.0, 1.0, 0.0});
        Vec3 x{};
        Vec3 z{};
        if (bone.has_local_axis) {
            // The file states the frame outright: X and Z are given, Y follows.
            x = normalized(bone.local_x, {1.0, 0.0, 0.0});
            z = normalized(bone.local_z, {0.0, 0.0, 1.0});
            y = normalized(cross_of(z, x), y);
            z = cross_of(x, y);
        } else {
            // The roll-0 frame keeps X as close to world +X as the bone's axis allows — measured
            // against Blender's own bone matrices, not assumed: an up-vector rule matched only the
            // bones that point straight up and was wrong by up to 180 degrees everywhere else.
            const double dot_x = y[0];
            const Vec3 reference = std::fabs(dot_x) > 0.99 ? Vec3{0.0, 0.0, 1.0}
                                                           : Vec3{1.0, 0.0, 0.0};
            const double along = reference[0] * y[0] + reference[1] * y[1] + reference[2] * y[2];
            const Vec3 orthogonal{reference[0] - along * y[0], reference[1] - along * y[1],
                                  reference[2] - along * y[2]};
            x = normalized(orthogonal, cross_of(y, {0.0, 0.0, 1.0}));
            z = cross_of(x, y);
        }
        // Each frame is built in model space from the bone's own axis. MMD does not compose a
        // parent's frame into a child's: a child's Y is its own head-to-tail direction, so a bone
        // whose parent points downwards still has its own Y pointing wherever it actually runs.
        frames[index] = columns(x, y, z);
    }
    (void)error;
    return frames;
}

}  // namespace pmx
