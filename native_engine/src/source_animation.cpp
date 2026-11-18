#include "source_animation.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "export_bvh.h"
#include "smoothing.h"
#include "surface_roll.h"

namespace source_animation {
namespace {

using mixamo::add;
using mixamo::cross;
using mixamo::dot;
using mixamo::length;
using mixamo::multiply;
using mixamo::rotate;
using mixamo::rotate_transposed;
using mixamo::scaled;
using mixamo::subtract;
using mixamo::transpose;

constexpr int kJoints = 52;
constexpr int kBodyJoints = 22;
constexpr double kDegrees = 3.14159265358979323846 / 180.0;

double clip(double value, double low, double high) {
    return std::min(high, std::max(low, value));
}

// Knee and elbow hinges with the signed axis the fitted rig turns about.
struct Hinge {
    int upper;
    int middle;
    int end;
    std::array<double, 3> axis;
};
const Hinge kHinges[4] = {{1, 4, 7, {1.0, 0.0, 0.0}},
                          {2, 5, 8, {1.0, 0.0, 0.0}},
                          {16, 18, 20, {0.0, -1.0, 0.0}},
                          {17, 19, 21, {0.0, 1.0, 0.0}}};

// The outgoing axis of a proper frame: the pole projected off `direction`, with
// two deterministic fallbacks so degenerate or parallel hints cannot produce NaN.
std::array<double, 3> outgoing_axis(const std::array<double, 3>& direction,
                                    const std::array<double, 3>& pole,
                                    const std::array<double, 3>& fallback) {
    const std::array<double, 3> y = mixamo::unit(direction);
    std::array<double, 3> x = subtract(pole, scaled(y, dot(pole, y)));
    if (length(x) <= 1e-8) x = subtract(fallback, scaled(y, dot(fallback, y)));
    if (length(x) <= 1e-8) {
        const std::array<double, 3> absolute{std::fabs(y[0]), std::fabs(y[1]), std::fabs(y[2])};
        int axis = 0;
        if (absolute[1] < absolute[axis]) axis = 1;
        if (absolute[2] < absolute[axis]) axis = 2;
        std::array<double, 3> cardinal{0.0, 0.0, 0.0};
        cardinal[static_cast<size_t>(axis)] = 1.0;
        x = subtract(cardinal, scaled(y, dot(cardinal, y)));
    }
    return mixamo::unit(x);
}

bool finite(const std::vector<double>& values) {
    for (const double value : values)
        if (!std::isfinite(value)) return false;
    return true;
}

// max |R^T R - I| for one row-major 3x3, the reference's off-axis measure.
double off_axis_residual(const double* matrix) {
    double worst = 0.0;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int index = 0; index < 3; ++index)
                sum += matrix[index * 3 + row] * matrix[index * 3 + column];
            worst = std::max(worst, std::fabs(sum - (row == column ? 1.0 : 0.0)));
        }
    return worst;
}

// Real rotation matrices only: an off-axis residual or a mirrored frame means the
// animation cannot be transported.
bool valid_frames(const double* matrices, int frames, double tolerance, std::string& error) {
    double smallest = 1.0;
    for (int frame = 0; frame < frames; ++frame) {
        const double* matrix = matrices + static_cast<size_t>(frame) * 9;
        if (off_axis_residual(matrix) > tolerance) {
            error = "invalid source animation rotation frame";
            return false;
        }
        const double determinant =
            matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
            matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
            matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
        smallest = std::min(smallest, determinant);
    }
    if (smallest < 0.9999) {
        error = "invalid source animation rotation frame";
        return false;
    }
    return true;
}

std::array<double, 3> point_at(const double* values, size_t index) {
    return {values[index * 3], values[index * 3 + 1], values[index * 3 + 2]};
}

}  // namespace

int temporal_halo(double fps) {
    if (!std::isfinite(fps) || fps <= 0.0) return 0;
    const auto radius = [fps](double seconds) {
        return static_cast<int>(3.0 * std::max(0.5, fps * seconds) + 0.5);
    };
    return radius(0.05) + radius(0.035) + 3 * radius(0.10) + 12 * radius(0.06);
}

bool fit(const mixamo::Rig& rig, const std::vector<double>& alignment,
         const std::vector<double>& roots, const std::vector<double>& source_world,
         const std::vector<double>& goals, int frames, double fps, Result& out,
         std::string& error, const std::vector<std::array<double, 3>>& surface_endpoints) {
    if (frames <= 0 || rig.joints() != kJoints) {
        error = "invalid animation length";
        return false;
    }
    if (static_cast<int>(alignment.size()) != kBodyJoints * 9 ||
        static_cast<int>(roots.size()) != frames * 3 ||
        static_cast<int>(source_world.size()) != frames * kBodyJoints * 9 ||
        static_cast<int>(goals.size()) != frames * kBodyJoints * 3) {
        error = "animation inputs do not match the frame count";
        return false;
    }
    if (!finite(roots) || !finite(source_world) || !finite(goals)) {
        error = "animation input is not finite";
        return false;
    }
    // The source frames must be rotations before anything is transported.
    for (size_t index = 0; index < source_world.size() / 9; ++index)
        if (off_axis_residual(source_world.data() + index * 9) > 2e-4) {
            error = "invalid inferred rotation frames";
            return false;
        }
    // The reference stores rotations as quaternions, so it always works from a
    // re-orthonormalised matrix.
    std::vector<double> rounded(static_cast<size_t>(frames) * kBodyJoints * 9);
    for (size_t index = 0; index < rounded.size() / 9; ++index)
        mixamo::orthonormalize(source_world.data() + index * 9, rounded.data() + index * 9);
    out.world.assign(static_cast<size_t>(frames) * kJoints * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * kJoints * 9;
        const double* source = rounded.data() + static_cast<size_t>(frame) * kBodyJoints * 9;
        for (int joint = 0; joint < kBodyJoints; ++joint)
            multiply(source + static_cast<size_t>(joint) * 9,
                     alignment.data() + static_cast<size_t>(joint) * 9,
                     out.world.data() + base + static_cast<size_t>(joint) * 9);
        for (int joint = kBodyJoints; joint < kJoints; ++joint)
            std::memcpy(out.world.data() + base + static_cast<size_t>(joint) * 9,
                        out.world.data() + base +
                            static_cast<size_t>(rig.parents[static_cast<size_t>(joint)]) * 9,
                        9 * sizeof(double));
    }
    const std::vector<double> reference = out.world;
    out.local = out.world;
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * kJoints * 9;
        for (int joint = 0; joint < kJoints; ++joint) {
            const int parent = rig.parents[static_cast<size_t>(joint)];
            if (parent < 0) continue;
            double transposed[9];
            transpose(reference.data() + base + static_cast<size_t>(parent) * 9, transposed);
            multiply(transposed, reference.data() + base + static_cast<size_t>(joint) * 9,
                     out.local.data() + base + static_cast<size_t>(joint) * 9);
        }
    }

    std::vector<double> positions, world_out;
    out.points.assign(static_cast<size_t>(frames) * kJoints, std::array<double, 3>{0.0, 0.0, 0.0});
    for (int frame = 0; frame < frames; ++frame) {
        mixamo::forward(rig, roots.data() + static_cast<size_t>(frame) * 3,
                        out.local.data() + static_cast<size_t>(frame) * kJoints * 9, positions,
                        world_out);
        for (int joint = 0; joint < kJoints; ++joint)
            out.points[static_cast<size_t>(frame) * kJoints + joint] = {
                positions[static_cast<size_t>(joint) * 3],
                positions[static_cast<size_t>(joint) * 3 + 1],
                positions[static_cast<size_t>(joint) * 3 + 2]};
    }

    const double sigma = std::max(0.5, fps * 0.05);
    const double limit = 5.0 * kDegrees;
    std::vector<double> sine_values(static_cast<size_t>(frames));
    std::vector<double> cosine_values(static_cast<size_t>(frames));
    for (const Hinge& hinge : kHinges) {
        const size_t upper = static_cast<size_t>(hinge.upper);
        const size_t middle = static_cast<size_t>(hinge.middle);
        const size_t end = static_cast<size_t>(hinge.end);
        std::vector<std::array<double, 3>> upper_direction(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> lower_direction(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> prior(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> pole(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            const std::array<double, 3>* points =
                out.points.data() + static_cast<size_t>(frame) * kJoints;
            const std::array<double, 3> a = mixamo::unit(subtract(points[middle], points[upper]));
            const std::array<double, 3> b = mixamo::unit(subtract(points[end], points[middle]));
            const double bend = std::acos(clip(dot(a, b), -1.0, 1.0)) / kDegrees;
            const std::array<double, 3> above =
                rotate(reference.data() + (static_cast<size_t>(frame) * kJoints + upper) * 9,
                       hinge.axis);
            const std::array<double, 3> observed = mixamo::unit(cross(a, b));
            const double turn = clip((bend - 20.0) / 25.0, 0.0, 1.0);
            const double weight = turn * turn * (3.0 - 2.0 * turn);
            upper_direction[static_cast<size_t>(frame)] = a;
            lower_direction[static_cast<size_t>(frame)] = b;
            prior[static_cast<size_t>(frame)] = above;
            pole[static_cast<size_t>(frame)] =
                mixamo::unit(add(scaled(above, 1.0 - weight), scaled(observed, weight)));
        }
        const int pairs[2][2] = {{hinge.upper, hinge.middle}, {hinge.middle, hinge.end}};
        for (const int* pair : pairs) {
            const size_t joint = static_cast<size_t>(pair[0]);
            const size_t child = static_cast<size_t>(pair[1]);
            const bool proximal = pair[0] == hinge.upper;
            // Each segment keeps its own source frame; only a small filtered roll
            // adjustment is allowed, so positions and distal frames stay exact.
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                const std::array<double, 3>& forward =
                    proximal ? upper_direction[index] : lower_direction[index];
                const std::array<double, 3> rest_axis = outgoing_axis(
                    subtract(rig.rest[child], rig.rest[joint]), hinge.axis, hinge.axis);
                const std::array<double, 3> source_axis =
                    rotate(reference.data() + (index * kJoints + joint) * 9, rest_axis);
                const std::array<double, 3> target_axis =
                    outgoing_axis(forward, pole[index], prior[index]);
                sine_values[index] = dot(forward, cross(source_axis, target_axis));
                cosine_values[index] = dot(source_axis, target_axis);
            }
            std::vector<double> sine, cosine;
            smoothing::gaussian_filter1d(sine_values.data(), frames, sigma, sine, 3.0);
            smoothing::gaussian_filter1d(cosine_values.data(), frames, sigma, cosine, 3.0);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                // An ambiguous circular mean has no reliable correction direction.
                double angle = std::hypot(sine[index], cosine[index]) > 1e-6
                                   ? std::atan2(sine[index], cosine[index])
                                   : 0.0;
                // Sine fades opposed hints back to the source instead of jumping
                // between +/- the limit at the atan2 branch cut.
                angle = limit * std::tanh(0.25 * std::sin(angle) / limit);
                const std::array<double, 3>& forward =
                    proximal ? upper_direction[index] : lower_direction[index];
                double adjustment[9];
                mixamo::from_rotation_vector(scaled(forward, angle), adjustment);
                multiply(adjustment, reference.data() + (index * kJoints + joint) * 9,
                         out.world.data() + (index * kJoints + joint) * 9);
            }
        }
    }

    // Roll stabilisation may only change frames, never joint positions.
    double moved = 0.0;
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * kJoints * 9;
        for (int joint = 0; joint < kJoints; ++joint) {
            const int parent = rig.parents[static_cast<size_t>(joint)];
            if (parent < 0) continue;
            double transposed[9];
            transpose(out.world.data() + base + static_cast<size_t>(parent) * 9, transposed);
            multiply(transposed, out.world.data() + base + static_cast<size_t>(joint) * 9,
                     out.local.data() + base + static_cast<size_t>(joint) * 9);
        }
    }
    for (int frame = 0; frame < frames; ++frame) {
        mixamo::forward(rig, roots.data() + static_cast<size_t>(frame) * 3,
                        out.local.data() + static_cast<size_t>(frame) * kJoints * 9, positions,
                        world_out);
        std::memcpy(out.world.data() + static_cast<size_t>(frame) * kJoints * 9, world_out.data(),
                    world_out.size() * sizeof(double));
        for (int joint = 0; joint < kJoints; ++joint) {
            const size_t index = static_cast<size_t>(frame) * kJoints + joint;
            const std::array<double, 3> previous = out.points[index];
            out.points[index] = point_at(positions.data(), static_cast<size_t>(joint));
            moved = std::max(moved, length(subtract(out.points[index], previous)));
        }
    }
    if (moved > 1e-7) {
        error = "roll stabilisation moved a source joint";
        return false;
    }
    if (!finite(out.local) || !valid_frames(out.local.data(), frames * kJoints, 1e-4, error))
        return false;
    double shape = 0.0;
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < kBodyJoints; ++joint)
            shape = std::max(
                shape,
                length(subtract(out.points[static_cast<size_t>(frame) * kJoints + joint],
                                point_at(goals.data(),
                                         static_cast<size_t>(frame) * kBodyJoints + joint))));
    if (shape > 2.5e-4) {
        error = "source shape/segment lengths changed; the fixed-length rig cannot hold this pose";
        return false;
    }
    if (!surface_endpoints.empty()) {
        if (static_cast<int>(surface_endpoints.size()) != frames * 32) {
            error = "invalid source surface direction samples";
            return false;
        }
        for (const std::array<double, 3>& sample : surface_endpoints)
            if (!std::isfinite(sample[0]) || !std::isfinite(sample[1]) ||
                !std::isfinite(sample[2])) {
                error = "invalid source surface direction samples";
                return false;
            }
        // The surface evidence lives in the export frames, so the roll pass runs
        // there and the result comes back through the same constant basis.
        export_bvh::Binding binding;
        if (!export_bvh::bind_pose(rig, alignment, binding, error)) return false;
        std::vector<double> exported(out.world.size());
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame) * kJoints * 9;
            for (int joint = 0; joint < kJoints; ++joint)
                multiply(out.world.data() + base + static_cast<size_t>(joint) * 9,
                         binding.basis.data() + static_cast<size_t>(joint) * 9,
                         exported.data() + base + static_cast<size_t>(joint) * 9);
        }
        std::vector<double> confidence, adjusted;
        if (!surface_roll::confidence_solve(out.points, exported, binding.rig.rest,
                                            surface_endpoints, frames, fps, confidence, error))
            return false;
        if (!surface_roll::paired(out.points, confidence, binding.rig.rest, frames, fps, exported,
                                  adjusted, error))
            return false;
        std::vector<double> transposed(binding.basis.size());
        for (int joint = 0; joint < kJoints; ++joint)
            transpose(binding.basis.data() + static_cast<size_t>(joint) * 9,
                      transposed.data() + static_cast<size_t>(joint) * 9);
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame) * kJoints * 9;
            for (int joint = 0; joint < kJoints; ++joint)
                multiply(adjusted.data() + base + static_cast<size_t>(joint) * 9,
                         transposed.data() + static_cast<size_t>(joint) * 9,
                         out.world.data() + base + static_cast<size_t>(joint) * 9);
        }
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame) * kJoints * 9;
            for (int joint = 0; joint < kJoints; ++joint) {
                const int parent = rig.parents[static_cast<size_t>(joint)];
                if (parent < 0) continue;
                double parent_inverse[9];
                transpose(out.world.data() + base + static_cast<size_t>(parent) * 9,
                          parent_inverse);
                multiply(parent_inverse, out.world.data() + base + static_cast<size_t>(joint) * 9,
                         out.local.data() + base + static_cast<size_t>(joint) * 9);
            }
        }
        moved = 0.0;
        for (int frame = 0; frame < frames; ++frame) {
            mixamo::forward(rig, roots.data() + static_cast<size_t>(frame) * 3,
                            out.local.data() + static_cast<size_t>(frame) * kJoints * 9, positions,
                            world_out);
            std::memcpy(out.world.data() + static_cast<size_t>(frame) * kJoints * 9,
                        world_out.data(), world_out.size() * sizeof(double));
            for (int joint = 0; joint < kJoints; ++joint) {
                const size_t index = static_cast<size_t>(frame) * kJoints + joint;
                const std::array<double, 3> previous = out.points[index];
                out.points[index] = point_at(positions.data(), static_cast<size_t>(joint));
                moved = std::max(moved, length(subtract(out.points[index], previous)));
            }
        }
        if (moved > 1e-7) {
            error = "surface roll moved a source joint";
            return false;
        }
        if (!valid_frames(out.local.data(), frames * kJoints, 1e-4, error)) return false;
    }
    return true;
}

}  // namespace source_animation
