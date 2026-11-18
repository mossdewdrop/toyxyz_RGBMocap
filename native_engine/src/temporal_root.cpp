#include "temporal_root.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "anatomical_ik.h"
#include "least_squares.h"
#include "mixamo.h"
#include "smpl_pose.h"

namespace temporal_root {
namespace {

constexpr double kPi = 3.14159265358979323846;

double radians(double degrees) { return degrees * kPi / 180.0; }

double clamp(double value, double low, double high) { return std::min(high, std::max(low, value)); }

// H += outer(values), g += values * residual. Columns must be ascending and at
// most two apart, which is what the temporal stencils produce.
void accumulate(std::vector<double>& diagonal, std::vector<std::vector<double>>& off,
                std::vector<double>& gradient, const int* columns, const double* values,
                int count, double residual) {
    for (int first = 0; first < count; ++first) {
        gradient[static_cast<size_t>(columns[first])] += values[first] * residual;
        for (int second = first; second < count; ++second) {
            const int distance = columns[second] - columns[first];
            const double product = values[first] * values[second];
            if (distance == 0)
                diagonal[static_cast<size_t>(columns[first])] += product;
            else if (distance <= 2)
                off[static_cast<size_t>(distance - 1)][static_cast<size_t>(columns[first])] +=
                    product;
        }
    }
}

class Planner : public least_squares::NormalEquations {
public:
    int frames = 0;
    std::vector<double> base;        // n
    std::vector<double> hy;          // 2n: original hip height minus the target height
    std::vector<double> horizontal;  // 2n
    std::vector<double> constant;    // 2n
    std::vector<double> radius;      // 2n
    std::vector<double> phase;       // 2n
    std::vector<double> extension;   // 2n
    std::vector<double> mask;        // 2n
    std::vector<double> w0;          // 2n
    std::vector<double> w1;          // 2(n - 1)
    std::vector<double> w2;          // 2(n - 2)
    double wr = 0.0;
    double position_sigma = 0.01;
    double pose_sigma = 0.175;

    int width() const override { return 2; }

    void angles(const std::vector<double>& x, std::vector<double>& value,
                std::vector<double>& derivative) const {
        value.assign(static_cast<size_t>(frames) * 2, 0.0);
        derivative.assign(static_cast<size_t>(frames) * 2, 0.0);
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const double dy = hy[slot] + x[static_cast<size_t>(frame)];
                const double cosine =
                    (horizontal[slot] + dy * dy - constant[slot]) / (2.0 * radius[slot]);
                const double bounded = clamp(cosine, -0.999999999, 0.999999999);
                value[slot] =
                    (phase[slot] * (1.0 - extension[slot]) + std::acos(bounded)) * mask[slot];
                derivative[slot] =
                    -dy / (radius[slot] *
                           std::sqrt(std::max(1.0 - bounded * bounded, 1e-12))) *
                    mask[slot] * ((std::fabs(cosine) < 0.999999999) ? 1.0 : 0.0);
            }
    }

    double cost_of(const std::vector<double>& x) const {
        std::vector<double> value, derivative;
        angles(x, value, derivative);
        double total = 0.0;
        for (int frame = 0; frame < frames; ++frame) {
            const double residual = (x[static_cast<size_t>(frame)] - base[static_cast<size_t>(frame)]) /
                                    position_sigma;
            total += residual * residual;
        }
        for (size_t slot = 0; slot < value.size(); ++slot) {
            const double residual = value[slot] * w0[slot];
            total += residual * residual;
        }
        for (int frame = 0; frame + 1 < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const double residual =
                    (value[slot + 2] - value[slot]) * w1[slot];
                total += residual * residual;
            }
        for (int frame = 0; frame + 2 < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const double residual =
                    (value[slot + 4] - 2.0 * value[slot + 2] + value[slot]) * w2[slot];
                total += residual * residual;
            }
        for (int frame = 0; frame + 2 < frames; ++frame) {
            const double residual = (x[static_cast<size_t>(frame) + 2] -
                                     2.0 * x[static_cast<size_t>(frame) + 1] +
                                     x[static_cast<size_t>(frame)]) *
                                    wr;
            total += residual * residual;
        }
        return 0.5 * total;
    }

    void operator()(const std::vector<double>& x, std::vector<double>& diagonal,
                    std::vector<std::vector<double>>& off,
                    std::vector<double>& gradient) const override {
        const size_t count = static_cast<size_t>(frames);
        diagonal.assign(count, 0.0);
        off.assign(2, std::vector<double>());
        off[0].assign(count - 1, 0.0);
        off[1].assign(count - 2, 0.0);
        gradient.assign(count, 0.0);
        std::vector<double> value, derivative;
        angles(x, value, derivative);
        const double prior = 1.0 / position_sigma;
        for (int frame = 0; frame < frames; ++frame) {
            const int column[1] = {frame};
            const double weight[1] = {prior};
            const double residual =
                (x[static_cast<size_t>(frame)] - base[static_cast<size_t>(frame)]) * prior;
            accumulate(diagonal, off, gradient, column, weight, 1, residual);
        }
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const int column[1] = {frame};
                const double weight[1] = {derivative[slot] * w0[slot]};
                accumulate(diagonal, off, gradient, column, weight, 1, value[slot] * w0[slot]);
            }
        for (int frame = 0; frame + 1 < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const double scale = w1[slot];
                const int column[2] = {frame, frame + 1};
                const double weight[2] = {-derivative[slot] * scale,
                                          derivative[slot + 2] * scale};
                accumulate(diagonal, off, gradient, column, weight, 2,
                           (value[slot + 2] - value[slot]) * scale);
            }
        for (int frame = 0; frame + 2 < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const double scale = w2[slot];
                const int column[3] = {frame, frame + 1, frame + 2};
                const double weight[3] = {derivative[slot] * scale,
                                          -2.0 * derivative[slot + 2] * scale,
                                          derivative[slot + 4] * scale};
                accumulate(diagonal, off, gradient, column, weight, 3,
                           (value[slot + 4] - 2.0 * value[slot + 2] + value[slot]) * scale);
            }
        for (int frame = 0; frame + 2 < frames; ++frame) {
            const int column[3] = {frame, frame + 1, frame + 2};
            const double weight[3] = {wr, -2.0 * wr, wr};
            accumulate(diagonal, off, gradient, column, weight, 3,
                       (x[static_cast<size_t>(frame) + 2] -
                        2.0 * x[static_cast<size_t>(frame) + 1] +
                        x[static_cast<size_t>(frame)]) *
                           wr);
        }
    }
};

// Angle of a relative rotation, as scipy's `Rotation.magnitude()` reports it.
double magnitude(const double* matrix) {
    const double trace = matrix[0] + matrix[4] + matrix[8];
    return std::acos(clamp((trace - 1.0) * 0.5, -1.0, 1.0));
}

std::array<double, 3> knee_axis(const std::array<double, 3>& upper) {
    double calibration[9];
    mixamo::align({0.0, -1.0, 0.0}, upper, calibration);
    return {calibration[0], calibration[3], calibration[6]};
}

}  // namespace

bool optimise(const Request& request, std::vector<std::array<double, 3>>& shift, Report& report,
              std::string& error) {
    error.clear();
    report = Report{};
    const int frames = static_cast<int>(request.roots.size() / 3);
    if (frames < 3) {
        error = "temporal root: at least three frames are required";
        return false;
    }
    if (frames > 4096) {
        error = "temporal root: bounded windows only";
        return false;
    }
    if (static_cast<int>(request.rest.size()) < 22 ||
        static_cast<int>(request.quats.size()) != frames * 22 * 4 ||
        static_cast<int>(request.probes.size()) != frames ||
        static_cast<int>(shift.size()) != frames ||
        static_cast<int>(request.target_shift.size()) != frames ||
        static_cast<int>(request.offsets.size()) != frames ||
        static_cast<int>(request.active.size()) != frames ||
        static_cast<int>(request.transition.size()) != frames ||
        static_cast<int>(request.flight.size()) != frames) {
        error = "temporal root: inconsistent input sizes";
        return false;
    }
    std::vector<std::array<double, 3>> positions;
    std::vector<double> world;
    smpl_pose::forward(request.rest, request.roots.data(), request.quats.data(), frames, positions,
                       world);
    std::vector<double> reach, minimum;
    anatomical::reach_lengths(request.rest, world, frames, reach);
    anatomical::minimum_reach_lengths(request.rest, world, frames, minimum);

    const size_t n = static_cast<size_t>(frames);
    std::vector<int> planned(n * 2);
    std::vector<std::array<double, 3>> target(n * 2);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * 22;
        const bool still = request.active[static_cast<size_t>(frame)][0] ||
                           request.active[static_cast<size_t>(frame)][1];
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const size_t ankle = base + 7 + static_cast<size_t>(foot);
            planned[slot] = (request.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ||
                             request.transition[static_cast<size_t>(frame)]
                                               [static_cast<size_t>(foot)])
                                ? 1
                                : 0;
            if (request.flight[static_cast<size_t>(frame)] && !still) planned[slot] = 0;
            for (int axis = 0; axis < 3; ++axis)
                target[slot][static_cast<size_t>(axis)] =
                    positions[ankle][static_cast<size_t>(axis)] +
                    request.target_shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)] +
                    request.offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                                   [static_cast<size_t>(axis)];
            const SoleSamples& sole = request.probes[static_cast<size_t>(frame)];
            const double lowest =
                std::min(sole[static_cast<size_t>(foot)][0][1],
                         sole[static_cast<size_t>(foot)][1][1]);
            if (request.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] &&
                request.flat) {
                const double expected = lowest + target[slot][1] - positions[ankle][1];
                target[slot][1] += clamp(request.floor - expected, 0.0, 0.12);
            }
        }
    }

    std::vector<double> horizontal(n * 2), hips_height(n * 2), upper(n * 2), lower(n * 2);
    std::vector<int> valid(n * 2, 0);
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const std::array<double, 3>& hip =
                positions[static_cast<size_t>(frame) * 22 + 1 + static_cast<size_t>(foot)];
            const double x = hip[0] + shift[static_cast<size_t>(frame)][0];
            const double z = hip[2] + shift[static_cast<size_t>(frame)][2];
            hips_height[slot] = hip[1] + shift[static_cast<size_t>(frame)][1];
            const double dx = x - target[slot][0];
            const double dz = z - target[slot][2];
            horizontal[slot] = dx * dx + dz * dz;
            const double far = reach[slot] * 0.9995;
            const double near = minimum[slot] * 1.0005;
            upper[slot] = target[slot][1] +
                          std::sqrt(std::max(far * far - horizontal[slot], 0.0)) - hip[1];
            lower[slot] = target[slot][1] +
                          std::sqrt(std::max(near * near - horizontal[slot], 0.0)) - hip[1];
            valid[slot] = (planned[slot] && hips_height[slot] > target[slot][1]) ? 1 : 0;
        }

    std::vector<double> base(n), low(n), high(n);
    int frozen = 0;
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame) * 2;
        base[static_cast<size_t>(frame)] = shift[static_cast<size_t>(frame)][1];
        double lower_bound = -std::numeric_limits<double>::infinity();
        double upper_bound = std::numeric_limits<double>::infinity();
        int count = 0;
        for (int foot = 0; foot < 2; ++foot)
            if (valid[slot + static_cast<size_t>(foot)]) {
                lower_bound = std::max(lower_bound, lower[slot + static_cast<size_t>(foot)]);
                upper_bound = std::min(upper_bound, upper[slot + static_cast<size_t>(foot)]);
                ++count;
            }
        low[static_cast<size_t>(frame)] =
            std::max(base[static_cast<size_t>(frame)] - 0.02, lower_bound);
        high[static_cast<size_t>(frame)] =
            std::min(base[static_cast<size_t>(frame)] + 0.02, upper_bound);
        if (count == 0 || high[static_cast<size_t>(frame)] - low[static_cast<size_t>(frame)] < 1e-7) {
            low[static_cast<size_t>(frame)] = base[static_cast<size_t>(frame)] - 1e-10;
            high[static_cast<size_t>(frame)] = base[static_cast<size_t>(frame)] + 1e-10;
            ++frozen;
        }
    }

    Planner planner;
    planner.frames = frames;
    planner.base = base;
    planner.position_sigma = 0.01;
    planner.constant.assign(n * 2, 0.0);
    planner.radius.assign(n * 2, 0.0);
    planner.phase.assign(n * 2, 0.0);
    planner.extension.assign(n * 2, 0.0);
    planner.mask.assign(n * 2, 0.0);
    planner.w0.assign(n * 2, 0.0);
    planner.w1.assign((n - 1) * 2, 0.0);
    planner.w2.assign((n - 2) * 2, 0.0);
    planner.hy.assign(n * 2, 0.0);
    planner.horizontal = horizontal;

    for (int foot = 0; foot < 2; ++foot) {
        const size_t hip = 1 + static_cast<size_t>(foot);
        const size_t knee = 4 + static_cast<size_t>(foot);
        const size_t ankle = 7 + static_cast<size_t>(foot);
        const std::array<double, 3>& rest_hip = request.rest[hip];
        const std::array<double, 3>& rest_knee = request.rest[knee];
        const std::array<double, 3>& rest_ankle = request.rest[ankle];
        const std::array<double, 3> upper_vector{rest_knee[0] - rest_hip[0],
                                                 rest_knee[1] - rest_hip[1],
                                                 rest_knee[2] - rest_hip[2]};
        const std::array<double, 3> lower_vector{rest_ankle[0] - rest_knee[0],
                                                 rest_ankle[1] - rest_knee[1],
                                                 rest_ankle[2] - rest_knee[2]};
        const std::array<double, 3> axis = knee_axis(upper_vector);
        const double upper_upper = upper_vector[0] * upper_vector[0] +
                                   upper_vector[1] * upper_vector[1] +
                                   upper_vector[2] * upper_vector[2];
        const double lower_lower = lower_vector[0] * lower_vector[0] +
                                   lower_vector[1] * lower_vector[1] +
                                   lower_vector[2] * lower_vector[2];
        const double upper_axis = upper_vector[0] * axis[0] + upper_vector[1] * axis[1] +
                                  upper_vector[2] * axis[2];
        for (int frame = 0; frame < frames; ++frame) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const double* hip_rotation =
                world.data() + (static_cast<size_t>(frame) * 22 + hip) * 9;
            const double* knee_rotation =
                world.data() + (static_cast<size_t>(frame) * 22 + knee) * 9;
            double local[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double total = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        total += hip_rotation[inner * 3 + row] * knee_rotation[inner * 3 + column];
                    local[row * 3 + column] = total;
                }
            double shin[3];
            for (int row = 0; row < 3; ++row)
                shin[row] = local[row * 3] * lower_vector[0] +
                            local[row * 3 + 1] * lower_vector[1] +
                            local[row * 3 + 2] * lower_vector[2];
            const double along =
                shin[0] * axis[0] + shin[1] * axis[1] + shin[2] * axis[2];
            const double perpendicular[3] = {shin[0] - along * axis[0],
                                             shin[1] - along * axis[1],
                                             shin[2] - along * axis[2]};
            const double first = perpendicular[0] * upper_vector[0] +
                                 perpendicular[1] * upper_vector[1] +
                                 perpendicular[2] * upper_vector[2];
            const double cross[3] = {axis[1] * shin[2] - axis[2] * shin[1],
                                     axis[2] * shin[0] - axis[0] * shin[2],
                                     axis[0] * shin[1] - axis[1] * shin[0]};
            const double second = cross[0] * upper_vector[0] + cross[1] * upper_vector[1] +
                                  cross[2] * upper_vector[2];
            planner.constant[slot] = upper_upper + lower_lower + 2.0 * upper_axis * along;
            planner.radius[slot] = std::max(std::hypot(first, second), 1e-9);
            planner.phase[slot] = std::atan2(second, first);
            planner.hy[slot] = positions[static_cast<size_t>(frame) * 22 + hip][1] -
                               target[slot][1];
            planner.mask[slot] = valid[slot] ? 1.0 : 0.0;
        }
    }
    for (size_t slot = 0; slot < n * 2; ++slot) {
        planner.extension[slot] =
            clamp((radians(5.0) - std::fabs(planner.phase[slot])) / radians(4.0), 0.0, 1.0);
        planner.w0[slot] = planner.mask[slot] / planner.pose_sigma;
    }

    // Penalise changes of the ADDED correction, not the speed of the animation.
    // The reference reads the stored LOCAL knee quaternions here, not the world
    // rotations, so the speed is source-relative to the thigh.
    std::vector<double> local_knee(n * 2 * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = (static_cast<size_t>(frame) * 22 + 4 + static_cast<size_t>(foot)) * 4;
            smpl_pose::rotation_of(request.quats[slot + 1], request.quats[slot + 2],
                                   request.quats[slot + 3], request.quats[slot],
                                   local_knee.data() +
                                       (static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)) * 9);
        }
    std::vector<double> speed(n * 2, 0.0);
    for (int frame = 1; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const double* previous =
                local_knee.data() + ((static_cast<size_t>(frame) - 1) * 2 + static_cast<size_t>(foot)) * 9;
            const double* current =
                local_knee.data() + (static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)) * 9;
            double relative[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double total = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        total += previous[inner * 3 + row] * current[inner * 3 + column];
                    relative[row * 3 + column] = total;
                }
            speed[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                magnitude(relative) * request.fps;
        }
    std::vector<double> still(n * 2, 0.0);
    for (size_t slot = 0; slot < n * 2; ++slot) {
        const double ratio = speed[slot] / radians(20.0);
        still[slot] = 0.25 + 0.75 / (1.0 + ratio * ratio);
    }
    const double rate = request.fps / 30.0;
    const double temporal = 0.5;
    for (int frame = 0; frame + 1 < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            planner.w1[slot] = std::min(planner.mask[slot], planner.mask[slot + 2]) *
                               std::sqrt(std::min(still[slot], still[slot + 2])) * rate *
                               temporal / 0.025;
        }
    for (int frame = 0; frame + 2 < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            planner.w2[slot] =
                std::min(std::min(planner.mask[slot], planner.mask[slot + 2]),
                         planner.mask[slot + 4]) *
                std::sqrt(std::min(std::min(still[slot], still[slot + 2]), still[slot + 4])) *
                rate * rate * temporal / 0.004;
        }
    planner.wr = rate * rate / 0.0004;

    std::vector<double> x(n, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        const double inset = std::min(1e-8, (high[slot] - low[slot]) / 4.0);
        x[slot] = clamp(base[slot], low[slot] + inset, high[slot] - inset);
    }
    least_squares::Report solved;
    const bool ok = least_squares::solve(
        [&planner](const std::vector<double>& value) { return planner.cost_of(value); }, planner,
        low, high, x, solved, 400);
    if (!ok) {
        error = "temporal root: the normal equations could not be factored";
        return false;
    }
    double moved = 0.0;
    for (int frame = 0; frame < frames; ++frame) {
        shift[static_cast<size_t>(frame)][1] = static_cast<double>(
            static_cast<float>(x[static_cast<size_t>(frame)]));
        moved = std::max(moved, std::fabs(x[static_cast<size_t>(frame)] -
                                          base[static_cast<size_t>(frame)]));
    }
    report.cost_before = solved.cost_before;
    report.cost_after = solved.cost_after;
    report.iterations = solved.iterations;
    report.converged = solved.converged;
    report.extra_max = moved;
    report.frozen = frozen;
    return true;
}

}  // namespace temporal_root
