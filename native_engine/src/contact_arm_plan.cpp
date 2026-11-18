#include "contact_arm_plan.h"

#include <algorithm>
#include <cmath>

#include "mixamo.h"

namespace arm_plan {
namespace {

constexpr double kPi = 3.14159265358979323846;

double clamp(double value, double low, double high) { return std::min(high, std::max(low, value)); }

// numpy's `%` returns a non-negative result for a positive modulus; fmod does not.
double positive_mod(double value, double modulus) {
    double result = std::fmod(value, modulus);
    if (result < 0.0) result += modulus;
    return result;
}

double norm(const std::array<double, 3>& value) {
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

std::array<double, 3> subtract(const std::array<double, 3>& left,
                               const std::array<double, 3>& right) {
    return {left[0] - right[0], left[1] - right[1], left[2] - right[2]};
}

double dot(const std::array<double, 3>& left, const std::array<double, 3>& right) {
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
}

std::array<double, 3> cross(const std::array<double, 3>& left,
                            const std::array<double, 3>& right) {
    return {left[1] * right[2] - left[2] * right[1], left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0]};
}

// Rotation of a vector by a row-major matrix.
std::array<double, 3> rotate(const double* matrix, const std::array<double, 3>& value) {
    return {matrix[0] * value[0] + matrix[1] * value[1] + matrix[2] * value[2],
            matrix[3] * value[0] + matrix[4] * value[1] + matrix[5] * value[2],
            matrix[6] * value[0] + matrix[7] * value[1] + matrix[8] * value[2]};
}

std::array<double, 3> scaled(const std::array<double, 3>& value, double factor) {
    return {value[0] * factor, value[1] * factor, value[2] * factor};
}

// Rotation matrix about `axis` (unit, possibly scaled by the angle) by `angle`.
void rotation_of_axis(const std::array<double, 3>& axis, double angle, double* matrix) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const double one = 1.0 - cosine;
    matrix[0] = one * axis[0] * axis[0] + cosine;
    matrix[1] = one * axis[0] * axis[1] - sine * axis[2];
    matrix[2] = one * axis[0] * axis[2] + sine * axis[1];
    matrix[3] = one * axis[0] * axis[1] + sine * axis[2];
    matrix[4] = one * axis[1] * axis[1] + cosine;
    matrix[5] = one * axis[1] * axis[2] - sine * axis[0];
    matrix[6] = one * axis[0] * axis[2] - sine * axis[1];
    matrix[7] = one * axis[1] * axis[2] + sine * axis[0];
    matrix[8] = one * axis[2] * axis[2] + cosine;
}

}  // namespace

void align_many(const std::vector<std::array<double, 3>>& from,
                const std::vector<std::array<double, 3>>& to, std::vector<double>& out) {
    const size_t count = from.size();
    out.assign(count * 9, 0.0);
    if (to.size() != count) return;
    for (size_t index = 0; index < count; ++index) {
        const double length_a = std::max(norm(from[index]), 1e-12);
        const double length_b = std::max(norm(to[index]), 1e-12);
        const std::array<double, 3> a = scaled(from[index], 1.0 / length_a);
        const std::array<double, 3> b = scaled(to[index], 1.0 / length_b);
        const std::array<double, 3> axis = cross(a, b);
        const double cosine = clamp(dot(a, b), -1.0, 1.0);
        double* matrix = out.data() + index * 9;
        if (cosine < -1.0 + 1e-8) {
            // Deterministic fallback for (near) antiparallel pairs.
            mixamo::align(a, b, matrix);
            continue;
        }
        const double skew[9] = {0.0, -axis[2], axis[1], axis[2], 0.0,
                                -axis[0], -axis[1], axis[0], 0.0};
        double squared[9];
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                double total = 0.0;
                for (int inner = 0; inner < 3; ++inner)
                    total += skew[row * 3 + inner] * skew[inner * 3 + column];
                squared[row * 3 + column] = total;
            }
        const double divisor = std::max(1.0 + cosine, 1e-10);
        for (int index9 = 0; index9 < 9; ++index9)
            matrix[index9] = ((index9 % 4 == 0) ? 1.0 : 0.0) + skew[index9] +
                             squared[index9] / divisor;
    }
}

void reach_gap(const std::vector<std::array<double, 3>>& rest,
               const std::vector<std::array<double, 3>>& joints, const std::vector<double>& world,
               const std::vector<double>& local, int frames, int hand,
               const std::vector<std::array<double, 3>>& target,
               const std::vector<std::array<double, 3>>& sample, double collar_degrees,
               double elbow_degrees, std::vector<double>& out) {
    out.assign(static_cast<size_t>(std::max(frames, 0)), 0.0);
    if (frames <= 0 || rest.size() < 22 || static_cast<int>(joints.size()) != frames * 22 ||
        static_cast<int>(world.size()) != frames * 22 * 9 ||
        static_cast<int>(local.size()) != frames * 22 * 9 ||
        static_cast<int>(target.size()) != frames ||
        static_cast<int>(sample.size()) != frames)
        return;
    const double sign = (hand == 0) ? 1.0 : -1.0;
    const int collar = 13 + hand;
    const int shoulder = 16 + hand;
    const int elbow = 18 + hand;
    const int wrist = 20 + hand;
    const std::array<double, 3> upper = subtract(rest[static_cast<size_t>(elbow)],
                                                rest[static_cast<size_t>(shoulder)]);
    const std::array<double, 3> lower = subtract(rest[static_cast<size_t>(wrist)],
                                                rest[static_cast<size_t>(elbow)]);
    double calibration[9];
    mixamo::align({sign, 0.0, 0.0}, upper, calibration);
    const std::array<double, 3> axis{-sign * calibration[1], -sign * calibration[4],
                                     -sign * calibration[7]};
    const double upper_upper = dot(upper, upper);
    const double lower_lower = dot(lower, lower);
    const double upper_axis = dot(upper, axis);
    const double elbow_bound = elbow_degrees * kPi / 180.0;
    const double collar_bound = collar_degrees * kPi / 180.0;
    const std::array<double, 3> collar_offset =
        subtract(rest[static_cast<size_t>(shoulder)], rest[static_cast<size_t>(collar)]);

    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame);
        const double* elbow_local = local.data() + (base * 22 + static_cast<size_t>(elbow)) * 9;
        const std::array<double, 3> shin = rotate(elbow_local, lower);
        const double along = dot(shin, axis);
        const double first = dot(shin, upper) - along * upper_axis;
        const double second = dot(cross(axis, shin), upper);
        const double constant = upper_upper + lower_lower + 2.0 * along * upper_axis;
        const double phase = std::atan2(second, first);
        // Elbow candidates: both limits plus the source phase clamped and wrapped.
        // The reference samples both limits, the source phase, and the wrapped
        // phase twice (its two wrap expressions are equivalent).
        const double wrapped = positive_mod(phase + 2.0 * kPi, 2.0 * kPi) - kPi;
        const double elbows[5] = {-elbow_bound, elbow_bound,
                                  clamp(phase, -elbow_bound, elbow_bound),
                                  clamp(wrapped, -elbow_bound, elbow_bound),
                                  clamp(wrapped, -elbow_bound, elbow_bound)};
        double lowest = 0.0, highest = 0.0;
        for (int index = 0; index < 5; ++index) {
            const double length =
                std::sqrt(std::max(constant + 2.0 * (first * std::cos(elbows[index]) +
                                                    second * std::sin(elbows[index])),
                                   0.0));
            if (index == 0) {
                lowest = length;
                highest = length;
            } else {
                lowest = std::min(lowest, length);
                highest = std::max(highest, length);
            }
        }

        // Collar circle: only the swing about the shoulder joint is free.
        const std::array<double, 3> offset =
            rotate(world.data() + (base * 22 + static_cast<size_t>(collar)) * 9, collar_offset);
        const std::array<double, 3> spin_raw = cross(offset, {0.0, -1.0, 0.0});
        const double spin_norm = norm(spin_raw);
        const std::array<double, 3> spin =
            (spin_norm > 0.0) ? scaled(spin_raw, 1.0 / spin_norm) : std::array<double, 3>{0.0, 0.0, 0.0};
        std::array<double, 3> desired{};
        for (int axis_index = 0; axis_index < 3; ++axis_index)
            desired[static_cast<size_t>(axis_index)] =
                joints[base * 22 + static_cast<size_t>(wrist)]
                      [static_cast<size_t>(axis_index)] +
                target[base][static_cast<size_t>(axis_index)] -
                sample[base][static_cast<size_t>(axis_index)] -
                joints[base * 22 + static_cast<size_t>(collar)]
                      [static_cast<size_t>(axis_index)];
        const double along_offset = dot(spin, offset);
        const std::array<double, 3> parallel = scaled(spin, along_offset);
        const std::array<double, 3> perpendicular = subtract(offset, parallel);
        const double ca = dot(desired, perpendicular);
        const double cb = dot(desired, cross(spin, offset));
        const double collar_phase = std::atan2(cb, ca);
        const double collars[4] = {
            -collar_bound, collar_bound, clamp(collar_phase, -collar_bound, collar_bound),
            clamp(positive_mod(collar_phase + kPi + kPi, 2.0 * kPi) - kPi, -collar_bound,
                  collar_bound)};
        const double squared = dot(desired, desired) + dot(offset, offset) -
                               2.0 * dot(desired, parallel);
        double closest = 0.0, farthest = 0.0;
        for (int index = 0; index < 4; ++index) {
            const double distance =
                std::sqrt(std::max(squared - 2.0 * (ca * std::cos(collars[index]) +
                                                    cb * std::sin(collars[index])),
                                   0.0));
            if (index == 0) {
                closest = distance;
                farthest = distance;
            } else {
                closest = std::min(closest, distance);
                farthest = std::max(farthest, distance);
            }
        }
        if (spin_norm < 1e-9) {
            const double direct = norm(subtract(desired, offset));
            closest = direct;
            farthest = direct;
        }
        out[base] = std::max(std::max(closest - highest, lowest - farthest), 0.0);
    }
}

}  // namespace arm_plan
