#include "anatomical_ik.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "mixamo.h"

namespace anatomical {
namespace {

// The knee axis is the calibrated anatomical one: the neutral femur direction
// carried into the source frame, then its canonical X.
std::array<double, 3> knee_axis(const std::array<double, 3>& upper) {
    double calibration[9];
    mixamo::align({0.0, -1.0, 0.0}, upper, calibration);
    return {calibration[0], calibration[3], calibration[6]};
}

struct Chain {
    std::array<double, 3> upper;
    std::array<double, 3> lower;
    std::array<double, 3> axis;
};

Chain chain_of(const std::vector<std::array<double, 3>>& rest, int leg) {
    const int hip = (leg == 0) ? 1 : 2;
    Chain chain;
    chain.upper = {rest[static_cast<size_t>(hip) + 3][0] - rest[static_cast<size_t>(hip)][0],
                   rest[static_cast<size_t>(hip) + 3][1] - rest[static_cast<size_t>(hip)][1],
                   rest[static_cast<size_t>(hip) + 3][2] - rest[static_cast<size_t>(hip)][2]};
    chain.lower = {rest[static_cast<size_t>(hip) + 6][0] - rest[static_cast<size_t>(hip) + 3][0],
                   rest[static_cast<size_t>(hip) + 6][1] - rest[static_cast<size_t>(hip) + 3][1],
                   rest[static_cast<size_t>(hip) + 6][2] - rest[static_cast<size_t>(hip) + 3][2]};
    chain.axis = knee_axis(chain.upper);
    return chain;
}

// `limit` is the sine of the smallest allowed flexion, in the same radius units
// the maximum reach uses; 1 is the straight leg.
void chain_lengths(const std::vector<std::array<double, 3>>& rest, const std::vector<double>& world,
                   int frames, double limit, std::vector<double>& lengths) {
    lengths.assign(static_cast<size_t>(std::max(0, frames)) * 2, 0.0);
    if (frames <= 0 || static_cast<int>(rest.size()) < 22 ||
        static_cast<int>(world.size()) != frames * 22 * 9)
        return;
    for (int leg = 0; leg < 2; ++leg) {
        const int hip = (leg == 0) ? 1 : 2;
        const int knee = hip + 3;
        const Chain chain = chain_of(rest, leg);
        const double upper_upper = chain.upper[0] * chain.upper[0] +
                                   chain.upper[1] * chain.upper[1] +
                                   chain.upper[2] * chain.upper[2];
        const double lower_lower = chain.lower[0] * chain.lower[0] +
                                   chain.lower[1] * chain.lower[1] +
                                   chain.lower[2] * chain.lower[2];
        const double upper_axis = chain.upper[0] * chain.axis[0] +
                                  chain.upper[1] * chain.axis[1] +
                                  chain.upper[2] * chain.axis[2];
        for (int frame = 0; frame < frames; ++frame) {
            const double* hip_matrix = world.data() + (static_cast<size_t>(frame) * 22 +
                                                       static_cast<size_t>(hip)) * 9;
            const double* knee_matrix = world.data() + (static_cast<size_t>(frame) * 22 +
                                                        static_cast<size_t>(knee)) * 9;
            // local = hip^T @ knee, so v is the shin direction in the source's
            // hip frame.
            double local[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double sum = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        sum += hip_matrix[inner * 3 + row] * knee_matrix[inner * 3 + column];
                    local[row * 3 + column] = sum;
                }
            double v[3];
            for (int row = 0; row < 3; ++row)
                v[row] = local[row * 3] * chain.lower[0] + local[row * 3 + 1] * chain.lower[1] +
                         local[row * 3 + 2] * chain.lower[2];
            const double along = v[0] * chain.axis[0] + v[1] * chain.axis[1] +
                                 v[2] * chain.axis[2];
            const double perpendicular[3] = {v[0] - along * chain.axis[0],
                                             v[1] - along * chain.axis[1],
                                             v[2] - along * chain.axis[2]};
            const double first = perpendicular[0] * chain.upper[0] +
                                 perpendicular[1] * chain.upper[1] +
                                 perpendicular[2] * chain.upper[2];
            // cross(axis, v) . upper
            const double cross[3] = {chain.axis[1] * v[2] - chain.axis[2] * v[1],
                                     chain.axis[2] * v[0] - chain.axis[0] * v[2],
                                     chain.axis[0] * v[1] - chain.axis[1] * v[0]};
            const double second = cross[0] * chain.upper[0] + cross[1] * chain.upper[1] +
                                  cross[2] * chain.upper[2];
            const double radius = std::hypot(first, second) * limit;
            const double constant = upper_axis * along;
            const double squared =
                upper_upper + lower_lower + 2.0 * (constant + radius);
            lengths[static_cast<size_t>(frame) * 2 + static_cast<size_t>(leg)] =
                std::sqrt(std::max(0.0, squared));
        }
    }
}

}  // namespace

void reach_lengths(const std::vector<std::array<double, 3>>& rest,
                   const std::vector<double>& world, int frames, std::vector<double>& lengths) {
    chain_lengths(rest, world, frames, 1.0, lengths);
}

void minimum_reach_lengths(const std::vector<std::array<double, 3>>& rest,
                           const std::vector<double>& world, int frames,
                           std::vector<double>& lengths) {
    // 160 degrees of flexion is the native solver's limit, so the shortest reach
    // is the radius projected onto cos(160).
    chain_lengths(rest, world, frames, std::cos(160.0 * 3.14159265358979323846 / 180.0), lengths);
}

void reachable_drop(const std::vector<std::array<double, 3>>& hips,
                    const std::vector<std::array<double, 3>>& targets,
                    const std::vector<double>& lengths,
                    const std::vector<std::array<bool, 2>>& active, int frames,
                    std::vector<double>& out) {
    out.assign(static_cast<size_t>(std::max(0, frames)), 0.0);
    if (frames <= 0 || static_cast<int>(hips.size()) != frames * 2 ||
        static_cast<int>(targets.size()) != frames * 2 ||
        static_cast<int>(lengths.size()) != frames * 2 ||
        static_cast<int>(active.size()) != frames)
        return;
    for (int frame = 0; frame < frames; ++frame) {
        double needed = 0.0;
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const double center = lengths[slot] * 0.9995;
            const double dx = hips[slot][0] - targets[slot][0];
            const double dz = hips[slot][2] - targets[slot][2];
            const double horizontal = dx * dx + dz * dz;
            const double vertical = hips[slot][1] - targets[slot][1];
            const double radius = std::sqrt(std::max(center * center - horizontal, 0.0));
            const double limit = vertical - radius;
            const bool possible = horizontal < center * center && vertical > 0.0 &&
                                  active[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
            if (possible) needed = std::max(needed, std::max(limit, 0.0));
        }
        out[static_cast<size_t>(frame)] = std::min(needed, 0.25);
    }
}

void reachable_lift(const std::vector<std::array<double, 3>>& hips,
                    const std::vector<std::array<double, 3>>& targets,
                    const std::vector<double>& minimum, const std::vector<double>& maximum,
                    const std::vector<std::array<bool, 2>>& active, int frames,
                    std::vector<double>& out) {
    out.assign(static_cast<size_t>(std::max(0, frames)), 0.0);
    if (frames <= 0 || static_cast<int>(hips.size()) != frames * 2 ||
        static_cast<int>(targets.size()) != frames * 2 ||
        static_cast<int>(minimum.size()) != frames * 2 ||
        static_cast<int>(maximum.size()) != frames * 2 ||
        static_cast<int>(active.size()) != frames)
        return;
    for (int frame = 0; frame < frames; ++frame) {
        double needed = 0.0;
        double permitted = std::numeric_limits<double>::infinity();
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const double dx = hips[slot][0] - targets[slot][0];
            const double dz = hips[slot][2] - targets[slot][2];
            const double horizontal = dx * dx + dz * dz;
            const double vertical = hips[slot][1] - targets[slot][1];
            const double near = minimum[slot] * 1.0005;
            const double far = maximum[slot] * 0.9995;
            const double low = std::sqrt(std::max(near * near - horizontal, 0.0)) - vertical;
            const double high = std::sqrt(std::max(far * far - horizontal, 0.0)) - vertical;
            const bool eligible =
                active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] && vertical > 0.0;
            if (eligible) {
                needed = std::max(needed, low);
                permitted = std::min(permitted, high);
            }
        }
        out[static_cast<size_t>(frame)] =
            std::min(std::min(needed, std::max(permitted, 0.0)), 0.12);
    }
}

}  // namespace anatomical
