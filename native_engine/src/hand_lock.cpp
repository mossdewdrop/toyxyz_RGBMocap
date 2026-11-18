#include "hand_lock.h"

#include <algorithm>
#include <cmath>

#include "correction.h"
#include "correction_settings.h"
#include "mixamo.h"
#include "smpl_pose.h"
#include "smoothing.h"

namespace hand_lock {
namespace {

constexpr double kPi = 3.14159265358979323846;

double clamp(double value, double low, double high) { return std::min(high, std::max(low, value)); }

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

std::array<double, 3> scaled(const std::array<double, 3>& value, double factor) {
    return {value[0] * factor, value[1] * factor, value[2] * factor};
}

double component(const double* matrix, int row, int column) { return matrix[row * 3 + column]; }

}  // namespace

void plan(const std::vector<std::array<double, 3>>& points,
          const std::vector<std::array<double, 3>>& joints, int frames, double fps, bool flat,
          double floor, bool weak, std::vector<std::array<bool, 2>>& active,
          std::vector<std::array<double, 3>>& anchors, std::vector<Segment>& segments,
          std::array<std::vector<std::array<int, 2>>, 2>& automatic,
          const std::array<std::vector<std::array<int, 2>>, 2>* manual) {
    active.assign(static_cast<size_t>(frames), std::array<bool, 2>{false, false});
    anchors = points;
    segments.clear();
    automatic[0].clear();
    automatic[1].clear();
    if (frames < 2) return;

    // Smoothed palm speed, then the geometric gates.
    std::vector<double> speed(static_cast<size_t>(frames) * 2, 0.0);
    for (int hand = 0; hand < 2; ++hand) {
        std::vector<double> series(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            series[static_cast<size_t>(frame)] =
                points[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)][0];
        for (int axis = 0; axis < 3; ++axis) {
            for (int frame = 0; frame < frames; ++frame)
                series[static_cast<size_t>(frame)] =
                    points[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)]
                          [static_cast<size_t>(axis)];
            std::vector<double> smoothed, gradient;
            smoothing::gaussian_filter1d(series.data(), frames, std::max(0.5, fps * 0.04), smoothed);
            smoothing::gradient(smoothed.data(), frames, gradient);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand);
                speed[slot] += gradient[static_cast<size_t>(frame)] *
                               gradient[static_cast<size_t>(frame)];
            }
        }
        for (int frame = 0; frame < frames; ++frame) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand);
            speed[slot] = std::sqrt(speed[slot]) * fps;
        }
    }
    const double limit = weak ? 0.10 : 0.18;
    for (int frame = 0; frame < frames; ++frame) {
        for (int hand = 0; hand < 2; ++hand) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand);
            const std::array<double, 3>& point = points[slot];
            const int shoulder = 16 + hand;
            const double below =
                joints[static_cast<size_t>(frame) * 22 + static_cast<size_t>(shoulder)][1] - 0.12;
            const std::array<double, 3> hip =
                joints[static_cast<size_t>(frame) * 22 + 1 + static_cast<size_t>(hand)];
            const bool away = norm(subtract(point, hip)) > 0.30;
            active[static_cast<size_t>(frame)][static_cast<size_t>(hand)] =
                speed[slot] < limit && point[1] < below && away;
            if (flat && std::fabs(point[1] - floor) >= 0.15)
                active[static_cast<size_t>(frame)][static_cast<size_t>(hand)] = false;
        }
    }

    // Bridge a brief dropout, then drop stances that are too short.
    const int bridge = std::max(1, static_cast<int>(std::nearbyint(fps * 0.10)));
    const int shortest = std::max(4, static_cast<int>(std::nearbyint(fps * 0.25)));
    for (int hand = 0; hand < 2; ++hand) {
        const size_t side = static_cast<size_t>(hand);
        std::vector<bool> column(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = active[static_cast<size_t>(frame)][side];
        std::vector<bool> empty(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            empty[static_cast<size_t>(frame)] = !column[static_cast<size_t>(frame)];
        for (const std::array<int, 2>& run : correction::intervals(empty)) {
            const int first = run[0];
            const int end = run[1];
            if (first == 0 || end == frames || end - first > bridge) continue;
            const size_t slot_end = static_cast<size_t>(end) * 2 + side;
            const size_t slot_before = static_cast<size_t>(first - 1) * 2 + side;
            if (norm(subtract(points[slot_end], points[slot_before])) >= 0.025) continue;
            double highest = 0.0;
            for (int frame = first; frame < end; ++frame)
                highest = std::max(highest,
                                   speed[static_cast<size_t>(frame) * 2 + side]);
            if (!(highest < 0.35)) continue;
            for (int frame = first; frame < end; ++frame)
                active[static_cast<size_t>(frame)][side] = true;
        }
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : correction::intervals(column))
            if (run[1] - run[0] < shortest)
                for (int frame = run[0]; frame < run[1]; ++frame)
                    active[static_cast<size_t>(frame)][side] = false;
    }

    // User timing is authoritative over the geometric evidence.
    if (manual != nullptr) {
        const std::vector<std::vector<std::array<int, 2>>> tracks{(*manual)[0], (*manual)[1]};
        std::vector<std::vector<std::array<int, 2>>> normalized;
        std::string error;
        if (!foot_contacts::normalize(tracks, frames, normalized, error)) return;
        for (std::array<bool, 2>& slot : active) slot = {false, false};
        for (int hand = 0; hand < 2 && static_cast<size_t>(hand) < normalized.size(); ++hand)
            for (const std::array<int, 2>& run : normalized[static_cast<size_t>(hand)])
                for (int frame = run[0]; frame < run[1]; ++frame)
                    active[static_cast<size_t>(frame)][static_cast<size_t>(hand)] = true;
    }

    for (int hand = 0; hand < 2; ++hand) {
        const size_t side = static_cast<size_t>(hand);
        std::vector<bool> column(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : correction::intervals(column)) {
            automatic[side].push_back(run);
            // One pin per observed stance, taken as the median so a single noisy
            // sample cannot drag it.
            std::array<double, 3> anchor{0.0, 0.0, 0.0};
            for (int axis = 0; axis < 3; ++axis) {
                std::vector<double> values(static_cast<size_t>(run[1] - run[0]));
                for (int frame = run[0]; frame < run[1]; ++frame)
                    values[static_cast<size_t>(frame - run[0])] =
                        points[static_cast<size_t>(frame) * 2 + side][static_cast<size_t>(axis)];
                std::sort(values.begin(), values.end());
                const size_t middle = values.size() / 2;
                anchor[static_cast<size_t>(axis)] =
                    (values.size() % 2 == 1) ? values[middle]
                                             : 0.5 * (values[middle - 1] + values[middle]);
            }
            for (int frame = run[0]; frame < run[1]; ++frame)
                anchors[static_cast<size_t>(frame) * 2 + side] = anchor;
            Segment segment;
            segment.hand = hand;
            segment.start = run[0];
            segment.end = run[1];
            segment.anchor = anchor;
            segments.push_back(segment);
        }
    }
}

bool solve(const std::vector<std::array<double, 3>>& rest, const std::vector<float>& roots,
           const std::vector<float>& quats, int frames,
           const std::vector<std::array<double, 3>>& targets,
           const std::vector<std::array<bool, 2>>& active, std::vector<float>& out,
           std::string& error) {
    error.clear();
    out = quats;
    if (frames <= 0 || rest.size() < 22 || static_cast<int>(quats.size()) != frames * 88 ||
        static_cast<int>(targets.size()) != frames * 2 ||
        static_cast<int>(active.size()) != frames) {
        error = "hand lock: inconsistent input sizes";
        return false;
    }
    std::vector<std::array<double, 3>> positions;
    std::vector<double> world;
    smpl_pose::forward(rest, roots.data(), quats.data(), frames, positions, world);
    std::vector<double> local(static_cast<size_t>(frames) * 22 * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < 22; ++joint) {
            const size_t slot = (static_cast<size_t>(frame) * 22 + static_cast<size_t>(joint)) * 4;
            smpl_pose::rotation_of(quats[slot + 1], quats[slot + 2], quats[slot + 3], quats[slot],
                                   local.data() + (static_cast<size_t>(frame) * 22 +
                                                   static_cast<size_t>(joint)) * 9);
        }
    for (int hand = 0; hand < 2; ++hand) {
        const int shoulder = 16 + hand;
        const int elbow = 18 + hand;
        const int wrist = 20 + hand;
        const double sign = (hand == 0) ? 1.0 : -1.0;
        const std::array<double, 3> upper = subtract(rest[static_cast<size_t>(elbow)],
                                                    rest[static_cast<size_t>(shoulder)]);
        const std::array<double, 3> lower = subtract(rest[static_cast<size_t>(wrist)],
                                                    rest[static_cast<size_t>(elbow)]);
        double calibration[9];
        mixamo::align({sign, 0.0, 0.0}, upper, calibration);
        // The hinge axis is -sign times the second column of the calibration.
        const std::array<double, 3> axis{-sign * component(calibration, 0, 1),
                                         -sign * component(calibration, 1, 1),
                                         -sign * component(calibration, 2, 1)};
        const double upper_upper = dot(upper, upper);
        const double lower_lower = dot(lower, lower);
        const double upper_axis = dot(upper, axis);
        for (int frame = 0; frame < frames; ++frame) {
            if (!active[static_cast<size_t>(frame)][static_cast<size_t>(hand)]) continue;
            const double* elbow_local = local.data() +
                                        (static_cast<size_t>(frame) * 22 +
                                         static_cast<size_t>(elbow)) * 9;
            double shin[3];
            for (int row = 0; row < 3; ++row)
                shin[row] = component(elbow_local, row, 0) * lower[0] +
                            component(elbow_local, row, 1) * lower[1] +
                            component(elbow_local, row, 2) * lower[2];
            const std::array<double, 3> v{shin[0], shin[1], shin[2]};
            const double along = dot(v, axis);
            const std::array<double, 3> perpendicular =
                subtract(v, scaled(axis, along));
            const std::array<double, 3> crossed = cross(axis, v);
            const double first = dot(perpendicular, upper);
            const double second = dot(crossed, upper);
            const double constant = along * upper_axis;
            const double radius = std::hypot(first, second);
            const double phase = std::atan2(second, first);
            const std::array<double, 3> delta = subtract(
                targets[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)],
                positions[static_cast<size_t>(frame) * 22 + static_cast<size_t>(shoulder)]);
            const double desired =
                (dot(delta, delta) - upper_upper - lower_lower) * 0.5 - constant;
            const double angle =
                std::acos(clamp(desired / std::max(radius, 1e-12), -1.0, 1.0));
            // Select the branch continuous with the source elbow.
            double candidates[2] = {phase + angle, phase - angle};
            for (double& value : candidates) {
                value = std::fmod(value + kPi, 2.0 * kPi);
                if (value < 0.0) value += 2.0 * kPi;
                value -= kPi;
            }
            double correction = (std::fabs(candidates[1]) < std::fabs(candidates[0]))
                                    ? candidates[1]
                                    : candidates[0];
            correction = clamp(correction, -kPi / 6.0, kPi / 6.0);
            double bend[9];
            {
                const double rodrigues[3] = {correction * axis[0], correction * axis[1],
                                             correction * axis[2]};
                const double length = std::sqrt(rodrigues[0] * rodrigues[0] +
                                                rodrigues[1] * rodrigues[1] +
                                                rodrigues[2] * rodrigues[2]);
                if (length > 0.0) {
                    const double x = rodrigues[0] / length;
                    const double y = rodrigues[1] / length;
                    const double z = rodrigues[2] / length;
                    const double cosine = std::cos(length);
                    const double sine = std::sin(length);
                    const double one = 1.0 - cosine;
                    bend[0] = one * x * x + cosine;
                    bend[1] = one * x * y - sine * z;
                    bend[2] = one * x * z + sine * y;
                    bend[3] = one * x * y + sine * z;
                    bend[4] = one * y * y + cosine;
                    bend[5] = one * y * z - sine * x;
                    bend[6] = one * x * z - sine * y;
                    bend[7] = one * y * z + sine * x;
                    bend[8] = one * z * z + cosine;
                } else {
                    for (int index = 0; index < 9; ++index)
                        bend[index] = (index % 4 == 0) ? 1.0 : 0.0;
                }
            }
            double elbow_posed[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double total = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        total += bend[row * 3 + inner] * component(elbow_local, inner, column);
                    elbow_posed[row * 3 + column] = total;
                }
            std::array<double, 3> end = upper;
            for (int row = 0; row < 3; ++row)
                end[static_cast<size_t>(row)] += component(elbow_posed, row, 0) * lower[0] +
                                                 component(elbow_posed, row, 1) * lower[1] +
                                                 component(elbow_posed, row, 2) * lower[2];
            const double* shoulder_world = world.data() +
                                           (static_cast<size_t>(frame) * 22 +
                                            static_cast<size_t>(shoulder)) * 9;
            double aimed[3];
            for (int row = 0; row < 3; ++row)
                aimed[row] = component(shoulder_world, row, 0) * end[0] +
                             component(shoulder_world, row, 1) * end[1] +
                             component(shoulder_world, row, 2) * end[2];
            double turn[9];
            mixamo::align({aimed[0], aimed[1], aimed[2]}, delta, turn);
            double upper_world[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double total = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        total += turn[row * 3 + inner] * component(shoulder_world, inner, column);
                    upper_world[row * 3 + column] = total;
                }
            // The shoulder's local rotation keeps its parent's frame.
            const int shoulder_parent = smpl_pose::kParents[shoulder];
            const double* parent_world =
                world.data() + (static_cast<size_t>(frame) * 22 +
                                static_cast<size_t>(shoulder_parent)) * 9;
            double* shoulder_local = local.data() +
                                     (static_cast<size_t>(frame) * 22 +
                                      static_cast<size_t>(shoulder)) * 9;
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double total = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        total += component(parent_world, inner, row) * upper_world[inner * 3 + column];
                    shoulder_local[row * 3 + column] = total;
                }
            double* elbow_out = local.data() +
                                (static_cast<size_t>(frame) * 22 +
                                 static_cast<size_t>(elbow)) * 9;
            for (int index = 0; index < 9; ++index) elbow_out[index] = elbow_posed[index];
            // The wrist keeps the source's world orientation.
            const double* wrist_world = world.data() +
                                        (static_cast<size_t>(frame) * 22 +
                                         static_cast<size_t>(wrist)) * 9;
            double forearm[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double total = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        total += upper_world[row * 3 + inner] * elbow_posed[inner * 3 + column];
                    forearm[row * 3 + column] = total;
                }
            double* wrist_local = local.data() +
                                  (static_cast<size_t>(frame) * 22 +
                                   static_cast<size_t>(wrist)) * 9;
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double total = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        total += component(forearm, inner, row) * wrist_world[inner * 3 + column];
                    wrist_local[row * 3 + column] = total;
                }
        }
    }
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 16; joint < 22; ++joint) {
            double rotation[4];
            mixamo::quaternion(local.data() + (static_cast<size_t>(frame) * 22 +
                                               static_cast<size_t>(joint)) * 9,
                               rotation);
            const size_t slot = (static_cast<size_t>(frame) * 22 + static_cast<size_t>(joint)) * 4;
            out[slot + 0] = static_cast<float>(rotation[0]);
            out[slot + 1] = static_cast<float>(rotation[1]);
            out[slot + 2] = static_cast<float>(rotation[2]);
            out[slot + 3] = static_cast<float>(rotation[3]);
        }
    return true;
}

}  // namespace hand_lock
