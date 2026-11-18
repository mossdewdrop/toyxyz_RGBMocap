// The palm contact solve: bounded collar depression, arm swivel and elbow flex.
//
// Mirrors `mocap/contact_arm_plan.py:solve`. Six variables per frame (collar
// depression, arm swivel, a 3D wrist-target trim, elbow correction). The per-stance
// anchor trims the reference also carries only ever enter its own regulariser
// (they are absent from `predict`), so they stay at zero; that keeps the normal
// equations banded with an eighteen-column colouring.
#include "contact_arm_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "banded.h"
#include "correction.h"
#include "least_squares.h"
#include "mixamo.h"
#include "smoothing.h"
#include "smpl_pose.h"

namespace arm_plan {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr size_t kAcross = 6;  // variables per frame
constexpr int kBand = 17;      // widest column span of one residual row
constexpr int kColours = 18;

double clamp(double value, double low, double high) { return std::min(high, std::max(low, value)); }
double radians(double degrees) { return degrees * kPi / 180.0; }
double degrees(double value) { return value * 180.0 / kPi; }

double magnitude(const std::array<double, 3>& value) {
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}
double dot(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
std::array<double, 3> subtract(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
std::array<double, 3> cross(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
std::array<double, 3> scaled(const std::array<double, 3>& value, double factor) {
    return {value[0] * factor, value[1] * factor, value[2] * factor};
}
std::array<double, 3> rotate(const double* matrix, const std::array<double, 3>& value) {
    return {matrix[0] * value[0] + matrix[1] * value[1] + matrix[2] * value[2],
            matrix[3] * value[0] + matrix[4] * value[1] + matrix[5] * value[2],
            matrix[6] * value[0] + matrix[7] * value[1] + matrix[8] * value[2]};
}
void multiply(const double* left, const double* right, double* out) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double total = 0.0;
            for (int inner = 0; inner < 3; ++inner)
                total += left[row * 3 + inner] * right[inner * 3 + column];
            out[row * 3 + column] = total;
        }
}
void transpose_multiply(const double* left, const double* right, double* out) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double total = 0.0;
            for (int inner = 0; inner < 3; ++inner)
                total += left[inner * 3 + row] * right[inner * 3 + column];
            out[row * 3 + column] = total;
        }
}
void axis_rotation(const std::array<double, 3>& axis, double angle, double* matrix) {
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
double wrap_angle(double value) {
    double result = std::fmod(value + kPi, 2.0 * kPi);
    if (result < 0.0) result += 2.0 * kPi;
    return result - kPi;
}
double median_of(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) return values[middle];
    return 0.5 * (values[middle - 1] + values[middle]);
}
// np.linspace(a, b, count, dtype=int): truncated, inclusive endpoints.
std::vector<int> sample_indexes(int first, int last, int count) {
    std::vector<int> result;
    if (count <= 0) return result;
    if (count == 1) {
        result.push_back(first);
        return result;
    }
    for (int index = 0; index < count; ++index) {
        const double value = static_cast<double>(first) +
                             (static_cast<double>(last) - static_cast<double>(first)) *
                                 static_cast<double>(index) / static_cast<double>(count - 1);
        result.push_back(static_cast<int>(value));
    }
    return result;
}

// One hand's solve, with everything geometric precomputed.
class Hand {
public:
    int frames = 0;
    int hand = 0;
    int collar = 0, shoulder = 0, elbow = 0, wrist = 0;
    std::array<double, 3> upper{}, lower{}, axis{}, collar_offset{}, palm{};
    std::vector<std::array<double, 3>> positions;  // frames * 22
    std::vector<double> world, local;              // frames * 22 * 9
    std::vector<std::array<double, 3>> source_sample, pin, source_palm;
    std::vector<double> influence, branch, phase, radius, constant, required, motion;
    std::vector<double> initial_distance;
    std::vector<double> w1, w2, flex_weight;
    std::vector<std::array<double, 3>> depression_axis;
    std::vector<int> planned, mask, group;
    std::vector<Contact> contacts;
    std::vector<double> lower_bound, upper_bound, start;
    std::array<double, 6> channel{1.0, 0.4, 0.4, 0.4, 1.0, 0.4};
    std::array<double, 6> state_sigma{0.20, 0.25, 0.25, 0.25, 0.12, 0.15};
    double contact_sigma = 0.0007;
    double elbow_sigma = 0.03;
    double velocity_sigma = 0.025;
    double acceleration_sigma = 0.004;
    double flex_sigma = 0.003;
    double temporal = 0.5;
    double rate = 1.0;
    double elbow_limit_degrees = 30.0;
    bool bidirectional_collar = false;
    double reach_gap_max = 0.0, reach_gain_min = 1.0;
    int geometry_unreachable = 0, infeasible_requested = 0;
    double reach_lower_bound_max = 0.0;
    int row_contact = 0, row_state = 0, row_elbow = 0;
    int row_velocity = 0, row_acceleration = 0, row_flex = 0, rows = 0;

    struct Predicted {
        std::vector<std::array<double, 3>> sample, shoulder, elbow, wrist;
        std::vector<double> collar_world, upper_world, elbow_local, state, flex, distance;
    };

    bool build(const SolveRequest& request, std::string& error);
    void layout();
    void predict(const std::vector<double>& x, Predicted& out) const;
    void residual(const std::vector<double>& x, std::vector<double>& out) const;
    double cost_of(const std::vector<double>& x) const;
    void normal(const std::vector<double>& x, std::vector<double>& diagonal,
                std::vector<std::vector<double>>& off, std::vector<double>& gradient) const;
};

bool Hand::build(const SolveRequest& request, std::string& error) {
    error.clear();
    frames = static_cast<int>(request.roots.size() / 3);
    if (frames < 3 || request.rest.size() < 22) return false;
    collar = 13 + hand;
    shoulder = 16 + hand;
    elbow = 18 + hand;
    wrist = 20 + hand;
    const double sign = (hand == 0) ? 1.0 : -1.0;
    upper = subtract(request.rest[static_cast<size_t>(elbow)],
                     request.rest[static_cast<size_t>(shoulder)]);
    lower = subtract(request.rest[static_cast<size_t>(wrist)],
                     request.rest[static_cast<size_t>(elbow)]);
    palm = request.palm_offsets[static_cast<size_t>(hand)];

    mask.assign(static_cast<size_t>(frames), 0);
    contacts.clear();
    const std::vector<std::array<int, 2>>& track = request.ranges[static_cast<size_t>(hand)];
    for (size_t index = 0; index < track.size(); ++index) {
        const int first = std::max(request.first, track[index][0]);
        const int last = std::min(request.first + frames, track[index][1]);
        if (last <= first) continue;
        for (int frame = first; frame < last; ++frame)
            mask[static_cast<size_t>(frame - request.first)] = 1;
        Contact contact;
        contact.hand = hand;
        contact.start = first - request.first;
        contact.end = last - request.first;
        contact.stance = static_cast<int>(index);
        contact.global_start = track[index][0];
        contact.global_end = track[index][1];
        contacts.push_back(contact);
    }
    planned.assign(static_cast<size_t>(frames), 0);
    bool any_planned = false;
    for (int value : mask) any_planned = any_planned || value != 0;
    if (!any_planned) return false;

    smpl_pose::forward(request.rest, request.roots.data(), request.quats.data(), frames, positions,
                       world);
    local.assign(static_cast<size_t>(frames) * 22 * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < 22; ++joint) {
            const size_t slot = (static_cast<size_t>(frame) * 22 + static_cast<size_t>(joint)) * 4;
            smpl_pose::rotation_of(request.quats[slot + 1], request.quats[slot + 2],
                                   request.quats[slot + 3], request.quats[slot],
                                   local.data() + (static_cast<size_t>(frame) * 22 +
                                                   static_cast<size_t>(joint)) * 9);
        }
    source_sample.assign(static_cast<size_t>(frames), std::array<double, 3>{});
    source_palm.assign(static_cast<size_t>(frames), std::array<double, 3>{});
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        const std::array<double, 3> offset =
            rotate(world.data() + (slot * 22 + static_cast<size_t>(wrist)) * 9, palm);
        source_palm[slot] = offset;
        const std::array<double, 3>& wrist_at = positions[slot * 22 + static_cast<size_t>(wrist)];
        source_sample[slot] = {wrist_at[0] + offset[0], wrist_at[1] + offset[1],
                               wrist_at[2] + offset[2]};
    }

    // Requested stances plus a finite halo, so the join back to the free motion is
    // planned rather than switched on.
    influence.assign(static_cast<size_t>(frames), 0.0);
    std::vector<int>& group = this->group;
    group.assign(static_cast<size_t>(frames), -1);
    for (int frame = 0; frame < frames; ++frame)
        influence[static_cast<size_t>(frame)] = mask[static_cast<size_t>(frame)] ? 1.0 : 0.0;
    for (size_t index = 0; index < contacts.size(); ++index)
        for (int frame = contacts[index].start; frame < contacts[index].end; ++frame)
            group[static_cast<size_t>(frame)] = static_cast<int>(index);
    const int radius_frames = std::max(2, static_cast<int>(std::nearbyint(request.fps * 0.20)));
    for (size_t index = 0; index < contacts.size(); ++index) {
        const int edges[2] = {contacts[index].start, contacts[index].end - 1};
        const int directions[2] = {-1, 1};
        for (int edge = 0; edge < 2; ++edge)
            for (int distance = 1; distance <= radius_frames; ++distance) {
                const int frame = edges[edge] + directions[edge] * distance;
                if (frame < 0 || frame >= frames) continue;
                if (mask[static_cast<size_t>(frame)]) continue;
                const double strength =
                    0.5 * (1.0 + std::cos(kPi * static_cast<double>(distance) /
                                          static_cast<double>(radius_frames + 1)));
                if (strength > influence[static_cast<size_t>(frame)]) {
                    influence[static_cast<size_t>(frame)] = strength;
                    group[static_cast<size_t>(frame)] = static_cast<int>(index);
                }
            }
    }
    for (int frame = 0; frame < frames; ++frame)
        planned[static_cast<size_t>(frame)] = (influence[static_cast<size_t>(frame)] > 0.0) ? 1 : 0;

    // Support weights: overlapping envelopes of the requested stances decide which
    // palm target a frame belongs to.
    std::map<int, std::vector<double>> stance_weights;
    std::vector<std::vector<double>> envelopes(contacts.size());
    std::vector<int> owners(contacts.size(), -1);
    for (size_t index = 0; index < contacts.size(); ++index) {
        envelopes[index].assign(static_cast<size_t>(frames), 0.0);
        for (int frame = contacts[index].start; frame < contacts[index].end; ++frame)
            envelopes[index][static_cast<size_t>(frame)] = 1.0;
        const int edges[2] = {contacts[index].start, contacts[index].end - 1};
        const int directions[2] = {-1, 1};
        for (int edge = 0; edge < 2; ++edge)
            for (int distance = 1; distance <= radius_frames; ++distance) {
                const int frame = edges[edge] + directions[edge] * distance;
                if (frame < 0 || frame >= frames) continue;
                envelopes[index][static_cast<size_t>(frame)] =
                    std::max(envelopes[index][static_cast<size_t>(frame)],
                             0.5 * (1.0 + std::cos(kPi * static_cast<double>(distance) /
                                                   static_cast<double>(radius_frames + 1))));
            }
        for (size_t stance = 0; stance < track.size(); ++stance)
            if (track[stance][0] <= contacts[index].global_start &&
                contacts[index].global_start < track[stance][1])
                owners[index] = static_cast<int>(stance);
    }
    for (size_t index = 0; index < contacts.size(); ++index) {
        if (owners[index] < 0) continue;
        std::vector<double>& target = stance_weights[owners[index]];
        if (target.empty()) target.assign(static_cast<size_t>(frames), 0.0);
        for (int frame = 0; frame < frames; ++frame) {
            double others = 1.0;
            for (size_t other = 0; other < contacts.size(); ++other)
                if (other != index)
                    others *= (1.0 - envelopes[other][static_cast<size_t>(frame)]);
            target[static_cast<size_t>(frame)] +=
                envelopes[index][static_cast<size_t>(frame)] * others;
        }
    }
    request.tracks.window(hand, request.first, request.first + frames, stance_weights, pin);

    // Reach evidence: soften the added motion where the target is unreachable.
    std::vector<double> gap;
    reach_gap(request.rest, positions, world, local, frames, hand, pin, source_sample, 15.0, 60.0,
              gap);
    std::vector<double> gain_input(static_cast<size_t>(frames), 0.0), gain;
    for (int frame = 0; frame < frames; ++frame) {
        const double ratio = gap[static_cast<size_t>(frame)] / 0.03;
        gain_input[static_cast<size_t>(frame)] = 1.0 / (1.0 + ratio * ratio * ratio * ratio);
        reach_gap_max = std::max(reach_gap_max, gap[static_cast<size_t>(frame)]);
        if (mask[static_cast<size_t>(frame)] && gap[static_cast<size_t>(frame)] > 0.005)
            ++geometry_unreachable;
    }
    smoothing::gaussian_filter1d(gain_input.data(), frames, std::max(0.5, request.fps * 0.08), gain,
                                 3.0);
    reach_gain_min = 1.0;
    for (int frame = 0; frame < frames; ++frame) {
        const double gain_value = gain[static_cast<size_t>(frame)];
        influence[static_cast<size_t>(frame)] *= gain_value * request.strength;
        if (mask[static_cast<size_t>(frame)]) reach_gain_min = std::min(reach_gain_min, gain_value);
    }

    double calibration[9];
    mixamo::align({sign, 0.0, 0.0}, upper, calibration);
    axis = {-sign * calibration[1], -sign * calibration[4], -sign * calibration[7]};
    const double upper_upper = dot(upper, upper);
    const double lower_lower = dot(lower, lower);
    const double upper_axis = dot(upper, axis);
    phase.assign(static_cast<size_t>(frames), 0.0);
    radius.assign(static_cast<size_t>(frames), 0.0);
    constant.assign(static_cast<size_t>(frames), 0.0);
    std::vector<double> v_along(static_cast<size_t>(frames), 0.0);
    branch.assign(static_cast<size_t>(frames), 1.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        const std::array<double, 3> shin =
            rotate(local.data() + (slot * 22 + static_cast<size_t>(elbow)) * 9, lower);
        const double along = dot(shin, axis);
        const double first = dot(shin, upper) - along * upper_axis;
        const double second = dot(cross(axis, shin), upper);
        phase[slot] = std::atan2(second, first);
        radius[slot] = std::max(std::hypot(first, second), 1e-12);
        constant[slot] = upper_upper + lower_lower + 2.0 * along * upper_axis;
        v_along[slot] = along;
    }
    (void)v_along;
    // One branch per stance, calibrated on the whole take so window order cannot
    // change it.
    for (size_t index = 0; index < contacts.size(); ++index) {
        const int first_global = contacts[index].global_start;
        const int last_global = contacts[index].global_end - 1;
        const int take_frames = static_cast<int>(request.take_quats.size() / 88);
        const int count = std::min(128, contacts[index].global_end - contacts[index].global_start);
        const std::vector<int> indexes = sample_indexes(first_global, last_global, count);
        std::vector<double> observed;
        for (int index2 : indexes) {
            if (index2 < 0 || index2 >= take_frames) continue;
            const size_t slot = static_cast<size_t>(index2);
            double matrix[9];
            const size_t quat_slot = (slot * 22 + static_cast<size_t>(elbow)) * 4;
            smpl_pose::rotation_of(request.take_quats[quat_slot + 1],
                                   request.take_quats[quat_slot + 2],
                                   request.take_quats[quat_slot + 3],
                                   request.take_quats[quat_slot], matrix);
            const std::array<double, 3> shin = rotate(matrix, lower);
            const double along = dot(shin, axis);
            const double angle = std::atan2(dot(cross(axis, shin), upper),
                                            dot(shin, upper) - along * upper_axis);
            if (std::fabs(angle) > radians(8.0)) observed.push_back(angle);
        }
        const double value = median_of(observed);
        const double sign_branch = (observed.empty() || value <= 0.0) ? 1.0 : -1.0;
        for (int frame = 0; frame < frames; ++frame)
            if (group[static_cast<size_t>(frame)] == static_cast<int>(index))
                branch[static_cast<size_t>(frame)] = sign_branch;
    }

    collar_offset = subtract(request.rest[static_cast<size_t>(shoulder)],
                             request.rest[static_cast<size_t>(collar)]);
    depression_axis.assign(static_cast<size_t>(frames), std::array<double, 3>{0.0, 1.0, 0.0});
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        const std::array<double, 3> world_offset =
            rotate(world.data() + (slot * 22 + static_cast<size_t>(collar)) * 9, collar_offset);
        const std::array<double, 3> spun = cross(world_offset, {0.0, -1.0, 0.0});
        const double length = magnitude(spun);
        depression_axis[slot] = (length > 0.0) ? scaled(spun, 1.0 / length)
                                               : std::array<double, 3>{0.0, 1.0, 0.0};
    }

    // Temporal weights from the source's own elbow speed; the first frame is still.
    motion.assign(static_cast<size_t>(frames), 1.0);
    for (int frame = 1; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        double relative[9];
        transpose_multiply(local.data() + ((slot - 1) * 22 + static_cast<size_t>(elbow)) * 9,
                           local.data() + (slot * 22 + static_cast<size_t>(elbow)) * 9, relative);
        const std::array<double, 3> skew{relative[7] - relative[5], relative[2] - relative[6],
                                         relative[3] - relative[1]};
        const double angle =
            std::atan2(0.5 * magnitude(skew),
                       clamp((relative[0] + relative[4] + relative[8] - 1.0) * 0.5, -1.0, 1.0));
        const double speed = angle * request.fps;
        const double ratio = speed / radians(30.0);
        motion[slot] = 0.25 + 0.75 / (1.0 + ratio * ratio);
    }
    w1.assign(static_cast<size_t>(std::max(0, frames - 1)), 0.0);
    w2.assign(static_cast<size_t>(std::max(0, frames - 2)), 0.0);
    flex_weight.assign(static_cast<size_t>(std::max(0, frames - 2)), 0.0);
    rate = request.fps / 30.0;
    for (int frame = 0; frame + 1 < frames; ++frame) {
        const bool one = planned[static_cast<size_t>(frame)] ||
                         planned[static_cast<size_t>(frame) + 1];
        if (!one) continue;
        w1[static_cast<size_t>(frame)] =
            std::sqrt(std::min(motion[static_cast<size_t>(frame)],
                               motion[static_cast<size_t>(frame) + 1])) *
            temporal * rate / velocity_sigma;
    }
    for (int frame = 0; frame + 2 < frames; ++frame) {
        const bool two = planned[static_cast<size_t>(frame)] ||
                         planned[static_cast<size_t>(frame) + 1] ||
                         planned[static_cast<size_t>(frame) + 2];
        if (!two) continue;
        const double lowest = std::min(std::min(motion[static_cast<size_t>(frame)],
                                                motion[static_cast<size_t>(frame) + 1]),
                                       motion[static_cast<size_t>(frame) + 2]);
        w2[static_cast<size_t>(frame)] = std::sqrt(lowest) * temporal * rate * rate /
                                         acceleration_sigma;
        flex_weight[static_cast<size_t>(frame)] =
            std::sqrt(lowest) * temporal * rate * rate / flex_sigma;
    }

    // Required elbow correction and the admissible box.
    required.assign(static_cast<size_t>(frames), 0.0);
    initial_distance.assign(static_cast<size_t>(frames), 0.0);
    double maximum_reach = magnitude(upper) + magnitude(lower) +
                           2.0 * magnitude(collar_offset) * std::sin(radians(15.0) * 0.5) + 0.012;
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        std::array<double, 3> desired = positions[slot * 22 + static_cast<size_t>(wrist)];
        if (planned[slot]) {
            const std::array<double, 3> shift =
                scaled(subtract(pin[slot], source_sample[slot]), influence[slot]);
            desired = {desired[0] + shift[0], desired[1] + shift[1], desired[2] + shift[2]};
        }
        initial_distance[slot] =
            magnitude(subtract(desired, positions[slot * 22 + static_cast<size_t>(shoulder)]));
        const double cosine =
            clamp((initial_distance[slot] * initial_distance[slot] - constant[slot]) /
                      (2.0 * radius[slot]),
                  -1.0, 1.0);
        required[slot] = wrap_angle(phase[slot] + branch[slot] * std::acos(cosine));
        if (mask[slot] && initial_distance[slot] > maximum_reach + 0.002) {
            ++infeasible_requested;
            reach_lower_bound_max =
                std::max(reach_lower_bound_max, initial_distance[slot] - maximum_reach);
        }
    }
    bool expanded = false;
    for (int frame = 0; frame < frames; ++frame)
        if (mask[static_cast<size_t>(frame)] &&
            std::fabs(required[static_cast<size_t>(frame)]) > radians(30.0))
            expanded = true;
    bidirectional_collar = expanded;
    elbow_limit_degrees = expanded ? 60.0 : 30.0;
    const double collar_lower = expanded ? -radians(15.0) : 0.0;
    lower_bound.assign(static_cast<size_t>(frames) * kAcross, 0.0);
    upper_bound.assign(static_cast<size_t>(frames) * kAcross, 0.0);
    start.assign(static_cast<size_t>(frames) * kAcross, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        const double box[kAcross] = {collar_lower, -radians(10.0), -0.006, -0.006, -0.006,
                                     -radians(elbow_limit_degrees)};
        const double top[kAcross] = {radians(15.0), radians(10.0), 0.006, 0.006, 0.006,
                                     radians(elbow_limit_degrees)};
        for (size_t index = 0; index < kAcross; ++index) {
            const bool free_variable = planned[slot] != 0;
            lower_bound[slot * kAcross + index] = free_variable ? box[index] : -1e-10;
            upper_bound[slot * kAcross + index] = free_variable ? top[index] : 1e-10;
            start[slot * kAcross + index] = 0.0;
        }
        start[slot * kAcross + 0] = mask[slot] ? radians(2.0) : 0.0;
        const size_t fifth = slot * kAcross + 5;
        start[fifth] =
            clamp(required[slot], lower_bound[fifth] + 1e-11, upper_bound[fifth] - 1e-11);
    }
    layout();
    return true;
}

void Hand::layout() {
    row_contact = 0;
    row_state = 3 * frames;
    row_elbow = row_state + 6 * frames;
    row_velocity = row_elbow + 3 * frames;
    row_acceleration = row_velocity + 6 * (frames - 1);
    row_flex = row_acceleration + 6 * (frames - 2);
    rows = row_flex + (frames - 2);
}

void Hand::predict(const std::vector<double>& x, Predicted& out) const {
    const size_t n = static_cast<size_t>(frames);
    out.sample.assign(n, std::array<double, 3>{});
    out.shoulder.assign(n, std::array<double, 3>{});
    out.elbow.assign(n, std::array<double, 3>{});
    out.wrist.assign(n, std::array<double, 3>{});
    out.collar_world.assign(n * 9, 0.0);
    out.upper_world.assign(n * 9, 0.0);
    out.elbow_local.assign(n * 9, 0.0);
    out.state.assign(n * 6, 0.0);
    out.flex.assign(n, 0.0);
    out.distance.assign(n, 0.0);
    std::vector<std::array<double, 3>> from(n), to(n);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        double xx[kAcross];
        for (size_t index = 0; index < kAcross; ++index)
            xx[index] = x[slot * kAcross + index] * influence[slot];
        std::array<double, 3> desired = positions[slot * 22 + static_cast<size_t>(wrist)];
        if (planned[slot]) {
            const std::array<double, 3> shift =
                scaled(subtract(pin[slot], source_sample[slot]), influence[slot]);
            desired = {desired[0] + shift[0], desired[1] + shift[1], desired[2] + shift[2]};
        }
        desired = {desired[0] + xx[2], desired[1] + xx[3], desired[2] + xx[4]};
        double collar_rotation[9];
        axis_rotation(depression_axis[slot], xx[0], collar_rotation);
        double* collar_world = out.collar_world.data() + slot * 9;
        multiply(collar_rotation,
                 world.data() + (slot * 22 + static_cast<size_t>(collar)) * 9, collar_world);
        const std::array<double, 3> collar_at =
            positions[slot * 22 + static_cast<size_t>(collar)];
        const std::array<double, 3> offset = rotate(collar_world, collar_offset);
        const std::array<double, 3> shoulder_at = {collar_at[0] + offset[0],
                                                  collar_at[1] + offset[1],
                                                  collar_at[2] + offset[2]};
        out.shoulder[slot] = shoulder_at;
        const std::array<double, 3> delta = subtract(desired, shoulder_at);
        out.distance[slot] = magnitude(delta);
        double bend[9];
        axis_rotation(axis, xx[5], bend);
        double* elbow_local = out.elbow_local.data() + slot * 9;
        multiply(bend, local.data() + (slot * 22 + static_cast<size_t>(elbow)) * 9, elbow_local);
        const std::array<double, 3> bent_lower = rotate(elbow_local, lower);
        const std::array<double, 3> end = {upper[0] + bent_lower[0], upper[1] + bent_lower[1],
                                           upper[2] + bent_lower[2]};
        double* upper_world = out.upper_world.data() + slot * 9;
        multiply(collar_rotation,
                 world.data() + (slot * 22 + static_cast<size_t>(shoulder)) * 9, upper_world);
        from[slot] = rotate(upper_world, end);
        to[slot] = delta;
        out.flex[slot] = std::acos(clamp(
            dot(upper, bent_lower) / (magnitude(upper) * magnitude(lower)), -1.0, 1.0));
        out.state[slot * 6 + 0] = xx[5];
        out.state[slot * 6 + 4] = xx[0];
        out.state[slot * 6 + 5] = xx[1];
    }
    std::vector<double> aligned;
    align_many(from, to, aligned);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        double swivelled[9];
        axis_rotation(scaled(to[slot], 1.0 / std::max(out.distance[slot], 1e-12)),
                      x[slot * kAcross + 1] * influence[slot], swivelled);
        double* upper_world = out.upper_world.data() + slot * 9;
        double aligned_upper[9];
        multiply(aligned.data() + slot * 9, upper_world, aligned_upper);
        multiply(swivelled, aligned_upper, upper_world);
        const std::array<double, 3> forearm = rotate(upper_world, upper);
        const std::array<double, 3> elbow_at = {out.shoulder[slot][0] + forearm[0],
                                                out.shoulder[slot][1] + forearm[1],
                                                out.shoulder[slot][2] + forearm[2]};
        out.elbow[slot] = elbow_at;
        const std::array<double, 3> bent_lower =
            rotate(out.elbow_local.data() + slot * 9, lower);
        const std::array<double, 3> hand = rotate(upper_world, bent_lower);
        out.wrist[slot] = {elbow_at[0] + hand[0], elbow_at[1] + hand[1], elbow_at[2] + hand[2]};
        out.sample[slot] = {out.wrist[slot][0] + source_palm[slot][0],
                            out.wrist[slot][1] + source_palm[slot][1],
                            out.wrist[slot][2] + source_palm[slot][2]};
        double relative[9];
        transpose_multiply(world.data() + (slot * 22 + static_cast<size_t>(shoulder)) * 9,
                           upper_world, relative);
        std::array<double, 3> rotation_vector{relative[7] - relative[5],
                                              relative[2] - relative[6],
                                              relative[3] - relative[1]};
        const double sine = magnitude(rotation_vector);
        const double angle =
            std::atan2(0.5 * sine,
                       clamp((relative[0] + relative[4] + relative[8] - 1.0) * 0.5, -1.0, 1.0));
        if (sine > 1e-12) rotation_vector = scaled(rotation_vector, angle / sine);
        const double hold = planned[slot] ? 1.0 : 0.0;
        for (int index = 0; index < 3; ++index)
            out.state[slot * 6 + 1 + static_cast<size_t>(index)] =
                rotation_vector[static_cast<size_t>(index)] * hold;
    }
}

void Hand::residual(const std::vector<double>& x, std::vector<double>& out) const {
    Predicted p;
    predict(x, p);
    out.assign(static_cast<size_t>(rows), 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        std::array<double, 3> goal = source_sample[slot];
        if (planned[slot]) {
            const std::array<double, 3> shift =
                scaled(subtract(pin[slot], source_sample[slot]), influence[slot]);
            goal = {goal[0] + shift[0], goal[1] + shift[1], goal[2] + shift[2]};
        }
        for (int axis_index = 0; axis_index < 3; ++axis_index) {
            const size_t component = static_cast<size_t>(axis_index);
            double contact = 0.0;
            if (planned[slot])
                contact = p.sample[slot][component] - goal[component];
            out[static_cast<size_t>(row_contact + frame * 3 + axis_index)] =
                contact / contact_sigma;
            const double elbow_error =
                (p.elbow[slot][component] -
                 positions[slot * 22 + static_cast<size_t>(elbow)][component]) *
                (planned[slot] ? 1.0 : 0.0);
            out[static_cast<size_t>(row_elbow + frame * 3 + axis_index)] =
                elbow_error / elbow_sigma;
        }
        for (size_t index = 0; index < kAcross; ++index)
            out[static_cast<size_t>(row_state + slot * kAcross + index)] =
                p.state[slot * kAcross + index] * channel[index] / state_sigma[index];
    }
    for (int frame = 0; frame + 1 < frames; ++frame)
        for (size_t index = 0; index < kAcross; ++index)
            out[static_cast<size_t>(row_velocity + static_cast<size_t>(frame) * kAcross + index)] =
                (p.state[(static_cast<size_t>(frame) + 1) * kAcross + index] -
                 p.state[static_cast<size_t>(frame) * kAcross + index]) *
                w1[static_cast<size_t>(frame)] * channel[index];
    for (int frame = 0; frame + 2 < frames; ++frame)
        for (size_t index = 0; index < kAcross; ++index)
            out[static_cast<size_t>(row_acceleration + static_cast<size_t>(frame) * kAcross +
                                    index)] =
                (p.state[(static_cast<size_t>(frame) + 2) * kAcross + index] -
                 2.0 * p.state[(static_cast<size_t>(frame) + 1) * kAcross + index] +
                 p.state[static_cast<size_t>(frame) * kAcross + index]) *
                w2[static_cast<size_t>(frame)] * channel[index];
    for (int frame = 0; frame + 2 < frames; ++frame)
        out[static_cast<size_t>(row_flex + frame)] =
            (p.flex[static_cast<size_t>(frame) + 2] -
             2.0 * p.flex[static_cast<size_t>(frame) + 1] + p.flex[static_cast<size_t>(frame)]) *
            flex_weight[static_cast<size_t>(frame)];
}

double Hand::cost_of(const std::vector<double>& x) const {
    std::vector<double> values;
    residual(x, values);
    double total = 0.0;
    for (double value : values) total += value * value;
    return 0.5 * total;
}

void Hand::normal(const std::vector<double>& x, std::vector<double>& diagonal,
                  std::vector<std::vector<double>>& off, std::vector<double>& gradient) const {
    const size_t variables = static_cast<size_t>(frames) * kAcross;
    std::vector<std::vector<double>> columns(kColours,
                                             std::vector<double>(static_cast<size_t>(rows), 0.0));
    std::vector<double> base, trial, perturbed;
    residual(x, base);
    const double step = 1e-6;
    for (int colour = 0; colour < kColours; ++colour) {
        trial = x;
        bool touched = false;
        for (size_t column = static_cast<size_t>(colour); column < variables;
             column += static_cast<size_t>(kColours)) {
            trial[column] += step;
            touched = true;
        }
        if (!touched) continue;
        residual(trial, perturbed);
        for (int row = 0; row < rows; ++row)
            columns[static_cast<size_t>(colour)][static_cast<size_t>(row)] =
                (perturbed[static_cast<size_t>(row)] - base[static_cast<size_t>(row)]) / step;
    }
    diagonal.assign(variables, 0.0);
    off.assign(static_cast<size_t>(kBand), std::vector<double>());
    for (int depth = 1; depth <= kBand; ++depth)
        off[static_cast<size_t>(depth - 1)].assign(variables - static_cast<size_t>(depth), 0.0);
    gradient.assign(variables, 0.0);
    const auto accumulate = [&](int row, int first, int last) {
        const size_t begin = static_cast<size_t>(first) * kAcross;
        const size_t end = static_cast<size_t>(last + 1) * kAcross;
        const double value = base[static_cast<size_t>(row)];
        for (size_t left = begin; left < end; ++left) {
            const double a =
                columns[left % static_cast<size_t>(kColours)][static_cast<size_t>(row)];
            if (a == 0.0) continue;
            gradient[left] += a * value;
            for (size_t right = left; right < end; ++right) {
                const double b =
                    columns[right % static_cast<size_t>(kColours)][static_cast<size_t>(row)];
                if (b == 0.0) continue;
                const double product = a * b;
                const size_t distance = right - left;
                if (distance == 0)
                    diagonal[left] += product;
                else
                    off[distance - 1][left] += product;
            }
        }
    };
    for (int frame = 0; frame < frames; ++frame) {
        for (int index = 0; index < 3; ++index) {
            accumulate(row_contact + frame * 3 + index, frame, frame);
            accumulate(row_elbow + frame * 3 + index, frame, frame);
        }
        for (size_t index = 0; index < kAcross; ++index)
            accumulate(row_state + static_cast<size_t>(frame) * kAcross + static_cast<int>(index),
                       frame, frame);
    }
    for (int frame = 0; frame + 1 < frames; ++frame)
        for (size_t index = 0; index < kAcross; ++index)
            accumulate(row_velocity + frame * static_cast<int>(kAcross) + static_cast<int>(index),
                       frame, frame + 1);
    for (int frame = 0; frame + 2 < frames; ++frame) {
        for (size_t index = 0; index < kAcross; ++index)
            accumulate(row_acceleration + frame * static_cast<int>(kAcross) +
                           static_cast<int>(index),
                       frame, frame + 2);
        accumulate(row_flex + frame, frame, frame + 2);
    }
}

// The band view least_squares::solve needs.
class HandNormal final : public least_squares::NormalEquations {
public:
    explicit HandNormal(const Hand& hand) : hand_(hand) {}
    int width() const override { return kBand; }
    void operator()(const std::vector<double>& x, std::vector<double>& diagonal,
                    std::vector<std::vector<double>>& off,
                    std::vector<double>& gradient) const override {
        hand_.normal(x, diagonal, off, gradient);
    }

private:
    const Hand& hand_;
};

}  // namespace

bool solve(const SolveRequest& request, std::vector<float>& quats,
           std::vector<SolveReport>& reports, std::vector<Contact>& contacts,
           std::string& error) {
    error.clear();
    reports.clear();
    contacts.clear();
    quats = request.quats;
    const int frames = static_cast<int>(request.roots.size() / 3);
    if (frames <= 0 || request.rest.size() < 22 ||
        static_cast<int>(request.quats.size()) != frames * 88 ||
        static_cast<int>(request.take_quats.size()) % 88 != 0 ||
        request.palm_offsets.size() != 2) {
        error = "arm plan: inconsistent input sizes";
        return false;
    }
    if (frames < 3) {
        SolveReport report;
        report.bypassed = true;
        reports.push_back(report);
        return true;
    }
    for (int hand = 0; hand < 2; ++hand) {
        Hand state;
        state.hand = hand;
        if (!state.build(request, error)) {
            SolveReport report;
            report.hand = hand;
            report.bypassed = true;
            reports.push_back(report);
            continue;
        }
        std::vector<double> x = state.start;
        double cost_before = 0.0, cost_after = 0.0;
        int iterations = 0;
        bool converged = false;
        least_squares::Report optimum;
        HandNormal normal(state);
        if (!least_squares::solve(
                [&state](const std::vector<double>& value) { return state.cost_of(value); }, normal,
                state.lower_bound, state.upper_bound, x, optimum, 80)) {
            error = "arm plan: the normal equations could not be factored";
            return false;
        }
        cost_before = optimum.cost_before;
        cost_after = optimum.cost_after;
        iterations = optimum.iterations;
        converged = optimum.converged;
        Hand::Predicted predicted;
        state.predict(x, predicted);
        // Write the solved arm rotations back; the fingers follow their hand.
        for (Contact contact : state.contacts) {
            contact.anchor = state.pin[static_cast<size_t>(contact.start)];
            contact.anchor_end = state.pin[static_cast<size_t>(contact.end - 1)];
            contacts.push_back(contact);
        }
        for (int frame = 0; frame < frames; ++frame) {
            const size_t slot = static_cast<size_t>(frame);
            if (!state.planned[slot]) continue;
            double matrix[9];
            // The collar keeps its parent's frame (joint 9).
            transpose_multiply(state.world.data() + (slot * 22 + 9) * 9,
                               predicted.collar_world.data() + slot * 9, matrix);
            double rotation[4];
            mixamo::quaternion(matrix, rotation);
            const size_t quat = (slot * 22 + static_cast<size_t>(state.collar)) * 4;
            for (int index = 0; index < 4; ++index)
                quats[quat + static_cast<size_t>(index)] = static_cast<float>(rotation[index]);
            transpose_multiply(predicted.collar_world.data() + slot * 9,
                               predicted.upper_world.data() + slot * 9, matrix);
            mixamo::quaternion(matrix, rotation);
            const size_t shoulder_quat = (slot * 22 + static_cast<size_t>(state.shoulder)) * 4;
            for (int index = 0; index < 4; ++index)
                quats[shoulder_quat + static_cast<size_t>(index)] =
                    static_cast<float>(rotation[index]);
            mixamo::quaternion(predicted.elbow_local.data() + slot * 9, rotation);
            const size_t elbow_quat = (slot * 22 + static_cast<size_t>(state.elbow)) * 4;
            for (int index = 0; index < 4; ++index)
                quats[elbow_quat + static_cast<size_t>(index)] = static_cast<float>(rotation[index]);
            double forearm[9];
            multiply(predicted.upper_world.data() + slot * 9, predicted.elbow_local.data() + slot * 9,
                     forearm);
            transpose_multiply(forearm,
                               state.world.data() + (slot * 22 + static_cast<size_t>(state.wrist)) * 9,
                               matrix);
            mixamo::quaternion(matrix, rotation);
            const size_t wrist_quat = (slot * 22 + static_cast<size_t>(state.wrist)) * 4;
            for (int index = 0; index < 4; ++index)
                quats[wrist_quat + static_cast<size_t>(index)] = static_cast<float>(rotation[index]);
        }
        SolveReport report;
        report.hand = hand;
        int contact_cells = 0;
        for (int value : state.mask) contact_cells += value;
        report.contacts = contact_cells;
        report.cost_before = cost_before;
        report.cost_after = cost_after;
        report.iterations = iterations;
        report.converged = converged;
        report.selected_elbow_limit_deg = state.elbow_limit_degrees;
        report.bidirectional_collar = state.bidirectional_collar;
        report.reach_gap_max_m = state.reach_gap_max;
        report.reach_gain_min = state.reach_gain_min;
        report.geometry_unreachable_frames = state.geometry_unreachable;
        report.infeasible_requested_frames = state.infeasible_requested;
        report.reach_lower_bound_max_m = state.reach_lower_bound_max;
        double error_max = 0.0;
        int unresolved = 0;
        double depression = 0.0, swivel = 0.0, elbow_added = 0.0, shoulder_change = 0.0;
        for (int frame = 0; frame < frames; ++frame) {
            const size_t slot = static_cast<size_t>(frame);
            if (!state.mask[slot]) continue;
            const double contact_error =
                magnitude(subtract(predicted.sample[slot], state.pin[slot]));
            error_max = std::max(error_max, contact_error);
            if (contact_error > 0.01) ++unresolved;
            depression = std::max(depression, std::fabs(x[slot * kAcross + 0]));
            swivel = std::max(swivel, std::fabs(x[slot * kAcross + 1]));
            elbow_added = std::max(elbow_added, std::fabs(x[slot * kAcross + 5]));
            shoulder_change = std::max(
                shoulder_change,
                magnitude(subtract(predicted.shoulder[slot],
                                   state.positions[slot * 22 + static_cast<size_t>(state.shoulder)])));
        }
        report.surface_contact_error_max = error_max;
        report.unresolved_full_contact_frames = unresolved;
        report.collar_depression_max_deg = degrees(depression);
        report.arm_swivel_max_deg = degrees(swivel);
        report.max_added_elbow_deg = degrees(elbow_added);
        report.shoulder_position_change_max_m = shoulder_change;
        reports.push_back(report);
    }
    return true;
}

}  // namespace arm_plan
