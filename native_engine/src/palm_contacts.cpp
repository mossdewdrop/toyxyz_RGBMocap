#include "palm_contacts.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "contact_arm_plan.h"
#include "correction_settings.h"
#include "hand_lock.h"
#include "palm_tracks.h"
#include "smpl_pose.h"

namespace palm_contacts {
namespace {

constexpr int kTile = 256;  // core frames per arm solve

double norm3(const std::array<double, 3>& value) {
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

std::array<double, 3> rotate(const double* matrix, const std::array<double, 3>& value) {
    return {matrix[0] * value[0] + matrix[1] * value[1] + matrix[2] * value[2],
            matrix[3] * value[0] + matrix[4] * value[1] + matrix[5] * value[2],
            matrix[6] * value[0] + matrix[7] * value[1] + matrix[8] * value[2]};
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

double angle_of(const double* matrix) {
    const std::array<double, 3> skew{matrix[7] - matrix[5], matrix[2] - matrix[6],
                                     matrix[3] - matrix[1]};
    return std::atan2(0.5 * norm3(skew),
                      std::min(1.0, std::max(-1.0, (matrix[0] + matrix[4] + matrix[8] - 1.0) * 0.5)));
}

// np.percentile(values, 95) with linear interpolation.
double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = fraction * static_cast<double>(values.size() - 1);
    const size_t low = static_cast<size_t>(std::floor(position));
    const size_t high = static_cast<size_t>(std::ceil(position));
    const double weight = position - static_cast<double>(low);
    return values[low] * (1.0 - weight) + values[high] * weight;
}

// Joint positions and world rotations for the palm samples.
void forward(const std::vector<std::array<double, 3>>& rest, const std::vector<float>& roots,
             const std::vector<float>& quats, int frames,
             std::vector<std::array<double, 3>>& joints, std::vector<double>& world) {
    smpl_pose::forward(rest, roots.data(), quats.data(), frames, joints, world);
}

void palm_points(const std::vector<std::array<double, 3>>& joints, const std::vector<double>& world,
                 const std::vector<std::array<double, 3>>& offsets, int frames,
                 std::vector<std::array<double, 3>>& points) {
    points.assign(static_cast<size_t>(frames) * 2, std::array<double, 3>{});
    for (int frame = 0; frame < frames; ++frame)
        for (int hand = 0; hand < 2; ++hand) {
            const size_t joint = static_cast<size_t>(frame) * 22 + 20 + static_cast<size_t>(hand);
            const std::array<double, 3> offset =
                rotate(world.data() + joint * 9, offsets[static_cast<size_t>(hand)]);
            const std::array<double, 3>& wrist = joints[joint];
            points[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)] = {
                wrist[0] + offset[0], wrist[1] + offset[1], wrist[2] + offset[2]};
        }
}

// np.convolve(active, ones(2*radius+1), 'same') > 0 reduces to "any active
// frame within radius".
void plan_mask(const std::vector<std::array<bool, 2>>& active, int frames, int radius,
               std::vector<int>& planned) {
    planned.assign(static_cast<size_t>(frames), 0);
    for (int frame = 0; frame < frames; ++frame) {
        const int low = std::max(0, frame - radius);
        const int high = std::min(frames - 1, frame + radius);
        int total = 0;
        for (int other = low; other <= high && total == 0; ++other)
            if (active[static_cast<size_t>(other)][0] ||
                active[static_cast<size_t>(other)][1])
                total = 1;
        planned[static_cast<size_t>(frame)] = total;
    }
}

double palm_speed_p95(const std::vector<std::array<double, 3>>& points,
                      const std::vector<std::array<bool, 2>>& active, int frames, double fps) {
    std::vector<double> speeds;
    for (int frame = 0; frame + 1 < frames; ++frame) {
        for (int hand = 0; hand < 2; ++hand) {
            if (!active[static_cast<size_t>(frame)][static_cast<size_t>(hand)] ||
                !active[static_cast<size_t>(frame) + 1][static_cast<size_t>(hand)])
                continue;
            const std::array<double, 3>& before =
                points[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)];
            const std::array<double, 3>& after =
                points[(static_cast<size_t>(frame) + 1) * 2 + static_cast<size_t>(hand)];
            const std::array<double, 3> delta{before[0] - after[0], before[1] - after[1],
                                              before[2] - after[2]};
            speeds.push_back(norm3(delta) * fps);
        }
    }
    return speeds.empty() ? 0.0 : percentile(speeds, 0.95);
}

}  // namespace

bool run(Request& request, Report& report, std::string& error) {
    error.clear();
    report = Report{};
    const int frames = static_cast<int>(request.roots.size() / 3);
    if (!request.enabled) {
        report.bypassed = true;
        return true;
    }
    if (frames < 3) {
        report.warning =
            "Short clip: original hand pose retained. Temporal hand correction needs at least "
            "three frames.";
        return true;
    }
    if (static_cast<int>(request.source_roots.size()) != frames * 3 ||
        static_cast<int>(request.source_quats.size()) != frames * 88 ||
        static_cast<int>(request.quats.size()) != frames * 88 || request.rest.size() < 22 ||
        request.offsets.size() != 2) {
        error = "palm contacts: inconsistent input sizes";
        return false;
    }

    std::vector<std::array<double, 3>> joints, points;
    std::vector<double> world;
    forward(request.rest, request.roots, request.source_quats, frames, joints, world);
    palm_points(joints, world, request.offsets, frames, points);

    std::vector<std::array<bool, 2>> active;
    std::vector<std::array<double, 3>> anchors;
    std::vector<hand_lock::Segment> detected;
    std::array<std::vector<std::array<int, 2>>, 2> automatic;
    hand_lock::plan(points, joints, frames, request.fps, request.flat, request.floor, request.weak,
                    active, anchors, detected, automatic,
                    request.manual ? &request.ranges : nullptr);
    report.automatic = automatic;

    std::vector<std::array<int, 2>> raw[2];
    if (request.manual) {
        for (int hand = 0; hand < 2; ++hand) raw[hand] = request.ranges[static_cast<size_t>(hand)];
    } else {
        for (const hand_lock::Segment& segment : detected)
            raw[static_cast<size_t>(segment.hand)].push_back({segment.start, segment.end});
    }
    std::array<std::vector<std::array<int, 2>>, 2> ranges;
    {
        const std::vector<std::vector<std::array<int, 2>>> tracks{raw[0], raw[1]};
        std::vector<std::vector<std::array<int, 2>>> merged;
        if (!foot_contacts::normalize(tracks, frames, merged, error)) return false;
        for (size_t hand = 0; hand < merged.size() && hand < 2; ++hand)
            ranges[hand] = merged[hand];
    }

    bool any_active = false;
    for (const std::array<bool, 2>& slot : active) any_active = any_active || slot[0] || slot[1];
    if (!any_active) {
        report.warning = request.manual ? "" : "No confident automatic hand contacts. Add hand "
                                               "lock intervals in the timeline if needed.";
        return true;
    }

    palm_tracks::Tracks tracks;
    tracks.build(points, frames, ranges, request.floor, request.flat);
    const int radius = std::max(2, static_cast<int>(std::nearbyint(request.fps * 0.20)));
    const int halo = std::max(64, static_cast<int>(std::nearbyint(request.fps * 0.40)));
    const int extra = std::max(10, static_cast<int>(std::nearbyint(request.fps * 0.30)) + 1);
    std::vector<int> planned;
    plan_mask(active, frames, radius, planned);

    std::vector<std::array<int, 2>> cores;
    for (int start = 0; start < frames; start += kTile) {
        const int end = std::min(frames, start + kTile);
        bool used = false;
        for (int frame = start; frame < end && !used; ++frame)
            used = planned[static_cast<size_t>(frame)] != 0;
        if (used) cores.push_back({start, end});
    }

    const int arm_joints[8] = {13, 14, 16, 17, 18, 19, 20, 21};
    for (const std::array<int, 2>& core : cores) {
        int first = std::max(0, core[0] - halo);
        int last = std::min(frames, core[1] + halo);
        int lowest = -1, highest = -1;
        for (int frame = first; frame < last; ++frame)
            if (planned[static_cast<size_t>(frame)]) {
                if (lowest < 0) lowest = frame;
                highest = frame;
            }
        if (lowest < 0) continue;
        const int end = std::min(last, first + highest + extra + 1);
        first = std::max(first, first + lowest - extra);
        last = end;

        arm_plan::SolveRequest arm;
        arm.rest = request.rest;
        arm.roots.assign(request.roots.begin() + static_cast<size_t>(first) * 3,
                         request.roots.begin() + static_cast<size_t>(last) * 3);
        arm.quats.assign(request.source_quats.begin() + static_cast<size_t>(first) * 88,
                         request.source_quats.begin() + static_cast<size_t>(last) * 88);
        arm.take_quats = request.source_quats;
        arm.palm_offsets = {request.offsets[0], request.offsets[1]};
        arm.tracks = tracks;
        arm.ranges = ranges;
        arm.fps = request.fps;
        arm.strength = request.strength;
        arm.first = first;
        std::vector<float> solved;
        std::vector<arm_plan::SolveReport> reports;
        std::vector<arm_plan::Contact> contacts;
        if (!arm_plan::solve(arm, solved, reports, contacts, error)) return false;
        ++report.tiles;
        const int low = std::max(core[0], first);
        const int high = std::min(core[1], last);
        for (int frame = low; frame < high; ++frame) {
            const size_t source = (static_cast<size_t>(frame) - static_cast<size_t>(first)) * 88;
            const size_t target = static_cast<size_t>(frame) * 88;
            for (int joint : arm_joints) {
                const size_t offset = static_cast<size_t>(joint) * 4;
                for (int index = 0; index < 4; ++index)
                    request.quats[target + offset + static_cast<size_t>(index)] =
                        solved[source + offset + static_cast<size_t>(index)];
            }
        }
    }

    // Home the solved palms on the planned supports.
    std::vector<std::array<double, 3>> after, solved_joints;
    std::vector<double> solved_world;
    forward(request.rest, request.roots, request.quats, frames, solved_joints, solved_world);
    palm_points(solved_joints, solved_world, request.offsets, frames, after);

    report.wrist_rotation_max_deg = 0.0;
    for (int frame = 0; frame < frames; ++frame)
        for (int hand = 0; hand < 2; ++hand) {
            const size_t joint = static_cast<size_t>(frame) * 22 + 20 + static_cast<size_t>(hand);
            double relative[9];
            transpose_multiply(world.data() + joint * 9, solved_world.data() + joint * 9, relative);
            report.wrist_rotation_max_deg =
                std::max(report.wrist_rotation_max_deg, angle_of(relative) * 180.0 /
                                                           3.14159265358979323846);
        }

    std::vector<std::array<double, 3>> targets = points;
    for (int hand = 0; hand < 2; ++hand)
        for (const palm_tracks::Phase& phase : tracks.phases(hand)) {
            for (int frame = phase.start; frame < phase.end; ++frame)
                targets[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)] = phase.anchor;
            Segment segment;
            segment.hand = hand;
            segment.start = phase.start;
            segment.end = phase.end;
            segment.anchor = phase.anchor;
            report.segments.push_back(segment);
        }

    double maximum = 0.0;
    int contacts = 0;
    for (int frame = 0; frame < frames; ++frame)
        for (int hand = 0; hand < 2; ++hand) {
            if (!active[static_cast<size_t>(frame)][static_cast<size_t>(hand)]) continue;
            ++contacts;
            const std::array<double, 3>& value =
                after[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)];
            const std::array<double, 3>& target =
                targets[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)];
            maximum = std::max(maximum, norm3({value[0] - target[0], value[1] - target[1],
                                               value[2] - target[2]}));
        }
    report.contacts = contacts;
    const bool full_strength = request.strength >= 0.999;
    report.full_lock_palm_error_max_m = full_strength ? maximum : 0.0;
    report.partial_lock_palm_error_max_m = full_strength ? 0.0 : maximum;

    // Geometry-only evidence for how many requested frames could not be reached.
    std::vector<double> local(static_cast<size_t>(frames) * 22 * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < 22; ++joint) {
            const size_t slot = (static_cast<size_t>(frame) * 22 + static_cast<size_t>(joint)) * 4;
            smpl_pose::rotation_of(request.source_quats[slot + 1], request.source_quats[slot + 2],
                                   request.source_quats[slot + 3], request.source_quats[slot],
                                   local.data() + (static_cast<size_t>(frame) * 22 +
                                                   static_cast<size_t>(joint)) * 9);
        }
    for (int hand = 0; hand < 2; ++hand) {
        std::vector<std::array<double, 3>> target(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> sample(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            target[static_cast<size_t>(frame)] =
                targets[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)];
            sample[static_cast<size_t>(frame)] =
                points[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)];
        }
        std::vector<double> gap;
        arm_plan::reach_gap(request.rest, joints, world, local, frames, hand, target, sample, 15.0,
                            60.0, gap);
        for (int frame = 0; frame < frames; ++frame)
            if (gap[static_cast<size_t>(frame)] > 0.005 &&
                active[static_cast<size_t>(frame)][static_cast<size_t>(hand)])
                ++report.limited_frames;
    }

    if (full_strength && maximum > 0.01)
        report.warning =
            "Some palm targets could not be fully reached; pose changes were limited.";
    report.palm_speed_before_p95_mps = palm_speed_p95(points, active, frames, request.fps);
    report.palm_speed_after_p95_mps = palm_speed_p95(after, active, frames, request.fps);
    return true;
}

}  // namespace palm_contacts
