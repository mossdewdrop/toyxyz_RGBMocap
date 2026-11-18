#include "correct.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "anatomical_ik.h"
#include "correction.h"
#include "mixamo.h"
#include "motion_correction.h"
#include "pose_plan.h"
#include "smpl_pose.h"
#include "smoothing.h"

namespace correct {
namespace {

constexpr int kJoints = 22;
constexpr int kCore = 1024;
constexpr double kHaloSeconds = 4.0;
constexpr double kPi = 3.14159265358979323846;

double degrees(double radians) { return radians * 180.0 / kPi; }

double rounded32(double value) { return static_cast<double>(static_cast<float>(value)); }

double angle_of(const double* relative) {
    const double trace = relative[0] + relative[4] + relative[8];
    return std::acos(std::min(1.0, std::max(-1.0, (trace - 1.0) * 0.5)));
}

}  // namespace

bool run(const Request& request, std::vector<float>& roots, std::vector<float>& quats,
         Report& report, std::string& error) {
    error.clear();
    report = Report{};
    const int frames = static_cast<int>(request.roots.size() / 3);
    if (request.rest.size() != kJoints) {
        error = "correction: expected a 22-joint SMPL-X rest";
        return false;
    }
    if (frames <= 0 || static_cast<int>(request.roots.size()) != frames * 3 ||
        static_cast<int>(request.quats.size()) != frames * kJoints * 4 ||
        static_cast<int>(request.probes.size()) != frames ||
        static_cast<int>(request.probabilities.size()) != frames * 4) {
        error = "correction: inconsistent input sizes";
        return false;
    }
    if (!(request.fps > 0.0)) {
        error = "correction: frame rate must be positive";
        return false;
    }
    for (int joint = 1; joint < kJoints; ++joint) {
        const int parent = smpl_pose::kParents[joint];
        const double dx = request.rest[static_cast<size_t>(joint)][0] -
                          request.rest[static_cast<size_t>(parent)][0];
        const double dy = request.rest[static_cast<size_t>(joint)][1] -
                          request.rest[static_cast<size_t>(parent)][1];
        const double dz = request.rest[static_cast<size_t>(joint)][2] -
                          request.rest[static_cast<size_t>(parent)][2];
        if (std::sqrt(dx * dx + dy * dy + dz * dz) < 1e-6 &&
            (joint == 4 || joint == 5 || joint == 7 || joint == 8)) {
            error = "correction: leg bone lengths must be nonzero";
            return false;
        }
    }
    correction::Preset settings;
    if (!correction::preset(request.options.preset, settings)) {
        error = "correction: unknown preset";
        return false;
    }
    // The contact layer reads a flat frames * 4 sample list.
    std::vector<std::array<double, 3>> flat_probes(static_cast<size_t>(frames) * 4);
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot)
            for (int patch = 0; patch < 2; ++patch)
                flat_probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2 +
                            static_cast<size_t>(patch)] =
                    request.probes[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                                  [static_cast<size_t>(patch)];
    correction::Plan plan;
    if (!correction::prepare(flat_probes, request.probabilities, frames, request.fps, settings,
                             request.options.has_floor, request.options.floor, plan,
                             request.has_ranges ? &request.ranges : nullptr)) {
        error = "correction: the contact plan rejected the input";
        return false;
    }
    report.frames = frames;
    report.floor = plan.floor;
    report.segments = static_cast<int>(plan.segments.size());
    report.contact_segments = plan.segments;
    report.debug_weights = plan.weights;
    report.debug_anchors = plan.anchors;
    // `automatic_ranges` reports what was detected; user timing replaces the
    // stances, never the evidence the UI previews.
    const auto ranges_of = [](const std::vector<correction::Segment>& segments,
                              std::array<std::vector<std::array<int, 2>>, 2>& out) {
        for (const correction::Segment& segment : segments)
            out[static_cast<size_t>(segment.foot)].push_back({segment.start, segment.end});
    };
    if (request.has_ranges) {
        correction::Plan detected;
        if (!correction::prepare(flat_probes, request.probabilities, frames, request.fps, settings,
                                 request.options.has_floor, request.options.floor, detected)) {
            error = "correction: the contact plan rejected the input";
            return false;
        }
        ranges_of(detected.segments, report.automatic);
    } else {
        ranges_of(plan.segments, report.automatic);
    }
    roots.assign(request.roots.begin(), request.roots.end());
    quats.assign(request.quats.begin(), request.quats.end());
    for (int frame = 0; frame < frames; ++frame)
        report.contacts += (plan.active[static_cast<size_t>(frame)][0] ? 1 : 0) +
                           (plan.active[static_cast<size_t>(frame)][1] ? 1 : 0);
    if (frames == 1) {
        report.warning = "One-frame clip: original pose retained.";
        return true;
    }

    // Contact strength, flight and the transition plan.
    std::vector<std::array<int, 3>> blocks;
    for (const correction::Segment& segment : plan.segments)
        blocks.push_back({segment.start, segment.end, segment.foot});
    std::vector<double> strength;
    correction::contact_strength(blocks, frames, settings, strength);
    std::vector<bool> flight;
    correction::airborne_excursions(flat_probes, frames, request.fps, flight);
    for (int frame = 0; frame < frames; ++frame)
        if (flight[static_cast<size_t>(frame)]) ++report.airborne_frames;
    const std::vector<std::array<double, 3>> target_shift = plan.shift;
    std::vector<std::array<std::array<double, 3>, 2>> goal_offsets;
    std::vector<std::array<bool, 2>> transition;
    correction::contact_offsets(flat_probes, plan.active, plan.anchors, plan.support, plan.shift,
                                plan.segments, frames, request.fps, strength, flight, goal_offsets,
                                transition);
    std::vector<std::array<double, 3>> shift = plan.shift;

    // Pelvis drop: resolve globally so no bounded window sees a different plan.
    std::vector<std::array<bool, 2>> solve_mask(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot)
            solve_mask[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                plan.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ||
                transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
    const int halo = std::max(2, static_cast<int>(std::nearbyint(request.fps * kHaloSeconds)));

    std::vector<double> drop(static_cast<size_t>(frames), 0.0);
    for (int first = 0; first < frames; first += kCore) {
        const int last = std::min(frames, first + kCore);
        const int span = last - first;
        std::vector<std::array<double, 3>> positions;
        std::vector<double> world;
        smpl_pose::forward(request.rest, request.roots.data() + first * 3,
                           request.quats.data() + static_cast<long>(first) * kJoints * 4, span,
                           positions, world);
        std::vector<double> lengths;
        anatomical::reach_lengths(request.rest, world, span, lengths);
        std::vector<std::array<double, 3>> hips(static_cast<size_t>(span) * 2);
        std::vector<std::array<double, 3>> targets(static_cast<size_t>(span) * 2);
        std::vector<std::array<bool, 2>> mask(static_cast<size_t>(span));
        for (int frame = 0; frame < span; ++frame) {
            const size_t base = static_cast<size_t>(frame) * 22;
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                for (int axis = 0; axis < 3; ++axis) {
                    hips[slot][static_cast<size_t>(axis)] =
                        positions[base + 1 + static_cast<size_t>(foot)]
                                 [static_cast<size_t>(axis)] +
                        shift[static_cast<size_t>(first + frame)][static_cast<size_t>(axis)];
                    targets[slot][static_cast<size_t>(axis)] =
                        positions[base + 7 + static_cast<size_t>(foot)]
                                 [static_cast<size_t>(axis)] +
                        target_shift[static_cast<size_t>(first + frame)]
                                    [static_cast<size_t>(axis)] +
                        goal_offsets[static_cast<size_t>(first + frame)]
                                    [static_cast<size_t>(foot)][static_cast<size_t>(axis)];
                }
                mask[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                    solve_mask[static_cast<size_t>(first + frame)][static_cast<size_t>(foot)];
            }
        }
        std::vector<double> window_drop;
        anatomical::reachable_drop(hips, targets, lengths, mask, span, window_drop);
        for (int frame = 0; frame < span; ++frame)
            drop[static_cast<size_t>(first + frame)] =
                rounded32(window_drop[static_cast<size_t>(frame)]);
    }
    bool any_drop = false;
    for (double value : drop)
        if (value > 0.0) any_drop = true;
    if (any_drop) {
        const int size = 2 * std::max(1, static_cast<int>(std::nearbyint(request.fps * 0.1))) + 1;
        std::vector<double> envelope, smoothed;
        smoothing::maximum_filter1d(drop.data(), frames, size, envelope);
        for (double& value : envelope) value = rounded32(value);
        smoothing::gaussian_filter1d(envelope.data(), frames, std::max(0.5, request.fps * 0.03),
                                     smoothed);
        for (int frame = 0; frame < frames; ++frame)
            drop[static_cast<size_t>(frame)] =
                std::max(drop[static_cast<size_t>(frame)],
                         rounded32(smoothed[static_cast<size_t>(frame)]));
        for (int frame = 0; frame < frames; ++frame)
            shift[static_cast<size_t>(frame)][1] =
                rounded32(shift[static_cast<size_t>(frame)][1] -
                          drop[static_cast<size_t>(frame)]);
    }

    std::vector<double> raise(static_cast<size_t>(frames), 0.0);
    for (int first = 0; first < frames; first += kCore) {
        const int last = std::min(frames, first + kCore);
        const int span = last - first;
        std::vector<std::array<double, 3>> positions;
        std::vector<double> world;
        smpl_pose::forward(request.rest, request.roots.data() + first * 3,
                           request.quats.data() + static_cast<long>(first) * kJoints * 4, span,
                           positions, world);
        std::vector<double> lengths, minimum;
        anatomical::reach_lengths(request.rest, world, span, lengths);
        anatomical::minimum_reach_lengths(request.rest, world, span, minimum);
        std::vector<std::array<double, 3>> hips(static_cast<size_t>(span) * 2);
        std::vector<std::array<double, 3>> targets(static_cast<size_t>(span) * 2);
        std::vector<std::array<bool, 2>> mask(static_cast<size_t>(span));
        for (int frame = 0; frame < span; ++frame) {
            const size_t base = static_cast<size_t>(frame) * 22;
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                for (int axis = 0; axis < 3; ++axis) {
                    hips[slot][static_cast<size_t>(axis)] =
                        positions[base + 1 + static_cast<size_t>(foot)]
                                 [static_cast<size_t>(axis)] +
                        shift[static_cast<size_t>(first + frame)][static_cast<size_t>(axis)];
                    targets[slot][static_cast<size_t>(axis)] =
                        positions[base + 7 + static_cast<size_t>(foot)]
                                 [static_cast<size_t>(axis)] +
                        target_shift[static_cast<size_t>(first + frame)]
                                    [static_cast<size_t>(axis)] +
                        goal_offsets[static_cast<size_t>(first + frame)]
                                    [static_cast<size_t>(foot)][static_cast<size_t>(axis)];
                }
                mask[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                    solve_mask[static_cast<size_t>(first + frame)][static_cast<size_t>(foot)];
            }
        }
        std::vector<double> window_raise;
        anatomical::reachable_lift(hips, targets, minimum, lengths, mask, span, window_raise);
        for (int frame = 0; frame < span; ++frame)
            raise[static_cast<size_t>(first + frame)] =
                rounded32(window_raise[static_cast<size_t>(frame)]);
    }
    for (int frame = 0; frame < frames; ++frame) {
        const size_t slot = static_cast<size_t>(frame);
        shift[slot][1] = rounded32(shift[slot][1] + raise[slot]);
        const double automatic = std::max(drop[slot] - raise[slot], 0.0);
        double adjustment = 0.0;
        if (request.options.pelvis_offset >= 0.0)
            adjustment = std::min(automatic, request.options.pelvis_offset);
        else
            adjustment = request.options.pelvis_offset *
                         std::max(strength[slot * 2], strength[slot * 2 + 1]);
        shift[slot][1] = rounded32(shift[slot][1] + rounded32(adjustment));
        report.max_reach_pelvis_drop = std::max(report.max_reach_pelvis_drop, automatic);
        report.max_reach_pelvis_raise =
            std::max(report.max_reach_pelvis_raise, std::max(raise[slot] - drop[slot], 0.0));
        report.max_pelvis_lift = std::max(report.max_pelvis_lift, std::max(adjustment, 0.0));
        report.max_pelvis_lower = std::max(report.max_pelvis_lower, std::max(-adjustment, 0.0));
    }

    // Flight keeps the original trajectory: lift the whole body only as needed.
    bool any_contact_frame = false;
    for (int frame = 0; frame < frames; ++frame)
        if (solve_mask[static_cast<size_t>(frame)][0] ||
            solve_mask[static_cast<size_t>(frame)][1])
            any_contact_frame = true;
    std::vector<double> air_clearance(static_cast<size_t>(frames), 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        bool airborne = flight[static_cast<size_t>(frame)];
        for (int foot = 0; foot < 2; ++foot)
            if (plan.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)])
                airborne = false;
        if (!airborne || !any_contact_frame || !request.options.flat) continue;
        double lowest = std::numeric_limits<double>::infinity();
        for (int foot = 0; foot < 2; ++foot)
            for (int patch = 0; patch < 2; ++patch)
                lowest = std::min(lowest,
                                  request.probes[static_cast<size_t>(frame)]
                                                [static_cast<size_t>(foot)]
                                                [static_cast<size_t>(patch)][1]);
        const double value =
            std::min(std::max(plan.floor - lowest - shift[static_cast<size_t>(frame)][1], 0.0),
                     0.12);
        if (value > 0.0) {
            air_clearance[static_cast<size_t>(frame)] = value;
            shift[static_cast<size_t>(frame)][1] =
                rounded32(shift[static_cast<size_t>(frame)][1] + value);
            ++report.air_clearance_frames;
            report.max_air_clearance_lift = std::max(report.max_air_clearance_lift, value);
        }
    }

    // Pose plan: root heights plus the per-transition target extras. A caller may
    // hand over a finished plan instead, which keeps the assembly checkable.
    if (request.has_plan) {
        shift = request.plan_shift;
        goal_offsets = request.plan_offsets;
        transition = request.plan_transition;
    } else {
        std::vector<std::array<bool, 2>> planner_flight(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            planner_flight[static_cast<size_t>(frame)][0] =
                flight[static_cast<size_t>(frame)] &&
                !transition[static_cast<size_t>(frame)][0] &&
                !transition[static_cast<size_t>(frame)][1];
        pose_plan::Request planning;
        planning.rest = request.rest;
        planning.roots = request.roots;
        planning.quats = request.quats;
        planning.probes = request.probes;
        planning.shift = shift;
        planning.target_shift = target_shift;
        planning.offsets = goal_offsets;
        planning.active = plan.active;
        planning.transition = transition;
        planning.flight.assign(static_cast<size_t>(frames), false);
        for (int frame = 0; frame < frames; ++frame)
            planning.flight[static_cast<size_t>(frame)] =
                planner_flight[static_cast<size_t>(frame)][0];
        planning.floor = plan.floor;
        planning.fps = request.fps;
        planning.flat = request.options.flat;
        pose_plan::Report planning_report;
        if (!pose_plan::optimise(planning, planning_report, error)) return false;
        shift = planning.shift;
        goal_offsets = planning.offsets;
        transition = planning.transition;
    }

    report.debug_shift = shift;
    report.debug_offsets = goal_offsets;
    report.debug_transition = transition;

    // Solve each bounded window with a halo, with the same target guards.
    std::vector<double> rest_offsets(static_cast<size_t>(kJoints) * 3, 0.0);
    for (int joint = 1; joint < kJoints; ++joint) {
        const int parent = smpl_pose::kParents[joint];
        for (int axis = 0; axis < 3; ++axis)
            rest_offsets[static_cast<size_t>(joint) * 3 + static_cast<size_t>(axis)] =
                request.rest[static_cast<size_t>(joint)][static_cast<size_t>(axis)] -
                request.rest[static_cast<size_t>(parent)][static_cast<size_t>(axis)];
    }
    std::array<double, 6> axes{};
    for (int foot = 0; foot < 2; ++foot) {
        const int hip = 1 + foot;
        const int knee = 4 + foot;
        double calibration[9];
        mixamo::align({0.0, -1.0, 0.0},
                      {request.rest[static_cast<size_t>(knee)][0] -
                           request.rest[static_cast<size_t>(hip)][0],
                       request.rest[static_cast<size_t>(knee)][1] -
                           request.rest[static_cast<size_t>(hip)][1],
                       request.rest[static_cast<size_t>(knee)][2] -
                           request.rest[static_cast<size_t>(hip)][2]},
                      calibration);
        axes[static_cast<size_t>(foot) * 3 + 0] = calibration[0];
        axes[static_cast<size_t>(foot) * 3 + 1] = calibration[3];
        axes[static_cast<size_t>(foot) * 3 + 2] = calibration[6];
    }

    for (int start = 0; start < frames; start += kCore) {
        const int end = std::min(frames, start + kCore);
        const int first = std::max(0, start - halo);
        const int last = std::min(frames, end + halo);
        const int span = last - first;
        std::vector<std::array<double, 3>> positions, original_global, final_global;
        std::vector<double> world, final_world;
        std::vector<float> original_roots(request.roots.begin() + first * 3,
                                          request.roots.begin() + last * 3);
        std::vector<float> original_quats(
            request.quats.begin() + static_cast<long>(first) * kJoints * 4,
            request.quats.begin() + static_cast<long>(last) * kJoints * 4);
        smpl_pose::forward(request.rest, original_roots.data(), original_quats.data(), span,
                           positions, world);
        std::vector<double> window_shift(static_cast<size_t>(span) * 3, 0.0);
        std::vector<float> moved_roots(static_cast<size_t>(span) * 3, 0.0f);
        for (int frame = 0; frame < span; ++frame) {
            const size_t slot = static_cast<size_t>(first + frame);
            for (int axis = 0; axis < 3; ++axis) {
                const double value = static_cast<double>(original_roots[static_cast<size_t>(frame) * 3 +
                                                                     static_cast<size_t>(axis)]) +
                                     shift[slot][static_cast<size_t>(axis)];
                window_shift[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] = value;
                moved_roots[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                    static_cast<float>(value);
            }
        }
        std::vector<std::array<double, 3>> targets(static_cast<size_t>(span) * 2);
        std::vector<double> support_height(static_cast<size_t>(span) * 2, 0.0);
        for (int frame = 0; frame < span; ++frame) {
            const size_t base = static_cast<size_t>(frame) * 22;
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const size_t global = static_cast<size_t>(first + frame);
                for (int axis = 0; axis < 3; ++axis)
                    targets[slot][static_cast<size_t>(axis)] =
                        positions[base + 7 + static_cast<size_t>(foot)]
                                 [static_cast<size_t>(axis)] +
                        target_shift[global][static_cast<size_t>(axis)] +
                        goal_offsets[global][static_cast<size_t>(foot)][static_cast<size_t>(axis)];
                support_height[slot] =
                    std::min(request.probes[global][static_cast<size_t>(foot)][0][1],
                             request.probes[global][static_cast<size_t>(foot)][1][1]);
            }
        }
        std::vector<int> guard(static_cast<size_t>(span) * 2, 0);
        std::vector<int> solve_active(static_cast<size_t>(span) * 2, 0);
        for (int frame = 0; frame < span; ++frame) {
            const size_t global = static_cast<size_t>(first + frame);
            const size_t base = static_cast<size_t>(frame) * 22;
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const bool planned = transition[global][static_cast<size_t>(foot)] ||
                                     plan.active[global][static_cast<size_t>(foot)];
                const double free_height =
                    support_height[slot] +
                    (planned ? targets[slot][1] - positions[base + 7 + static_cast<size_t>(foot)][1]
                             : shift[global][1]);
                const bool lifted = !plan.active[global][static_cast<size_t>(foot)] &&
                                    any_contact_frame &&
                                    !flight[global] && free_height < plan.floor - 0.01 &&
                                    request.options.flat;
                if (lifted) guard[slot] = 1;
                solve_active[slot] = (planned || lifted) ? 1 : 0;
            }
        }
        for (int frame = 0; frame < span; ++frame) {
            const size_t global = static_cast<size_t>(first + frame);
            const size_t base = static_cast<size_t>(frame) * 22;
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const size_t ankle = base + 7 + static_cast<size_t>(foot);
                const bool planned = transition[global][static_cast<size_t>(foot)] ||
                                     plan.active[global][static_cast<size_t>(foot)];
                if (guard[slot]) {
                    // A guarded free frame keeps its own goal and is lifted to the
                    // floor; a planned one keeps the planned target and is lifted.
                    const double free_height =
                        support_height[slot] + (planned ? targets[slot][1] - positions[ankle][1]
                                                       : shift[global][1]);
                    const double lift = std::min(std::max(plan.floor - free_height, 0.0), 0.12);
                    if (!planned)
                        for (int axis = 0; axis < 3; ++axis)
                            targets[slot][static_cast<size_t>(axis)] =
                                positions[ankle][static_cast<size_t>(axis)] +
                                shift[global][static_cast<size_t>(axis)];
                    targets[slot][1] += lift;
                    if (global >= static_cast<size_t>(start) && global < static_cast<size_t>(end)) {
                        ++report.swing_clearance_frames;
                        report.max_swing_clearance_lift =
                            std::max(report.max_swing_clearance_lift, lift);
                    }
                } else if (plan.active[global][static_cast<size_t>(foot)] &&
                           request.options.flat) {
                    const double expected =
                        support_height[slot] + targets[slot][1] - positions[ankle][1];
                    targets[slot][1] += std::min(std::max(plan.floor - expected, 0.0), 0.12);
                }
            }
        }

        std::vector<float> window_targets(static_cast<size_t>(span) * 6, 0.0f);
        std::vector<float> window_contacts(static_cast<size_t>(span) * 4, 0.0f);
        for (int frame = 0; frame < span; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                for (int axis = 0; axis < 3; ++axis)
                    window_targets[slot * 3 + static_cast<size_t>(axis)] =
                        static_cast<float>(targets[slot][static_cast<size_t>(axis)]);
                window_contacts[static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2] =
                    solve_active[slot] ? 1.0f : 0.0f;
            }
        motion_correction::Request solving;
        solving.frames = span;
        solving.parents.assign(smpl_pose::kParents, smpl_pose::kParents + kJoints);
        solving.reference.resize(kJoints);
        for (int joint = 0; joint < kJoints; ++joint)
            solving.reference[static_cast<size_t>(joint)] = {
                rest_offsets[static_cast<size_t>(joint) * 3],
                rest_offsets[static_cast<size_t>(joint) * 3 + 1],
                rest_offsets[static_cast<size_t>(joint) * 3 + 2]};
        solving.rotations = original_quats;
        solving.roots = moved_roots;
        solving.targets = window_targets;
        solving.contacts = window_contacts;
        solving.axes = axes;
        motion_correction::Result solved;
        if (!motion_correction::solve(solving, solved, error)) return false;
        report.max_added_knee_off_axis = std::max(report.max_added_knee_off_axis, 0.0);
        report.max_added_knee_rotation =
            std::max(report.max_added_knee_rotation, degrees(solved.max_delta));
        report.max_corrected_knee_flex =
            std::max(report.max_corrected_knee_flex, degrees(solved.max_flex));

        smpl_pose::forward(request.rest, solving.roots.data(), solving.rotations.data(), span,
                           final_global, final_world);
        for (int frame = start; frame < end; ++frame) {
            const int local = frame - first;
            for (int axis = 0; axis < 3; ++axis)
                roots[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                    solving.roots[static_cast<size_t>(local) * 3 + static_cast<size_t>(axis)];
            for (int joint = 0; joint < kJoints; ++joint)
                for (int component = 0; component < 4; ++component)
                    quats[(static_cast<size_t>(frame) * kJoints + static_cast<size_t>(joint)) * 4 +
                          static_cast<size_t>(component)] =
                        solving.rotations[(static_cast<size_t>(local) * kJoints +
                                           static_cast<size_t>(joint)) *
                                              4 +
                                          static_cast<size_t>(component)];
        }
        for (int frame = 0; frame < span; ++frame) {
            const int global = first + frame;
            const size_t base = static_cast<size_t>(frame) * 22;
            const size_t slot = static_cast<size_t>(frame) * 2;
            for (int foot = 0; foot < 2; ++foot) {
                const size_t index = slot + static_cast<size_t>(foot);
                const size_t ankle = base + 7 + static_cast<size_t>(foot);
                double error = 0.0;
                for (int axis = 0; axis < 3; ++axis) {
                    const double value = final_global[ankle][static_cast<size_t>(axis)] -
                                         targets[index][static_cast<size_t>(axis)];
                    error += value * value;
                }
                error = std::sqrt(error);
                const bool inside = global >= start && global < end;
                if (inside && plan.active[static_cast<size_t>(global)]
                                                 [static_cast<size_t>(foot)])
                    report.max_contact_goal_error =
                        std::max(report.max_contact_goal_error, error);
                if (inside && transition[static_cast<size_t>(global)]
                                                [static_cast<size_t>(foot)])
                    report.max_transition_goal_error =
                        std::max(report.max_transition_goal_error, error);
                double relative[9];
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double total = 0.0;
                        for (int inner = 0; inner < 3; ++inner)
                            total += world[(ankle * 9) + inner * 3 + row] *
                                     final_world[(ankle * 9) + inner * 3 + column];
                        relative[row * 3 + column] = total;
                    }
                if (inside)
                    report.max_ankle_global_change =
                        std::max(report.max_ankle_global_change, degrees(angle_of(relative)));
            }
        }
    }

    // Report the root plan and the transition speed.
    for (int frame = 0; frame < frames; ++frame) {
        report.max_root_y_offset =
            std::max(report.max_root_y_offset, std::fabs(shift[static_cast<size_t>(frame)][1]));
        const double dx = shift[static_cast<size_t>(frame)][0];
        const double dz = shift[static_cast<size_t>(frame)][2];
        report.max_root_xz_offset =
            std::max(report.max_root_xz_offset, std::sqrt(dx * dx + dz * dz));
        if (transition[static_cast<size_t>(frame)][0] ||
            transition[static_cast<size_t>(frame)][1])
            ++report.transition_frames;
    }
    for (int frame = 1; frame < frames; ++frame) {
        const bool adjacent = (transition[static_cast<size_t>(frame)][0] ||
                               transition[static_cast<size_t>(frame - 1)][0] ||
                               transition[static_cast<size_t>(frame)][1] ||
                               transition[static_cast<size_t>(frame - 1)][1]) &&
                              !flight[static_cast<size_t>(frame)] &&
                              !flight[static_cast<size_t>(frame - 1)];
        if (!adjacent) continue;
        for (int foot = 0; foot < 2; ++foot) {
            const double dx = goal_offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)][0] -
                              goal_offsets[static_cast<size_t>(frame - 1)]
                                          [static_cast<size_t>(foot)][0];
            const double dz = goal_offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)][2] -
                              goal_offsets[static_cast<size_t>(frame - 1)]
                                          [static_cast<size_t>(foot)][2];
            const double speed = std::sqrt(dx * dx + dz * dz) * request.fps;
            report.max_transition_offset_speed =
                std::max(report.max_transition_offset_speed, speed);
            if (speed > 2.0) ++report.fast_transition_steps;
        }
    }
    if (report.max_contact_goal_error > 0.01)
        report.warning = "Some foot locks remain unresolved; inspect the result.";
    if (report.fast_transition_steps)
        report.warning += " Some short contact gaps still require rapid foot motion.";

    // The palm pass runs last, on the already corrected roots and pose.
    if (request.options.hand_lock) {
        if (request.palm_offsets.size() != 2) {
            error = "correction: palm offsets are required for hand lock";
            return false;
        }
        correction::Preset hand_settings;
        if (!correction::preset(request.options.preset, hand_settings)) {
            error = "correction: unknown preset";
            return false;
        }
        palm_contacts::Request hands;
        hands.rest = request.rest;
        hands.source_roots = request.roots;
        hands.source_quats = request.quats;
        hands.roots = roots;
        hands.quats = quats;
        hands.offsets = request.palm_offsets;
        hands.fps = request.fps;
        hands.flat = request.options.flat;
        hands.floor = report.floor;
        hands.weak = request.options.preset == "weak";
        hands.strength = hand_settings.strength;
        hands.enabled = true;
        hands.manual = request.hand_manual;
        hands.ranges = request.hand_ranges;
        if (!palm_contacts::run(hands, report.hands, error)) return false;
        quats = hands.quats;
        if (!report.hands.warning.empty())
            report.warning = report.warning.empty()
                                 ? report.hands.warning
                                 : report.warning + " " + report.hands.warning;
    }
    return true;
}

}  // namespace correct
