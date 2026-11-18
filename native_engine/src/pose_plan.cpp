#include "pose_plan.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "anatomical_ik.h"
#include "correction.h"
#include "least_squares.h"
#include "mixamo.h"
#include "smpl_pose.h"
#include "temporal_root.h"

namespace pose_plan {
namespace {

constexpr double kPi = 3.14159265358979323846;

double radians(double degrees) { return degrees * kPi / 180.0; }

double clamp(double value, double low, double high) { return std::min(high, std::max(low, value)); }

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

// Everything one bounded window needs, including the residual model itself.
class Window : public least_squares::NormalEquations {
public:
    int frames = 0;
    int variables = 0;
    int extras = 0;
    int rows = 0;
    int band = 1;
    bool flat = true;
    double floor = 0.0;
    double rate = 1.0;

    int row_root = 0;
    int row_extra = 0;
    int row_pose = 0;
    int row_velocity = 0;
    int row_acceleration = 0;
    int row_root_acceleration = 0;
    int row_reach = 0;

    double root_sigma = 0.01;
    double target_sigma = 0.02;
    double pose_sigma = 0.175;
    double root_acceleration_sigma = 0.0004;
    std::array<double, 4> channel{1.0, 0.5, 0.5, 0.5};

    // Per (frame, foot), indexed by frame * 2 + foot.
    std::vector<double> base_y;                    // frames
    std::vector<double> base_x;                    // frames
    std::vector<double> base_z;                    // frames
    std::vector<std::array<double, 3>> positions;  // frames * 22
    std::vector<double> follow;
    std::vector<std::array<double, 3>> reference_shift;
    std::vector<int> planned;
    std::vector<int> has_active;
    std::vector<std::array<double, 3>> targets;
    std::vector<double> height;
    std::vector<double> constant;
    std::vector<double> radius;
    std::vector<double> phase;
    std::vector<double> extension;
    std::vector<std::array<double, 3>> shin;
    std::vector<double> hip_world;  // frames * 2 * 9
    std::vector<double> dot;
    std::vector<std::array<double, 3>> hips;
    std::vector<double> high_reach;
    std::vector<double> low_reach;
    std::vector<double> w1;  // (frames - 1) * 2
    std::vector<double> w2;  // (frames - 2) * 2
    std::array<std::array<double, 3>, 2> axes{};
    std::array<std::array<double, 3>, 2> upper_vector{};
    std::array<std::array<double, 3>, 2> lower_vector{};

    // Column layout: one root height per frame, then one extra per movable
    // (frame, foot). Frame-major keeps J^T J banded.
    std::vector<int> frame_start;                  // frames + 1
    std::vector<std::array<int, 2>> extra_column;  // frames, foot
    std::vector<int> extra_variable;               // extras -> (frame * 2 + foot)
    std::vector<int> extra_column_of_extra;        // extras -> column index
    std::vector<double> gain;                      // extras
    std::vector<int> extra_number;                 // (frame * 2 + foot) -> extra index or -1

    int width() const override { return band; }

    void predict(const std::vector<double>& x, std::vector<double>& state,
                 std::vector<std::array<double, 3>>& goal,
                 std::vector<std::array<double, 3>>& delta) const {
        goal.assign(static_cast<size_t>(frames) * 2, std::array<double, 3>{});
        delta.assign(static_cast<size_t>(frames) * 2, std::array<double, 3>{});
        state.assign(static_cast<size_t>(frames) * 8, 0.0);
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                // The dynamic shift is the root shift itself, not the hip position.
                const std::array<double, 3> dynamic{
                    base_x[static_cast<size_t>(frame)],
                    x[static_cast<size_t>(frame_start[static_cast<size_t>(frame)])],
                    base_z[static_cast<size_t>(frame)]};
                for (int axis = 0; axis < 3; ++axis)
                    goal[slot][static_cast<size_t>(axis)] =
                        targets[slot][static_cast<size_t>(axis)] +
                        follow[slot] * (dynamic[static_cast<size_t>(axis)] -
                                        reference_shift[slot][static_cast<size_t>(axis)]);
            }
        for (int index = 0; index < extras; ++index) {
            const size_t slot = static_cast<size_t>(extra_variable[static_cast<size_t>(index)]);
            goal[slot][1] +=
                x[static_cast<size_t>(extra_column_of_extra[static_cast<size_t>(index)])] *
                gain[static_cast<size_t>(index)];
        }
        if (flat) {
            for (int frame = 0; frame < frames; ++frame)
                for (int foot = 0; foot < 2; ++foot) {
                    const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                    const double ankle = positions[static_cast<size_t>(frame) * 22 + 7 +
                                                   static_cast<size_t>(foot)][1];
                    const double gap = floor - (height[slot] + goal[slot][1] - ankle);
                    const double lift = (gap >= 0.01) ? gap
                                        : (gap <= -0.01) ? 0.0
                                                         : (gap + 0.01) * (gap + 0.01) / 0.04;
                    const bool clearance = planned[slot] && !has_active[slot] &&
                                           !flight_flag[static_cast<size_t>(frame)];
                    goal[slot][1] += clearance ? std::min(lift, 0.12) : 0.0;
                }
        }
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                const double origin[3] = {
                    hips[slot][0],
                    hips[slot][1] + x[static_cast<size_t>(frame_start[static_cast<size_t>(frame)])],
                    hips[slot][2]};
                for (int axis = 0; axis < 3; ++axis)
                    delta[slot][static_cast<size_t>(axis)] =
                        goal[slot][static_cast<size_t>(axis)] - origin[axis];
                const double squared = delta[slot][0] * delta[slot][0] +
                                       delta[slot][1] * delta[slot][1] +
                                       delta[slot][2] * delta[slot][2];
                const double cosine = (squared - constant[slot]) / (2.0 * radius[slot]);
                const double flex = std::min(std::acos(clamp(cosine, -1.0, 1.0)), radians(160.0));
                const double angle = (phase[slot] + flex) * (planned[slot] ? 1.0 : 0.0);
                const double cv = std::cos(angle);
                const double sv = std::sin(angle);
                const std::array<double, 3>& axis = axes[static_cast<size_t>(foot)];
                const std::array<double, 3>& shinv = shin[slot];
                const double crossed[3] = {axis[1] * shinv[2] - axis[2] * shinv[1],
                                           axis[2] * shinv[0] - axis[0] * shinv[2],
                                           axis[0] * shinv[1] - axis[1] * shinv[0]};
                double end[3];
                for (int component = 0; component < 3; ++component)
                    end[component] = shinv[static_cast<size_t>(component)] * cv +
                                     crossed[component] * sv +
                                     axis[static_cast<size_t>(component)] * dot[slot] * (1.0 - cv) +
                                     upper_vector[static_cast<size_t>(foot)]
                                                  [static_cast<size_t>(component)];
                const double* rotation = hip_world.data() + slot * 9;
                double direction[3];
                for (int row = 0; row < 3; ++row)
                    direction[row] = rotation[row * 3] * end[0] + rotation[row * 3 + 1] * end[1] +
                                     rotation[row * 3 + 2] * end[2];
                const double length = std::sqrt(direction[0] * direction[0] +
                                                direction[1] * direction[1] +
                                                direction[2] * direction[2]);
                const double unit_scale = 1.0 / std::max(length, 1e-12);
                const double reach = std::sqrt(squared);
                const double target_scale = 1.0 / std::max(reach, 1e-12);
                double unit[3] = {delta[slot][0] * target_scale, delta[slot][1] * target_scale,
                                  delta[slot][2] * target_scale};
                for (double& value : direction) value *= unit_scale;
                const double product[3] = {direction[1] * unit[2] - direction[2] * unit[1],
                                           direction[2] * unit[0] - direction[0] * unit[2],
                                           direction[0] * unit[1] - direction[1] * unit[0]};
                const double sine = std::sqrt(product[0] * product[0] +
                                              product[1] * product[1] +
                                              product[2] * product[2]);
                const double cosine_goal = clamp(direction[0] * unit[0] + direction[1] * unit[1] +
                                                     direction[2] * unit[2], -1.0, 1.0);
                const double theta = std::atan2(sine, cosine_goal);
                double* state_slot = state.data() + slot * 4;
                state_slot[0] = angle - phase[slot] * extension[slot];
                const double hold = planned[slot] ? 1.0 : 0.0;
                double world_rv[3];
                for (int component = 0; component < 3; ++component)
                    world_rv[component] = product[component] * (theta / std::max(sine, 1e-12));
                for (int component = 0; component < 3; ++component) {
                    // hip_rv = hip_world^T @ world_rv
                    double total = 0.0;
                    for (int row = 0; row < 3; ++row)
                        total += rotation[row * 3 + component] * world_rv[row];
                    state_slot[1 + component] = total * hold;
                }
            }
    }

    void residual(const std::vector<double>& x, std::vector<double>& out) const {
        std::vector<double> state;
        std::vector<std::array<double, 3>> goal, delta;
        predict(x, state, goal, delta);
        out.assign(static_cast<size_t>(rows), 0.0);
        for (int frame = 0; frame < frames; ++frame)
            out[static_cast<size_t>(row_root + frame)] =
                (x[static_cast<size_t>(frame_start[static_cast<size_t>(frame)])] -
                 base_y[static_cast<size_t>(frame)]) /
                root_sigma;
        for (int index = 0; index < extras; ++index)
            out[static_cast<size_t>(row_extra + index)] =
                x[static_cast<size_t>(extra_column_of_extra[static_cast<size_t>(index)])] /
                target_sigma;
        for (size_t slot = 0; slot < static_cast<size_t>(frames) * 2; ++slot)
            for (int component = 0; component < 4; ++component)
                out[static_cast<size_t>(row_pose) + slot * 4 + static_cast<size_t>(component)] =
                    state[slot * 4 + static_cast<size_t>(component)] *
                    channel[static_cast<size_t>(component)] / pose_sigma;
        for (size_t slot = 0; slot + 2 < static_cast<size_t>(frames) * 2; ++slot)
            for (int component = 0; component < 4; ++component)
                out[static_cast<size_t>(row_velocity) + slot * 4 + static_cast<size_t>(component)] =
                    (state[slot * 4 + 8 + static_cast<size_t>(component)] -
                     state[slot * 4 + static_cast<size_t>(component)]) *
                    w1[slot] * channel[static_cast<size_t>(component)];
        for (size_t slot = 0; slot + 4 < static_cast<size_t>(frames) * 2; ++slot)
            for (int component = 0; component < 4; ++component)
                out[static_cast<size_t>(row_acceleration) + slot * 4 +
                    static_cast<size_t>(component)] =
                    (state[slot * 4 + 16 + static_cast<size_t>(component)] -
                     2.0 * state[slot * 4 + 8 + static_cast<size_t>(component)] +
                     state[slot * 4 + static_cast<size_t>(component)]) *
                    w2[slot] * channel[static_cast<size_t>(component)];
        for (int frame = 0; frame + 2 < frames; ++frame)
            out[static_cast<size_t>(row_root_acceleration + frame)] =
                (x[static_cast<size_t>(frame_start[static_cast<size_t>(frame) + 2])] -
                 2.0 * x[static_cast<size_t>(frame_start[static_cast<size_t>(frame) + 1])] +
                 x[static_cast<size_t>(frame_start[static_cast<size_t>(frame)])]) *
                rate * rate / root_acceleration_sigma;
        for (size_t slot = 0; slot < static_cast<size_t>(frames) * 2; ++slot) {
            const double reach = std::sqrt(delta[slot][0] * delta[slot][0] +
                                           delta[slot][1] * delta[slot][1] +
                                           delta[slot][2] * delta[slot][2]);
            out[static_cast<size_t>(row_reach) + slot] =
                (std::max(reach - high_reach[slot], 0.0) +
                 std::min(reach - low_reach[slot], 0.0)) *
                (planned[slot] ? 1.0 : 0.0) / 0.0005;
        }
    }

    double cost_of(const std::vector<double>& x) const {
        std::vector<double> values;
        residual(x, values);
        double total = 0.0;
        for (double value : values) total += value * value;
        return 0.5 * total;
    }

    // Coloured forward differences: nine perturbations cover every column
    // because no residual row spans more than nine consecutive variables.
    void coloured_jacobian(const std::vector<double>& x, std::vector<std::vector<double>>& columns,
                           std::vector<double>& base) const {
        constexpr int kColours = 9;
        residual(x, base);
        columns.assign(kColours, std::vector<double>(static_cast<size_t>(rows), 0.0));
        std::vector<std::vector<int>> group(kColours);
        for (int frame = 0; frame < frames; ++frame) {
            const int extra_index[2] = {
                extra_column[static_cast<size_t>(frame)][0] < 0
                    ? -1
                    : extra_number[static_cast<size_t>(frame) * 2],
                extra_column[static_cast<size_t>(frame)][1] < 0
                    ? -1
                    : extra_number[static_cast<size_t>(frame) * 2 + 1]};
            group[static_cast<size_t>(frame_start[static_cast<size_t>(frame)] % kColours)]
                .push_back(frame_start[static_cast<size_t>(frame)]);
            for (int foot = 0; foot < 2; ++foot) {
                const int column =
                    extra_column[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
                if (column < 0) continue;
                if (extra_index[foot] < 0) continue;
                group[static_cast<size_t>(column % kColours)].push_back(column);
            }
        }
        const double step = 1e-6;
        std::vector<double> trial, perturbed;
        for (int colour = 0; colour < kColours; ++colour) {
            if (group[static_cast<size_t>(colour)].empty()) continue;
            trial = x;
            for (int index : group[static_cast<size_t>(colour)])
                trial[static_cast<size_t>(index)] += step;
            residual(trial, perturbed);
            for (int row = 0; row < rows; ++row)
                columns[static_cast<size_t>(colour)][static_cast<size_t>(row)] =
                    (perturbed[static_cast<size_t>(row)] - base[static_cast<size_t>(row)]) / step;
        }
    }

    void operator()(const std::vector<double>& x, std::vector<double>& diagonal,
                    std::vector<std::vector<double>>& off,
                    std::vector<double>& gradient) const override {
        std::vector<std::vector<double>> columns;
        std::vector<double> base;
        coloured_jacobian(x, columns, base);
        diagonal.assign(static_cast<size_t>(variables), 0.0);
        off.assign(static_cast<size_t>(band), std::vector<double>());
        for (int depth = 1; depth <= band; ++depth)
            off[static_cast<size_t>(depth - 1)].assign(
                static_cast<size_t>(variables - depth), 0.0);
        gradient.assign(static_cast<size_t>(variables), 0.0);
        const auto accumulate = [&](int row, int first_frame, int last_frame) {
            const int begin = frame_start[static_cast<size_t>(first_frame)];
            const int end = frame_start[static_cast<size_t>(last_frame) + 1];
            const double value = base[static_cast<size_t>(row)];
            for (int first = begin; first < end; ++first) {
                const double left =
                    columns[static_cast<size_t>(first % 9)][static_cast<size_t>(row)];
                if (left == 0.0) continue;
                gradient[static_cast<size_t>(first)] += left * value;
                for (int second = first; second < end; ++second) {
                    const double right =
                        columns[static_cast<size_t>(second % 9)][static_cast<size_t>(row)];
                    if (right == 0.0) continue;
                    const double product = left * right;
                    const int distance = second - first;
                    if (distance == 0)
                        diagonal[static_cast<size_t>(first)] += product;
                    else
                        off[static_cast<size_t>(distance - 1)][static_cast<size_t>(first)] +=
                            product;
                }
            }
        };
        for (int frame = 0; frame < frames; ++frame) {
            accumulate(row_root + frame, frame, frame);
            accumulate(row_reach + frame * 2, frame, frame);
            accumulate(row_reach + frame * 2 + 1, frame, frame);
            for (int foot = 0; foot < 2; ++foot)
                for (int component = 0; component < 4; ++component)
                    accumulate(row_pose + (frame * 2 + foot) * 4 + component, frame, frame);
        }
        for (int index = 0; index < extras; ++index) {
            const int row = row_extra + index;
            const double value = base[static_cast<size_t>(row)];
            const int variable = extra_column_of_extra[static_cast<size_t>(index)];
            const double left = columns[static_cast<size_t>(variable % 9)][static_cast<size_t>(row)];
            gradient[static_cast<size_t>(variable)] += left * value;
            diagonal[static_cast<size_t>(variable)] += left * left;
        }
        for (int frame = 0; frame + 1 < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot)
                for (int component = 0; component < 4; ++component)
                    accumulate(row_velocity + (frame * 2 + foot) * 4 + component, frame,
                               frame + 1);
        for (int frame = 0; frame + 2 < frames; ++frame) {
            for (int foot = 0; foot < 2; ++foot)
                for (int component = 0; component < 4; ++component)
                    accumulate(row_acceleration + (frame * 2 + foot) * 4 + component, frame,
                               frame + 2);
            accumulate(row_root_acceleration + frame, frame, frame + 2);
        }
    }

    std::vector<bool> flight_flag;
};

constexpr int kColours = 9;

bool solve_window(const Request& in, Request& out, Report& report, std::string& error) {
    error.clear();
    report = Report{};
    const int n = static_cast<int>(in.roots.size() / 3);
    out = in;

    temporal_root::Request warm_in;
    warm_in.rest = in.rest;
    warm_in.roots = in.roots;
    warm_in.quats = in.quats;
    warm_in.probes = in.probes;
    warm_in.shift = in.shift;
    warm_in.target_shift = in.target_shift;
    warm_in.offsets = in.offsets;
    warm_in.active = in.active;
    warm_in.transition = in.transition;
    warm_in.flight = in.flight;
    warm_in.floor = in.floor;
    warm_in.fps = in.fps;
    warm_in.flat = in.flat;
    std::vector<std::array<double, 3>> warm = in.shift;
    temporal_root::Report warm_report;
    if (!temporal_root::optimise(warm_in, warm, warm_report, error)) return false;
    report.cost_before = warm_report.cost_before;
    report.cost_after = warm_report.cost_after;
    report.iterations = warm_report.iterations;
    bool any_active = false;
    for (const std::array<bool, 2>& pair : in.active) any_active = any_active || pair[0] || pair[1];
    if (!any_active) {
        out.shift = warm;
        return true;
    }

    std::vector<std::array<double, 3>> positions;
    std::vector<double> world;
    smpl_pose::forward(in.rest, in.roots.data(), in.quats.data(), n, positions, world);

    Window window;
    window.frames = n;
    window.floor = in.floor;
    window.flat = in.flat;
    window.rate = in.fps / 30.0;
    window.positions = positions;
    out.debug_world = world;
    window.flight_flag = in.flight;
    window.hip_world.assign(static_cast<size_t>(n) * 18, 0.0);
    window.follow.assign(static_cast<size_t>(n) * 2, 0.0);
    window.reference_shift.assign(static_cast<size_t>(n) * 2, std::array<double, 3>{});
    window.planned.assign(static_cast<size_t>(n) * 2, 0);
    window.has_active.assign(static_cast<size_t>(n) * 2, 0);
    window.targets.assign(static_cast<size_t>(n) * 2, std::array<double, 3>{});
    window.height.assign(static_cast<size_t>(n) * 2, 0.0);
    window.hips.assign(static_cast<size_t>(n) * 2, std::array<double, 3>{});
    window.base_y.assign(static_cast<size_t>(n), 0.0);
    window.base_x.assign(static_cast<size_t>(n), 0.0);
    window.base_z.assign(static_cast<size_t>(n), 0.0);
    std::vector<std::array<double, 2>> follow;
    correction::free_follow_weights(in.active, in.transition, n, follow);
    std::vector<int> original_planned(static_cast<size_t>(n) * 2, 0);

    for (int frame = 0; frame < n; ++frame) {
        window.base_y[static_cast<size_t>(frame)] = in.shift[static_cast<size_t>(frame)][1];
        window.base_x[static_cast<size_t>(frame)] = in.shift[static_cast<size_t>(frame)][0];
        window.base_z[static_cast<size_t>(frame)] = in.shift[static_cast<size_t>(frame)][2];
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const size_t ankle = static_cast<size_t>(frame) * 22 + 7 + static_cast<size_t>(foot);
            const size_t hip = static_cast<size_t>(frame) * 22 + 1 + static_cast<size_t>(foot);
            window.follow[slot] = follow[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
            const bool moving = in.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ||
                                in.transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
            window.planned[slot] = moving ? 1 : 0;
            original_planned[slot] = window.planned[slot];
            window.has_active[slot] =
                in.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ? 1 : 0;
            window.reference_shift[slot] = in.target_shift[static_cast<size_t>(frame)];
            for (int axis = 0; axis < 3; ++axis)
                window.targets[slot][static_cast<size_t>(axis)] =
                    positions[ankle][static_cast<size_t>(axis)] +
                    in.target_shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)] +
                    in.offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                              [static_cast<size_t>(axis)];
            // Height is the lower sole patch, matching the contact layer.
            const double lowest =
                std::min(in.probes[static_cast<size_t>(frame)][static_cast<size_t>(foot)][0][1],
                         in.probes[static_cast<size_t>(frame)][static_cast<size_t>(foot)][1][1]);
            window.height[slot] = lowest;
            if (in.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] && in.flat) {
                const double expected = lowest + window.targets[slot][1] - positions[ankle][1];
                window.targets[slot][1] += clamp(in.floor - expected, 0.0, 0.12);
            }
            window.hips[slot] = positions[hip];
            window.hips[slot][0] += in.shift[static_cast<size_t>(frame)][0];
            window.hips[slot][2] += in.shift[static_cast<size_t>(frame)][2];
        }
    }

    // Free frames fall back to the planned root, and the follow weight becomes 1
    // there so the join is continuous; a clearance guard then admits frames that
    // could need floor clearance inside the bounded search.
    std::vector<int> guard(static_cast<size_t>(n) * 2, 0);
    for (int frame = 0; frame < n; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const size_t ankle = static_cast<size_t>(frame) * 22 + 7 + static_cast<size_t>(foot);
            if (!window.planned[slot]) {
                for (int axis = 0; axis < 3; ++axis)
                    window.targets[slot][static_cast<size_t>(axis)] =
                        positions[ankle][static_cast<size_t>(axis)] +
                        warm[static_cast<size_t>(frame)][static_cast<size_t>(axis)];
                window.follow[slot] = 1.0;
                window.reference_shift[slot] = warm[static_cast<size_t>(frame)];
            }
            const double possible =
                window.height[slot] +
                std::min(window.targets[slot][1] - positions[ankle][1],
                         window.base_y[static_cast<size_t>(frame)] - 0.02);
            guard[slot] = (!window.has_active[slot] &&
                           !in.flight[static_cast<size_t>(frame)] && possible < in.floor + 0.01 &&
                           in.flat)
                              ? 1
                              : 0;
            if (guard[slot]) window.planned[slot] = 1;
        }

    std::vector<int> movable(static_cast<size_t>(n) * 2, 0);
    std::vector<int> extra_number(static_cast<size_t>(n) * 2, -1);
    int extras = 0;
    for (int frame = 0; frame < n; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            movable[slot] = (original_planned[slot] && !window.has_active[slot] &&
                             !in.flight[static_cast<size_t>(frame)])
                                ? 1
                                : 0;
            if (movable[slot]) extra_number[slot] = extras++;
        }

    // Column layout: frame-major so J^T J stays banded.
    window.frame_start.assign(static_cast<size_t>(n) + 1, 0);
    window.extra_column.assign(static_cast<size_t>(n) * 2, std::array<int, 2>{-1, -1});
    window.extra_variable.assign(static_cast<size_t>(extras), 0);
    window.extra_column_of_extra.assign(static_cast<size_t>(extras), 0);
    window.gain.assign(static_cast<size_t>(extras), 0.0);
    window.extra_number = extra_number;
    int cursor = 0;
    for (int frame = 0; frame < n; ++frame) {
        window.frame_start[static_cast<size_t>(frame)] = cursor;
        ++cursor;  // root height
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            if (!movable[slot]) continue;
            const int index = extra_number[slot];
            window.extra_column[slot][static_cast<size_t>(foot)] = cursor;
            window.extra_column_of_extra[static_cast<size_t>(index)] = cursor;
            window.extra_variable[static_cast<size_t>(index)] = static_cast<int>(slot);
            window.gain[static_cast<size_t>(index)] = 1.0 - window.follow[slot];
            ++cursor;
        }
    }
    window.frame_start[static_cast<size_t>(n)] = cursor;
    window.variables = cursor;
    window.extras = extras;
    window.row_root = 0;
    window.row_extra = n;
    window.row_pose = n + extras;
    window.row_velocity = window.row_pose + 8 * n;
    window.row_acceleration = window.row_velocity + 8 * (n - 1);
    window.row_root_acceleration = window.row_acceleration + 8 * (n - 2);
    window.row_reach = window.row_root_acceleration + (n - 2);
    window.rows = window.row_reach + 2 * n;
    int band = 1;
    for (int frame = 0; frame + 2 < n; ++frame)
        band = std::max(band, window.frame_start[static_cast<size_t>(frame) + 3] -
                                  window.frame_start[static_cast<size_t>(frame)]);
    for (int frame = 0; frame + 1 < n; ++frame)
        band = std::max(band, window.frame_start[static_cast<size_t>(frame) + 2] -
                                  window.frame_start[static_cast<size_t>(frame)]);
    window.band = std::min(band, std::max(1, window.variables - 1));

    // Reach model and per-frame constants.
    std::vector<double> reach, minimum;
    anatomical::reach_lengths(in.rest, world, n, reach);
    anatomical::minimum_reach_lengths(in.rest, world, n, minimum);
    window.high_reach.assign(static_cast<size_t>(n) * 2, 0.0);
    window.low_reach.assign(static_cast<size_t>(n) * 2, 0.0);
    window.constant.assign(static_cast<size_t>(n) * 2, 0.0);
    window.radius.assign(static_cast<size_t>(n) * 2, 0.0);
    window.phase.assign(static_cast<size_t>(n) * 2, 0.0);
    window.extension.assign(static_cast<size_t>(n) * 2, 0.0);
    window.shin.assign(static_cast<size_t>(n) * 2, std::array<double, 3>{});
    window.dot.assign(static_cast<size_t>(n) * 2, 0.0);
    for (int foot = 0; foot < 2; ++foot) {
        const size_t hip = 1 + static_cast<size_t>(foot);
        const size_t knee = 4 + static_cast<size_t>(foot);
        const size_t ankle = 7 + static_cast<size_t>(foot);
        const std::array<double, 3>& rest_hip = in.rest[hip];
        const std::array<double, 3>& rest_knee = in.rest[knee];
        const std::array<double, 3>& rest_ankle = in.rest[ankle];
        const std::array<double, 3> upper_vector{rest_knee[0] - rest_hip[0],
                                                 rest_knee[1] - rest_hip[1],
                                                 rest_knee[2] - rest_hip[2]};
        const std::array<double, 3> lower_vector{rest_ankle[0] - rest_knee[0],
                                                 rest_ankle[1] - rest_knee[1],
                                                 rest_ankle[2] - rest_knee[2]};
        const std::array<double, 3> axis = knee_axis(upper_vector);
        window.axes[static_cast<size_t>(foot)] = axis;
        window.upper_vector[static_cast<size_t>(foot)] = upper_vector;
        window.lower_vector[static_cast<size_t>(foot)] = lower_vector;
        const double upper_upper = upper_vector[0] * upper_vector[0] +
                                   upper_vector[1] * upper_vector[1] +
                                   upper_vector[2] * upper_vector[2];
        const double lower_lower = lower_vector[0] * lower_vector[0] +
                                   lower_vector[1] * lower_vector[1] +
                                   lower_vector[2] * lower_vector[2];
        for (int frame = 0; frame < n; ++frame) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const double* hip_rotation = world.data() + (static_cast<size_t>(frame) * 22 + hip) * 9;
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
            std::array<double, 3>& shin = window.shin[slot];
            for (int row = 0; row < 3; ++row)
                shin[static_cast<size_t>(row)] = local[row * 3] * lower_vector[0] +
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
            const double crossed[3] = {axis[1] * shin[2] - axis[2] * shin[1],
                                       axis[2] * shin[0] - axis[0] * shin[2],
                                       axis[0] * shin[1] - axis[1] * shin[0]};
            const double second =
                crossed[0] * upper_vector[0] + crossed[1] * upper_vector[1] +
                crossed[2] * upper_vector[2];
            const double upper_axis =
                upper_vector[0] * axis[0] + upper_vector[1] * axis[1] + upper_vector[2] * axis[2];
            window.dot[slot] = along;
            window.constant[slot] = upper_upper + lower_lower + 2.0 * upper_axis * along;
            window.radius[slot] = std::max(std::hypot(first, second), 1e-12);
            window.phase[slot] = std::atan2(second, first);
            window.extension[slot] =
                clamp((radians(5.0) - std::fabs(window.phase[slot])) / radians(4.0), 0.0, 1.0);
            std::copy(hip_rotation, hip_rotation + 9, window.hip_world.begin() +
                                                          static_cast<long>(slot) * 9);
            window.high_reach[slot] = reach[slot] * 0.9995;
            window.low_reach[slot] = minimum[slot] * 1.0005;
        }
    }

    // Temporal weights from the source's own joint speed.
    std::vector<double> motion(static_cast<size_t>(n) * 2, 0.0);
    {
        std::vector<double> local(static_cast<size_t>(n) * 4 * 9, 0.0);
        for (int frame = 0; frame < n; ++frame)
            for (int joint = 0; joint < 4; ++joint) {
                const int source = (joint < 2) ? (1 + joint) : (4 + joint - 2);
                const size_t slot =
                    (static_cast<size_t>(frame) * 22 + static_cast<size_t>(source)) * 4;
                smpl_pose::rotation_of(in.quats[slot + 1], in.quats[slot + 2], in.quats[slot + 3],
                                       in.quats[slot], local.data() +
                                           (static_cast<size_t>(frame) * 4 +
                                            static_cast<size_t>(joint)) * 9);
            }
        for (int frame = 1; frame < n; ++frame) {
            double increment[4] = {0, 0, 0, 0};
            for (int joint = 0; joint < 4; ++joint) {
                const double* previous =
                    local.data() + ((static_cast<size_t>(frame) - 1) * 4 +
                                    static_cast<size_t>(joint)) * 9;
                const double* current =
                    local.data() + (static_cast<size_t>(frame) * 4 + static_cast<size_t>(joint)) * 9;
                double relative[9];
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double total = 0.0;
                        for (int inner = 0; inner < 3; ++inner)
                            total += previous[inner * 3 + row] * current[inner * 3 + column];
                        relative[row * 3 + column] = total;
                    }
                increment[joint] = magnitude(relative) * in.fps;
            }
            motion[static_cast<size_t>(frame) * 2] = std::max(increment[0], increment[2]);
            motion[static_cast<size_t>(frame) * 2 + 1] = std::max(increment[1], increment[3]);
        }
    }
    std::vector<double> weight(static_cast<size_t>(n) * 2, 0.0);
    for (size_t slot = 0; slot < static_cast<size_t>(n) * 2; ++slot) {
        const double ratio = motion[slot] / radians(20.0);
        weight[slot] = 0.25 + 0.75 / (1.0 + ratio * ratio);
    }
    window.w1.assign(static_cast<size_t>(n - 1) * 2, 0.0);
    window.w2.assign(static_cast<size_t>(n - 2) * 2, 0.0);
    for (int frame = 0; frame + 1 < n; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const bool valid = (window.planned[slot] || window.planned[slot + 2]) &&
                               !in.flight[static_cast<size_t>(frame)] &&
                               !in.flight[static_cast<size_t>(frame) + 1];
            window.w1[slot] = valid ? std::sqrt(std::min(weight[slot], weight[slot + 2])) *
                                          window.rate * 0.5 / 0.025
                                    : 0.0;
        }
    for (int frame = 0; frame + 2 < n; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const bool valid = (window.planned[slot] || window.planned[slot + 2] ||
                                window.planned[slot + 4]) &&
                               !in.flight[static_cast<size_t>(frame)] &&
                               !in.flight[static_cast<size_t>(frame) + 1] &&
                               !in.flight[static_cast<size_t>(frame) + 2];
            window.w2[slot] =
                valid ? std::sqrt(std::min(std::min(weight[slot], weight[slot + 2]),
                                           weight[slot + 4])) *
                            window.rate * window.rate * 0.5 / 0.002
                      : 0.0;
        }

    // Bounds: 2 cm around the warm start, clipped by the reach window.
    std::vector<double> lower(static_cast<size_t>(window.variables),
                              -0.02);
    std::vector<double> upper(static_cast<size_t>(window.variables), 0.02);
    std::vector<int> frozen(static_cast<size_t>(n), 0);
    int frozen_count = 0;
    for (int frame = 0; frame < n; ++frame) {
        const size_t slot = static_cast<size_t>(frame) * 2;
        double low = -std::numeric_limits<double>::infinity();
        double high = std::numeric_limits<double>::infinity();
        int count = 0;
        for (int foot = 0; foot < 2; ++foot) {
            if (!window.has_active[slot + static_cast<size_t>(foot)]) continue;
            const size_t at = slot + static_cast<size_t>(foot);
            const double hip_height = positions[static_cast<size_t>(frame) * 22 + 1 +
                                                static_cast<size_t>(foot)][1];
            if (!(hip_height + warm[static_cast<size_t>(frame)][1] > window.targets[at][1]))
                continue;
            const double dx = positions[static_cast<size_t>(frame) * 22 + 1 +
                                        static_cast<size_t>(foot)][0] +
                              in.shift[static_cast<size_t>(frame)][0] - window.targets[at][0];
            const double dz = positions[static_cast<size_t>(frame) * 22 + 1 +
                                        static_cast<size_t>(foot)][2] +
                              in.shift[static_cast<size_t>(frame)][2] - window.targets[at][2];
            const double horizontal = dx * dx + dz * dz;
            const double far = window.high_reach[at];
            const double near = window.low_reach[at];
            low = std::max(low, window.targets[at][1] +
                                    std::sqrt(std::max(near * near - horizontal, 0.0)) -
                                    hip_height);
            high = std::min(high, window.targets[at][1] +
                                     std::sqrt(std::max(far * far - horizontal, 0.0)) -
                                     hip_height);
            ++count;
        }
        double low_bound = std::max(window.base_y[static_cast<size_t>(frame)] - 0.02, low);
        double high_bound = std::min(window.base_y[static_cast<size_t>(frame)] + 0.02, high);
        bool any_planned = false;
        for (int foot = 0; foot < 2; ++foot)
            any_planned = any_planned || window.planned[slot + static_cast<size_t>(foot)] != 0;
        const bool any_active = window.has_active[slot] || window.has_active[slot + 1];
        const bool froz = !any_planned ||
                          (in.flight[static_cast<size_t>(frame)] && !any_active) ||
                          (high_bound - low_bound < 1e-7);
        if (froz) {
            low_bound = warm[static_cast<size_t>(frame)][1] - 1e-10;
            high_bound = warm[static_cast<size_t>(frame)][1] + 1e-10;
            frozen[static_cast<size_t>(frame)] = 1;
            ++frozen_count;
        }
        lower[static_cast<size_t>(window.frame_start[static_cast<size_t>(frame)])] = low_bound;
        upper[static_cast<size_t>(window.frame_start[static_cast<size_t>(frame)])] = high_bound;
    }

    std::vector<double> x(static_cast<size_t>(window.variables), 0.0);
    for (int frame = 0; frame < n; ++frame) {
        const size_t column = static_cast<size_t>(window.frame_start[static_cast<size_t>(frame)]);
        const double inset = std::min(1e-11, (upper[column] - lower[column]) / 4.0);
        x[column] = clamp(warm[static_cast<size_t>(frame)][1], lower[column] + inset,
                          upper[column] - inset);
    }
    for (size_t extra = 0; extra < static_cast<size_t>(extras); ++extra) {
        const size_t column = static_cast<size_t>(window.extra_column_of_extra[extra]);
        const double inset = std::min(1e-11, (upper[column] - lower[column]) / 4.0);
        x[column] = clamp(0.0, lower[column] + inset, upper[column] - inset);
    }


    out.debug_x0_root.assign(static_cast<size_t>(n), 0.0);
    out.debug_x0_extra.assign(static_cast<size_t>(extras), 0.0);
    for (int frame = 0; frame < n; ++frame)
        out.debug_x0_root[static_cast<size_t>(frame)] =
            x[static_cast<size_t>(window.frame_start[static_cast<size_t>(frame)])];
    for (int index = 0; index < extras; ++index)
        out.debug_x0_extra[static_cast<size_t>(index)] =
            x[static_cast<size_t>(window.extra_column_of_extra[static_cast<size_t>(index)])];
    {
        std::vector<double> state;
        std::vector<std::array<double, 3>> goal, delta;
        window.predict(x, state, goal, delta);
        out.debug_state = state;
    }
    least_squares::Report solved;
    if (!least_squares::solve(
            [&window](const std::vector<double>& value) { return window.cost_of(value); }, window,
            lower, upper, x, solved, 60)) {
        error = "pose plan: the normal equations could not be factored";
        return false;
    }

    std::vector<double> state;
    std::vector<std::array<double, 3>> goal, delta;
    window.predict(x, state, goal, delta);
    for (int frame = 0; frame < n; ++frame) {
        out.shift[static_cast<size_t>(frame)] = warm[static_cast<size_t>(frame)];
        out.shift[static_cast<size_t>(frame)][1] =
            static_cast<double>(static_cast<float>(x[static_cast<size_t>(
                window.frame_start[static_cast<size_t>(frame)])]));
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            const size_t ankle = static_cast<size_t>(frame) * 22 + 7 + static_cast<size_t>(foot);
            for (int axis = 0; axis < 3; ++axis)
                out.offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                           [static_cast<size_t>(axis)] =
                    goal[slot][static_cast<size_t>(axis)] -
                    positions[ankle][static_cast<size_t>(axis)] -
                    in.target_shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)];
            out.transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                window.planned[slot] && !window.has_active[slot];
        }
    }
    out.debug_lower.assign(static_cast<size_t>(n), 0.0);
    out.debug_upper.assign(static_cast<size_t>(n), 0.0);
    out.debug_frozen.assign(static_cast<size_t>(n), 0);
    for (int frame = 0; frame < n; ++frame) {
        const size_t column = static_cast<size_t>(window.frame_start[static_cast<size_t>(frame)]);
        out.debug_lower[static_cast<size_t>(frame)] = lower[column];
        out.debug_upper[static_cast<size_t>(frame)] = upper[column];
        out.debug_frozen[static_cast<size_t>(frame)] = frozen[static_cast<size_t>(frame)];
    }
    report.cost_before = solved.cost_before;
    report.cost_after = solved.cost_after;
    report.iterations = solved.iterations;
    report.transition_variables = extras;
    report.frozen = frozen_count;
    int clearance = 0;
    for (int value : guard) clearance += value;
    report.clearance_frames = clearance;
    double extra_max = 0.0;
    for (int index = 0; index < extras; ++index)
        extra_max = std::max(
            extra_max, std::fabs(x[static_cast<size_t>(
                           window.extra_column_of_extra[static_cast<size_t>(index)])]));
    report.extra_max = extra_max;
    double root_extra = 0.0;
    for (int frame = 0; frame < n; ++frame)
        root_extra = std::max(root_extra,
                              std::fabs(x[static_cast<size_t>(
                                            window.frame_start[static_cast<size_t>(frame)])] -
                                        window.base_y[static_cast<size_t>(frame)]));
    report.root_extra_max = root_extra;
    return true;
}
}  // namespace

bool optimise(Request& request, Report& report, std::string& error) {
    error.clear();
    report = Report{};
    const int frames = static_cast<int>(request.roots.size() / 3);
    if (frames < 3) {
        error = "pose plan: at least three frames are required";
        return false;
    }
    if (static_cast<int>(request.rest.size()) < 22 ||
        static_cast<int>(request.quats.size()) != frames * 22 * 4 ||
        static_cast<int>(request.probes.size()) != frames ||
        static_cast<int>(request.shift.size()) != frames ||
        static_cast<int>(request.target_shift.size()) != frames ||
        static_cast<int>(request.offsets.size()) != frames ||
        static_cast<int>(request.active.size()) != frames ||
        static_cast<int>(request.transition.size()) != frames ||
        static_cast<int>(request.flight.size()) != frames) {
        error = "pose plan: inconsistent input sizes";
        return false;
    }
    const int core = 1024;
    const int halo = std::max(4, static_cast<int>(std::nearbyint(request.fps * 4.0)));
    if (frames <= core + 2 * halo) return solve_window(request, request, report, error);

    const Request original = request;
    std::vector<double> weight(static_cast<size_t>(frames), 0.0);
    std::vector<std::array<double, 3>> summed(static_cast<size_t>(frames));
    std::vector<std::array<std::array<double, 3>, 2>> goals(static_cast<size_t>(frames));
    std::vector<std::array<bool, 2>> transition(static_cast<size_t>(frames),
                                                std::array<bool, 2>{false, false});
    Report aggregate;
    for (int start = 0; start < frames; start += core) {
        const int end = std::min(frames, start + core);
        const int first = std::max(0, start - halo);
        const int last = std::min(frames, end + halo);
        Request window;
        window.rest = original.rest;
        window.floor = original.floor;
        window.fps = original.fps;
        window.flat = original.flat;
        window.roots.assign(original.roots.begin() + first * 3, original.roots.begin() + last * 3);
        window.quats.assign(original.quats.begin() + first * 88,
                            original.quats.begin() + last * 88);
        window.probes.assign(original.probes.begin() + first, original.probes.begin() + last);
        window.shift.assign(original.shift.begin() + first, original.shift.begin() + last);
        window.target_shift.assign(original.target_shift.begin() + first,
                                   original.target_shift.begin() + last);
        window.offsets.assign(original.offsets.begin() + first,
                              original.offsets.begin() + last);
        window.active.assign(original.active.begin() + first, original.active.begin() + last);
        window.transition.assign(original.transition.begin() + first,
                                 original.transition.begin() + last);
        window.flight.assign(original.flight.begin() + first, original.flight.begin() + last);
        Request solved;
        Report local;
        if (!solve_window(window, solved, local, error)) return false;
        for (int frame = first; frame < last; ++frame) {
            double blend = 1.0;
            const int lead = start - first;
            if (lead > 0 && frame < start) {
                const double t = (lead > 1) ? static_cast<double>(frame - first) /
                                                  static_cast<double>(lead - 1)
                                            : 0.0;
                blend = 0.5 - 0.5 * std::cos(kPi * t);
            } else if (last > end && frame >= end) {
                const int trail = last - end;
                const double t = (trail > 1) ? static_cast<double>(frame - end) /
                                                   static_cast<double>(trail - 1)
                                             : 0.0;
                blend = 0.5 + 0.5 * std::cos(kPi * t);
            }
            const size_t local_index = static_cast<size_t>(frame - first);
            for (int axis = 0; axis < 3; ++axis)
                summed[static_cast<size_t>(frame)][static_cast<size_t>(axis)] +=
                    solved.shift[local_index][static_cast<size_t>(axis)] * blend;
            for (int foot = 0; foot < 2; ++foot)
                for (int axis = 0; axis < 3; ++axis)
                    goals[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                         [static_cast<size_t>(axis)] +=
                        solved.offsets[local_index][static_cast<size_t>(foot)]
                                      [static_cast<size_t>(axis)] *
                        blend;
            weight[static_cast<size_t>(frame)] += blend;
            for (int foot = 0; foot < 2; ++foot)
                transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                    transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ||
                    solved.transition[local_index][static_cast<size_t>(foot)];
        }
        aggregate.cost_before += local.cost_before;
        aggregate.cost_after += local.cost_after;
        aggregate.iterations += local.iterations;
        aggregate.transition_variables =
            std::max(aggregate.transition_variables, local.transition_variables);
        aggregate.frozen = std::max(aggregate.frozen, local.frozen);
        aggregate.clearance_frames += local.clearance_frames;
        aggregate.extra_max = std::max(aggregate.extra_max, local.extra_max);
        aggregate.root_extra_max = std::max(aggregate.root_extra_max, local.root_extra_max);
    }
    for (int frame = 0; frame < frames; ++frame) {
        const double divisor = weight[static_cast<size_t>(frame)] > 0.0
                                   ? weight[static_cast<size_t>(frame)]
                                   : 1.0;
        for (int axis = 0; axis < 3; ++axis)
            request.shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)] =
                summed[static_cast<size_t>(frame)][static_cast<size_t>(axis)] / divisor;
        for (int foot = 0; foot < 2; ++foot)
            for (int axis = 0; axis < 3; ++axis)
                request.offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                               [static_cast<size_t>(axis)] =
                    goals[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                         [static_cast<size_t>(axis)] /
                    divisor;
        request.transition[static_cast<size_t>(frame)] = transition[static_cast<size_t>(frame)];
    }
    report = aggregate;
    return true;
}

}  // namespace pose_plan

