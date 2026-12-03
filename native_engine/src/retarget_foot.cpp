#include "retarget_foot.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <utility>

#include "correction.h"
#include "least_squares.h"
#include "smoothing.h"

namespace retarget_foot {

const std::array<int, kJoints> kParents{
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19};

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kChains[2][3] = {{1, 4, 7}, {2, 5, 8}};   // hip, knee, ankle

using Bool2 = std::array<bool, 2>;
using Vec2 = std::array<double, 2>;
using Pin2 = std::array<Vec3, 2>;

inline double clip(double value, double low, double high) {
    return std::min(high, std::max(low, value));
}

inline Vec3 add(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline Vec3 sub(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 scaled(const Vec3& a, double factor) {
    return {a[0] * factor, a[1] * factor, a[2] * factor};
}

inline double dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

// `v / max(|v|, 1e-12)`, the reference's `unit`: a vanishing vector stays vanishing.
inline Vec3 unit(const Vec3& a) { return scaled(a, 1.0 / std::max(norm(a), 1e-12)); }

inline Mat3 multiply(const Mat3& a, const Mat3& b) {
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            out[static_cast<size_t>(row * 3 + column)] =
                a[static_cast<size_t>(row * 3)] * b[static_cast<size_t>(column)] +
                a[static_cast<size_t>(row * 3 + 1)] * b[static_cast<size_t>(3 + column)] +
                a[static_cast<size_t>(row * 3 + 2)] * b[static_cast<size_t>(6 + column)];
    return out;
}

inline Mat3 transpose(const Mat3& a) {
    return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}

inline Vec3 mv(const Mat3& m, const Vec3& v) {
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}

inline Vec3 column(const Mat3& m, int index) {
    return {m[static_cast<size_t>(index)], m[static_cast<size_t>(3 + index)],
            m[static_cast<size_t>(6 + index)]};
}

// The rotation that takes `from` onto `to` (`solver.py: align`), including the
// antiparallel case, which picks the axis furthest from `from`.
Mat3 align(const Vec3& from, const Vec3& to) {
    const Vec3 a = unit(from);
    const Vec3 b = unit(to);
    const Vec3 v = cross(a, b);
    const double c = clip(dot(a, b), -1.0, 1.0);
    const Mat3 identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (c < -1.0 + 1e-8) {
        int least = 0;
        for (int axis = 1; axis < 3; ++axis)
            if (std::fabs(a[static_cast<size_t>(axis)]) <
                std::fabs(a[static_cast<size_t>(least)]))
                least = axis;
        const Vec3 x = unit(cross(a, Vec3{least == 0 ? 1.0 : 0.0, least == 1 ? 1.0 : 0.0,
                                         least == 2 ? 1.0 : 0.0}));
        Mat3 out{};
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                out[static_cast<size_t>(row * 3 + col)] =
                    2.0 * x[static_cast<size_t>(row)] * x[static_cast<size_t>(col)] -
                    (row == col ? 1.0 : 0.0);
        return out;
    }
    const double k[9] = {0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0};
    const double factor = 1.0 / std::max(1.0 + c, 1e-10);
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) {
            double square = 0.0;
            for (int step = 0; step < 3; ++step)
                square += k[static_cast<size_t>(row * 3 + step)] *
                          k[static_cast<size_t>(step * 3 + col)];
            out[static_cast<size_t>(row * 3 + col)] =
                identity[static_cast<size_t>(row * 3 + col)] +
                k[static_cast<size_t>(row * 3 + col)] + square * factor;
        }
    return out;
}

// Rodrigues; a zero rotation vector is the identity.
Mat3 rotation_from_rotvec(const Vec3& v) {
    const double angle = norm(v);
    if (!(angle > 1e-12)) return Mat3{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double x = v[0] / angle, y = v[1] / angle, z = v[2] / angle;
    const double sine = std::sin(angle), cosine = std::cos(angle), rest = 1.0 - cosine;
    return {cosine + x * x * rest, x * y * rest - z * sine, x * z * rest + y * sine,
            y * x * rest + z * sine, cosine + y * y * rest, y * z * rest - x * sine,
            z * x * rest - y * sine, z * y * rest + x * sine, cosine + z * z * rest};
}

// The logarithm: the rotation vector of a rotation matrix.
Vec3 rotvec_from_matrix(const Mat3& m) {
    const double cosine = clip((m[0] + m[4] + m[8] - 1.0) * 0.5, -1.0, 1.0);
    const double angle = std::acos(cosine);
    const double anti[3] = {m[7] - m[5], m[2] - m[6], m[3] - m[1]};
    if (angle < 1e-6) return {0.5 * anti[0], 0.5 * anti[1], 0.5 * anti[2]};
    if (angle < kPi - 1e-4) {
        const double sine = 2.0 * std::sin(angle);
        return {anti[0] / sine * angle, anti[1] / sine * angle, anti[2] / sine * angle};
    }
    // Near half a turn the antisymmetric part vanishes; the axis is then the
    // direction of the largest column of the symmetric part.
    int best = 0;
    for (int axis = 1; axis < 3; ++axis)
        if (m[static_cast<size_t>(axis * 4)] > m[static_cast<size_t>(best * 4)]) best = axis;
    Vec3 axis{m[6] + m[2], m[7] + m[5], m[8] + 1.0};
    axis = unit(axis);
    if (norm(axis) < 1e-9) axis = Vec3{best == 0 ? 1.0 : 0.0, best == 1 ? 1.0 : 0.0,
                                       best == 2 ? 1.0 : 0.0};
    if (dot(axis, Vec3{anti[0], anti[1], anti[2]}) < 0.0) axis = scaled(axis, -1.0);
    return scaled(axis, angle);
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) return values[middle];
    return 0.5 * (values[middle - 1] + values[middle]);
}

// numpy.quantile's linear interpolation between order statistics.
double quantile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = q * static_cast<double>(values.size() - 1);
    const size_t low = static_cast<size_t>(std::floor(position));
    const size_t high = std::min(values.size() - 1, low + 1);
    const double fraction = position - static_cast<double>(low);
    return values[low] * (1.0 - fraction) + values[high] * fraction;
}

// One frame of forward kinematics on the slot chain.
void forward_frame(const Mat3* world, const Vec3& root, const std::vector<Vec3>& rest,
                   Vec3* points) {
    points[0] = root;
    for (int joint = 1; joint < kJoints; ++joint) {
        const int parent = kParents[static_cast<size_t>(joint)];
        points[joint] = add(points[parent], mv(world[parent], sub(rest[static_cast<size_t>(joint)],
                                                                   rest[static_cast<size_t>(parent)])));
    }
}

// The skinned foot of one frame: every vertex by its ankle/toe weights, the two
// sole patches' samples (mean of the patch, its lowest point) and the lowest
// point of the whole foot.
struct FootSample {
    Vec3 heel{0.0, 0.0, 0.0};
    Vec3 toe{0.0, 0.0, 0.0};
    double lowest = 0.0;
    std::vector<Vec3> vertices;   // per call, for the clearance pass
};

void skin_foot(const Mat3* world, const Vec3* points, const std::vector<Vec3>& rest, int side,
               const Foot& foot, FootSample& sample) {
    const int ankle = 7 + side;
    const int toe = 10 + side;
    const bool has_toe = foot.weights.empty() ? false : foot.weights.front()[1] > 0.0 ||
                                                             foot.weights.back()[1] > 0.0;
    sample.vertices.assign(foot.vertices.size(), Vec3{0.0, 0.0, 0.0});
    const Vec3 zero{0.0, 0.0, 0.0};
    double lowest = std::numeric_limits<double>::infinity();
    for (size_t index = 0; index < foot.vertices.size(); ++index) {
        const Vec3& v = foot.vertices[index];
        const Vec2& w = foot.weights[index];
        Vec3 p = scaled(v, 1.0 - w[0] - w[1]);
        if (w[0] > 0.0)
            p = add(p, scaled(add(points[ankle], mv(world[ankle], sub(v, rest[static_cast<size_t>(ankle)]))), w[0]));
        if (w[1] > 0.0 && has_toe)
            p = add(p, scaled(add(points[toe], mv(world[toe], sub(v, rest[static_cast<size_t>(toe)]))), w[1]));
        sample.vertices[index] = p;
        lowest = std::min(lowest, p[1]);
    }
    if (!std::isfinite(lowest)) lowest = 0.0;
    sample.lowest = lowest;
    const auto patch = [&](const std::vector<int>& ids, Vec3& out) {
        out = zero;
        if (ids.empty()) return;
        double low = std::numeric_limits<double>::infinity();
        for (const int id : ids) {
            out = add(out, sample.vertices[static_cast<size_t>(id)]);
            low = std::min(low, sample.vertices[static_cast<size_t>(id)][1]);
        }
        out = scaled(out, 1.0 / static_cast<double>(ids.size()));
        out[1] = low;
    };
    patch(foot.heel, sample.heel);
    patch(foot.toe, sample.toe);
}

// Every frame's sole probes (frames * 4, the correction's layout) and each foot's
// lowest vertex.
void sample_pose(const Pose& pose, const Geometry& geometry, const std::vector<Vec3>& rest,
                 std::vector<Vec3>& probes, std::vector<double>& lowest) {
    const int frames = pose.frames;
    probes.assign(static_cast<size_t>(frames) * 4, Vec3{0.0, 0.0, 0.0});
    lowest.assign(static_cast<size_t>(frames) * 2, 0.0);
    FootSample sample;
    for (int frame = 0; frame < frames; ++frame) {
        const Mat3* world = pose.world.data() + static_cast<size_t>(frame) * kJoints;
        const Vec3* points = pose.points.data() + static_cast<size_t>(frame) * kJoints;
        for (int side = 0; side < 2; ++side) {
            skin_foot(world, points, rest, side, geometry.feet[static_cast<size_t>(side)], sample);
            probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(side) * 2] = sample.heel;
            probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(side) * 2 + 1] = sample.toe;
            lowest[static_cast<size_t>(frame) * 2 + static_cast<size_t>(side)] = sample.lowest;
        }
    }
}

struct Plan {
    std::vector<Bool2> active;
    std::vector<Bool2> transition;
    std::vector<Bool2> planned;
    std::vector<bool> flight;
    std::vector<Vec2> weights;
    std::vector<Pin2> support;
    std::vector<Pin2> anchors;
    std::vector<Pin2> goals;
};

// Everything the leg solve reads about the take and its source.
struct Context {
    const std::vector<Vec3>* rest = nullptr;
    const Source* source = nullptr;
    std::vector<Bool2> active;
    std::vector<Vec2> reach;      // `source_safe_reach` per frame and leg
    double u[2] = {0.0, 0.0};     // thigh length per leg
    double v[2] = {0.0, 0.0};     // shin length per leg
    double span = 0.0;            // rest height span of the slot chain
    double fps = 30.0;
    bool debug = false;
};

// The pins the plan holds: the weighted sole point, its height the lowest skin.
void eval_pins(const Pose& pose, const Geometry& geometry, const std::vector<Vec3>& rest,
               const Plan& plan, std::vector<Pin2>& pins) {
    std::vector<Vec3> probes;
    std::vector<double> lowest;
    sample_pose(pose, geometry, rest, probes, lowest);
    std::vector<Pin2> points;
    correction::support_points(probes, plan.weights, pose.frames, points);
    pins = points;
    for (int frame = 0; frame < pose.frames; ++frame)
        for (int side = 0; side < 2; ++side)
            pins[static_cast<size_t>(frame)][static_cast<size_t>(side)][1] =
                lowest[static_cast<size_t>(frame) * 2 + static_cast<size_t>(side)];
}

// `setup_targets` for the feet: where each stance is pinned and how the correction
// reaches into the swing around it. `level` is a stance's height above the source
// floor, scaled, per frame and foot (zero on flat ground).
void setup_targets(const Pose& base, const Geometry& geometry, const std::vector<Vec3>& rest,
                   const Context& context, const std::vector<Vec2>& level, double floor,
                   Plan& plan) {
    const int frames = base.frames;
    std::vector<Vec3> probes;
    std::vector<double> lowest;
    sample_pose(base, geometry, rest, probes, lowest);
    correction::support_weights(probes, plan.active, frames, context.fps, plan.weights);
    correction::support_points(probes, plan.weights, frames, plan.support);
    for (int frame = 0; frame < frames; ++frame)
        for (int side = 0; side < 2; ++side)
            plan.support[static_cast<size_t>(frame)][static_cast<size_t>(side)][1] =
                lowest[static_cast<size_t>(frame) * 2 + static_cast<size_t>(side)];
    plan.anchors = plan.support;
    for (int side = 0; side < 2; ++side) {
        std::vector<bool> column(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = plan.active[static_cast<size_t>(frame)][static_cast<size_t>(side)];
        for (const std::array<int, 2>& run : correction::intervals(column)) {
            std::vector<std::array<Vec3, 2>> patches(static_cast<size_t>(run[1] - run[0]));
            std::vector<double> weights(patches.size());
            std::vector<double> levels(patches.size());
            for (int frame = run[0]; frame < run[1]; ++frame) {
                const size_t index = static_cast<size_t>(frame - run[0]);
                patches[index] = {probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(side) * 2],
                                  probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(side) * 2 + 1]};
                weights[index] = plan.weights[static_cast<size_t>(frame)][static_cast<size_t>(side)];
                levels[index] = level[static_cast<size_t>(frame)][static_cast<size_t>(side)];
            }
            std::vector<Vec3> path;
            correction::rolling_anchor(patches, weights, floor + median(levels), path);
            for (int frame = run[0]; frame < run[1]; ++frame)
                plan.anchors[static_cast<size_t>(frame)][static_cast<size_t>(side)] =
                    path[static_cast<size_t>(frame - run[0])];
        }
    }
    // The source's own flight: both feet off the ground and well above the floor.
    plan.flight.assign(static_cast<size_t>(frames), false);
    for (int frame = 0; frame < frames; ++frame) {
        const bool planted = plan.active[static_cast<size_t>(frame)][0] ||
                             plan.active[static_cast<size_t>(frame)][1];
        if (planted) continue;
        const Vec3* points = context.source->points.data() + static_cast<size_t>(frame) * kJoints;
        const double ankle = std::min(points[7][1], points[8][1]);
        plan.flight[static_cast<size_t>(frame)] = ankle - context.source->floor > 0.3;
    }
    const std::vector<Vec3> nothing(static_cast<size_t>(frames), Vec3{0.0, 0.0, 0.0});
    const std::vector<double> strength(static_cast<size_t>(frames) * 2, 1.0);
    std::vector<Pin2> offsets;
    correction::contact_offsets(probes, plan.active, plan.anchors, plan.support, nothing, {},
                                frames, context.fps, strength, plan.flight, offsets,
                                plan.transition);
    plan.goals.assign(static_cast<size_t>(frames), {});
    for (int frame = 0; frame < frames; ++frame)
        for (int side = 0; side < 2; ++side) {
            const size_t index = static_cast<size_t>(frame), s = static_cast<size_t>(side);
            plan.goals[index][s] = add(plan.support[index][s], offsets[index][s]);
        }
    // A free foot may not be left under the floor; it is lifted a bounded amount,
    // smoothed, and the lift counts as a transition rather than a contact.
    for (int side = 0; side < 2; ++side) {
        std::vector<double> lift(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            const size_t index = static_cast<size_t>(frame), s = static_cast<size_t>(side);
            const bool free = !plan.active[index][s] && !plan.flight[index];
            lift[index] = free ? std::min(std::max(floor + 0.001 - plan.goals[index][s][1], 0.0), 0.08)
                               : 0.0;
        }
        std::vector<double> widened, smooth;
        smoothing::maximum_filter1d(lift.data(), frames, 5, widened);
        smoothing::gaussian_filter1d(widened.data(), frames, 1.0, smooth);
        for (int frame = 0; frame < frames; ++frame) {
            const size_t index = static_cast<size_t>(frame), s = static_cast<size_t>(side);
            if (plan.active[index][s] || plan.flight[index]) continue;
            const double amount = smooth[index];
            plan.goals[index][s][1] += amount;
            if (amount > 1e-5) plan.transition[index][s] = true;
        }
    }
    plan.planned.assign(static_cast<size_t>(frames), {false, false});
    for (int frame = 0; frame < frames; ++frame)
        for (int side = 0; side < 2; ++side)
            plan.planned[static_cast<size_t>(frame)][static_cast<size_t>(side)] =
                plan.active[static_cast<size_t>(frame)][static_cast<size_t>(side)] ||
                plan.transition[static_cast<size_t>(frame)][static_cast<size_t>(side)];
}

// One leg of one frame: the hip and knee frames that put the ankle on `goal`,
// keeping the bend plane the transfer chose (`solver.py: two_bone`).
struct LegSolution {
    Mat3 hip;
    Mat3 knee;
    Vec3 ankle;
    bool unreachable = false;
    bool solved = false;
};

LegSolution solve_leg(const Mat3* world, const Vec3* points, const double* u, const double* v,
                      int side, const Vec3& goal, bool contact, double reach,
                      const Mat3& source_thigh, const Mat3& source_hips) {
    LegSolution out;
    const int a = kChains[side][0], b = kChains[side][1], c = kChains[side][2];
    const double upper = *u, lower = *v;
    const Vec3 start = points[a];
    const Vec3 delta = sub(goal, start);
    const double distance = norm(delta);
    if (!(distance > 1e-9)) return out;
    const Vec3 axis = unit(delta);
    double maximum = upper + lower - 1e-7;
    if (contact) maximum = std::min(maximum, reach);
    const double clipped = clip(distance, std::fabs(upper - lower) + 1e-7, maximum);
    out.unreachable = std::fabs(clipped - distance) > 0.001;
    const Vec3 end = add(start, scaled(axis, clipped));
    Vec3 observed = sub(points[b], start);
    observed = sub(observed, scaled(axis, dot(observed, axis)));
    const double confidence = clip((norm(observed) / std::max(upper, 1e-9) - 0.02) / 0.08, 0.0, 1.0);
    // The knee points where the source's thigh frame points, turned towards the
    // bend the transfer already has; a straight leg has no bend of its own.
    Vec3 prior = column(source_thigh, 2);
    prior = sub(prior, scaled(axis, dot(prior, axis)));
    if (norm(prior) < 1e-6) prior = cross(axis, column(source_hips, 0));
    prior = unit(prior);
    const Vec3 seen = norm(observed) > 1e-9 ? unit(observed) : prior;
    const double angle = std::atan2(dot(axis, cross(prior, seen)), clip(dot(prior, seen), -1.0, 1.0));
    const Vec3 hint = mv(rotation_from_rotvec(scaled(axis, angle * confidence)), prior);
    const double along = (upper * upper - lower * lower + clipped * clipped) / (2.0 * clipped);
    const double height = std::sqrt(std::max(0.0, upper * upper - along * along));
    const Vec3 middle = add(add(start, scaled(axis, along)), scaled(hint, height));
    out.hip = multiply(align(sub(points[b], start), sub(middle, start)), world[a]);
    out.knee = multiply(align(sub(points[c], points[b]), sub(end, middle)), world[b]);
    out.ankle = end;
    out.solved = true;
    return out;
}

// The hips' vertical plan (`solver.py: root_plan`): the least knee-angle change
// over the take that keeps every planned leg within reach of its goal. One
// variable per frame, banded with width two, bounded by the reach.
class RootPlan final : public least_squares::NormalEquations {
public:
    // Per frame and leg.
    std::vector<Vec2> height, horizontal, reference, mask;
    std::vector<std::array<double, 4>> lengths;   // (u, v) per leg, both legs
    double sigma = 1.0;
    double w1 = 5.0, w2 = 25.0, wr = 350.0;
    const double w0 = 4.0;   // the legs' weight in the reference, 1 / 0.25
    bool debug = false;

    int width() const override { return 2; }
    int count() const { return static_cast<int>(height.size()); }

    void values(const std::vector<double>& x, std::vector<Vec2>& angle,
                std::vector<Vec2>& derivative) const {
        const int n = count();
        angle.resize(static_cast<size_t>(n));
        derivative.resize(static_cast<size_t>(n));
        for (int frame = 0; frame < n; ++frame)
            for (int leg = 0; leg < 2; ++leg) {
                const size_t f = static_cast<size_t>(frame), l = static_cast<size_t>(leg);
                const double dy = height[f][l] + x[f];
                const double u = lengths[f][l * 2], v = lengths[f][l * 2 + 1];
                const double c = (horizontal[f][l] + dy * dy - (u * u + v * v)) / (2.0 * u * v);
                const double bounded = clip(c, -0.999999, 0.999999);
                angle[f][l] = (std::acos(bounded) - reference[f][l]) * mask[f][l];
                // The reference floors the sine at 1e-10 and lets scipy's lsmr cope
                // with the stiff rows that makes; a direct Cholesky cannot, so the
                // slope is capped where the knee is within half a degree of its
                // singular poses, where the angle barely responds anyway.
                const double slope =
                    -dy / (u * v * std::sqrt(std::max(1.0 - bounded * bounded, 1e-4)));
                derivative[f][l] = (std::fabs(c) < 0.999999 ? slope : 0.0) * mask[f][l];
            }
    }

    void operator()(const std::vector<double>& x, std::vector<double>& diagonal,
                    std::vector<std::vector<double>>& off,
                    std::vector<double>& gradient) const override {
        const int n = count();
        std::vector<Vec2> angle, derivative;
        values(x, angle, derivative);
        diagonal.assign(static_cast<size_t>(n), 0.0);
        off.assign(2, {});
        off[0].assign(static_cast<size_t>(std::max(0, n - 1)), 0.0);
        off[1].assign(static_cast<size_t>(std::max(0, n - 2)), 0.0);
        gradient.assign(static_cast<size_t>(n), 0.0);
        // One residual row: its coefficients on the variables it touches and its value.
        // Each pair of variables is accumulated once, so the band holds J^T J itself.
        const auto row = [&](std::initializer_list<std::pair<int, double>> coefficients, double r) {
            for (const auto& first : coefficients) {
                gradient[static_cast<size_t>(first.first)] += first.second * r;
                for (const auto& second : coefficients) {
                    if (second.first < first.first) continue;
                    const int i = first.first, j = second.first;
                    if (i == j) {
                        diagonal[static_cast<size_t>(i)] += first.second * second.second;
                    } else {
                        const int depth = j - i;
                        off[static_cast<size_t>(depth - 1)][static_cast<size_t>(i)] +=
                            first.second * second.second;
                    }
                }
            }
        };
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            row({{frame, 1.0 / sigma}}, x[f] / sigma);
            for (int leg = 0; leg < 2; ++leg)
                row({{frame, derivative[f][static_cast<size_t>(leg)] * w0}},
                    angle[f][static_cast<size_t>(leg)] * w0);
        }
        for (int frame = 0; frame + 1 < n; ++frame)
            for (int leg = 0; leg < 2; ++leg) {
                const size_t l = static_cast<size_t>(leg);
                const double da = derivative[static_cast<size_t>(frame)][l] * w1;
                const double db = derivative[static_cast<size_t>(frame + 1)][l] * w1;
                const double r = (angle[static_cast<size_t>(frame + 1)][l] - angle[static_cast<size_t>(frame)][l]) * w1;
                row({{frame, -da}, {frame + 1, db}}, r);
            }
        for (int frame = 0; frame + 2 < n; ++frame)
            for (int leg = 0; leg < 2; ++leg) {
                const size_t l = static_cast<size_t>(leg);
                const double da = derivative[static_cast<size_t>(frame)][l] * w2;
                const double db = derivative[static_cast<size_t>(frame + 1)][l] * w2;
                const double dc = derivative[static_cast<size_t>(frame + 2)][l] * w2;
                const double r = (angle[static_cast<size_t>(frame + 2)][l] -
                                  2.0 * angle[static_cast<size_t>(frame + 1)][l] +
                                  angle[static_cast<size_t>(frame)][l]) * w2;
                row({{frame, da}, {frame + 1, -2.0 * db}, {frame + 2, dc}}, r);
            }
        for (int frame = 0; frame + 2 < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            const double r = (x[f + 2] - 2.0 * x[f + 1] + x[f]) * wr;
            row({{frame, wr}, {frame + 1, -2.0 * wr}, {frame + 2, wr}}, r);
        }
        if (debug) {
            int nonfinite = 0;
            double smallest = std::numeric_limits<double>::infinity(), largest = 0.0;
            for (int frame = 0; frame < n; ++frame) {
                if (!std::isfinite(diagonal[static_cast<size_t>(frame)]) ||
                    !std::isfinite(gradient[static_cast<size_t>(frame)]))
                    ++nonfinite;
                smallest = std::min(smallest, diagonal[static_cast<size_t>(frame)]);
                largest = std::max(largest, diagonal[static_cast<size_t>(frame)]);
            }
            for (const std::vector<double>& band : off)
                for (const double value : band)
                    if (!std::isfinite(value)) ++nonfinite;
            std::printf("foot-lock debug:   normal equations nonfinite %d, diagonal %.3e .. %.3e\n",
                        nonfinite, smallest, largest);
        }
    }

    double cost(const std::vector<double>& x) const {
        std::vector<Vec2> angle, derivative;
        values(x, angle, derivative);
        double total = 0.0;
        const auto add = [&](double r) { total += r * r; };
        const int n = count();
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            add(x[f] / sigma);
            for (int leg = 0; leg < 2; ++leg) add(angle[f][static_cast<size_t>(leg)] * w0);
        }
        for (int frame = 0; frame + 1 < n; ++frame)
            for (int leg = 0; leg < 2; ++leg)
                add((angle[static_cast<size_t>(frame + 1)][static_cast<size_t>(leg)] -
                     angle[static_cast<size_t>(frame)][static_cast<size_t>(leg)]) * w1);
        for (int frame = 0; frame + 2 < n; ++frame) {
            for (int leg = 0; leg < 2; ++leg)
                add((angle[static_cast<size_t>(frame + 2)][static_cast<size_t>(leg)] -
                     2.0 * angle[static_cast<size_t>(frame + 1)][static_cast<size_t>(leg)] +
                     angle[static_cast<size_t>(frame)][static_cast<size_t>(leg)]) * w2);
            add((x[static_cast<size_t>(frame + 2)] - 2.0 * x[static_cast<size_t>(frame + 1)] +
                 x[static_cast<size_t>(frame)]) * wr);
        }
        return 0.5 * total;
    }
};

// The vertical root plan itself: bounded by what the legs can reach, solved by
// projected Levenberg-Marquardt as the reference's bounded least squares is.
struct RootShift {
    std::vector<double> shift;
    int evaluations = 0;
    int conflicting = 0;
    double maximum = 0.0;
};

RootShift root_plan(const Pose& base, const std::vector<Pin2>& goals,
                    const std::vector<Bool2>& planned, const Context& context) {
    RootShift result;
    const int n = base.frames;
    result.shift.assign(static_cast<size_t>(n), 0.0);
    if (n < 3) return result;
    const std::vector<Vec3>& rest = *context.rest;
    std::vector<double> hi(static_cast<size_t>(n)), lo(static_cast<size_t>(n));
    const double limit = 0.2 * context.span;
    std::vector<bool> moving(static_cast<size_t>(n));
    for (int frame = 0; frame < n; ++frame) {
        hi[static_cast<size_t>(frame)] = limit;
        lo[static_cast<size_t>(frame)] = -limit;
        moving[static_cast<size_t>(frame)] = planned[static_cast<size_t>(frame)][0] ||
                                             planned[static_cast<size_t>(frame)][1];
        if (!moving[static_cast<size_t>(frame)]) {
            hi[static_cast<size_t>(frame)] = 1e-10;
            lo[static_cast<size_t>(frame)] = -1e-10;
        }
    }
    RootPlan plan;
    plan.height.assign(static_cast<size_t>(n), {0.0, 0.0});
    plan.horizontal = plan.reference = plan.mask = plan.height;
    plan.lengths.assign(static_cast<size_t>(n), {0.0, 0.0, 0.0, 0.0});
    for (int side = 0; side < 2; ++side) {
        const int a = kChains[side][0], b = kChains[side][1], c = kChains[side][2];
        const double u = context.u[side], v = context.v[side];
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame), s = static_cast<size_t>(side);
            const Vec3* p = base.points.data() + f * kJoints;
            const Vec3 d = sub(p[a], goals[f][s]);
            plan.horizontal[f][s] = d[0] * d[0] + d[2] * d[2];
            plan.height[f][s] = d[1];
            plan.lengths[f][s * 2] = u;
            plan.lengths[f][s * 2 + 1] = v;
            const double old = norm(sub(p[c], p[a]));
            plan.reference[f][s] = std::acos(clip((old * old - u * u - v * v) / (2.0 * u * v), -1.0, 1.0));
            plan.mask[f][s] = planned[f][s] ? 1.0 : 0.0;
            // Reach comfort: a planted leg may bend a little further than the
            // transfer's own knee angle, never straighter than its safe reach.
            const double flex = std::acos(clip(
                dot(unit(sub(p[b], p[a])), unit(sub(p[c], p[b]))), -1.0, 1.0));
            const double maximum_flex = std::min(flex + 5.0 * kPi / 180.0, 175.0 * kPi / 180.0);
            const double minimum = std::sqrt(std::max(
                u * u + v * v + 2.0 * u * v * std::cos(maximum_flex), 1e-10));
            const double maximum = context.reach[f][s];
            const bool can = context.active[f][s] && plan.horizontal[f][s] < maximum * maximum;
            const double upper = -d[1] + std::sqrt(std::max(maximum * maximum - plan.horizontal[f][s], 0.0));
            const double lower = -d[1] + std::sqrt(std::max(minimum * minimum - plan.horizontal[f][s], 0.0));
            if (can) {
                hi[f] = std::min(hi[f], upper);
                lo[f] = std::max(lo[f], lower);
            }
        }
    }
    std::vector<bool> bad(static_cast<size_t>(n));
    for (int frame = 0; frame < n; ++frame) {
        const size_t f = static_cast<size_t>(frame);
        bad[f] = (hi[f] <= lo[f] + 1e-9) || (hi[f] < -limit) || (lo[f] > limit);
        hi[f] = clip(hi[f], -limit, limit);
        lo[f] = clip(lo[f], -limit, limit);
        bad[f] = bad[f] || hi[f] <= lo[f] + 1e-9;
    }
    for (int frame = 0; frame < n; ++frame) {
        const size_t f = static_cast<size_t>(frame);
        if (!bad[f]) continue;
        const double fallback = clip(std::min(hi[f], 0.0), -limit, limit);
        lo[f] = fallback - 1e-10;
        hi[f] = fallback + 1e-10;
        ++result.conflicting;
    }
    plan.sigma = 0.04 * std::max(0.4, 0.5 * (context.u[0] + context.v[0] + context.u[1] + context.v[1]));
    plan.wr = 350.0 / std::max(0.4, 0.5 * (context.u[0] + context.v[0] + context.u[1] + context.v[1]));
    plan.debug = context.debug;
    std::vector<double> x(static_cast<size_t>(n));
    for (int frame = 0; frame < n; ++frame) {
        const size_t f = static_cast<size_t>(frame);
        const double margin = std::min(1e-9, (hi[f] - lo[f]) / 4.0);
        x[f] = clip(0.0, lo[f] + margin, hi[f] - margin);
    }
    least_squares::Report solved;
    const bool ok = least_squares::solve(
        [&](const std::vector<double>& at) { return plan.cost(at); }, plan, lo, hi, x, solved, 45);
    if (context.debug)
        std::printf("foot-lock debug:   root plan ok %d converged %d iterations %d cost %.3e -> %.3e sigma %.3f wr %.1f\n",
                    ok ? 1 : 0, solved.converged ? 1 : 0, solved.iterations, solved.cost_before,
                    solved.cost_after, plan.sigma, plan.wr);
    if (!ok) {
        result.shift.assign(static_cast<size_t>(n), 0.0);
        return result;
    }
    result.shift = x;
    result.evaluations = solved.iterations;
    for (int frame = 0; frame < n; ++frame)
        result.maximum = std::max(result.maximum, std::fabs(x[static_cast<size_t>(frame)]));
    return result;
}

// Solves the planned legs of every frame towards `goals` with the hips at `root`
// (`solver.py: two_bone`). The ankle keeps its world rotation; only the hip and
// the knee turn.
Pose two_bone(const Pose& base, const std::vector<Vec3>& root, const std::vector<Pin2>& goals,
              const std::vector<Bool2>& planned, const Context& context,
              std::vector<Bool2>& unreachable) {
    Pose out = base;
    out.root = root;
    const int frames = base.frames;
    unreachable.assign(static_cast<size_t>(frames), {false, false});
    for (int frame = 0; frame < frames; ++frame) {
        Mat3* world = out.world.data() + static_cast<size_t>(frame) * kJoints;
        Vec3 points[kJoints];
        forward_frame(world, root[static_cast<size_t>(frame)], *context.rest, points);
        for (int side = 0; side < 2; ++side) {
            if (!planned[static_cast<size_t>(frame)][static_cast<size_t>(side)]) continue;
            const size_t f = static_cast<size_t>(frame), s = static_cast<size_t>(side);
            const Mat3* prior = context.source->world.data() + f * kJoints;
            const LegSolution solved = solve_leg(
                world, points, &context.u[s], &context.v[s], side, goals[f][s],
                context.active[f][s], context.reach[f][s], prior[kChains[side][0]], prior[0]);
            if (!solved.solved) continue;
            unreachable[f][s] = solved.unreachable;
            world[kChains[side][0]] = solved.hip;
            world[kChains[side][1]] = solved.knee;
            forward_frame(world, root[f], *context.rest, points);
        }
    }
    forward_kinematics(out, *context.rest);
    return out;
}

// Outside the stances, only the rotation the solve *added* is carried into the
// swing: a short gap is bridged, a longer one returns to the transfer within
// 0.2 s. No pole or endpoint is rebuilt for a released leg.
void release_to_fk(Pose& data, const Pose& base, const std::vector<Bool2>& active,
                   const Context& context) {
    const int n = data.frames;
    const int radius = std::max(3, static_cast<int>(std::lround(0.2 * context.fps)));
    const Vec3 zero{0.0, 0.0, 0.0};
    for (int side = 0; side < 2; ++side) {
        const int upper = kChains[side][0], middle = kChains[side][1];
        std::vector<std::array<Vec3, 2>> vectors(static_cast<size_t>(n)), out(static_cast<size_t>(n));
        std::vector<bool> mask(static_cast<size_t>(n));
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            for (int part = 0; part < 2; ++part) {
                const int joint = part == 0 ? upper : middle;
                vectors[f][static_cast<size_t>(part)] = rotvec_from_matrix(multiply(
                    transpose(base.world[f * kJoints + static_cast<size_t>(joint)]),
                    data.world[f * kJoints + static_cast<size_t>(joint)]));
            }
            mask[f] = active[f][static_cast<size_t>(side)];
            out[f] = mask[f] ? vectors[f] : std::array<Vec3, 2>{zero, zero};
        }
        std::vector<bool> free(static_cast<size_t>(n));
        for (int frame = 0; frame < n; ++frame) free[static_cast<size_t>(frame)] = !mask[static_cast<size_t>(frame)];
        for (const std::array<int, 2>& run : correction::intervals(free)) {
            const int first = run[0], stop = run[1];
            const bool left = first > 0 && mask[static_cast<size_t>(first - 1)];
            const bool right = stop < n && mask[static_cast<size_t>(stop)];
            if (!left && !right) continue;
            const int count = stop - first;
            const std::array<Vec3, 2> a = left ? vectors[static_cast<size_t>(first - 1)]
                                               : std::array<Vec3, 2>{zero, zero};
            const std::array<Vec3, 2> b = right ? vectors[static_cast<size_t>(stop)]
                                                : std::array<Vec3, 2>{zero, zero};
            std::vector<Vec3> blended;
            if (left && right && count <= 2 * radius) {
                for (int part = 0; part < 2; ++part) {
                    correction::hermite(a[static_cast<size_t>(part)], zero, b[static_cast<size_t>(part)],
                                        zero, count, blended);
                    for (int index = 0; index < count; ++index)
                        out[static_cast<size_t>(first + index)][static_cast<size_t>(part)] =
                            blended[static_cast<size_t>(index)];
                }
                continue;
            }
            if (left) {
                const int duration = stop < n ? std::min(radius, count) : radius;
                const int take = std::min(duration, count);
                for (int part = 0; part < 2; ++part) {
                    correction::hermite(a[static_cast<size_t>(part)], zero, zero, zero, duration, blended);
                    for (int index = 0; index < take; ++index)
                        out[static_cast<size_t>(first + index)][static_cast<size_t>(part)] =
                            blended[static_cast<size_t>(index)];
                }
            }
            if (right) {
                const int duration = first > 0 ? std::min(radius, count) : radius;
                const int take = std::min(duration, count);
                for (int part = 0; part < 2; ++part) {
                    correction::hermite(zero, zero, b[static_cast<size_t>(part)], zero, duration, blended);
                    for (int index = 0; index < take; ++index)
                        out[static_cast<size_t>(stop - take + index)][static_cast<size_t>(part)] =
                            blended[static_cast<size_t>(duration - take + index)];
                }
            }
        }
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            for (int part = 0; part < 2; ++part) {
                const int joint = part == 0 ? upper : middle;
                data.world[f * kJoints + static_cast<size_t>(joint)] = multiply(
                    base.world[f * kJoints + static_cast<size_t>(joint)],
                    rotation_from_rotvec(out[f][static_cast<size_t>(part)]));
            }
        }
    }
    forward_kinematics(data, *context.rest);
}

// Bounded floor clearance for a free foot that the solve left under the floor.
// Raising a free ankle shortens its reach, so this cannot reintroduce the
// straight-leg target the release was protecting against.
void free_clearance(Pose& data, const Context& context, const Geometry& geometry,
                    const Plan& plan, double floor, std::vector<Bool2>& lifted, double& maximum) {
    const int n = data.frames;
    maximum = 0.0;
    lifted.assign(static_cast<size_t>(n), {false, false});
    std::vector<Vec3> probes;
    std::vector<double> lowest;
    for (int round = 0; round < 3; ++round) {
        sample_pose(data, geometry, *context.rest, probes, lowest);
        std::vector<Pin2> goals(static_cast<size_t>(n));
        std::vector<Bool2> mask(static_cast<size_t>(n), {false, false});
        std::vector<Vec2> amount(static_cast<size_t>(n), {0.0, 0.0});
        for (int frame = 0; frame < n; ++frame)
            for (int side = 0; side < 2; ++side)
                goals[static_cast<size_t>(frame)][static_cast<size_t>(side)] =
                    data.points[static_cast<size_t>(frame) * kJoints + static_cast<size_t>(7 + side)];
        for (int side = 0; side < 2; ++side) {
            const size_t s = static_cast<size_t>(side);
            std::vector<bool> free(static_cast<size_t>(n));
            std::vector<double> raw(static_cast<size_t>(n));
            for (int frame = 0; frame < n; ++frame) {
                free[static_cast<size_t>(frame)] = !plan.active[static_cast<size_t>(frame)][s];
                raw[static_cast<size_t>(frame)] =
                    free[static_cast<size_t>(frame)]
                        ? clip(floor + 0.001 - lowest[static_cast<size_t>(frame) * 2 + s], 0.0, 0.08)
                        : 0.0;
            }
            for (const std::array<int, 2>& run : correction::intervals(free)) {
                const int count = run[1] - run[0];
                std::vector<double> widened, smooth;
                smoothing::maximum_filter1d(raw.data() + run[0], count, 5, widened);
                smoothing::gaussian_filter1d(widened.data(), count, 1.0, smooth);
                for (int index = 0; index < count; ++index) {
                    const double x = std::min(std::min((index + 1) / 4.0, (count - index) / 4.0), 1.0);
                    const double taper = x * x * (3.0 - 2.0 * x);
                    amount[static_cast<size_t>(run[0] + index)][s] =
                        std::max(raw[static_cast<size_t>(run[0] + index)], smooth[static_cast<size_t>(index)] * taper);
                }
            }
            for (int frame = 0; frame < n; ++frame) {
                const size_t f = static_cast<size_t>(frame);
                amount[f][s] = std::min(amount[f][s], 0.08);
                mask[f][s] = free[f] && amount[f][s] > 0.0002;
            }
        }
        bool any = false;
        for (int frame = 0; frame < n && !any; ++frame)
            any = mask[static_cast<size_t>(frame)][0] || mask[static_cast<size_t>(frame)][1];
        if (!any) break;
        for (int frame = 0; frame < n; ++frame)
            for (int side = 0; side < 2; ++side) {
                const size_t f = static_cast<size_t>(frame), s = static_cast<size_t>(side);
                if (!mask[f][s]) continue;
                goals[f][s][1] += amount[f][s];
                lifted[f][s] = true;
                maximum = std::max(maximum, amount[f][s]);
            }
        std::vector<Bool2> unreachable;
        data = two_bone(data, data.root, goals, mask, context, unreachable);
    }
}

// A bounded horizontal adjustment of the hips for feet that would otherwise be
// out of reach (`solver.py: reachable_root_xz`): projected into both legs' reach
// shells, smoothed, and projected again. Anchors and timings never move.
std::vector<Vec3> reachable_root_xz(const Pose& base, const std::vector<Vec3>& root,
                                    const std::vector<Pin2>& goals,
                                    const std::vector<Bool2>& planned, const Context& context,
                                    bool smooth) {
    const int n = base.frames;
    const double span = context.span;
    const double limit = 0.12 * span;
    std::vector<Vec3> delta(static_cast<size_t>(n));
    for (int frame = 0; frame < n; ++frame)
        delta[static_cast<size_t>(frame)] =
            sub(root[static_cast<size_t>(frame)], base.root[static_cast<size_t>(frame)]);
    const auto project_shell = [&](std::vector<Vec3>& d) {
        for (int iteration = 0; iteration < 32; ++iteration)
            for (int side = 0; side < 2; ++side) {
                const int a = kChains[side][0], b = kChains[side][1];
                const double u = context.u[side], v = context.v[side];
                for (int frame = 0; frame < n; ++frame) {
                    const size_t f = static_cast<size_t>(frame), s = static_cast<size_t>(side);
                    const Vec3* sp = context.source->points.data() + f * kJoints;
                    const double flex = std::acos(clip(
                        dot(unit(sub(sp[b], sp[a])), unit(sub(sp[kChains[side][2]], sp[b]))), -1.0, 1.0));
                    const double maximum_flex = std::min(flex + 5.0 * kPi / 180.0, 175.0 * kPi / 180.0);
                    const double minimum = std::sqrt(std::max(
                        u * u + v * v + 2.0 * u * v * std::cos(maximum_flex), 1e-10));
                    const double maximum = context.active[f][s] ? context.reach[f][s] : u + v - 1e-5;
                    const Vec3 hip = add(base.points[f * kJoints + static_cast<size_t>(a)], d[f]);
                    const Vec3 vec = sub(goals[f][s], hip);
                    const double distance = norm(vec);
                    const double correction =
                        (distance - clip(distance, minimum, maximum)) * (planned[f][s] ? 1.0 : 0.0);
                    d[f] = add(d[f], scaled(vec, correction / std::max(distance, 1e-9)));
                    const double planar = std::sqrt(d[f][0] * d[f][0] + d[f][2] * d[f][2]);
                    const double factor = std::min(1.0, limit / std::max(planar, 1e-9));
                    d[f][0] *= factor;
                    d[f][2] *= factor;
                    d[f][1] = clip(d[f][1], -0.2 * span, 0.2 * span);
                }
            }
    };
    const auto smooth_components = [&](const std::vector<Vec3>& in, double sigma, double truncate,
                                       std::vector<Vec3>& out) {
        out.assign(static_cast<size_t>(n), Vec3{0.0, 0.0, 0.0});
        std::vector<double> column(static_cast<size_t>(n)), filtered;
        for (int axis = 0; axis < 3; ++axis) {
            for (int frame = 0; frame < n; ++frame)
                column[static_cast<size_t>(frame)] = in[static_cast<size_t>(frame)][static_cast<size_t>(axis)];
            smoothing::gaussian_filter1d(column.data(), n, sigma, filtered, truncate);
            for (int frame = 0; frame < n; ++frame)
                out[static_cast<size_t>(frame)][static_cast<size_t>(axis)] = filtered[static_cast<size_t>(frame)];
        }
    };
    if (smooth) {
        const std::vector<Vec3> reference = delta;
        project_shell(delta);
        std::vector<double> support(static_cast<size_t>(n)), widened;
        for (int frame = 0; frame < n; ++frame)
            support[static_cast<size_t>(frame)] =
                (planned[static_cast<size_t>(frame)][0] || planned[static_cast<size_t>(frame)][1]) ? 1.0 : 0.0;
        smoothing::maximum_filter1d(support.data(), n, 31, widened);
        std::vector<Vec3> blurred, proposed(static_cast<size_t>(n));
        for (int iteration = 0; iteration < 8; ++iteration) {
            smooth_components(delta, 1.4, 3.0, blurred);
            for (int frame = 0; frame < n; ++frame) {
                const size_t f = static_cast<size_t>(frame);
                proposed[f] = add(scaled(reference[f], 0.1), scaled(blurred[f], 0.9));
                if (!(widened[f] > 0.0)) proposed[f] = reference[f];
            }
            delta = proposed;
            project_shell(delta);
        }
    } else {
        project_shell(delta);
        std::vector<Vec3> blurred;
        smooth_components(delta, 1.5, 3.0, blurred);
        delta = blurred;
        project_shell(delta);
        for (int frame = 0; frame < n; ++frame)
            if (!planned[static_cast<size_t>(frame)][0] && !planned[static_cast<size_t>(frame)][1]) {
                delta[static_cast<size_t>(frame)][0] = 0.0;
                delta[static_cast<size_t>(frame)][2] = 0.0;
            }
    }
    std::vector<Vec3> out(static_cast<size_t>(n));
    for (int frame = 0; frame < n; ++frame)
        out[static_cast<size_t>(frame)] = add(base.root[static_cast<size_t>(frame)], delta[static_cast<size_t>(frame)]);
    return out;
}

// The weighted sole pin of one frame's foot, its height the lowest skin.
Vec3 pin_of(const Mat3* world, const Vec3* points, const std::vector<Vec3>& rest, int side,
            const Geometry& geometry, double weight) {
    FootSample sample;
    skin_foot(world, points, rest, side, geometry.feet[static_cast<size_t>(side)], sample);
    Vec3 pin = add(scaled(sample.heel, 1.0 - weight), scaled(sample.toe, weight));
    pin[1] = sample.lowest;
    return pin;
}

// A small numerical refinement on each planted frame so the pin lands on its
// target within a tenth of a millimetre where the leg can reach it
// (`solver.py: polish_feet`). The frozen frame is its own source for the pole
// prior, as the reference's wrapper makes it inside the polish.
double polish_feet(Pose& data, const Context& context, const Geometry& geometry, const Plan& plan,
                   int& polished) {
    const int n = data.frames;
    double largest = 0.0;
    polished = 0;
    for (int side = 0; side < 2; ++side) {
        const int a = kChains[side][0], b = kChains[side][1];
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame), s = static_cast<size_t>(side);
            if (!plan.active[f][s]) continue;
            const double weight = plan.weights[f][s];
            Mat3* world = data.world.data() + f * kJoints;
            const Mat3 initial[2] = {world[a], world[b]};
            const Vec3 target = plan.goals[f][s];
            const double eps = 1e-5;
            // Solves this frame's leg for an ankle goal and skins the pin it
            // produces; the candidate frames are handed back for the best step.
            const auto evaluate = [&](const Vec3& at, Mat3* candidate_out, Vec3& pin) {
                Mat3 candidate[kJoints];
                std::copy(world, world + kJoints, candidate);
                Vec3 points[kJoints];
                forward_frame(candidate, data.root[f], *context.rest, points);
                const LegSolution solved = solve_leg(
                    candidate, points, &context.u[s], &context.v[s], side, at, context.active[f][s],
                    context.reach[f][s], candidate[a], candidate[0]);
                if (!solved.solved) return false;
                candidate[a] = solved.hip;
                candidate[b] = solved.knee;
                forward_frame(candidate, data.root[f], *context.rest, points);
                pin = pin_of(candidate, points, *context.rest, side, geometry, weight);
                if (candidate_out != nullptr) std::copy(candidate, candidate + kJoints, candidate_out);
                return true;
            };
            Mat3 best_world[kJoints];
            Vec3 pin;
            if (!evaluate(data.points[f * kJoints + static_cast<size_t>(7 + side)], best_world, pin))
                continue;
            double best_error = norm(sub(target, pin));
            if (best_error < 0.0003) continue;
            ++polished;
            Vec3 x = data.points[f * kJoints + static_cast<size_t>(7 + side)];
            for (int iteration = 0; iteration < 5; ++iteration) {
                Mat3 trial[kJoints];
                if (!evaluate(x, trial, pin)) break;
                const Vec3 residual = sub(target, pin);
                if (norm(residual) < best_error) {
                    std::copy(trial, trial + kJoints, best_world);
                    best_error = norm(residual);
                }
                if (best_error < 0.00015) break;
                Mat3 jacobian{};
                for (int column = 0; column < 3; ++column) {
                    Vec3 plus_pin, minus_pin;
                    Vec3 probe = x;
                    probe[static_cast<size_t>(column)] += eps;
                    if (!evaluate(probe, nullptr, plus_pin)) break;
                    probe[static_cast<size_t>(column)] -= 2.0 * eps;
                    if (!evaluate(probe, nullptr, minus_pin)) break;
                    for (int row = 0; row < 3; ++row)
                        jacobian[static_cast<size_t>(row * 3 + column)] =
                            (plus_pin[static_cast<size_t>(row)] - minus_pin[static_cast<size_t>(row)]) /
                            (2.0 * eps);
                }
                // J step = residual, by Gaussian elimination with pivoting.
                double augmented[3][4];
                for (int row = 0; row < 3; ++row) {
                    for (int column = 0; column < 3; ++column)
                        augmented[row][column] = jacobian[static_cast<size_t>(row * 3 + column)];
                    augmented[row][3] = residual[static_cast<size_t>(row)];
                }
                Vec3 delta{0.0, 0.0, 0.0};
                bool singular = false;
                for (int pivot = 0; pivot < 3 && !singular; ++pivot) {
                    int best_row = pivot;
                    for (int row = pivot + 1; row < 3; ++row)
                        if (std::fabs(augmented[row][pivot]) > std::fabs(augmented[best_row][pivot]))
                            best_row = row;
                    if (std::fabs(augmented[best_row][pivot]) < 1e-12) {
                        singular = true;
                        break;
                    }
                    std::swap(augmented[pivot], augmented[best_row]);
                    for (int row = pivot + 1; row < 3; ++row) {
                        const double factor = augmented[row][pivot] / augmented[pivot][pivot];
                        for (int column = pivot; column < 4; ++column)
                            augmented[row][column] -= factor * augmented[pivot][column];
                    }
                }
                if (singular) break;
                for (int row = 2; row >= 0; --row) {
                    double sum = augmented[row][3];
                    for (int column = row + 1; column < 3; ++column)
                        sum -= augmented[row][column] * delta[static_cast<size_t>(column)];
                    delta[static_cast<size_t>(row)] = sum / augmented[row][row];
                }
                const double size = norm(delta);
                if (size > 0.015) delta = scaled(delta, 0.015 / size);
                x = add(x, delta);
            }
            std::copy(best_world, best_world + kJoints, world);
            Vec3 points[kJoints];
            forward_frame(world, data.root[f], *context.rest, points);
            for (int joint = 0; joint < kJoints; ++joint)
                data.points[f * kJoints + static_cast<size_t>(joint)] = points[joint];
            for (int part = 0; part < 2; ++part) {
                const int joint = part == 0 ? a : b;
                largest = std::max(largest, norm(rotvec_from_matrix(multiply(
                                      transpose(initial[static_cast<size_t>(part)]), world[joint]))));
            }
        }
    }
    return largest;
}

}  // namespace

void forward_kinematics(Pose& pose, const std::vector<Vec3>& rest) {
    pose.points.assign(static_cast<size_t>(pose.frames) * kJoints, Vec3{0.0, 0.0, 0.0});
    for (int frame = 0; frame < pose.frames; ++frame)
        forward_frame(pose.world.data() + static_cast<size_t>(frame) * kJoints,
                      pose.root[static_cast<size_t>(frame)], rest,
                      pose.points.data() + static_cast<size_t>(frame) * kJoints);
}

bool solve(const Pose& base_full, const std::vector<Vec3>& rest, const Geometry& geometry,
           const Source& source_full, const std::vector<Contact>& contacts,
           const Settings& settings, Pose& out_full, Report& report) {
    const auto started = std::chrono::steady_clock::now();
    report = Report{};
    out_full = base_full;
    if (!geometry.valid) {
        report.reason = "the character has no skinned feet";
        return true;
    }
    const int first = std::max(0, std::min(settings.first_frame, base_full.frames));
    const int n = base_full.frames - first;
    if (n < 2) {
        report.reason = "fewer than two motion frames";
        return true;
    }
    for (const int joint : {1, 2, 4, 5, 7, 8})
        if (static_cast<int>(rest.size()) <= joint) {
            report.reason = "the map names no leg";
            return false;
        }
    for (const auto& pair : {std::array<int, 2>{1, 4}, {4, 7}, {2, 5}, {5, 8}})
        if (!(norm(sub(rest[static_cast<size_t>(pair[1])], rest[static_cast<size_t>(pair[0])])) > 1e-6)) {
            report.reason = "a leg bone has no length";
            return false;
        }
    // The solve runs on the motion frames; a prefix in front of them is copied
    // through untouched.
    Pose base;
    base.frames = n;
    base.root.assign(base_full.root.begin() + first, base_full.root.begin() + first + n);
    base.world.assign(base_full.world.begin() + static_cast<size_t>(first) * kJoints,
                      base_full.world.begin() + static_cast<size_t>(first + n) * kJoints);
    forward_kinematics(base, rest);
    Source source;
    source.floor = source_full.floor;
    source.world.assign(source_full.world.begin() + static_cast<size_t>(first) * kJoints,
                        source_full.world.begin() + static_cast<size_t>(first + n) * kJoints);
    source.points.assign(source_full.points.begin() + static_cast<size_t>(first) * kJoints,
                         source_full.points.begin() + static_cast<size_t>(first + n) * kJoints);
    if (static_cast<int>(source.world.size()) != n * kJoints ||
        static_cast<int>(source.points.size()) != n * kJoints) {
        report.reason = "the source take does not match the motion";
        return false;
    }
    Context context;
    context.rest = &rest;
    context.source = &source;
    context.fps = settings.fps > 0.0 ? settings.fps : 30.0;
    context.debug = settings.debug;
    context.active.assign(static_cast<size_t>(n), {false, false});
    std::vector<Vec2> level(static_cast<size_t>(n), {0.0, 0.0});
    for (const Contact& contact : contacts) {
        const int foot = contact.foot == 1 ? 1 : 0;
        const int start = std::max(0, contact.start - first);
        const int end = std::min(n, contact.end - first);
        if (end <= start) continue;
        ++report.segments;
        const double height = (contact.anchor[1] - source.floor) * settings.scale;
        for (int frame = start; frame < end; ++frame) {
            context.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] = true;
            level[static_cast<size_t>(frame)][static_cast<size_t>(foot)] = height;
        }
    }
    bool any = false;
    for (int frame = 0; frame < n && !any; ++frame)
        any = context.active[static_cast<size_t>(frame)][0] || context.active[static_cast<size_t>(frame)][1];
    if (!any) {
        report.reason = "no contact segments in the motion";
        return true;
    }
    double low = std::numeric_limits<double>::infinity(), high = -std::numeric_limits<double>::infinity();
    for (int joint = 0; joint < kJoints; ++joint) {
        low = std::min(low, rest[static_cast<size_t>(joint)][1]);
        high = std::max(high, rest[static_cast<size_t>(joint)][1]);
    }
    context.span = high - low;
    for (int side = 0; side < 2; ++side) {
        context.u[side] = norm(sub(rest[static_cast<size_t>(kChains[side][1])], rest[static_cast<size_t>(kChains[side][0])]));
        context.v[side] = norm(sub(rest[static_cast<size_t>(kChains[side][2])], rest[static_cast<size_t>(kChains[side][1])]));
    }
    // The safe reach of each leg per frame: the transfer's own knee angle, less
    // six degrees and at most thirty, so a lock never has to straighten a leg.
    context.reach.assign(static_cast<size_t>(n), {0.0, 0.0});
    for (int side = 0; side < 2; ++side) {
        const int a = kChains[side][0], b = kChains[side][1], c = kChains[side][2];
        const double u = context.u[side], v = context.v[side];
        for (int frame = 0; frame < n; ++frame) {
            const Vec3* p = base.points.data() + static_cast<size_t>(frame) * kJoints;
            const double flex = std::acos(clip(
                dot(unit(sub(p[b], p[a])), unit(sub(p[c], p[b]))), -1.0, 1.0));
            const double minimum_flex = std::min(30.0 * kPi / 180.0, std::max(flex - 6.0 * kPi / 180.0, 0.0));
            context.reach[static_cast<size_t>(frame)][static_cast<size_t>(side)] =
                std::sqrt(std::max(u * u + v * v + 2.0 * u * v * std::cos(minimum_flex), 1e-12)) - 1e-6;
        }
    }
    // The take's floor: where the lower sole sits at the lowest stances, as the
    // correction finds the source's.
    std::vector<Vec3> probes;
    std::vector<double> lowest;
    sample_pose(base, geometry, rest, probes, lowest);
    std::vector<double> heights;
    for (int frame = 0; frame < n; ++frame)
        for (int side = 0; side < 2; ++side) {
            if (!context.active[static_cast<size_t>(frame)][static_cast<size_t>(side)]) continue;
            const size_t at = static_cast<size_t>(frame) * 4 + static_cast<size_t>(side) * 2;
            heights.push_back(std::min(probes[at][1], probes[at + 1][1]));
        }
    const double floor = quantile(heights, 0.05);
    report.floor = floor;
    for (int frame = 0; frame < n; ++frame)
        for (int side = 0; side < 2; ++side)
            report.planted[side] += context.active[static_cast<size_t>(frame)][static_cast<size_t>(side)] ? 1 : 0;
    Plan plan;
    plan.active = context.active;
    setup_targets(base, geometry, rest, context, level, floor, plan);
    if (settings.debug) {
        std::printf("foot-lock debug: floor %.4f span %.3f legs %.3f/%.3f %.3f/%.3f scale %.4f\n", floor,
                    context.span, context.u[0], context.v[0], context.u[1], context.v[1], settings.scale);
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            std::printf("  f%02d act %d%d root %.3f %.3f %.3f | L ankle %.3f %.3f %.3f support %.3f %.3f %.3f goal %.3f %.3f %.3f reach %.3f | R ankle %.3f %.3f %.3f goal %.3f %.3f %.3f reach %.3f\n",
                        frame, plan.active[f][0] ? 1 : 0, plan.active[f][1] ? 1 : 0,
                        base.root[f][0], base.root[f][1], base.root[f][2],
                        base.points[f * kJoints + 7][0], base.points[f * kJoints + 7][1], base.points[f * kJoints + 7][2],
                        plan.support[f][0][0], plan.support[f][0][1], plan.support[f][0][2],
                        plan.goals[f][0][0], plan.goals[f][0][1], plan.goals[f][0][2], context.reach[f][0],
                        base.points[f * kJoints + 8][0], base.points[f * kJoints + 8][1], base.points[f * kJoints + 8][2],
                        plan.goals[f][1][0], plan.goals[f][1][1], plan.goals[f][1][2], context.reach[f][1]);
        }
    }
    // The reference's `refine`: alternate the root plan, the reach projection and
    // the leg solve until the pins stop improving.
    Pose current = base;
    std::vector<Bool2> unreachable;
    double best_error = std::numeric_limits<double>::infinity();
    int stale = 0;
    int iterations = 0;
    Pose best = base;
    std::vector<Bool2> best_unreachable;
    std::vector<double> root_shift_max(static_cast<size_t>(n), 0.0);
    for (int iteration = 0; iteration < 20; ++iteration) {
        iterations = iteration + 1;
        std::vector<Pin2> pin;
        eval_pins(current, geometry, rest, plan, pin);
        const double gain = iteration == 0 ? 1.0 : 0.6;
        std::vector<Pin2> goals(static_cast<size_t>(n));
        for (int frame = 0; frame < n; ++frame)
            for (int side = 0; side < 2; ++side) {
                const size_t f = static_cast<size_t>(frame), s = static_cast<size_t>(side);
                const Vec3 ankle = current.points[f * kJoints + static_cast<size_t>(7 + side)];
                goals[f][s] = add(ankle, scaled(sub(plan.goals[f][s], pin[f][s]), gain));
            }
        const RootShift shift = root_plan(base, goals, plan.planned, context);
        std::vector<Vec3> root = base.root;
        for (int frame = 0; frame < n; ++frame) {
            root[static_cast<size_t>(frame)][1] += shift.shift[static_cast<size_t>(frame)];
            root_shift_max[static_cast<size_t>(frame)] = shift.maximum;
        }
        report.root_iterations = shift.evaluations;
        report.root_conflicting_frames = shift.conflicting;
        // Pose-aware: a standing body keeps the legacy projection, a crouching or
        // airborne one the smoothed stance one.
        const std::vector<Vec3> legacy = reachable_root_xz(base, root, goals, plan.planned, context, false);
        const std::vector<Vec3> smooth = reachable_root_xz(base, root, goals, plan.active, context, true);
        const double legs = 0.5 * (context.u[0] + context.v[0] + context.u[1] + context.v[1]);
        const double source_legs = legs / std::max(settings.scale, 1e-9);
        std::vector<double> blend(static_cast<size_t>(n));
        for (int frame = 0; frame < n; ++frame) {
            const double x = clip(
                ((source.points[static_cast<size_t>(frame) * kJoints][1] - source.floor) / source_legs - 0.6) / 0.25,
                0.0, 1.0);
            blend[static_cast<size_t>(frame)] = x * x * (3.0 - 2.0 * x);
        }
        std::vector<double> blurred;
        smoothing::gaussian_filter1d(blend.data(), n, 1.0, blurred, 3.0);
        for (int frame = 0; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            root[f] = add(scaled(legacy[f], 1.0 - blurred[f]), scaled(smooth[f], blurred[f]));
        }
        if (settings.debug) {
            double legacy_max = 0.0, smooth_max = 0.0, goal_max = 0.0, root_max = 0.0;
            for (int frame = 0; frame < n; ++frame) {
                const size_t f = static_cast<size_t>(frame);
                legacy_max = std::max(legacy_max, norm(sub(legacy[f], base.root[f])));
                smooth_max = std::max(smooth_max, norm(sub(smooth[f], base.root[f])));
                root_max = std::max(root_max, norm(sub(root[f], base.root[f])));
                for (int side = 0; side < 2; ++side)
                    goal_max = std::max(goal_max, norm(sub(goals[f][static_cast<size_t>(side)],
                                                           base.points[f * kJoints + static_cast<size_t>(7 + side)])));
            }
            std::printf("foot-lock debug:   roots legacy %.3f smooth %.3f blended %.3f m (y shift evals %d); goals up to %.3f m from the ankles\n",
                        legacy_max, smooth_max, root_max, shift.evaluations, goal_max);
        }
        std::vector<Bool2> solve_mask = plan.planned;
        for (int frame = 0; frame < n; ++frame) {
            solve_mask[static_cast<size_t>(frame)][0] = plan.active[static_cast<size_t>(frame)][0];
            solve_mask[static_cast<size_t>(frame)][1] = plan.active[static_cast<size_t>(frame)][1];
        }
        current = two_bone(base, root, goals, solve_mask, context, unreachable);
        if (settings.debug) {
            const auto farthest = [&](const Pose& pose) {
                double hips = 0.0, ankles = 0.0;
                for (int frame = 0; frame < n; ++frame) {
                    const size_t f = static_cast<size_t>(frame);
                    hips = std::max(hips, norm(sub(pose.root[f], base.root[f])));
                    for (int side = 0; side < 2; ++side)
                        ankles = std::max(ankles, norm(sub(pose.points[f * kJoints + static_cast<size_t>(7 + side)],
                                                            base.points[f * kJoints + static_cast<size_t>(7 + side)])));
                }
                return std::pair<double, double>{hips, ankles};
            };
            const std::pair<double, double> step = farthest(current);
            std::printf("foot-lock debug:   after two_bone hips %.3f m ankles %.3f m\n", step.first,
                        step.second);
        }
        release_to_fk(current, base, plan.active, context);
        std::vector<Bool2> lifted;
        double lift = 0.0;
        free_clearance(current, context, geometry, plan, floor, lifted, lift);
        eval_pins(current, geometry, rest, plan, pin);
        double error = 0.0;
        for (int frame = 0; frame < n; ++frame)
            for (int side = 0; side < 2; ++side) {
                if (!plan.active[static_cast<size_t>(frame)][static_cast<size_t>(side)]) continue;
                error = std::max(error, norm(sub(pin[static_cast<size_t>(frame)][static_cast<size_t>(side)],
                                               plan.goals[static_cast<size_t>(frame)][static_cast<size_t>(side)])));
            }
        const bool significant = std::isfinite(best_error)
                                     ? error < best_error - std::max(1e-5, best_error * 0.01)
                                     : true;
        if (error < best_error) {
            best_error = error;
            best = current;
            best_unreachable = unreachable;
        }
        stale = significant ? 0 : stale + 1;
        if (settings.debug) {
            double moved = 0.0;
            for (int frame = 0; frame < n; ++frame)
                moved = std::max(moved, norm(sub(current.root[static_cast<size_t>(frame)],
                                                 base.root[static_cast<size_t>(frame)])));
            std::printf("foot-lock debug: iteration %d error %.4f m hips moved %.3f m root_shift max %.3f conflicting %d\n",
                        iteration + 1, error, moved, shift.maximum, shift.conflicting);
        }
        if (error < 0.0005) break;
        if (stale >= 3 && iteration >= 3) break;
    }
    current = best;
    unreachable = best_unreachable;
    int polished = 0;
    const double polish_rotation = polish_feet(current, context, geometry, plan, polished);
    // Measurements: the sole material's XZ speed across each planted edge, before
    // and after, per foot, and the worst move any ankle makes between two frames.
    std::vector<Vec3> after;
    std::vector<double> after_lowest;
    sample_pose(current, geometry, rest, after, after_lowest);
    const auto slip_of = [&](const std::vector<Vec3>& samples, int side) {
        double maximum = 0.0;
        for (int frame = 1; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame), s = static_cast<size_t>(side);
            if (!plan.active[f][s] || !plan.active[f - 1][s]) continue;
            const double weight = 0.5 * (plan.weights[f][s] + plan.weights[f - 1][s]);
            const Vec3 first = sub(samples[f * 4 + s * 2], samples[(f - 1) * 4 + s * 2]);
            const Vec3 second = sub(samples[f * 4 + s * 2 + 1], samples[(f - 1) * 4 + s * 2 + 1]);
            const double dx = first[0] * (1.0 - weight) + second[0] * weight;
            const double dz = first[2] * (1.0 - weight) + second[2] * weight;
            maximum = std::max(maximum, std::sqrt(dx * dx + dz * dz) * context.fps);
        }
        return maximum;
    };
    for (int side = 0; side < 2; ++side) {
        report.slide_before_mps[side] = slip_of(probes, side);
        report.slide_after_mps[side] = slip_of(after, side);
        report.slide_before_cm[side] = report.slide_before_mps[side] / context.fps * 100.0;
        report.slide_after_cm[side] = report.slide_after_mps[side] / context.fps * 100.0;
        for (int frame = 1; frame < n; ++frame) {
            const size_t f = static_cast<size_t>(frame);
            const Vec3 before_step = sub(base.points[f * kJoints + static_cast<size_t>(7 + side)],
                                         base.points[(f - 1) * kJoints + static_cast<size_t>(7 + side)]);
            const Vec3 after_step = sub(current.points[f * kJoints + static_cast<size_t>(7 + side)],
                                        current.points[(f - 1) * kJoints + static_cast<size_t>(7 + side)]);
            report.worst_step_before_cm = std::max(report.worst_step_before_cm,
                                                   std::sqrt(before_step[0] * before_step[0] + before_step[2] * before_step[2]) * 100.0);
            report.worst_step_after_cm = std::max(report.worst_step_after_cm,
                                                  std::sqrt(after_step[0] * after_step[0] + after_step[2] * after_step[2]) * 100.0);
        }
    }
    for (int frame = 0; frame < n; ++frame) {
        const size_t f = static_cast<size_t>(frame);
        for (int side = 0; side < 2; ++side) {
            if (!plan.active[f][static_cast<size_t>(side)]) continue;
            const int a = kChains[side][0], b = kChains[side][1], c = kChains[side][2];
            for (const auto& segment : {std::array<int, 2>{a, b}, std::array<int, 2>{b, c}}) {
                const Vec3* sp = source.points.data() + f * kJoints;
                const Vec3* tp = current.points.data() + f * kJoints;
                const double cosine = dot(unit(sub(sp[segment[1]], sp[segment[0]])),
                                          unit(sub(tp[segment[1]], tp[segment[0]])));
                report.planted_direction_deg =
                    std::max(report.planted_direction_deg,
                             std::acos(clip(cosine, -1.0, 1.0)) * 180.0 / kPi);
            }
        }
    }
    for (int frame = 0; frame < n; ++frame) {
        const size_t f = static_cast<size_t>(frame);
        report.root_shift_max_cm = std::max(report.root_shift_max_cm, norm(sub(current.root[f], base.root[f])) * 100.0);
        for (int side = 0; side < 2; ++side)
            report.unreachable[side] += unreachable[f][static_cast<size_t>(side)] ? 1 : 0;
    }
    report.iterations = iterations;
    report.contact_error_max_mm = std::isfinite(best_error) ? best_error * 1000.0 : 0.0;
    report.solved = true;
    out_full = base_full;
    std::copy(current.root.begin(), current.root.end(), out_full.root.begin() + first);
    std::copy(current.world.begin(), current.world.end(),
              out_full.world.begin() + static_cast<size_t>(first) * kJoints);
    forward_kinematics(out_full, rest);
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return true;
}

}  // namespace retarget_foot
