#include "surface_roll.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "export_bvh.h"
#include "mixamo.h"
#include "smoothing.h"

namespace surface_roll {
namespace {

using mixamo::add;
using mixamo::cross;
using mixamo::dot;
using mixamo::length;
using mixamo::multiply;
using mixamo::rotate;
using mixamo::scaled;
using mixamo::subtract;
using mixamo::transpose;

constexpr int kJoints = 52;
constexpr double kDegrees = 3.14159265358979323846 / 180.0;
constexpr double kFiveDegrees = 5.0 * kDegrees;

// The reference normalises with a 1e-12 floor and no fallback axis, so a
// degenerate projection collapses to zero rather than to a default direction.
std::array<double, 3> normalize(const std::array<double, 3>& vector) {
    const double size = std::max(length(vector), 1e-12);
    return {vector[0] / size, vector[1] / size, vector[2] / size};
}

double smooth_step(double value, double low, double high) {
    const double t = std::min(1.0, std::max(0.0, (value - low) / (high - low)));
    return t * t * (3.0 - 2.0 * t);
}

std::array<double, 3> clean(const std::array<double, 3>& vector) {
    return {std::isfinite(vector[0]) ? vector[0] : 0.0, std::isfinite(vector[1]) ? vector[1] : 0.0,
            std::isfinite(vector[2]) ? vector[2] : 0.0};
}

// Column `index` of a row-major 3x3, as a vector.
std::array<double, 3> column(const double* matrix, int index) {
    return {matrix[index], matrix[3 + index], matrix[6 + index]};
}

const double* frame_at(const std::vector<double>& world, int frame, int joint) {
    return world.data() + (static_cast<size_t>(frame) * kJoints + static_cast<size_t>(joint)) * 9;
}

const std::array<double, 3>* points_at(const std::vector<std::array<double, 3>>& points,
                                       int frame) {
    return points.data() + static_cast<size_t>(frame) * kJoints;
}

// One constrained one-angle Wahba estimate around a fixed outgoing shaft.
struct Evidence {
    std::vector<double> cosine;
    std::vector<double> tangent;
    std::vector<double> strength;
    std::vector<double> side;
    std::vector<double> agreement;
};

Evidence measure(const std::vector<std::array<double, 3>>& axis,
                 const std::vector<std::array<double, 3>>& hx,
                 const std::vector<std::array<double, 3>>& hz,
                 const std::vector<std::array<double, 3>>& front,
                 const std::vector<std::array<double, 3>>& side, int frames) {
    Evidence out;
    out.cosine.assign(static_cast<size_t>(frames), 0.0);
    out.tangent.assign(static_cast<size_t>(frames), 0.0);
    out.strength.assign(static_cast<size_t>(frames), 0.0);
    out.side.assign(static_cast<size_t>(frames), 0.0);
    out.agreement.assign(static_cast<size_t>(frames), 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t index = static_cast<size_t>(frame);
        const std::array<double, 3>& y = axis[index];
        const std::array<double, 3> f = clean(front[index]);
        const std::array<double, 3> s = clean(side[index]);
        const std::array<double, 3> fp = subtract(f, scaled(y, dot(f, y)));
        const std::array<double, 3> sp = subtract(s, scaled(y, dot(s, y)));
        const double front_norm = length(fp);
        const double side_norm = length(sp);
        const double agreement = dot(normalize(fp), normalize(cross(sp, y)));
        // A folded joint's skin points along the shaft; fade the front then.
        const double front_weight = front_norm * smooth_step(agreement, -0.1, 0.5);
        const double side_weight = side_norm;
        out.cosine[index] =
            front_weight * dot(hz[index], fp) + side_weight * dot(hx[index], sp);
        out.tangent[index] = front_weight * dot(y, cross(hz[index], fp)) +
                             side_weight * dot(y, cross(hx[index], sp));
        out.strength[index] = front_weight * front_norm + side_weight * side_norm;
        out.side[index] = side_norm;
        out.agreement[index] = agreement;
    }
    return out;
}

// The shared outgoing normal for both segments of one limb: weighted between the
// calibrated prior and the measured bend plane, then filtered and re-anchored.
void common_axis(const std::vector<std::array<double, 3>>& points,
                 const std::vector<std::array<double, 3>>& prior, int frames, double fps,
                 std::vector<std::array<double, 3>>& target) {
    target.assign(static_cast<size_t>(frames) * 8, std::array<double, 3>{0.0, 0.0, 0.0});
    const double sigma = std::max(0.5, fps * 0.1);
    for (int k = 0; k < 4; ++k) {
        const Limb& limb = limbs()[static_cast<size_t>(k)];
        std::vector<double> raw(static_cast<size_t>(frames), 0.0);
        std::vector<double> bends(static_cast<size_t>(frames), 0.0);
        std::vector<double> agreements(static_cast<size_t>(frames), 0.0);
        std::vector<std::array<double, 3>> upper(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> lower(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> prior_x(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            const size_t index = static_cast<size_t>(frame);
            const std::array<double, 3>* p = points_at(points, frame);
            upper[index] = normalize(subtract(p[limb.middle], p[limb.upper]));
            lower[index] = normalize(subtract(p[limb.end], p[limb.middle]));
            prior_x[index] =
                normalize(cross(upper[index], prior[static_cast<size_t>(frame) * 8 + k * 2]));
            const std::array<double, 3> bend_cross = cross(upper[index], lower[index]);
            bends[index] = std::atan2(length(bend_cross), dot(upper[index], lower[index])) / kDegrees;
            // The knee and elbow planes face opposite ways for a given bend sign.
            const std::array<double, 3> normal =
                k < 2 ? scaled(normalize(bend_cross), -1.0) : normalize(bend_cross);
            agreements[index] = dot(prior_x[index], normal);
            const double discrepancy =
                std::acos(std::min(1.0, std::max(-1.0, agreements[index]))) / kDegrees;
            const double observable = smooth_step(bends[index], 35.0, 95.0) *
                                      (1.0 - smooth_step(bends[index], 160.0, 175.0)) *
                                      smooth_step(agreements[index], -0.2, 0.3);
            const double confidence = std::exp(
                -(discrepancy / 45.0) * (discrepancy / 45.0) *
                (1.0 - smooth_step(bends[index], 70.0, 110.0)));
            const double weight = observable * confidence;
            const std::array<double, 3> common = normalize(
                add(scaled(prior_x[index], 1.0 - weight), scaled(normal, weight)));
            raw[index] =
                std::atan2(dot(upper[index], cross(prior_x[index], common)),
                           dot(prior_x[index], common));
        }
        std::vector<double> sine(static_cast<size_t>(frames));
        std::vector<double> cosine(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            sine[static_cast<size_t>(frame)] = std::sin(raw[static_cast<size_t>(frame)]);
            cosine[static_cast<size_t>(frame)] = std::cos(raw[static_cast<size_t>(frame)]);
        }
        std::vector<double> filtered_sine, filtered_cosine;
        smoothing::gaussian_filter1d(sine.data(), frames, sigma, filtered_sine, 3.0);
        smoothing::gaussian_filter1d(cosine.data(), frames, sigma, filtered_cosine, 3.0);
        for (int frame = 0; frame < frames; ++frame) {
            const size_t index = static_cast<size_t>(frame);
            const double bend = bends[index];
            const double agreement = agreements[index];
            const double filtered = std::atan2(filtered_sine[index], filtered_cosine[index]);
            const double strong = smooth_step(bend, 70.0, 110.0) *
                                  (1.0 - smooth_step(bend, 160.0, 175.0)) *
                                  smooth_step(agreement, -0.2, 0.3);
            double turn = filtered + strong * std::atan2(std::sin(raw[index] - filtered),
                                                         std::cos(raw[index] - filtered));
            turn *= smooth_step(bend, 25.0, 40.0);
            const std::array<double, 3> common =
                add(scaled(prior_x[index], std::cos(turn)),
                    scaled(cross(upper[index], prior_x[index]), std::sin(turn)));
            const std::array<double, 3> axes[2] = {upper[index], lower[index]};
            for (int segment = 0; segment < 2; ++segment) {
                const std::array<double, 3>& axis = axes[segment];
                std::array<double, 3> x = subtract(common, scaled(axis, dot(common, axis)));
                const double norm = length(x);
                const std::array<double, 3> fallback = normalize(cross(
                    axis, prior[index * 8 + static_cast<size_t>(k) * 2 + static_cast<size_t>(segment)]));
                const std::array<double, 3> candidate = normalize(x);
                const double theta =
                    std::atan2(dot(axis, cross(fallback, candidate)), dot(fallback, candidate)) *
                    smooth_step(norm, 0.02, 0.2);
                x = add(scaled(fallback, std::cos(theta)),
                        scaled(cross(axis, fallback), std::sin(theta)));
                target[index * 8 + static_cast<size_t>(k) * 2 + static_cast<size_t>(segment)] =
                    normalize(cross(x, axis));
            }
        }
    }
}

}  // namespace

const std::vector<Limb>& limbs() {
    static const std::vector<Limb> entries{{1, 4, 7}, {2, 5, 8}, {16, 18, 20}, {17, 19, 21}};
    return entries;
}

bool confidence_solve(const std::vector<std::array<double, 3>>& points,
                      const std::vector<double>& world,
                      const std::vector<std::array<double, 3>>& rest,
                      const std::vector<std::array<double, 3>>& endpoints, int frames, double fps,
                      std::vector<double>& out, std::string& error) {
    if (frames <= 0 || static_cast<int>(points.size()) != frames * kJoints ||
        static_cast<int>(world.size()) != frames * kJoints * 9 ||
        static_cast<int>(rest.size()) != kJoints ||
        static_cast<int>(endpoints.size()) != frames * 32) {
        error = "surface roll inputs do not match the frame count";
        return false;
    }
    // front/back and side are measured for the limbs, then across the torso.
    std::vector<std::array<double, 3>> front(static_cast<size_t>(frames) * 4);
    std::vector<std::array<double, 3>> side(static_cast<size_t>(frames) * 4);
    std::vector<std::array<double, 3>> upper_front(static_cast<size_t>(frames) * 4);
    std::vector<std::array<double, 3>> upper_side(static_cast<size_t>(frames) * 4);
    for (int frame = 0; frame < frames; ++frame) {
        const std::array<double, 3>* samples =
            endpoints.data() + static_cast<size_t>(frame) * 32;
        for (int patch = 0; patch < 4; ++patch) {
            const size_t index = static_cast<size_t>(frame) * 4 + static_cast<size_t>(patch);
            front[index] = normalize(subtract(samples[patch * 4], samples[patch * 4 + 1]));
            side[index] = normalize(subtract(samples[patch * 4 + 2], samples[patch * 4 + 3]));
            upper_front[index] = normalize(
                subtract(samples[16 + patch * 4], samples[16 + patch * 4 + 1]));
            upper_side[index] = normalize(
                subtract(samples[16 + patch * 4 + 2], samples[16 + patch * 4 + 3]));
        }
    }

    out = world;
    std::vector<std::array<double, 3>> prior_targets(static_cast<size_t>(frames) * 8);
    std::vector<std::array<double, 3>> axis(static_cast<size_t>(frames));
    std::vector<std::array<double, 3>> hx(static_cast<size_t>(frames));
    std::vector<std::array<double, 3>> hz(static_cast<size_t>(frames));
    std::vector<std::array<double, 3>> surfaces(static_cast<size_t>(frames));
    std::vector<std::array<double, 3>> front_skin(static_cast<size_t>(frames));
    std::vector<std::array<double, 3>> shared_front(static_cast<size_t>(frames));
    std::vector<std::array<double, 3>> shared_side(static_cast<size_t>(frames));
    for (int k = 0; k < 4; ++k) {
        const Limb& limb = limbs()[static_cast<size_t>(k)];
        std::vector<std::array<double, 3>> upper(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> lower(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            const std::array<double, 3>* p = points_at(points, frame);
            upper[static_cast<size_t>(frame)] =
                normalize(subtract(p[limb.middle], p[limb.upper]));
            lower[static_cast<size_t>(frame)] =
                normalize(subtract(p[limb.end], p[limb.middle]));
        }
        for (int segment = 0; segment < 2; ++segment) {
            const int base = segment == 0 ? limb.upper : limb.middle;
            const int child = segment == 0 ? limb.middle : limb.end;
            double local_frame[9];
            export_bvh::reference_frame(
                subtract(rest[static_cast<size_t>(child)], rest[static_cast<size_t>(base)]),
                local_frame);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                const std::array<double, 3>* p = points_at(points, frame);
                axis[index] = normalize(subtract(p[child], p[base]));
                hx[index] = rotate(frame_at(world, frame, base), column(local_frame, 0));
                hz[index] = rotate(frame_at(world, frame, base), column(local_frame, 2));
                surfaces[index] = side[index * 4 + static_cast<size_t>(k)];
                front_skin[index] = front[index * 4 + static_cast<size_t>(k)];
                shared_front[index] = upper_front[index * 4 + static_cast<size_t>(k)];
                shared_side[index] = upper_side[index * 4 + static_cast<size_t>(k)];
                if (base == limb.middle) {
                    const std::array<double, 3> bend_cross = cross(upper[index], lower[index]);
                    const double bend_cosine = dot(upper[index], lower[index]);
                    const double divisor = std::max(1.0 + bend_cosine, 1e-6);
                    // Transport the torso-fixed directions through the measured bend.
                    auto transport = [&](const std::array<double, 3>& vector) {
                        return add(add(vector, cross(bend_cross, vector)),
                                   scaled(cross(bend_cross, cross(bend_cross, vector)),
                                          1.0 / divisor));
                    };
                    shared_front[index] = transport(shared_front[index]);
                    shared_side[index] = transport(shared_side[index]);
                }
            }
            const Evidence measured = measure(axis, hx, hz, front_skin, surfaces, frames);
            const Evidence anatomical = measure(axis, hx, hz, shared_front, shared_side, frames);
            std::vector<double> bend_cosine(static_cast<size_t>(frames), 1.0);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                bend_cosine[index] = dot(upper[index], lower[index]);
            }
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                double alpha = 0.65 * (1.0 - smooth_step(measured.side[index], 0.3, 0.8)) *
                               smooth_step(measured.agreement[index], -0.2, 0.5);
                if (base == limb.middle)
                    alpha *= smooth_step(1.0 + bend_cosine[index], 0.005, 0.08);
                const double cosine =
                    (1.0 - alpha) * measured.cosine[index] + alpha * anatomical.cosine[index];
                const double tangent =
                    (1.0 - alpha) * measured.tangent[index] + alpha * anatomical.tangent[index];
                const double norm = std::hypot(cosine, tangent);
                const double theta = std::atan2(tangent, cosine) * smooth_step(norm, 0.005, 0.08);
                double adjusted[9];
                mixamo::from_rotation_vector(scaled(axis[index], theta), adjusted);
                double current[9];
                std::memcpy(current, frame_at(out, frame, base), 9 * sizeof(double));
                multiply(adjusted, current, out.data() +
                                              (static_cast<size_t>(frame) * kJoints +
                                               static_cast<size_t>(base)) * 9);
                prior_targets[index * 8 + static_cast<size_t>(k) * 2 +
                              static_cast<size_t>(segment == 0 ? 0 : 1)] =
                    rotate(frame_at(out, frame, base), column(local_frame, 2));
            }
        }
    }
    // Project the priors into each thigh's frame through a short temporal filter,
    // so the two segments of a limb share one normal that cannot flicker.
    for (int k = 0; k < 4; ++k) {
        const int upper = limbs()[static_cast<size_t>(k)].upper;
        for (int segment = 0; segment < 2; ++segment) {
            std::vector<double> x(static_cast<size_t>(frames));
            std::vector<double> y(static_cast<size_t>(frames));
            std::vector<double> z(static_cast<size_t>(frames));
            for (int frame = 0; frame < frames; ++frame) {
                double local[9];
                transpose(frame_at(world, frame, upper), local);
                const std::array<double, 3> relative = rotate(
                    local,
                    prior_targets[static_cast<size_t>(frame) * 8 + static_cast<size_t>(k) * 2 +
                                  static_cast<size_t>(segment)]);
                x[static_cast<size_t>(frame)] = relative[0];
                y[static_cast<size_t>(frame)] = relative[1];
                z[static_cast<size_t>(frame)] = relative[2];
            }
            const double sigma = std::max(0.5, fps * 0.035);
            std::vector<double> fx, fy, fz;
            smoothing::gaussian_filter1d(x.data(), frames, sigma, fx, 3.0);
            smoothing::gaussian_filter1d(y.data(), frames, sigma, fy, 3.0);
            smoothing::gaussian_filter1d(z.data(), frames, sigma, fz, 3.0);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                prior_targets[index * 8 + static_cast<size_t>(k) * 2 +
                              static_cast<size_t>(segment)] = normalize(rotate(
                    frame_at(world, frame, upper),
                    {fx[index], fy[index], fz[index]}));
            }
        }
    }

    std::vector<std::array<double, 3>> target;
    common_axis(points, prior_targets, frames, fps, target);

    out = world;
    const double sigma = fps * 0.1;
    std::vector<double> sine(static_cast<size_t>(frames));
    std::vector<double> cosine(static_cast<size_t>(frames));
    for (int k = 0; k < 4; ++k) {
        const Limb& limb = limbs()[static_cast<size_t>(k)];
        for (int segment = 0; segment < 2; ++segment) {
            const int base = segment == 0 ? limb.upper : limb.middle;
            const int child = segment == 0 ? limb.middle : limb.end;
            double local_frame[9];
            export_bvh::reference_frame(
                subtract(rest[static_cast<size_t>(child)], rest[static_cast<size_t>(base)]),
                local_frame);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                const std::array<double, 3>* p = points_at(points, frame);
                const std::array<double, 3> direction =
                    normalize(subtract(p[child], p[base]));
                const std::array<double, 3> have =
                    rotate(frame_at(world, frame, base), column(local_frame, 2));
                const std::array<double, 3>& wanted =
                    target[index * 8 + static_cast<size_t>(k) * 2 + static_cast<size_t>(segment)];
                const std::array<double, 3> desired_flat =
                    subtract(wanted, scaled(direction, dot(wanted, direction)));
                const double condition = length(desired_flat);
                const std::array<double, 3> desired = normalize(desired_flat);
                const double theta =
                    std::atan2(dot(direction, cross(have, desired)), dot(have, desired)) *
                    smooth_step(condition, 0.02, 0.2);
                sine[index] = std::sin(theta);
                cosine[index] = std::cos(theta);
            }
            std::vector<double> filtered_sine, filtered_cosine;
            smoothing::gaussian_filter1d(sine.data(), frames, sigma, filtered_sine, 3.0);
            smoothing::gaussian_filter1d(cosine.data(), frames, sigma, filtered_cosine, 3.0);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                const std::array<double, 3>* p = points_at(points, frame);
                const std::array<double, 3> direction =
                    normalize(subtract(p[child], p[base]));
                const double theta = std::atan2(filtered_sine[index], filtered_cosine[index]);
                double adjusted[9];
                mixamo::from_rotation_vector(scaled(direction, theta), adjusted);
                multiply(adjusted, frame_at(world, frame, base), out.data() +
                                                                    (index * kJoints +
                                                                     static_cast<size_t>(base)) * 9);
            }
        }
    }
    return true;
}

bool paired(const std::vector<std::array<double, 3>>& points, const std::vector<double>& world,
            const std::vector<std::array<double, 3>>& rest, int frames, double fps,
            const std::vector<double>& source, std::vector<double>& out, std::string& error) {
    if (frames <= 0 || static_cast<int>(points.size()) != frames * kJoints ||
        static_cast<int>(world.size()) != frames * kJoints * 9 ||
        static_cast<int>(rest.size()) != kJoints ||
        (!source.empty() && static_cast<int>(source.size()) != frames * kJoints * 9)) {
        error = "paired roll inputs do not match the frame count";
        return false;
    }
    out = world;
    const double rigidity = 4.0;
    const double stiffness = 3.0;
    const double sigma = std::max(0.5, fps * 0.06);
    std::vector<double> first(static_cast<size_t>(frames));
    std::vector<double> second(static_cast<size_t>(frames));
    std::vector<std::array<double, 3>> direction(static_cast<size_t>(frames) * 2);
    std::vector<std::array<double, 3>> start(static_cast<size_t>(frames) * 2);
    for (int k = 0; k < 4; ++k) {
        const Limb& limb = limbs()[static_cast<size_t>(k)];
        double upper_frame[9];
        double lower_frame[9];
        export_bvh::reference_frame(
            subtract(rest[static_cast<size_t>(limb.middle)],
                     rest[static_cast<size_t>(limb.upper)]),
            upper_frame);
        export_bvh::reference_frame(
            subtract(rest[static_cast<size_t>(limb.end)], rest[static_cast<size_t>(limb.middle)]),
            lower_frame);
        for (int frame = 0; frame < frames; ++frame) {
            const std::array<double, 3>* p = points_at(points, frame);
            direction[static_cast<size_t>(frame) * 2] =
                normalize(subtract(p[limb.middle], p[limb.upper]));
            direction[static_cast<size_t>(frame) * 2 + 1] =
                normalize(subtract(p[limb.end], p[limb.middle]));
            start[static_cast<size_t>(frame) * 2] =
                rotate(frame_at(world, frame, limb.upper), column(upper_frame, 0));
            start[static_cast<size_t>(frame) * 2 + 1] =
                rotate(frame_at(world, frame, limb.middle), column(lower_frame, 0));
        }
        // Twelve fixed synchronous iterations: a symmetric Gauss-Newton step on
        // the two rolls, with the temporal term keeping them smooth.
        std::vector<double> delta0(static_cast<size_t>(frames), 0.0);
        std::vector<double> delta1(static_cast<size_t>(frames), 0.0);
        for (int iteration = 0; iteration < 12; ++iteration) {
            std::vector<double> temporal0, temporal1;
            smoothing::gaussian_filter1d(delta0.data(), frames, sigma, temporal0, 3.0);
            smoothing::gaussian_filter1d(delta1.data(), frames, sigma, temporal1, 3.0);
            std::vector<double> step0(static_cast<size_t>(frames));
            std::vector<double> step1(static_cast<size_t>(frames));
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                std::array<double, 3> rolled[2];
                std::array<double, 3> lever[2];
                for (int segment = 0; segment < 2; ++segment) {
                    const double angle = segment == 0 ? delta0[index] : delta1[index];
                    const std::array<double, 3>& y = direction[index * 2 + static_cast<size_t>(segment)];
                    const std::array<double, 3>& x = start[index * 2 + static_cast<size_t>(segment)];
                    rolled[segment] = add(scaled(x, std::cos(angle)),
                                          scaled(cross(y, x), std::sin(angle)));
                    lever[segment] = cross(y, rolled[segment]);
                }
                const std::array<double, 3> residual = subtract(rolled[0], rolled[1]);
                const double g0 = delta0[index] + stiffness * (delta0[index] - temporal0[index]) +
                                  rigidity * dot(lever[0], residual);
                const double g1 = delta1[index] + stiffness * (delta1[index] - temporal1[index]) -
                                  rigidity * dot(lever[1], residual);
                const double h0 = 1.0 + stiffness + rigidity * dot(lever[0], lever[0]);
                const double h1 = 1.0 + stiffness + rigidity * dot(lever[1], lever[1]);
                const double cross_term = -rigidity * dot(lever[0], lever[1]);
                const double determinant = h0 * h1 - cross_term * cross_term;
                step0[index] = (h1 * g0 - cross_term * g1) / determinant;
                step1[index] = (h0 * g1 - cross_term * g0) / determinant;
            }
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                delta0[index] -= 0.8 * std::min(0.15, std::max(-0.15, step0[index]));
                delta1[index] -= 0.8 * std::min(0.15, std::max(-0.15, step1[index]));
            }
        }
        if (!source.empty()) {
            // The correction is measured against the unadjusted frames, then
            // limited and filtered as one total roll.
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                delta0[index] = kFiveDegrees * std::tanh(delta0[index] / kFiveDegrees);
                delta1[index] = kFiveDegrees * std::tanh(delta1[index] / kFiveDegrees);
            }
            const double roll_sigma = std::max(0.5, fps * 0.1);
            for (int segment = 0; segment < 2; ++segment) {
                const int base = segment == 0 ? limb.upper : limb.middle;
                const int child = segment == 0 ? limb.middle : limb.end;
                double local_frame[9];
                export_bvh::reference_frame(
                    subtract(rest[static_cast<size_t>(child)], rest[static_cast<size_t>(base)]),
                    local_frame);
                std::vector<double> sine(static_cast<size_t>(frames));
                std::vector<double> cosine(static_cast<size_t>(frames));
                for (int frame = 0; frame < frames; ++frame) {
                    const size_t index = static_cast<size_t>(frame);
                    const std::array<double, 3>& y = direction[index * 2 + static_cast<size_t>(segment)];
                    const std::array<double, 3> have =
                        rotate(frame_at(source, frame, base), column(local_frame, 2));
                    const std::array<double, 3> now =
                        rotate(frame_at(world, frame, base), column(local_frame, 2));
                    const double beta =
                        std::atan2(dot(y, cross(have, now)), dot(have, now));
                    const double total = beta + (segment == 0 ? delta0[index] : delta1[index]);
                    sine[index] = std::sin(total);
                    cosine[index] = std::cos(total);
                }
                std::vector<double> filtered_sine, filtered_cosine;
                smoothing::gaussian_filter1d(sine.data(), frames, roll_sigma, filtered_sine, 3.0);
                smoothing::gaussian_filter1d(cosine.data(), frames, roll_sigma, filtered_cosine, 3.0);
                for (int frame = 0; frame < frames; ++frame) {
                    const size_t index = static_cast<size_t>(frame);
                    const std::array<double, 3>& y =
                        direction[index * 2 + static_cast<size_t>(segment)];
                    const double total = std::atan2(filtered_sine[index], filtered_cosine[index]);
                    double adjusted[9];
                    mixamo::from_rotation_vector(scaled(y, total), adjusted);
                    multiply(adjusted, frame_at(source, frame, base),
                             out.data() + (index * kJoints + static_cast<size_t>(base)) * 9);
                }
            }
        } else {
            const int bases[2] = {limb.upper, limb.middle};
            for (int segment = 0; segment < 2; ++segment) {
                const double* values = segment == 0 ? delta0.data() : delta1.data();
                for (int frame = 0; frame < frames; ++frame) {
                    const size_t index = static_cast<size_t>(frame);
                    const std::array<double, 3>& y =
                        direction[index * 2 + static_cast<size_t>(segment)];
                    double adjusted[9];
                    mixamo::from_rotation_vector(scaled(y, values[index]), adjusted);
                    multiply(adjusted, frame_at(world, frame, bases[segment]),
                             out.data() +
                                 (index * kJoints + static_cast<size_t>(bases[segment])) * 9);
                }
            }
        }
    }
    return true;
}

}  // namespace surface_roll
