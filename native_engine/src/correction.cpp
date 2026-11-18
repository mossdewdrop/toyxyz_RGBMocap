#include "correction.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "banded.h"
#include "correction_settings.h"
#include "smoothing.h"

namespace correction {
namespace {

constexpr double kFloorClearance = 0.15;  // metres above the local envelope
constexpr double kRiseGate = 0.15;        // apex must clear both shoulders
constexpr double kShoulderBand = 0.06;    // how close counts as "at that level"
constexpr double kDescentFast = -0.8;     // m/s, the landing has begun
constexpr double kDescentSettled = -0.35; // m/s, the descent has stopped
constexpr double kSlowestTake = 8.0;      // seconds; longer arcs are not a jump
constexpr double kReachSeconds = 4.0;     // local envelope radius

}  // namespace

bool preset(const std::string& name, Preset& out) {
    if (name == "weak") {
        out = Preset{0.75, 0.75, 0.06, 0.16, 0.12, 0.6, 0.0};
        return true;
    }
    if (name == "normal") {
        out = Preset{0.65, 0.65, 0.06, 0.1, 0.12, 1.0, 0.0};
        return true;
    }
    if (name == "strong") {
        out = Preset{0.65, 0.5, 0.06, 0.06, 0.20, 1.0, 0.08};
        return true;
    }
    return false;
}

std::vector<std::array<int, 2>> intervals(const std::vector<bool>& mask) {
    std::vector<std::array<int, 2>> runs;
    int start = -1;
    for (int index = 0; index < static_cast<int>(mask.size()); ++index) {
        if (mask[static_cast<size_t>(index)]) {
            if (start < 0) start = index;
        } else if (start >= 0) {
            runs.push_back({start, index});
            start = -1;
        }
    }
    if (start >= 0) runs.push_back({start, static_cast<int>(mask.size())});
    return runs;
}

void contact_strength(const std::vector<std::array<int, 3>>& segments, int frames,
                      const Preset& settings, std::vector<double>& out) {
    out.assign(static_cast<size_t>(frames) * 2, 0.0);
    for (const std::array<int, 3>& segment : segments) {
        const int foot = segment[2];
        if (foot < 0 || foot > 1) continue;
        // Transitions live outside the immutable stance interval; fading inside
        // a contact produced skating and a harder release.
        // The reference keeps these in a float32 array, so the stored value is
        // rounded even though the arithmetic here is double.
        const double value = static_cast<double>(static_cast<float>(settings.strength));
        for (int frame = std::max(0, segment[0]); frame < std::min(frames, segment[1]); ++frame)
            out[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] = value;
    }
}

namespace {

constexpr double kSlowSpeed = 0.7;        // m/s, a planted foot does not slide
constexpr double kSlowVertical = 0.8;     // m/s, and does not lift
constexpr double kLevelBand = 0.12;       // metres between the two feet
constexpr double kNearFloor = 0.04;       // how close counts as "still down"
constexpr double kHoldSpeed = 0.25;       // m/s, slow enough to keep a stance
constexpr double kBridgeStep = 0.04;      // metres a bridged gap may travel

// Linear-interpolation quantile, matching numpy.
double quantile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = fraction * static_cast<double>(values.size() - 1);
    const size_t low = static_cast<size_t>(std::floor(position));
    const size_t high = std::min(values.size() - 1, low + 1);
    const double weight = position - static_cast<double>(low);
    return values[low] + (values[high] - values[low]) * weight;
}

double quantile05(std::vector<double> values) { return quantile(std::move(values), 0.05); }

}  // namespace

void stance(const std::vector<std::array<double, 3>>& probes,
            const std::vector<double>& probabilities, int frames, double fps,
            const Preset& settings, bool has_floor, double floor,
            std::vector<std::array<bool, 2>>& active) {
    active.assign(static_cast<size_t>(frames), std::array<bool, 2>{false, false});
    if (frames <= 0 || static_cast<int>(probes.size()) != frames * 4 ||
        static_cast<int>(probabilities.size()) != frames * 4)
        return;

    // Sole height is the lower of the two probes; the contact point is their
    // midpoint, so a rolled foot still reports one central position.
    std::vector<std::array<double, 2>> height(static_cast<size_t>(frames));
    std::vector<std::array<double, 2>> confidence(static_cast<size_t>(frames));
    std::vector<std::array<std::array<double, 2>, 2>> points(static_cast<size_t>(frames));
    double lowest = 0.0;
    for (int frame = 0; frame < frames; ++frame) {
        for (int foot = 0; foot < 2; ++foot) {
            const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
            const std::array<double, 3>& first = probes[base];
            const std::array<double, 3>& second = probes[base + 1];
            const size_t index = static_cast<size_t>(frame);
            const size_t side = static_cast<size_t>(foot);
            height[index][side] = std::min(first[1], second[1]);
            points[index][side][0] = (first[0] + second[0]) * 0.5;
            points[index][side][1] = (first[2] + second[2]) * 0.5;
            confidence[index][side] = std::max(probabilities[base], probabilities[base + 1]);
            lowest = (frame == 0 && foot == 0) ? height[index][side]
                                               : std::min(lowest, height[index][side]);
        }
    }

    std::vector<std::array<double, 2>> speed(static_cast<size_t>(frames));
    std::vector<std::array<double, 2>> vertical(static_cast<size_t>(frames));
    for (int frame = 1; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t index = static_cast<size_t>(frame);
            const size_t previous = static_cast<size_t>(frame - 1);
            const size_t side = static_cast<size_t>(foot);
            const double dx = points[index][side][0] - points[previous][side][0];
            const double dz = points[index][side][1] - points[previous][side][1];
            speed[index][side] = std::sqrt(dx * dx + dz * dz) * fps;
            vertical[index][side] =
                std::fabs(height[index][side] - height[previous][side]) * fps;
        }
    if (frames > 1) {
        speed[0] = speed[1];
        vertical[0] = vertical[1];
    }

    std::vector<std::array<bool, 2>> geometry(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame) {
        const size_t index = static_cast<size_t>(frame);
        const double level = std::min(height[index][0], height[index][1]);
        for (int foot = 0; foot < 2; ++foot) {
            const size_t side = static_cast<size_t>(foot);
            geometry[index][side] = speed[index][side] < kSlowSpeed &&
                                    vertical[index][side] < kSlowVertical &&
                                    (height[index][side] - level) < kLevelBand;
            active[index][side] = confidence[index][side] > settings.confidence &&
                                  geometry[index][side];
        }
    }

    if (settings.gap > 0.0) {
        // Extend only seeded stances, and close a brief dropout only between two
        // of them: a new step still has to pass the original entry gate.
        std::vector<double> support_height;
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot)
                if (active[static_cast<size_t>(frame)][static_cast<size_t>(foot)])
                    support_height.push_back(
                        height[static_cast<size_t>(frame)][static_cast<size_t>(foot)]);
        const double reference = has_floor
                                     ? floor
                                     : ((!support_height.empty()) ? quantile05(support_height)
                                                                  : lowest);
        std::vector<std::array<bool, 2>> near(static_cast<size_t>(frames));
        std::vector<std::array<bool, 2>> holding(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t index = static_cast<size_t>(frame);
                const size_t side = static_cast<size_t>(foot);
                near[index][side] = std::fabs(height[index][side] - reference) < kNearFloor;
                holding[index][side] = confidence[index][side] > settings.release &&
                                       geometry[index][side] && near[index][side] &&
                                       speed[index][side] < kHoldSpeed;
            }
        for (int foot = 0; foot < 2; ++foot) {
            const size_t side = static_cast<size_t>(foot);
            std::vector<bool> reachable(static_cast<size_t>(frames));
            std::vector<bool> column(static_cast<size_t>(frames));
            for (int frame = 0; frame < frames; ++frame) {
                const size_t index = static_cast<size_t>(frame);
                column[index] = active[index][side];
                reachable[index] = holding[index][side] || active[index][side];
            }
            for (const std::array<int, 2>& run : intervals(reachable)) {
                bool seeded = false;
                for (int frame = run[0]; frame < run[1] && !seeded; ++frame)
                    seeded = column[static_cast<size_t>(frame)];
                if (!seeded) continue;
                for (int frame = run[0]; frame < run[1]; ++frame)
                    active[static_cast<size_t>(frame)][side] = true;
            }
            std::vector<bool> empty(static_cast<size_t>(frames));
            for (int frame = 0; frame < frames; ++frame)
                empty[static_cast<size_t>(frame)] = !active[static_cast<size_t>(frame)][side];
            for (const std::array<int, 2>& run : intervals(empty)) {
                const int first = run[0];
                const int end = run[1];
                if (first == 0 || end == frames) continue;
                if (static_cast<double>(end - first) > std::nearbyint(fps * settings.gap))
                    continue;
                bool keep = true;
                for (int frame = first; frame < end && keep; ++frame) {
                    const size_t index = static_cast<size_t>(frame);
                    keep = geometry[index][side] && near[index][side];
                }
                if (!keep) continue;
                const double dx = points[static_cast<size_t>(end)][side][0] -
                                  points[static_cast<size_t>(first - 1)][side][0];
                const double dz = points[static_cast<size_t>(end)][side][1] -
                                  points[static_cast<size_t>(first - 1)][side][1];
                if (std::sqrt(dx * dx + dz * dz) > kBridgeStep) continue;
                for (int frame = first; frame < end; ++frame)
                    active[static_cast<size_t>(frame)][side] = true;
            }
        }
    }

    const int minimum = std::max(2, static_cast<int>(std::nearbyint(fps * settings.minimum)));
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> column(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : intervals(column))
            if (run[1] - run[0] < minimum)
                for (int frame = run[0]; frame < run[1]; ++frame)
                    active[static_cast<size_t>(frame)][side] = false;
    }
    std::vector<bool> flight;
    airborne_excursions(probes, frames, fps, flight);
    for (int frame = 0; frame < frames; ++frame)
        if (flight[static_cast<size_t>(frame)])
            active[static_cast<size_t>(frame)] = {false, false};
}

void support_weights(const std::vector<std::array<double, 3>>& probes,
                     const std::vector<std::array<bool, 2>>& active, int frames, double fps,
                     std::vector<std::array<double, 2>>& weights) {
    weights.assign(static_cast<size_t>(frames), std::array<double, 2>{0.5, 0.5});
    if (frames <= 0 || static_cast<int>(probes.size()) != frames * 4 ||
        static_cast<int>(active.size()) != frames)
        return;
    const double sigma = std::max(0.5, fps * 0.04);
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> column(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : intervals(column)) {
            const int count = run[1] - run[0];
            std::vector<double> delta(static_cast<size_t>(count));
            for (int frame = run[0]; frame < run[1]; ++frame) {
                const size_t base = static_cast<size_t>(frame) * 4 + side * 2;
                delta[static_cast<size_t>(frame - run[0])] = probes[base][1] - probes[base + 1][1];
            }
            // Smooth inside one observed stance only; an airborne gap must not
            // leak heel/forefoot pressure across it.
            std::vector<double> smooth;
            smoothing::gaussian_filter1d(delta.data(), count, sigma, smooth);
            for (int frame = run[0]; frame < run[1]; ++frame) {
                const double value = smooth[static_cast<size_t>(frame - run[0])];
                double flat = (std::fabs(value) - 0.005) / 0.02;
                flat = std::min(1.0, std::max(0.0, flat));
                const double sign = (value > 0.0) ? 1.0 : ((value < 0.0) ? -1.0 : 0.0);
                weights[static_cast<size_t>(frame)][side] +=
                    0.5 * sign * flat * flat * (3.0 - 2.0 * flat);
            }
        }
    }
}

void support_points(const std::vector<std::array<double, 3>>& probes,
                    const std::vector<std::array<double, 2>>& weights, int frames,
                    std::vector<std::array<std::array<double, 3>, 2>>& points) {
    points.assign(static_cast<size_t>(frames), {});
    if (frames <= 0 || static_cast<int>(probes.size()) != frames * 4 ||
        static_cast<int>(weights.size()) != frames)
        return;
    for (int frame = 0; frame < frames; ++frame) {
        for (int foot = 0; foot < 2; ++foot) {
            const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
            const double weight = weights[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
            const std::array<double, 3>& first = probes[base];
            const std::array<double, 3>& second = probes[base + 1];
            std::array<double, 3>& out =
                points[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
            for (int axis = 0; axis < 3; ++axis)
                out[axis] = first[axis] * (1.0 - weight) + second[axis] * weight;
            // Height is the lower sole, not the weighted midpoint: a rolled foot
            // still reports the floor it is standing on.
            out[1] = std::min(first[1], second[1]);
        }
    }
}

namespace {

// numpy median: the mean of the two middles for an even count.
double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) return values[middle];
    return 0.5 * (values[middle - 1] + values[middle]);
}

}  // namespace

void rolling_anchor(const std::vector<std::array<std::array<double, 3>, 2>>& patches,
                    const std::vector<double>& weights, double floor,
                    std::vector<std::array<double, 3>>& path) {
    const size_t count = patches.size();
    path.assign(count, std::array<double, 3>{0.0, 0.0, 0.0});
    if (count == 0 || weights.size() != count) return;
    // Trapezoidal discrete no-slip: the contact location may travel while the
    // planted material stays put, so the separation is weighted by the average
    // of the adjacent frames' weights.
    for (size_t index = 1; index < count; ++index) {
        const double step = weights[index] - weights[index - 1];
        for (int axis = 0; axis < 3; ++axis) {
            const double before =
                patches[index - 1][1][static_cast<size_t>(axis)] -
                patches[index - 1][0][static_cast<size_t>(axis)];
            const double after = patches[index][1][static_cast<size_t>(axis)] -
                                 patches[index][0][static_cast<size_t>(axis)];
            path[index][static_cast<size_t>(axis)] =
                path[index - 1][static_cast<size_t>(axis)] + 0.5 * (after + before) * step;
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        std::vector<double> residual(count);
        for (size_t index = 0; index < count; ++index) {
            const double observed =
                patches[index][0][static_cast<size_t>(axis)] * (1.0 - weights[index]) +
                patches[index][1][static_cast<size_t>(axis)] * weights[index];
            residual[index] = observed - path[index][static_cast<size_t>(axis)];
        }
        const double offset = median(residual);
        for (size_t index = 0; index < count; ++index)
            path[index][static_cast<size_t>(axis)] += offset;
    }
    for (size_t index = 0; index < count; ++index) path[index][1] = floor;
}

namespace {

double rounded32(double value) { return static_cast<double>(static_cast<float>(value)); }

std::array<double, 3> difference(const std::array<double, 3>& left,
                                 const std::array<double, 3>& right) {
    return {left[0] - right[0], left[1] - right[1], left[2] - right[2]};
}

std::array<double, 3> sum(const std::array<double, 3>& left,
                          const std::array<double, 3>& right) {
    return {left[0] + right[0], left[1] + right[1], left[2] + right[2]};
}

// numpy.interp over ascending integer positions.
double interpolate(const std::vector<double>& values, const std::vector<int>& positions,
                   int frame) {
    if (values.empty() || values.size() != positions.size()) return 0.0;
    const double x = static_cast<double>(frame);
    if (x <= static_cast<double>(positions.front())) return values.front();
    if (x >= static_cast<double>(positions.back())) return values.back();
    size_t index = 0;
    while (index + 2 < positions.size() && static_cast<double>(positions[index + 1]) <= x) ++index;
    const double span = static_cast<double>(positions[index + 1] - positions[index]);
    const double slope = (values[index + 1] - values[index]) / span;
    return slope * (x - static_cast<double>(positions[index])) + values[index];
}

std::vector<size_t> stances_of(const std::vector<Segment>& segments, int foot) {
    std::vector<size_t> order;
    for (size_t index = 0; index < segments.size(); ++index)
        if (segments[index].foot == foot) order.push_back(index);
    return order;
}

}  // namespace

void hermite(const std::array<double, 3>& left, const std::array<double, 3>& left_velocity,
             const std::array<double, 3>& right, const std::array<double, 3>& right_velocity,
             int count, std::vector<std::array<double, 3>>& out) {
    out.assign(static_cast<size_t>(std::max(0, count)), std::array<double, 3>{0.0, 0.0, 0.0});
    if (count <= 0) return;
    const double duration = static_cast<double>(count + 1);
    for (int index = 0; index < count; ++index) {
        const double t = static_cast<double>(index + 1) / duration;
        const double square = t * t;
        const double cube = square * t;
        const double start = 2.0 * cube - 3.0 * square + 1.0;
        const double start_slope = cube - 2.0 * square + t;
        const double end = -2.0 * cube + 3.0 * square;
        const double end_slope = cube - square;
        for (int axis = 0; axis < 3; ++axis)
            out[static_cast<size_t>(index)][static_cast<size_t>(axis)] =
                start * left[static_cast<size_t>(axis)] +
                start_slope * duration * left_velocity[static_cast<size_t>(axis)] +
                end * right[static_cast<size_t>(axis)] +
                end_slope * duration * right_velocity[static_cast<size_t>(axis)];
    }
}

void couple_anchors(std::vector<std::array<std::array<double, 3>, 2>>& anchors,
                    const std::vector<std::array<std::array<double, 3>, 2>>& support,
                    std::vector<Segment>& segments, double fps) {
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        const std::vector<size_t> order = stances_of(segments, foot);
        const size_t count = order.size();
        if (count < 2) continue;
        std::vector<double> diagonal(count, 1.0);
        std::vector<double> off(count - 1, 0.0);
        std::vector<double> rhs(count * 2, 0.0);
        for (size_t index = 0; index + 1 < count; ++index) {
            const Segment& left = segments[order[index]];
            const Segment& right = segments[order[index + 1]];
            const double gap = static_cast<double>(right.start - left.end);
            if (gap > fps * 0.12) continue;
            const double weight =
                std::min(1000.0, 10.0 * std::pow(fps * 0.12 / std::max(1.0, gap + 1.0), 3.0));
            const int before = left.end - 1;
            const int after = right.start;
            for (int axis = 0; axis < 2; ++axis) {
                const size_t real = (axis == 0) ? 0 : 2;
                const double value =
                    (anchors[static_cast<size_t>(after)][side][real] -
                     support[static_cast<size_t>(after)][side][real]) -
                    (anchors[static_cast<size_t>(before)][side][real] -
                     support[static_cast<size_t>(before)][side][real]);
                rhs[index * 2 + static_cast<size_t>(axis)] += weight * value;
                rhs[(index + 1) * 2 + static_cast<size_t>(axis)] -= weight * value;
            }
            diagonal[index] += weight;
            diagonal[index + 1] += weight;
            off[index] = -weight;
        }
        std::vector<std::vector<double>> bands(1);
        bands[0] = off;
        if (!banded::symmetric_solve(diagonal, bands, 2, rhs)) continue;
        for (size_t index = 0; index < count; ++index) {
            const double dx = rhs[index * 2];
            const double dz = rhs[index * 2 + 1];
            const double size = std::sqrt(dx * dx + dz * dz);
            const double factor = std::min(1.0, 0.12 / std::max(size, 1e-10));
            Segment& segment = segments[order[index]];
            for (int frame = segment.start; frame < segment.end; ++frame) {
                anchors[static_cast<size_t>(frame)][side][0] += dx * factor;
                anchors[static_cast<size_t>(frame)][side][2] += dz * factor;
            }
            segment.anchor = anchors[static_cast<size_t>(segment.start)][side];
            segment.anchor_end = anchors[static_cast<size_t>(segment.end - 1)][side];
            segment.continuity_adjustment = size * factor;
        }
    }
}

void handoff_mask(const std::vector<Segment>& segments, int frames,
                  std::vector<std::array<bool, 2>>& mask) {
    mask.assign(static_cast<size_t>(std::max(0, frames)), std::array<bool, 2>{false, false});
    for (const Segment& segment : segments) {
        if (!segment.has_handoff) continue;
        for (int frame = std::max(0, segment.handoff[0]);
             frame < std::min(frames, segment.handoff[1]); ++frame)
            mask[static_cast<size_t>(frame)][static_cast<size_t>(segment.foot)] = true;
    }
}

void smooth_auto_handoffs(std::vector<std::array<std::array<double, 3>, 2>>& anchors,
                          const std::vector<std::array<double, 3>>& probes,
                          const std::vector<std::array<double, 2>>& weights,
                          std::vector<Segment>& segments, int frames, double fps) {
    if (frames <= 0 || static_cast<int>(probes.size()) != frames * 4) return;
    const int radius = std::max(3, static_cast<int>(std::nearbyint(fps * 0.20)));
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        const std::vector<size_t> order = stances_of(segments, foot);
        std::vector<bool> mask(static_cast<size_t>(frames), false);
        std::vector<bool> active(static_cast<size_t>(frames), false);
        for (size_t index : order)
            for (int frame = segments[index].start; frame < segments[index].end; ++frame)
                active[static_cast<size_t>(frame)] = true;
        std::vector<std::array<double, 3>> reference(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            reference[static_cast<size_t>(frame)] = anchors[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : intervals(active)) {
            const size_t count = static_cast<size_t>(run[1] - run[0]);
            std::vector<std::array<std::array<double, 3>, 2>> patches(count);
            std::vector<double> run_weights(count);
            for (size_t index = 0; index < count; ++index) {
                const size_t frame = static_cast<size_t>(run[0]) + index;
                const size_t base = frame * 4 + side * 2;
                patches[index] = {probes[base], probes[base + 1]};
                run_weights[index] = weights[frame][side];
            }
            std::vector<std::array<double, 3>> path;
            rolling_anchor(patches, run_weights, anchors[static_cast<size_t>(run[0])][side][1],
                           path);
            for (size_t index = 0; index < count; ++index)
                reference[static_cast<size_t>(run[0]) + index] = path[index];
        }
        for (size_t index = 0; index + 1 < order.size(); ++index) {
            Segment& left = segments[order[index]];
            Segment& right = segments[order[index + 1]];
            if (left.end != right.start) continue;
            const int boundary = right.start;
            const int first = std::max(left.start, boundary - radius);
            const int end = std::min(right.end, boundary + radius);
            for (int frame = first; frame < end; ++frame) mask[static_cast<size_t>(frame)] = true;
            right.has_handoff = true;
            right.handoff = {first, end};
        }
        for (const std::array<int, 2>& run : intervals(mask)) {
            const size_t count = static_cast<size_t>(run[1] - run[0]);
            if (count < 3) continue;
            std::vector<std::array<double, 3>> correction(count);
            for (size_t index = 0; index < count; ++index) {
                const size_t frame = static_cast<size_t>(run[0]) + index;
                correction[index] =
                    difference(anchors[frame][side], reference[frame]);
            }
            const std::array<double, 3> left = correction.front();
            const std::array<double, 3> right = correction.back();
            const std::array<double, 3> left_velocity = difference(correction[1], left);
            const std::array<double, 3> right_velocity =
                difference(right, correction[count - 2]);
            std::vector<std::array<double, 3>> blended;
            hermite(left, left_velocity, right, right_velocity,
                    static_cast<int>(count) - 2, blended);
            for (size_t index = 1; index + 1 < count; ++index) {
                const size_t frame = static_cast<size_t>(run[0]) + index;
                anchors[frame][side][0] = reference[frame][0] + blended[index - 1][0];
                anchors[frame][side][2] = reference[frame][2] + blended[index - 1][2];
            }
        }
        for (size_t index : order) {
            Segment& segment = segments[index];
            segment.anchor = anchors[static_cast<size_t>(segment.start)][side];
            segment.anchor_end = anchors[static_cast<size_t>(segment.end - 1)][side];
        }
    }
}

void contact_offsets(const std::vector<std::array<double, 3>>& probes,
                     const std::vector<std::array<bool, 2>>& active,
                     const std::vector<std::array<std::array<double, 3>, 2>>& anchors,
                     const std::vector<std::array<std::array<double, 3>, 2>>& support,
                     const std::vector<std::array<double, 3>>& shift,
                     const std::vector<Segment>& segments, int frames, double fps,
                     const std::vector<double>& strength, const std::vector<bool>& flight,
                     std::vector<std::array<std::array<double, 3>, 2>>& offsets,
                     std::vector<std::array<bool, 2>>& transition) {
    (void)probes;
    (void)segments;
    offsets.assign(static_cast<size_t>(frames), std::array<std::array<double, 3>, 2>{});
    transition.assign(static_cast<size_t>(frames), std::array<bool, 2>{false, false});
    if (frames <= 0 || static_cast<int>(active.size()) != frames ||
        static_cast<int>(flight.size()) != frames ||
        static_cast<int>(strength.size()) != frames * 2)
        return;
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t side = static_cast<size_t>(foot);
            if (!active[static_cast<size_t>(frame)][side]) continue;
            const double hold = strength[static_cast<size_t>(frame) * 2 + side];
            for (int axis = 0; axis < 3; ++axis)
                offsets[static_cast<size_t>(frame)][side][static_cast<size_t>(axis)] =
                    (anchors[static_cast<size_t>(frame)][side][static_cast<size_t>(axis)] -
                     support[static_cast<size_t>(frame)][side][static_cast<size_t>(axis)] -
                     shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)]) *
                    hold;
        }
    const int longest = std::max(2, static_cast<int>(std::nearbyint(fps * 0.5)));
    const int shortest = std::max(2, static_cast<int>(std::nearbyint(fps * 0.12)));
    // Larger corrections need more time than a two-frame strength ramp.
    const auto extent = [&](const std::array<double, 3>& value) {
        const double size =
            std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
        return std::min(longest,
                        std::max(shortest, static_cast<int>(std::ceil(size * fps / 0.8))));
    };
    const std::array<double, 3> nothing{0.0, 0.0, 0.0};
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> column(static_cast<size_t>(frames), false);
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = active[static_cast<size_t>(frame)][side];
        const std::vector<std::array<int, 2>> stances = intervals(column);
        std::vector<bool> released(static_cast<size_t>(frames), false);
        for (int frame = 0; frame < frames; ++frame)
            released[static_cast<size_t>(frame)] = !column[static_cast<size_t>(frame)] &&
                                                   !flight[static_cast<size_t>(frame)];
        for (const std::array<int, 2>& run : intervals(released)) {
            const int first = run[0];
            const int end = run[1];
            int left = -1, right = -1;
            for (size_t index = 0; index < stances.size(); ++index) {
                if (stances[index][1] == first) left = static_cast<int>(index);
                if (stances[index][0] == end) right = static_cast<int>(index);
            }
            if (left < 0 && right < 0) continue;
            const int length = end - first;
            const std::array<double, 3> left_value =
                (left >= 0) ? offsets[static_cast<size_t>(first - 1)][side] : nothing;
            const std::array<double, 3> right_value =
                (right >= 0) ? offsets[static_cast<size_t>(end)][side] : nothing;
            const int left_extent = (left >= 0) ? extent(left_value) : 0;
            const int right_extent = (right >= 0) ? extent(right_value) : 0;
            const int left_count = std::min(length, left_extent);
            const int right_count = std::min(length, right_extent);
            std::array<double, 3> left_velocity = nothing;
            std::array<double, 3> right_velocity = nothing;
            if (left >= 0 && stances[static_cast<size_t>(left)][1] -
                                     stances[static_cast<size_t>(left)][0] >=
                                 2)
                left_velocity = difference(offsets[static_cast<size_t>(stances[static_cast<size_t>(left)][1] - 1)][side],
                                           offsets[static_cast<size_t>(stances[static_cast<size_t>(left)][1] - 2)][side]);
            if (right >= 0 && stances[static_cast<size_t>(right)][1] -
                                      stances[static_cast<size_t>(right)][0] >=
                                  2)
                right_velocity = difference(offsets[static_cast<size_t>(stances[static_cast<size_t>(right)][0] + 1)][side],
                                            offsets[static_cast<size_t>(stances[static_cast<size_t>(right)][0])][side]);
            if (left >= 0 && right >= 0 && left_count + right_count >= length) {
                std::vector<std::array<double, 3>> blended;
                hermite(left_value, left_velocity, right_value, right_velocity, length, blended);
                for (int index = 0; index < length; ++index) {
                    const size_t frame = static_cast<size_t>(first + index);
                    offsets[frame][side] = blended[static_cast<size_t>(index)];
                    transition[frame][side] = true;
                }
                continue;
            }
            if (left >= 0) {
                // End-of-video is not evidence that the foot returned to the raw
                // trajectory, so keep the natural release duration.
                const int duration = (end == frames) ? left_extent : left_count;
                std::vector<std::array<double, 3>> blended;
                hermite(left_value, left_velocity, nothing, nothing, duration, blended);
                for (int index = 0; index < left_count; ++index) {
                    const size_t frame = static_cast<size_t>(first + index);
                    offsets[frame][side] = blended[static_cast<size_t>(index)];
                    transition[frame][side] = true;
                }
            }
            if (right >= 0) {
                const int duration = (first == 0) ? right_extent : right_count;
                std::vector<std::array<double, 3>> blended;
                hermite(nothing, nothing, right_value, right_velocity, duration, blended);
                for (int index = 0; index < right_count; ++index) {
                    const size_t frame = static_cast<size_t>(end - right_count + index);
                    offsets[frame][side] =
                        blended[static_cast<size_t>(duration - right_count + index)];
                    transition[frame][side] = true;
                }
            }
        }
    }
}

void free_follow_weights(const std::vector<std::array<bool, 2>>& active,
                         const std::vector<std::array<bool, 2>>& transition, int frames,
                         std::vector<std::array<double, 2>>& out) {
    out.assign(static_cast<size_t>(frames), std::array<double, 2>{0.0, 0.0});
    if (frames <= 0 || static_cast<int>(active.size()) != frames ||
        static_cast<int>(transition.size()) != frames)
        return;
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> free_run(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            free_run[static_cast<size_t>(frame)] =
                transition[static_cast<size_t>(frame)][side] &&
                !active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : intervals(free_run)) {
            const int left_active =
                run[0] > 0 && active[static_cast<size_t>(run[0] - 1)][side];
            const int right_active =
                run[1] < frames && active[static_cast<size_t>(run[1])][side];
            const double span = static_cast<double>(run[1] - run[0] + 1);
            for (int frame = run[0]; frame < run[1]; ++frame) {
                const double t = static_cast<double>(frame - run[0] + 1) / span;
                const double smooth = t * t * (3.0 - 2.0 * t);
                out[static_cast<size_t>(frame)][side] =
                    (left_active && right_active) ? 0.0
                    : left_active                 ? smooth
                    : right_active                ? 1.0 - smooth
                                                  : 1.0;
            }
        }
    }
}

void material_slip(const std::vector<std::array<double, 3>>& before,
                   const std::vector<std::array<double, 3>>& after,
                   const std::vector<std::array<bool, 2>>& active,
                   const std::vector<std::array<double, 2>>& weights, int frames, double fps,
                   Slip& before_slip, Slip& after_slip) {
    before_slip = Slip{};
    after_slip = Slip{};
    if (frames <= 1 || static_cast<int>(active.size()) != frames ||
        static_cast<int>(weights.size()) != frames)
        return;
    std::vector<double> speed;
    speed.reserve(static_cast<size_t>(frames) * 2);
    for (const std::vector<std::array<double, 3>>* probes : {&before, &after}) {
        if (static_cast<int>(probes->size()) != frames * 4) return;
        speed.clear();
        for (int frame = 1; frame < frames; ++frame) {
            for (int foot = 0; foot < 2; ++foot) {
                if (!active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ||
                    !active[static_cast<size_t>(frame - 1)][static_cast<size_t>(foot)])
                    continue;
                const double weight =
                    0.5 * (weights[static_cast<size_t>(frame)][static_cast<size_t>(foot)] +
                           weights[static_cast<size_t>(frame - 1)][static_cast<size_t>(foot)]);
                const size_t base = static_cast<size_t>(frame) * 4 +
                                    static_cast<size_t>(foot) * 2;
                double dx = 0.0, dz = 0.0;
                for (int patch = 0; patch < 2; ++patch) {
                    const size_t slot = base + static_cast<size_t>(patch);
                    const size_t prior = slot - 4;
                    const double share = (patch == 0) ? (1.0 - weight) : weight;
                    dx += ((*probes)[slot][0] - (*probes)[prior][0]) * share;
                    dz += ((*probes)[slot][2] - (*probes)[prior][2]) * share;
                }
                speed.push_back(std::sqrt(dx * dx + dz * dz) * fps);
            }
        }
        Slip& result = (probes == &before) ? before_slip : after_slip;
        if (speed.empty()) continue;
        result.has_speed = true;
        result.maximum = *std::max_element(speed.begin(), speed.end());
        result.p95 = quantile(speed, 0.95);
    }
}

bool prepare(const std::vector<std::array<double, 3>>& probes,
             const std::vector<double>& probabilities, int frames, double fps,
             const Preset& settings, bool has_floor, double floor_value, Plan& out,
             const std::array<std::vector<std::array<int, 2>>, 2>* ranges) {
    out = Plan{};
    if (frames <= 0 || static_cast<int>(probes.size()) != frames * 4) return false;
    if (static_cast<int>(probabilities.size()) != frames * 4) return false;
    stance(probes, probabilities, frames, fps, settings, has_floor, floor_value, out.active);
    if (ranges != nullptr) {
        // The user's timing is authoritative: normalise it, then rebuild.
        const std::vector<std::vector<std::array<int, 2>>> tracks{(*ranges)[0], (*ranges)[1]};
        std::vector<std::vector<std::array<int, 2>>> normalized;
        std::string error;
        if (!foot_contacts::normalize(tracks, frames, normalized, error)) return false;
        for (std::array<bool, 2>& slot : out.active) slot = {false, false};
        for (size_t foot = 0; foot < normalized.size() && foot < 2; ++foot)
            for (const std::array<int, 2>& run : normalized[foot])
                for (int frame = run[0]; frame < run[1]; ++frame)
                    out.active[static_cast<size_t>(frame)][foot] = true;
    }
    const size_t count = static_cast<size_t>(frames);
    const int minimum = std::max(2, static_cast<int>(std::nearbyint(fps * settings.minimum)));

    std::vector<double> sole(count * 2);
    double lowest = probes[0][1];
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
            const double value = std::min(probes[base][1], probes[base + 1][1]);
            sole[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] = value;
            lowest = std::min(lowest, value);
        }
    std::vector<double> supported;
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot)
            if (out.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)])
                supported.push_back(
                    sole[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)]);
    out.floor = has_floor ? floor_value
                          : (supported.empty() ? lowest : quantile05(supported));

    std::vector<bool> support(count, false);
    for (int frame = 0; frame < frames; ++frame)
        support[static_cast<size_t>(frame)] = out.active[static_cast<size_t>(frame)][0] ||
                                              out.active[static_cast<size_t>(frame)][1];
    const bool anchored = std::find(support.begin(), support.end(), true) != support.end();

    // Grounding target: how far the lowest supported sole must rise to the floor,
    // interpolated across the unsupported frames and then smoothed.
    std::vector<double> target(count, 0.0);
    if (anchored) {
        std::vector<int> positions;
        std::vector<double> desired;
        for (int frame = 0; frame < frames; ++frame) {
            if (!support[static_cast<size_t>(frame)]) continue;
            positions.push_back(frame);
            double raised = std::numeric_limits<double>::infinity();
            for (int foot = 0; foot < 2; ++foot)
                if (out.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)])
                    raised = std::min(raised,
                                      sole[static_cast<size_t>(frame) * 2 +
                                           static_cast<size_t>(foot)]);
            desired.push_back(std::min(0.75, std::max(-0.75, out.floor - raised)));
        }
        for (int frame = 0; frame < frames; ++frame)
            target[static_cast<size_t>(frame)] = interpolate(desired, positions, frame);
        if (frames >= 3) {
            std::vector<double> weight(count);
            for (int frame = 0; frame < frames; ++frame)
                weight[static_cast<size_t>(frame)] = support[static_cast<size_t>(frame)] ? 1.0 : 0.02;
            const double smooth = 4.0 * std::pow(fps / 30.0, 4.0);
            std::vector<double> diagonal(count);
            std::vector<std::vector<double>> off(2);
            off[0].assign(count - 1, 0.0);
            off[1].assign(count - 2, smooth);
            if (frames >= 4) {
                // One-sided biharmonic stencils at the ends: the main diagonal is
                // [1, 5, 6, ..., 6, 5, 1] and the first off-diagonal [1, 2, ..., 2, 1].
                for (int frame = 0; frame < frames; ++frame) {
                    double value = 6.0;
                    if (frame == 0 || frame == frames - 1) value = 1.0;
                    else if (frame == 1 || frame == frames - 2) value = 5.0;
                    diagonal[static_cast<size_t>(frame)] =
                        weight[static_cast<size_t>(frame)] + smooth * value;
                    if (frame + 1 < frames)
                        off[0][static_cast<size_t>(frame)] =
                            -2.0 * smooth *
                            ((frame == 0 || frame == frames - 2) ? 1.0 : 2.0);
                }
            } else {
                const double pattern[3] = {1.0, 4.0, 1.0};
                for (int frame = 0; frame < 3; ++frame)
                    diagonal[static_cast<size_t>(frame)] =
                        weight[static_cast<size_t>(frame)] + smooth * pattern[frame];
                for (int frame = 0; frame < 2; ++frame)
                    off[0][static_cast<size_t>(frame)] = -2.0 * smooth;
            }
            std::vector<double> right(count);
            for (int frame = 0; frame < frames; ++frame)
                right[static_cast<size_t>(frame)] =
                    weight[static_cast<size_t>(frame)] * target[static_cast<size_t>(frame)];
            if (!banded::symmetric_solve(diagonal, off, 1, right)) return false;
            target = right;
        }
    }

    std::vector<std::array<double, 2>> weights;
    support_weights(probes, out.active, frames, fps, weights);
    out.weights = weights;
    support_points(probes, weights, frames, out.support);
    out.anchors = out.support;
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> column(count);
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = out.active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : intervals(column)) {
            int start = run[0];
            while (start < run[1]) {
                int stop = start + 1;
                while (stop < run[1]) {
                    if (ranges != nullptr) {
                        ++stop;
                        continue;
                    }
                    const double dx = out.support[static_cast<size_t>(stop)][side][0] -
                                      out.support[static_cast<size_t>(start)][side][0];
                    const double dz = out.support[static_cast<size_t>(stop)][side][2] -
                                      out.support[static_cast<size_t>(start)][side][2];
                    if (std::sqrt(dx * dx + dz * dz) >= settings.anchor_drift) break;
                    ++stop;
                }
                // A one/two-sample tail is not a new stance; keep the timing and
                // let the previous anchor cover it.
                if (run[1] - stop < minimum) stop = run[1];
                const size_t length = static_cast<size_t>(stop - start);
                std::vector<std::array<std::array<double, 3>, 2>> patches(length);
                std::vector<double> run_weights(length);
                for (size_t index = 0; index < length; ++index) {
                    const size_t frame = static_cast<size_t>(start) + index;
                    const size_t base = frame * 4 + side * 2;
                    patches[index] = {probes[base], probes[base + 1]};
                    run_weights[index] = weights[frame][side];
                }
                std::vector<std::array<double, 3>> path;
                rolling_anchor(patches, run_weights, out.floor, path);
                for (size_t index = 0; index < length; ++index)
                    out.anchors[static_cast<size_t>(start) + index][side] = path[index];
                Segment segment;
                segment.foot = foot;
                segment.start = start;
                segment.end = stop;
                segment.anchor = path.front();
                segment.anchor_end = path.back();
                out.segments.push_back(segment);
                start = stop;
            }
        }
    }
    smooth_auto_handoffs(out.anchors, probes, weights, out.segments, frames, fps);

    out.shift.assign(count, std::array<double, 3>{0.0, 0.0, 0.0});
    for (int frame = 0; frame < frames; ++frame)
        out.shift[static_cast<size_t>(frame)][1] =
            rounded32(std::min(0.75, std::max(-0.75, target[static_cast<size_t>(frame)])));
    if (anchored) {
        std::vector<int> positions;
        std::array<std::vector<double>, 2> drift;
        for (int frame = 0; frame < frames; ++frame) {
            int feet = 0;
            std::array<double, 3> value{0.0, 0.0, 0.0};
            for (int foot = 0; foot < 2; ++foot) {
                if (!out.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)]) continue;
                ++feet;
                for (int axis = 0; axis < 3; ++axis)
                    value[static_cast<size_t>(axis)] +=
                        out.anchors[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                                   [static_cast<size_t>(axis)] -
                        out.support[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                                   [static_cast<size_t>(axis)];
            }
            const double divisor = static_cast<double>(std::max(feet, 1));
            if (!support[static_cast<size_t>(frame)]) continue;
            positions.push_back(frame);
            drift[0].push_back(value[0] / divisor);
            drift[1].push_back(value[2] / divisor);
        }
        for (int axis = 0; axis < 2; ++axis) {
            std::vector<double> values(count);
            for (int frame = 0; frame < frames; ++frame)
                values[static_cast<size_t>(frame)] = interpolate(drift[static_cast<size_t>(axis)],
                                                                 positions, frame);
            std::vector<double> filtered;
            smoothing::gaussian_filter1d(values.data(), frames, std::max(1.0, fps * 0.06), filtered);
            for (int frame = 0; frame < frames; ++frame)
                out.shift[static_cast<size_t>(frame)][axis == 0 ? 0 : 2] =
                    rounded32(filtered[static_cast<size_t>(frame)]);
        }
        for (int frame = 0; frame < frames; ++frame) {
            const double x = out.shift[static_cast<size_t>(frame)][0];
            const double z = out.shift[static_cast<size_t>(frame)][2];
            const double factor = std::min(1.0, 0.12 / std::max(std::sqrt(x * x + z * z), 1e-8));
            out.shift[static_cast<size_t>(frame)][0] = rounded32(x * factor);
            out.shift[static_cast<size_t>(frame)][2] = rounded32(z * factor);
        }
    }
    return true;
}

void flight_mask(const std::vector<std::array<double, 3>>& probes, int frames, double fps,
                 const std::vector<std::array<bool, 2>>& active, std::vector<bool>& flight) {
    airborne_excursions(probes, frames, fps, flight);
    if (frames <= 0 || static_cast<int>(active.size()) != frames ||
        static_cast<int>(probes.size()) != frames * 4) {
        flight.assign(static_cast<size_t>(std::max(frames, 0)), false);
        return;
    }
    std::vector<double> height(static_cast<size_t>(frames) * 2, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
            height[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                std::min(probes[base][1], probes[base + 1][1]);
        }
    // A raised arc is only airborne if neither foot held a stable stance inside it.
    std::vector<bool> stable(static_cast<size_t>(frames) * 2, true);
    if (frames > 1) {
        const double sigma = std::max(0.5, fps * 0.04);
        for (int foot = 0; foot < 2; ++foot) {
            std::vector<double> column(static_cast<size_t>(frames));
            for (int frame = 0; frame < frames; ++frame)
                column[static_cast<size_t>(frame)] =
                    height[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)];
            std::vector<double> smoothed, gradient;
            smoothing::gaussian_filter1d(column.data(), frames, sigma, smoothed);
            smoothing::gradient(smoothed.data(), frames, gradient);
            for (int frame = 0; frame < frames; ++frame)
                stable[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                    std::fabs(gradient[static_cast<size_t>(frame)]) * fps < 0.1;
        }
    }
    const int needed = std::max(3, static_cast<int>(std::ceil(fps * 0.20)));
    for (const std::array<int, 2>& run : intervals(flight)) {
        const int first = run[0];
        const int end = run[1];
        bool settles = false;
        for (int foot = 0; foot < 2 && !settles; ++foot) {
            std::vector<bool> held(static_cast<size_t>(end - first), false);
            for (int frame = first; frame < end; ++frame) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                held[static_cast<size_t>(frame - first)] =
                    active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] && stable[slot];
            }
            for (const std::array<int, 2>& stance : intervals(held))
                if (stance[1] - stance[0] >= needed) settles = true;
        }
        if (settles)
            for (int frame = first; frame < end; ++frame) flight[static_cast<size_t>(frame)] = false;
    }
}

bool prepare_levels(const std::vector<std::array<double, 3>>& probes,
                    const std::vector<double>& probabilities, int frames, double fps,
                    const Preset& settings, Plan& out) {
    out = Plan{};
    if (frames <= 0 || static_cast<int>(probes.size()) != frames * 4 ||
        static_cast<int>(probabilities.size()) != frames * 4)
        return false;
    const size_t count = static_cast<size_t>(frames);
    std::vector<std::array<double, 2>> confidence(count);
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
            confidence[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                std::max(probabilities[base], probabilities[base + 1]);
        }
    // Per-patch speed; the reference keeps the minimum over the two patches, so a
    // rolling heel can move while the forefoot is planted. Frame 0 repeats frame 1.
    std::vector<double> speed(count * 2, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame);
            const size_t side = static_cast<size_t>(foot);
            const int from = (frame > 0) ? frame - 1 : 0;
            double lowest = 0.0;
            for (int patch = 0; patch < 2; ++patch) {
                double squared = 0.0;
                const size_t current = slot * 4 + side * 2 + static_cast<size_t>(patch);
                const size_t prior = static_cast<size_t>(from) * 4 + side * 2 +
                                     static_cast<size_t>(patch);
                for (int axis = 0; axis < 3; ++axis) {
                    const double difference = probes[current][static_cast<size_t>(axis)] -
                                              probes[prior][static_cast<size_t>(axis)];
                    squared += difference * difference;
                }
                const double value = std::sqrt(squared) * fps;
                lowest = (patch == 0) ? value : std::min(lowest, value);
            }
            speed[slot * 2 + side] = lowest;
        }
    std::vector<int> geometry(count * 2, 0);
    out.active.assign(count, std::array<bool, 2>{false, false});
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            geometry[slot] = (speed[slot] < 0.45) ? 1 : 0;
            out.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                confidence[static_cast<size_t>(frame)][static_cast<size_t>(foot)] >
                    settings.confidence &&
                geometry[slot] != 0;
        }
    if (settings.gap > 0.0) {
        std::vector<int> holding(count * 2, 0);
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                holding[slot] = (confidence[static_cast<size_t>(frame)]
                                            [static_cast<size_t>(foot)] > settings.release &&
                                 geometry[slot] != 0)
                                    ? 1
                                    : 0;
            }
        for (int foot = 0; foot < 2; ++foot) {
            const size_t side = static_cast<size_t>(foot);
            std::vector<bool> reachable(count), column(count);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t slot = static_cast<size_t>(frame) * 2 + side;
                column[static_cast<size_t>(frame)] =
                    out.active[static_cast<size_t>(frame)][side];
                reachable[static_cast<size_t>(frame)] =
                    holding[slot] != 0 || out.active[static_cast<size_t>(frame)][side];
            }
            for (const std::array<int, 2>& run : intervals(reachable)) {
                bool seeded = false;
                for (int frame = run[0]; frame < run[1] && !seeded; ++frame)
                    seeded = column[static_cast<size_t>(frame)];
                if (!seeded) continue;
                for (int frame = run[0]; frame < run[1]; ++frame)
                    out.active[static_cast<size_t>(frame)][side] = true;
            }
            std::vector<bool> empty(count);
            for (int frame = 0; frame < frames; ++frame)
                empty[static_cast<size_t>(frame)] =
                    !out.active[static_cast<size_t>(frame)][side];
            for (const std::array<int, 2>& run : intervals(empty)) {
                const int first = run[0];
                const int end = run[1];
                if (first == 0 || end == frames) continue;
                if (static_cast<double>(end - first) > std::nearbyint(fps * settings.gap)) continue;
                bool keep = true;
                for (int frame = first; frame < end && keep; ++frame)
                    keep = geometry[static_cast<size_t>(frame) * 2 + side] != 0;
                if (!keep) continue;
                double moved = 0.0;
                for (int axis = 0; axis < 3; ++axis) {
                    const double after =
                        (probes[static_cast<size_t>(end) * 4 + side * 2][static_cast<size_t>(axis)] +
                         probes[static_cast<size_t>(end) * 4 + side * 2 + 1]
                               [static_cast<size_t>(axis)]) *
                        0.5;
                    const double before =
                        (probes[static_cast<size_t>(first - 1) * 4 + side * 2]
                               [static_cast<size_t>(axis)] +
                         probes[static_cast<size_t>(first - 1) * 4 + side * 2 + 1]
                               [static_cast<size_t>(axis)]) *
                        0.5;
                    const double difference = after - before;
                    moved += difference * difference;
                }
                if (std::sqrt(moved) > 0.04) continue;
                for (int frame = first; frame < end; ++frame)
                    out.active[static_cast<size_t>(frame)][side] = true;
            }
        }
    }
    const int minimum =
        std::max(3, static_cast<int>(std::nearbyint(fps * std::max(0.10, settings.minimum))));
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> column(count);
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = out.active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : intervals(column))
            if (run[1] - run[0] < minimum)
                for (int frame = run[0]; frame < run[1]; ++frame)
                    out.active[static_cast<size_t>(frame)][side] = false;
    }
    std::vector<bool> flight;
    flight_mask(probes, frames, fps, out.active, flight);
    for (int frame = 0; frame < frames; ++frame)
        if (flight[static_cast<size_t>(frame)])
            out.active[static_cast<size_t>(frame)] = {false, false};

    std::vector<std::array<double, 2>> weights;
    support_weights(probes, out.active, frames, fps, weights);
    support_points(probes, weights, frames, out.support);
    out.anchors = out.support;
    // Segments split on 3D support drift, and each keeps its own median height.
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> column(count);
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = out.active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : intervals(column)) {
            int start = run[0];
            while (start < run[1]) {
                int stop = start + 1;
                while (stop < run[1]) {
                    double moved = 0.0;
                    for (int axis = 0; axis < 3; ++axis) {
                        const double difference =
                            out.support[static_cast<size_t>(stop)][side][static_cast<size_t>(axis)] -
                            out.support[static_cast<size_t>(start)][side]
                                        [static_cast<size_t>(axis)];
                        moved += difference * difference;
                    }
                    if (std::sqrt(moved) >= settings.anchor_drift) break;
                    ++stop;
                }
                if (run[1] - stop < minimum) stop = run[1];
                std::vector<double> heights(static_cast<size_t>(stop - start));
                for (int frame = start; frame < stop; ++frame)
                    heights[static_cast<size_t>(frame - start)] =
                        out.support[static_cast<size_t>(frame)][side][1];
                std::sort(heights.begin(), heights.end());
                const size_t middle = heights.size() / 2;
                const double level = (heights.size() % 2 == 1)
                                         ? heights[middle]
                                         : 0.5 * (heights[middle - 1] + heights[middle]);
                const size_t length = static_cast<size_t>(stop - start);
                std::vector<std::array<std::array<double, 3>, 2>> run_patches(length);
                std::vector<double> run_weights(length);
                for (size_t index = 0; index < length; ++index) {
                    const size_t frame = static_cast<size_t>(start) + index;
                    const size_t base = frame * 4 + side * 2;
                    run_patches[index] = {probes[base], probes[base + 1]};
                    run_weights[index] = weights[frame][side];
                }
                std::vector<std::array<double, 3>> path;
                rolling_anchor(run_patches, run_weights, level, path);
                for (size_t index = 0; index < length; ++index)
                    out.anchors[static_cast<size_t>(start) + index][side] = path[index];
                Segment segment;
                segment.foot = foot;
                segment.start = start;
                segment.end = stop;
                segment.anchor = path.front();
                segment.anchor_end = path.back();
                out.segments.push_back(segment);
                start = stop;
            }
        }
    }
    // Adjacent automatic splits blend their *corrections*, in all three axes;
    // absolute heights are never smoothed across separate steps.
    {
        const int radius = std::max(2, static_cast<int>(std::nearbyint(fps * 0.1)));
        const double sigma = std::max(0.5, fps * 0.04);
        for (int foot = 0; foot < 2; ++foot) {
            const size_t side = static_cast<size_t>(foot);
            std::vector<size_t> order;
            for (size_t index = 0; index < out.segments.size(); ++index)
                if (out.segments[index].foot == foot) order.push_back(index);
            for (size_t index = 0; index + 1 < order.size(); ++index) {
                Segment& left = out.segments[order[index]];
                Segment& right = out.segments[order[index + 1]];
                if (left.end != right.start) continue;
                const int boundary = right.start;
                const int first = std::max(left.start, boundary - radius);
                const int end = std::min(right.end, boundary + radius);
                if (end <= first) continue;
                std::vector<double> delta_x(static_cast<size_t>(end - first));
                std::vector<double> delta_y(static_cast<size_t>(end - first));
                std::vector<double> delta_z(static_cast<size_t>(end - first));
                for (int frame = first; frame < end; ++frame) {
                    const size_t slot = static_cast<size_t>(frame);
                    delta_x[static_cast<size_t>(frame - first)] =
                        out.anchors[slot][side][0] - out.support[slot][side][0];
                    delta_y[static_cast<size_t>(frame - first)] =
                        out.anchors[slot][side][1] - out.support[slot][side][1];
                    delta_z[static_cast<size_t>(frame - first)] =
                        out.anchors[slot][side][2] - out.support[slot][side][2];
                }
                std::vector<double> smooth_x, smooth_y, smooth_z;
                smoothing::gaussian_filter1d(delta_x.data(), end - first, sigma, smooth_x);
                smoothing::gaussian_filter1d(delta_y.data(), end - first, sigma, smooth_y);
                smoothing::gaussian_filter1d(delta_z.data(), end - first, sigma, smooth_z);
                for (int frame = first; frame < end; ++frame) {
                    const size_t slot = static_cast<size_t>(frame);
                    const size_t index = static_cast<size_t>(frame - first);
                    out.anchors[slot][side][0] = out.support[slot][side][0] + smooth_x[index];
                    out.anchors[slot][side][1] = out.support[slot][side][1] + smooth_y[index];
                    out.anchors[slot][side][2] = out.support[slot][side][2] + smooth_z[index];
                }
                right.has_handoff = true;
                right.handoff = {first, end};
            }
        }
        for (Segment& segment : out.segments) {
            const size_t side = static_cast<size_t>(segment.foot);
            segment.anchor = out.anchors[static_cast<size_t>(segment.start)][side];
            segment.anchor_end = out.anchors[static_cast<size_t>(segment.end - 1)][side];
        }
    }
    // No global grounding shift: the inferred climb or descent is retained.
    out.shift.assign(count, std::array<double, 3>{0.0, 0.0, 0.0});
    out.floor = probes[0][1];
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
            out.floor = std::min(out.floor, std::min(probes[base][1], probes[base + 1][1]));
        }
    return true;
}

void airborne_excursions(const std::vector<std::array<double, 3>>& probes, int frames, double fps,
                         std::vector<bool>& flight) {
    flight.assign(static_cast<size_t>(frames), false);
    if (frames < 5 || static_cast<int>(probes.size()) != frames * 4) return;

    std::vector<double> height(static_cast<size_t>(frames), 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        double lowest = probes[static_cast<size_t>(frame) * 4][1];
        for (int probe = 1; probe < 4; ++probe)
            lowest = std::min(lowest, probes[static_cast<size_t>(frame) * 4 +
                                            static_cast<size_t>(probe)][1]);
        height[static_cast<size_t>(frame)] = lowest;
    }
    // A slow-motion jump can stay airborne for seconds, so the envelope is
    // local: world-height drift over a long take must not read as a jump.
    const int reach = std::min(
        frames, std::max(2, static_cast<int>(std::nearbyint(fps * kReachSeconds))));
    std::vector<double> baseline, smoothed, velocity;
    smoothing::minimum_filter1d(height.data(), frames, 2 * reach + 1, baseline);
    std::vector<bool> raised(static_cast<size_t>(frames), false);
    for (int frame = 0; frame < frames; ++frame)
        raised[static_cast<size_t>(frame)] =
            height[static_cast<size_t>(frame)] - baseline[static_cast<size_t>(frame)] >
            kFloorClearance;
    smoothing::gaussian_filter1d(height.data(), frames, std::max(0.5, fps * 0.03), smoothed);
    smoothing::gradient(smoothed.data(), frames, velocity);
    for (double& value : velocity) value *= fps;

    for (const std::array<int, 2>& run : intervals(raised)) {
        const int first = run[0];
        const int end = run[1];
        int peak = first;
        for (int frame = first; frame < end; ++frame)
            if (smoothed[static_cast<size_t>(frame)] > smoothed[static_cast<size_t>(peak)])
                peak = frame;
        const int low = std::max(0, peak - reach);
        const int high = std::min(frames, peak + reach + 1);
        if (peak == low || peak + 1 == high) continue;
        double left = smoothed[static_cast<size_t>(low)];
        for (int frame = low; frame < peak; ++frame)
            left = std::min(left, smoothed[static_cast<size_t>(frame)]);
        double right = smoothed[static_cast<size_t>(peak + 1)];
        for (int frame = peak + 1; frame < high; ++frame)
            right = std::min(right, smoothed[static_cast<size_t>(frame)]);
        const double top = smoothed[static_cast<size_t>(peak)];
        // Both sides must be observed: a first or last frame is not a landing.
        if (top - std::max(left, right) < kRiseGate) continue;
        int last_before = -1;
        for (int frame = low; frame < peak; ++frame)
            if (smoothed[static_cast<size_t>(frame)] < left + kShoulderBand) last_before = frame;
        int first_after = -1;
        for (int frame = peak + 1; frame < high; ++frame)
            if (smoothed[static_cast<size_t>(frame)] < right + kShoulderBand) {
                first_after = frame;
                break;
            }
        if (last_before < 0 || first_after < 0) continue;
        const int start = last_before + 1;
        int stop = first_after;
        // The landing may return to a different inferred height, so the end is
        // the moment the rapid descent settles, not the old floor value.
        double falling = velocity[static_cast<size_t>(peak + 1)];
        for (int frame = peak + 1; frame <= stop; ++frame) {
            falling = std::min(falling, velocity[static_cast<size_t>(frame)]);
            if (falling < kDescentFast && velocity[static_cast<size_t>(frame)] > kDescentSettled &&
                top - smoothed[static_cast<size_t>(frame)] > kRiseGate) {
                stop = frame;
                break;
            }
        }
        if (static_cast<double>(stop - start) > kSlowestTake * fps) continue;
        for (int frame = start; frame < stop; ++frame) flight[static_cast<size_t>(frame)] = true;
    }
}

}  // namespace correction
