#include "palm_tracks.h"

#include <algorithm>
#include <cmath>

namespace palm_tracks {
namespace {

double median_of(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) return values[middle];
    return 0.5 * (values[middle - 1] + values[middle]);
}

}  // namespace

void Tracks::build(const std::vector<std::array<double, 3>>& points, int frames,
                   const std::array<std::vector<std::array<int, 2>>, 2>& ranges, double floor,
                   bool flat) {
    phases_[0].clear();
    phases_[1].clear();
    if (frames <= 0 || static_cast<int>(points.size()) != frames * 2) return;
    for (int hand = 0; hand < 2; ++hand) {
        const size_t side = static_cast<size_t>(hand);
        for (size_t index = 0; index < ranges[side].size(); ++index) {
            const int start = std::max(0, ranges[side][index][0]);
            const int end = std::min(frames, ranges[side][index][1]);
            if (end <= start) continue;
            Phase phase;
            phase.start = start;
            phase.end = end;
            phase.stance = static_cast<int>(index);
            std::array<double, 3> anchor{0.0, 0.0, 0.0};
            std::vector<double> heights;
            for (int frame = start; frame < end; ++frame) {
                const std::array<double, 3>& point =
                    points[static_cast<size_t>(frame) * 2 + side];
                for (int axis = 0; axis < 3; ++axis)
                    anchor[static_cast<size_t>(axis)] += point[static_cast<size_t>(axis)];
                heights.push_back(point[1]);
            }
            const double count = static_cast<double>(end - start);
            for (int axis = 0; axis < 3; ++axis) anchor[static_cast<size_t>(axis)] /= count;
            anchor[1] = flat ? floor : median_of(heights);
            phase.anchor = anchor;
            phases_[side].push_back(phase);
        }
    }
}

void Tracks::window(int hand, int first, int last,
                    const std::map<int, std::vector<double>>& stance_weights,
                    std::vector<std::array<double, 3>>& target) const {
    target.assign(static_cast<size_t>(std::max(0, last - first)), std::array<double, 3>{});
    const std::vector<Phase>& phases = phases_[hand];
    if (phases.empty() || last <= first) return;
    // The owning phase is the last one whose start is at or before the frame.
    for (int frame = first; frame < last; ++frame) {
        size_t owner = 0;
        for (size_t index = 0; index < phases.size(); ++index)
            if (phases[index].start <= frame) owner = index;
        target[static_cast<size_t>(frame - first)] = phases[owner].anchor;
    }
    if (stance_weights.empty()) return;
    std::vector<double> weights(static_cast<size_t>(last - first), 0.0);
    std::vector<std::array<double, 3>> mixed(static_cast<size_t>(last - first),
                                             std::array<double, 3>{});
    for (const auto& entry : stance_weights) {
        const Phase* phase = nullptr;
        for (const Phase& candidate : phases)
            if (candidate.stance == entry.first) phase = &candidate;
        if (phase == nullptr) continue;
        if (static_cast<int>(entry.second.size()) != last - first) continue;
        for (int frame = first; frame < last; ++frame) {
            const size_t slot = static_cast<size_t>(frame - first);
            const double weight = entry.second[slot];
            weights[slot] += weight;
            for (int axis = 0; axis < 3; ++axis)
                mixed[slot][static_cast<size_t>(axis)] +=
                    phase->anchor[static_cast<size_t>(axis)] * weight;
        }
    }
    for (int frame = first; frame < last; ++frame) {
        const size_t slot = static_cast<size_t>(frame - first);
        if (!(weights[slot] > 0.0)) continue;
        for (int axis = 0; axis < 3; ++axis)
            target[slot][static_cast<size_t>(axis)] =
                mixed[slot][static_cast<size_t>(axis)] / weights[slot];
    }
}

}  // namespace palm_tracks
