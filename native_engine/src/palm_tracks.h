// Palm support phases and the target a bounded window asks for.
//
// Mirrors `mocap/palm_contact.py:Tracks`: one phase per requested hand range, with
// the anchor height taken from the floor (flat) or the range's median (multi
// level), and a per-frame target that can be blended between stances.
#pragma once

#include <array>
#include <map>
#include <vector>

namespace palm_tracks {

struct Phase {
    int start = 0;
    int end = 0;
    int stance = 0;
    std::array<double, 3> anchor{0.0, 0.0, 0.0};
};

class Tracks {
public:
    // `points` is frames * 2 palm positions; `ranges` holds the requested intervals
    // per hand. `flat` picks the floor as the anchor height, otherwise the median.
    void build(const std::vector<std::array<double, 3>>& points, int frames,
               const std::array<std::vector<std::array<int, 2>>, 2>& ranges, double floor,
               bool flat);

    const std::vector<Phase>& phases(int hand) const { return phases_[hand]; }

    // Per-frame target over [first, last). When `stance_weights` is given, frames
    // whose weights are non-zero take the weighted anchor mixture instead.
    void window(int hand, int first, int last,
                const std::map<int, std::vector<double>>& stance_weights,
                std::vector<std::array<double, 3>>& target) const;

private:
    std::array<std::vector<Phase>, 2> phases_;
};

}  // namespace palm_tracks
