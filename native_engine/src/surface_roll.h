// Paired surface roll: the approved limb-roll refinement.
//
// Only the eight outgoing limb frames change; no joint position, distal frame or
// source skin is refitted. The method is frozen (paired-surface-refine-2026-10-24)
// and mirrors `mocap/surface_roll.py`: finite centred filters and fixed
// synchronous iterations, so a chunked run sees a bounded history.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace surface_roll {

// One limb: upper, middle and end joint, in the order the reference lists them.
struct Limb {
    int upper;
    int middle;
    int end;
};
const std::vector<Limb>& limbs();

// `points` is frames * 22 world positions, `world` frames * 22 * 9 rotations,
// `rest` the 22 export rest positions and `endpoints` frames * 8 * 4 samples
// (front/back/side_a/side_b for eight surface patches). `out` becomes
// frames * 22 * 9 and starts from a copy of `world`.
bool confidence_solve(const std::vector<std::array<double, 3>>& points,
                      const std::vector<double>& world,
                      const std::vector<std::array<double, 3>>& rest,
                      const std::vector<std::array<double, 3>>& endpoints, int frames, double fps,
                      std::vector<double>& out, std::string& error);

// Two roll degrees of freedom per limb: signed axis agreement plus a surface
// prior, solved by twelve fixed synchronous iterations. `source` (optional, may
// be empty) is the unadjusted frame set the correction is measured against.
bool paired(const std::vector<std::array<double, 3>>& points, const std::vector<double>& world,
            const std::vector<std::array<double, 3>>& rest, int frames, double fps,
            const std::vector<double>& source, std::vector<double>& out, std::string& error);

}  // namespace surface_roll
