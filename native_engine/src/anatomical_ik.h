// Physical reach of the two leg chains, used to decide how far the pelvis may
// drop or lift before a contact goal becomes unreachable.
//
// Only the source's non-hinge components are fixed here, so these lengths are
// per frame: the maximum reach of a leg depends on the current hip rotation, not
// on the rest pose alone. Mirrors `mocap/anatomical_ik.py` and the two reach
// helpers in `mocap/correction.py`.
#pragma once

#include <array>
#include <vector>

namespace anatomical {

// Maximum physical reach in metres, per frame and per leg (0 = left).
// `rest` holds the 22 SMPL-X joints and `world` is frames * 22 * 9 row-major
// world rotations; `lengths` receives frames * 2 values.
void reach_lengths(const std::vector<std::array<double, 3>>& rest,
                   const std::vector<double>& world, int frames, std::vector<double>& lengths);

// Physical minimum reach at the native solver's 160 degree flex limit.
void minimum_reach_lengths(const std::vector<std::array<double, 3>>& rest,
                           const std::vector<double>& world, int frames,
                           std::vector<double>& lengths);

// Minimum downward pelvis move that keeps both support legs inside their
// maximum reach, with a small singularity margin. `hips` and `targets` are
// frames * 2 world positions; the result is one value per frame, at most 25 cm.
void reachable_drop(const std::vector<std::array<double, 3>>& hips,
                    const std::vector<std::array<double, 3>>& targets,
                    const std::vector<double>& lengths,
                    const std::vector<std::array<bool, 2>>& active, int frames,
                    std::vector<double>& out);

// Small upward reach compensation for deep crouches: lowering alone can make a
// target too close when knee flexion is limited. One value per frame, at most
// 12 cm.
void reachable_lift(const std::vector<std::array<double, 3>>& hips,
                    const std::vector<std::array<double, 3>>& targets,
                    const std::vector<double>& minimum, const std::vector<double>& maximum,
                    const std::vector<std::array<bool, 2>>& active, int frames,
                    std::vector<double>& out);

}  // namespace anatomical
