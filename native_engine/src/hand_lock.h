// Palm contact timing and the arm-only solve.
//
// Mirrors the algorithmic core of `mocap/hand_lock.py`: geometric palm contact
// detection, one anchor per stance, and a calibrated elbow increment that keeps
// the source's arm branch. The torso and the solved legs are never touched.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace hand_lock {

struct Segment {
    int hand = 0;
    int start = 0;
    int end = 0;
    std::array<double, 3> anchor{0.0, 0.0, 0.0};
};

// `points` is frames * 2 palm positions, `joints` frames * 22 joint positions.
// `active` (frames * 2), `anchors` (frames * 2 * 3) and `segments` come back
// filled; `automatic` reports the detected intervals per hand. When `manual` is
// non-null the user's intervals replace the detection.
void plan(const std::vector<std::array<double, 3>>& points,
          const std::vector<std::array<double, 3>>& joints, int frames, double fps, bool flat,
          double floor, bool weak, std::vector<std::array<bool, 2>>& active,
          std::vector<std::array<double, 3>>& anchors, std::vector<Segment>& segments,
          std::array<std::vector<std::array<int, 2>>, 2>& automatic,
          const std::array<std::vector<std::array<int, 2>>, 2>* manual = nullptr);

// Solves the arms towards `targets` (frames * 2 * 3) where `active` is set and
// writes the shoulder/elbow/wrist rotations back into `quats`.
bool solve(const std::vector<std::array<double, 3>>& rest, const std::vector<float>& roots,
           const std::vector<float>& quats, int frames,
           const std::vector<std::array<double, 3>>& targets,
           const std::vector<std::array<bool, 2>>& active, std::vector<float>& out,
           std::string& error);

}  // namespace hand_lock
