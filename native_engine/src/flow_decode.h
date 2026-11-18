// Decode the FlowHMR latent back to SMPL-H parameters.
//
// Mirrors `mocap/native_dit.py:decode` (motion_style "basic"): de-normalise the
// latent slices with the exported statistics, integrate the root velocity into a
// trajectory, and rebuild the per-joint parameters.
#pragma once

#include <string>
#include <vector>

#include "artifacts.h"

namespace flow {

struct Motion {
    int frames = 0;
    std::vector<float> rot6d;                   // 1 x T x 52 x 6
    std::vector<float> shapes;                  // 1 x 1 x 16
    std::vector<float> trans;                   // 1 x T x 3
    std::vector<float> root_rot6d;              // 1 x T x 6
    std::vector<float> body_rot6d;              // 1 x T x 51 x 6
    std::vector<float> local_joints_positions;  // 1 x T x 52 x 3
    std::vector<float> foot_contacts;           // 1 x T x 4
    std::vector<float> smooth_root_pos;         // 1 x T x 3
    std::vector<float> pelvis_world;            // 1 x T x 3
};

// `latent` is (1, frames, 491) float32; `stats` is the exported decode_statistics.
bool decode(const float* latent, int frames, const artifacts::Archive& stats, float fps,
            Motion& motion, std::string& error);

}  // namespace flow
