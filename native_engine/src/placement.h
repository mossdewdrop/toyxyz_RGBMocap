// Rigid FlowHMR WV placement: one shared scene basis, one constant XZ offset per
// actor and one camera height.
//
// This mirrors `mocap/flow_placement.py` operation for operation, because the
// numbers have to match the reference: the take's own WV heading is transported
// into the scene heading, and the only fitted quantity is a constant offset,
// taken from the SAM pelvis anchors. Nothing here scales or bends a body, and the
// prediction's own numbers are never rewritten in place.
#pragma once

#include <string>
#include <vector>

namespace placement {

constexpr int kVersion = 2;

// Anchors are only read from the head of the clip, as the reference does.
constexpr int kAnchorFrames = 30;
// A pelvis closer than this to the camera carries no usable depth.
constexpr double kMinimumDepth = 0.05;

struct Fit {
    double rotation[9] = {};      // take WV -> scene WV
    double scene_basis[9] = {};   // rows: right, up, forward
    double offset[3] = {};        // constant offset, its Y component always 0
    double camera_height = 0.0;   // the camera's height above the scene floor
    double residual_mean = 0.0;   // anchor reprojection error, metres
    double residual_max = 0.0;
};

// Gravity-aligned basis of a camera rotation: rows are the right, up and forward
// axes of the heading the camera looks along.
bool wv_basis(const double rotation[9], double basis[9], std::string& error);

// `pelvis` is (frames, 3) row-major, `cameras` (frames, 16) row-major
// `camera_RT_yup`, `anchors` (count, 4) row-major `[frame, x, y, z]` with the
// pelvis in metres in the original camera frame. `scene_first` is the first
// camera rotation of the scene the actor is placed into.
bool fit(const std::vector<double>& pelvis, const std::vector<float>& cameras,
         const std::vector<float>& anchors, const double scene_first[9], Fit& out,
         std::string& error);

// The placed root translation per frame: the pelvis is rotated into the scene and
// shifted by the constant offset, then turned back into a root translation by
// taking the rest pelvis off again.
void place_translation(const Fit& fit, const double rest[3], int frames, const float* trans,
                       std::vector<float>& out);

// The scene camera a placed actor is viewed with: the take camera with its own
// heading folded out, and its translation reduced to the camera's height above the
// shared floor. One static view serves the whole scene.
bool scene_camera(const double rotation[9], double camera_height, double out[16],
                  std::string& error);

}  // namespace placement
