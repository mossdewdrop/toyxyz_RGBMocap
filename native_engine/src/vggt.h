// Camera solving helpers for the VGGT stage.
//
// The service hands back a per-view pose encoding; turning it into extrinsics and
// intrinsics, filling the frames that were not sampled, and flipping to the
// y-up world are pure maths, ported from `mocap/native_vggt.py`.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vggt {

// XYZW quaternions (scalar last) to rotation matrices, one 3x3 per view.
void quat_to_matrix(const float* quat, int count, float* matrix);

// (frames, 9) pose encodings and the *original* frame size -> (frames, 12)
// extrinsics and (frames, 9) intrinsics.
bool decode(const float* pose_encoding, int frames, int height, int width,
            std::vector<float>& extrinsic, std::vector<float>& intrinsic, std::string& error);

// Slerps the sampled rotations and interpolates the rest to every frame.
bool interpolate(const float* extrinsic, const float* intrinsic,
                 const std::vector<int64_t>& sample_indices, int target_len,
                 std::vector<float>& full_extrinsic, std::vector<float>& full_intrinsic,
                 std::string& error);

// Raw camera-to-world from VGGT to the y-up world the motion stage expects.
void to_yup(const float* camera_rt, int frames, std::vector<float>& out);

// The network input size for an aspect ratio, rounded to whole patches.
struct ViewShape {
    int height = 0;
    int width = 0;
};

ViewShape target_shape(int height, int width, int resolution = 512);

// Crops a too-wide or too-tall frame, resizes it and normalises to planar RGB in
// [0, 1). `planar` holds 3 * shape.height * shape.width floats.
bool preprocess(const uint8_t* bgr, int width, int height, const ViewShape& shape, float* planar,
                std::string& error);

}  // namespace vggt
