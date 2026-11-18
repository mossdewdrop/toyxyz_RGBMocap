// HaMeR hand crops and the temporal smoothing of its finger rotations.
//
// The graph takes one 256x256 crop per hand per frame: a square window around
// the box centre, mirrored for the left hand, converted to BGR, normalised with
// the ImageNet statistics and with its 32-pixel side bars removed. The rotations
// that come back are smoothed along time and projected back onto SO(3).
#pragma once

#include <cstdint>
#include <vector>

namespace hand_crop {

constexpr int kPatchSize = 256;
constexpr int kCropAspectWidth = 192;
constexpr int kCropAspectHeight = 256;
constexpr int kSideBars = 32;

// Grows a (width, height) box to the target aspect ratio.
void expand_to_aspect(double width, double height, double target_width, double target_height,
                      double& out_width, double& out_height);

// One square crop around the centre, resized to `patch`, optionally mirrored.
// Pixels outside the image are black, like the reference's border constant.
void crop(const uint8_t* rgb, int width, int height, double centre_x, double centre_y,
          double box, int patch, bool flip, std::vector<uint8_t>& out);

// The normalised 3 x height x (width - 2 * kSideBars) patch the graph consumes.
// `box` is (x1, y1, x2, y2) and `side` 0 mirrors the crop (the left hand).
void prepare(const uint8_t* rgb, int width, int height, const double* box, int side,
             std::vector<float>& out);

// A normalised 1D Gaussian, and the smoothing the pass applies to a sequence of
// rotation matrices (frames * 9, row-major), projected back onto SO(3).
std::vector<float> gaussian_kernel(double sigma);

void smooth_rotations(std::vector<float>& matrices, int frames, double sigma);

// Gaussian smoothing along the first axis with replicate padding, matching the
// reference for any trailing dimension. `values` is frames * row_size.
std::vector<float> gaussian_smooth(const std::vector<float>& values, int frames, int row_size,
                                   const std::vector<float>& kernel);

}  // namespace hand_crop
