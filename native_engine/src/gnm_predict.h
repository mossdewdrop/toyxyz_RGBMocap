// GNM prediction-side geometry and decode, mirroring the reference Python:
// ROI framing (`Rectangle.set_aspect_ratio` + `expand`, `ROI.from_box`), the
// OpenCV `warpAffine` ROI extraction (`ROI.extract_image`), ROI-to-image point
// mapping, and rotation-matrix -> axis-angle (scipy `Rotation.as_rotvec`).
//
// Used by the GNM backend of `face_track`: GLR and GMR both take a square ROI
// with an expansion factor, in RGB uint8, extracted with bilinear sampling.
#pragma once

#include <cstdint>
#include <vector>

namespace gnm {

struct Rect {
    double left = 0.0;
    double top = 0.0;
    double width = 0.0;
    double height = 0.0;
    double right() const { return left + width; }
    double bottom() const { return top + height; }
    double centre_x() const { return left + width * 0.5; }
    double centre_y() const { return top + height * 0.5; }
    double area() const { return width * height; }
};

// Rectangle.set_aspect_ratio (keeps the larger-area framing about the centre).
Rect set_aspect_ratio(const Rect& box, double aspect);
// Rectangle.expand: scale about the centre by 1 + factor.
Rect expand(const Rect& box, double factor);
double iou(const Rect& a, const Rect& b);
Rect box_from_points(const float* xy, int count);

enum class Border { Replicate, Constant, Reflect };

struct Roi {
    Rect source;
    int dest_width = 0;
    int dest_height = 0;
};

// ROI.from_box: aspect-fit to the destination size, then expand(expansion).
Roi roi_from_box(const Rect& box, int dest_width, int dest_height, double expansion);
// ROI.map_roi_points_to_source for (x, y) pairs.
void map_roi_points_to_source(const Roi& roi, const float* in_xy, int count, float* out_xy);

// Input is 3-channel BGR row-major (the clip decoder's order); output is
// dest_height x dest_width RGB uint8, sampled bilinearly like cv2.warpAffine
// with INTER_LINEAR and the given border mode (pixel centres on integers).
void extract_roi(const uint8_t* bgr, int width, int height, const Roi& roi, Border border,
                 uint8_t* out_rgb);

// Rotation matrices (joints * 9 floats, row-major) to axis-angle rotation
// vectors (joints * 3 floats, radians), the scipy convention (angle in [0, pi]).
void rotation_matrices_to_rotvec(const float* matrices, int joints, float* out);

// The fitter's default camera intrinsics for an image: focal = max(width,
// height) on both axes, principal point at the image centre (the reference
// `IntrinsicsFromImageSizeProcessor`). Row-major 3x3.
void image_intrinsics(int width, int height, double out[9]);

// The same intrinsics mapped into the crop pixel space of `roi` (the
// `source_to_roi @ K` product the GMR camera signature takes as
// `camera_to_image`), row-major 3x3 floats.
void crop_intrinsics(const double intrinsics[9], const Roi& roi, float out[9]);

}  // namespace gnm
