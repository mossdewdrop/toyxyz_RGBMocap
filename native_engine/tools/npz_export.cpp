// Writes the take as an NPZ archive — the pose in the neutral form a research tool or a Blender
// script expects, with no character offsets baked in.
//
// usage: npz_export --prediction <flow_prediction.npz> --out <out.npz> [--fps 30]
//
//   poses            (frames, 52, 3) float32   axis-angle, root space
//   trans            (frames, 3)    float32   pelvis translation, root space
//   betas            (1, 16)        float32   body shape
//   mocap_framerate  scalar         float64   the clip's rate
//   fps              scalar         float64   the same number, the name this tree uses
//
// The rotations come from the prediction's own 6D encoding through `smpl::rot6d_to_matrix`, so
// the archive is the same motion the BVH/FBX deliverable is built from, not a re-derivation.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/smpl.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

// Rodrigues' inverse: the rotation vector a matrix represents, in radians.
void matrix_to_axis_angle(const double* matrix, double* out) {
    const double trace = matrix[0] + matrix[4] + matrix[8];
    const double cosine = (std::min)(1.0, (std::max)(-1.0, (trace - 1.0) * 0.5));
    const double angle = std::acos(cosine);
    const double skew[3] = {matrix[7] - matrix[5], matrix[2] - matrix[6],
                            matrix[3] - matrix[1]};
    const double length = std::sqrt(skew[0] * skew[0] + skew[1] * skew[1] + skew[2] * skew[2]);
    if (angle < 1e-8) {
        // 0 or 2pi: the skew part is the rotation vector to first order.
        out[0] = skew[0] * 0.5;
        out[1] = skew[1] * 0.5;
        out[2] = skew[2] * 0.5;
        return;
    }
    if (length < 1e-8) {
        // A half turn: the axis is in the symmetric part's largest diagonal.
        const double xx = (std::max)(0.0, (matrix[0] + 1.0) * 0.5);
        const double yy = (std::max)(0.0, (matrix[4] + 1.0) * 0.5);
        const double zz = (std::max)(0.0, (matrix[8] + 1.0) * 0.5);
        double axis[3] = {std::sqrt(xx), std::sqrt(yy), std::sqrt(zz)};
        if (axis[0] >= axis[1] && axis[0] >= axis[2]) {
            axis[1] = matrix[1] >= 0.0 ? axis[1] : -axis[1];
            axis[2] = matrix[2] >= 0.0 ? axis[2] : -axis[2];
        } else if (axis[1] >= axis[2]) {
            axis[0] = matrix[1] >= 0.0 ? axis[0] : -axis[0];
            axis[2] = matrix[5] >= 0.0 ? axis[2] : -axis[2];
        } else {
            axis[0] = matrix[2] >= 0.0 ? axis[0] : -axis[0];
            axis[1] = matrix[5] >= 0.0 ? axis[1] : -axis[1];
        }
        for (int axis_index = 0; axis_index < 3; ++axis_index)
            out[axis_index] = axis[axis_index] * angle;
        return;
    }
    const double scale = angle / length;
    out[0] = skew[0] * scale;
    out[1] = skew[1] * scale;
    out[2] = skew[2] * scale;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string prediction_path = option(argc, argv, "--prediction");
    const std::string out_path = option(argc, argv, "--out");
    if (prediction_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: npz_export --prediction <flow_prediction.npz> --out <out.npz> "
                             "[--fps 30]\n");
        return 2;
    }
    double fps = 30.0;
    if (const std::string text = option(argc, argv, "--fps"); !text.empty())
        fps = std::atof(text.c_str());

    std::string error;
    artifacts::Archive prediction;
    if (!artifacts::load_any(prediction_path, prediction, error)) {
        std::fprintf(stderr, "npz_export: prediction: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* rot6d = prediction.find("rot6d");
    if (rot6d == nullptr || rot6d->dtype != artifacts::Dtype::F32 ||
        rot6d->shape.size() != 4) {
        std::fprintf(stderr, "npz_export: the prediction has no (1, frames, joints, 6) "
                             "rot6d array\n");
        return 1;
    }
    const int64_t frames = rot6d->shape[1];
    const int64_t joints = rot6d->shape[2];
    if (frames <= 0 || joints <= 0) {
        std::fprintf(stderr, "npz_export: the prediction declares no frames\n");
        return 1;
    }

    std::vector<double> matrices;
    smpl::rot6d_to_matrix(rot6d->f32(), static_cast<int>(frames * joints), matrices);

    artifacts::Archive archive;
    artifacts::Array poses =
        artifacts::Array::make_f32("poses", {frames, joints, int64_t{3}});
    for (int64_t index = 0; index < frames * joints; ++index) {
        double vector[3] = {0.0, 0.0, 0.0};
        matrix_to_axis_angle(&matrices[static_cast<size_t>(index) * 9], vector);
        float* into = &poses.f32()[static_cast<size_t>(index) * 3];
        into[0] = static_cast<float>(vector[0]);
        into[1] = static_cast<float>(vector[1]);
        into[2] = static_cast<float>(vector[2]);
    }
    archive.add(std::move(poses));

    // The pelvis translation: `trans` when the decoder wrote it, `smooth_root_pos` otherwise.
    const artifacts::Array* translation = prediction.find("trans");
    if (translation == nullptr || translation->dtype != artifacts::Dtype::F32 ||
        translation->count() < static_cast<size_t>(frames) * 3)
        translation = prediction.find("smooth_root_pos");
    if (translation == nullptr || translation->dtype != artifacts::Dtype::F32 ||
        translation->count() < static_cast<size_t>(frames) * 3) {
        std::fprintf(stderr, "npz_export: the prediction has no (1, frames, 3) translation\n");
        return 1;
    }
    artifacts::Array trans = artifacts::Array::make_f32("trans", {frames, int64_t{3}});
    // A (1, frames, 3) array is contiguous already; the copy makes the shape explicit.
    std::memcpy(trans.f32(),
                translation->f32() + (translation->count() - static_cast<size_t>(frames) * 3),
                static_cast<size_t>(frames) * 3 * sizeof(float));
    archive.add(std::move(trans));

    if (const artifacts::Array* shapes = prediction.find("shapes");
        shapes != nullptr && shapes->dtype == artifacts::Dtype::F32 && shapes->count() >= 16) {
        artifacts::Array betas = artifacts::Array::make_f32("betas", {int64_t{1}, int64_t{16}});
        std::memcpy(betas.f32(), shapes->f32(), 16 * sizeof(float));
        archive.add(std::move(betas));
    }

    artifacts::Array rate = artifacts::Array::make_f64("mocap_framerate", {});
    rate.f64()[0] = fps;
    archive.add(std::move(rate));
    artifacts::Array same = artifacts::Array::make_f64("fps", {});
    same.f64()[0] = fps;
    archive.add(std::move(same));

    if (!artifacts::save_npz(out_path, archive, error)) {
        std::fprintf(stderr, "npz_export: %s\n", error.c_str());
        return 1;
    }
    std::printf("npz: %lld frames, %lld joints, fps %.3f -> %s\n",
                static_cast<long long>(frames), static_cast<long long>(joints), fps,
                out_path.c_str());
    return 0;
}
