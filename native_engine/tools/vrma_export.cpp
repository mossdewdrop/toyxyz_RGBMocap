// Writes a VRMA (VRM Animation) from a decoded prediction.
//
// usage: vrma_export --prediction <flow_prediction.npz> --out <take.vrma> [--fps 30]
//
// The rotations are the prediction's own 6D joints, turned into unit quaternions; the rest
// translations come from one frame of `local_joints_positions`, so the file stands up without a
// retarget; the pelvis translation is `trans`.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/glb.h"
#include "../src/smpl.h"
#include "../src/vrma.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::array<float, 4> quaternion_of(const double* matrix) {
    const double trace = matrix[0] + matrix[4] + matrix[8];
    double x, y, z, w;
    if (trace > 0.0) {
        const double scale = 0.5 / std::sqrt(trace + 1.0);
        w = 0.25 / scale;
        x = (matrix[7] - matrix[5]) * scale;
        y = (matrix[2] - matrix[6]) * scale;
        z = (matrix[3] - matrix[1]) * scale;
    } else if (matrix[0] > matrix[4] && matrix[0] > matrix[8]) {
        const double scale = 2.0 * std::sqrt(1.0 + matrix[0] - matrix[4] - matrix[8]);
        w = (matrix[7] - matrix[5]) / scale;
        x = 0.25 * scale;
        y = (matrix[1] + matrix[3]) / scale;
        z = (matrix[2] + matrix[6]) / scale;
    } else if (matrix[4] > matrix[8]) {
        const double scale = 2.0 * std::sqrt(1.0 + matrix[4] - matrix[0] - matrix[8]);
        w = (matrix[2] - matrix[6]) / scale;
        x = (matrix[1] + matrix[3]) / scale;
        y = 0.25 * scale;
        z = (matrix[5] + matrix[7]) / scale;
    } else {
        const double scale = 2.0 * std::sqrt(1.0 + matrix[8] - matrix[0] - matrix[4]);
        w = (matrix[3] - matrix[1]) / scale;
        x = (matrix[2] + matrix[6]) / scale;
        y = (matrix[5] + matrix[7]) / scale;
        z = 0.25 * scale;
    }
    const double norm = std::sqrt(x * x + y * y + z * z + w * w);
    const double scale = norm > 1e-12 ? 1.0 / norm : 1.0;
    return {static_cast<float>(x * scale), static_cast<float>(y * scale),
            static_cast<float>(z * scale), static_cast<float>(w * scale)};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string prediction_path = option(argc, argv, "--prediction");
    const std::string out_path = option(argc, argv, "--out");
    if (prediction_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: vrma_export --prediction <flow_prediction.npz> "
                             "--out <take.vrma> [--fps 30]\n");
        return 2;
    }
    double fps = 30.0;
    if (const std::string text = option(argc, argv, "--fps"); !text.empty())
        fps = std::atof(text.c_str());

    std::string error;
    artifacts::Archive prediction;
    if (!artifacts::load_any(prediction_path, prediction, error)) {
        std::fprintf(stderr, "vrma_export: prediction: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* rot6d = prediction.find("rot6d");
    if (rot6d == nullptr || rot6d->dtype != artifacts::Dtype::F32 || rot6d->shape.size() != 4) {
        std::fprintf(stderr, "vrma_export: the prediction has no (1, frames, joints, 6) rot6d\n");
        return 1;
    }
    const int64_t frames = rot6d->shape[1];
    const int64_t joints = rot6d->shape[2];
    if (frames <= 0 || joints < 52) {
        std::fprintf(stderr, "vrma_export: the prediction has %lld frames of %lld joints; a VRMA "
                             "needs the 52-joint body\n",
                     static_cast<long long>(frames), static_cast<long long>(joints));
        return 1;
    }
    std::vector<double> matrices;
    smpl::rot6d_to_matrix(rot6d->f32(), static_cast<int>(frames * joints), matrices);
    std::vector<float> rotations(static_cast<size_t>(frames) * 52 * 4);
    for (int64_t index = 0; index < frames * 52; ++index) {
        const std::array<float, 4> quaternion = quaternion_of(&matrices[static_cast<size_t>(index) * 9]);
        for (int component = 0; component < 4; ++component)
            rotations[static_cast<size_t>(index) * 4 + static_cast<size_t>(component)] =
                quaternion[static_cast<size_t>(component)];
    }

    const artifacts::Array* translation = prediction.find("trans");
    if (translation == nullptr || translation->dtype != artifacts::Dtype::F32 ||
        translation->count() < static_cast<size_t>(frames) * 3) {
        std::fprintf(stderr, "vrma_export: the prediction has no (1, frames, 3) translation\n");
        return 1;
    }
    std::vector<float> hips(static_cast<size_t>(frames) * 3);
    std::memcpy(hips.data(),
                translation->f32() + translation->count() - static_cast<size_t>(frames) * 3,
                static_cast<size_t>(frames) * 3 * sizeof(float));

    // One frame of the local joint positions is the rest skeleton the node offsets are read
    // from. A prediction without it still writes: the bones then sit at the origin and the
    // consumer retargets onto its own rest, which is what the format is for.
    std::vector<float> rest;
    if (const artifacts::Array* local = prediction.find("local_joints_positions");
        local != nullptr && local->dtype == artifacts::Dtype::F32 &&
        local->count() >= static_cast<size_t>(52) * 3) {
        rest.assign(local->f32(), local->f32() + 52 * 3);
    }

    vrma::Input input;
    input.frames = static_cast<int>(frames);
    input.fps = fps;
    input.rotations = &rotations;
    input.hips = &hips;
    input.rest = rest.empty() ? nullptr : &rest;

    glb::Document document;
    if (!vrma::document(input, document, error)) {
        std::fprintf(stderr, "vrma_export: %s\n", error.c_str());
        return 1;
    }
    if (!glb::write(out_path, document, error)) {
        std::fprintf(stderr, "vrma_export: %s\n", error.c_str());
        return 1;
    }
    std::printf("vrma: %d frames, %d humanoid bones, fps %.3f -> %s\n", input.frames,
                static_cast<int>(document.nodes.size()), fps, out_path.c_str());
    return 0;
}
