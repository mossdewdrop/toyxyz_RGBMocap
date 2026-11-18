// Camera maths without the service: pose encodings -> extrinsics/intrinsics.
//
// usage: vggt_math --input pose.npz --height 1080 --width 1920 [--target 12]
//                  [--out camera.npz]
//
// `pose.npz` holds `pose_enc` (samples, 9) and `sample_indices` (samples,); the
// output carries the decoded and the interpolated camera plus its y-up form.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/vggt.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string input_text = option(argc, argv, "--input");
    const std::string out_text = option(argc, argv, "--out");
    if (input_text.empty()) {
        std::fprintf(stderr, "usage: vggt_math --input pose.npz --height 1080 --width 1920 "
                             "[--target 12] [--out camera.npz]\n");
        return 2;
    }
    const int height = std::stoi(option(argc, argv, "--height"));
    const int width = std::stoi(option(argc, argv, "--width"));
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: input: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* pose = input.find("pose_enc");
    if (pose == nullptr || pose->shape.size() != 2 || pose->shape[1] != 9) {
        std::fprintf(stderr, "error: pose_enc must be (samples, 9)\n");
        return 1;
    }
    const int samples = static_cast<int>(pose->shape[0]);
    std::vector<int64_t> indices(static_cast<size_t>(samples));
    if (const artifacts::Array* stored = input.find("sample_indices")) {
        if (stored->count() != samples) {
            std::fprintf(stderr, "error: sample_indices must match pose_enc\n");
            return 1;
        }
        std::memcpy(indices.data(), stored->i64(), static_cast<size_t>(samples) * sizeof(int64_t));
    } else {
        for (int index = 0; index < samples; ++index) indices[index] = index;
    }
    const std::string target_text = option(argc, argv, "--target");
    const int target_len = target_text.empty() ? samples : std::stoi(target_text);

    std::vector<float> extrinsic, intrinsic, full_extrinsic, full_intrinsic, yup;
    if (!vggt::decode(pose->f32(), samples, height, width, extrinsic, intrinsic, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (!vggt::interpolate(extrinsic.data(), intrinsic.data(), indices, target_len, full_extrinsic,
                           full_intrinsic, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> camera_rt(static_cast<size_t>(target_len) * 16, 0.0f);
    for (int frame = 0; frame < target_len; ++frame) {
        float* matrix = camera_rt.data() + static_cast<size_t>(frame) * 16;
        for (int index = 0; index < 16; ++index) matrix[index] = index % 5 == 0 ? 1.0f : 0.0f;
        std::memcpy(matrix, full_extrinsic.data() + static_cast<size_t>(frame) * 12,
                    12 * sizeof(float));
    }
    vggt::to_yup(camera_rt.data(), target_len, yup);
    std::printf("samples=%d target=%d\n", samples, target_len);

    if (!out_text.empty()) {
        artifacts::Archive archive;
        const auto add = [&archive](const char* name, const std::vector<float>& values,
                                    std::vector<int64_t> shape) {
            artifacts::Array array = artifacts::Array::make_f32(name, std::move(shape));
            std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
            archive.add(std::move(array));
        };
        add("extrinsic", extrinsic, {samples, 3, 4});
        add("intrinsic", intrinsic, {samples, 3, 3});
        add("camera_RT", camera_rt, {target_len, 4, 4});
        add("camera_RT_yup", yup, {target_len, 4, 4});
        add("K", full_intrinsic, {target_len, 3, 3});
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
