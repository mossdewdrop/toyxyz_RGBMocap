// Solve one scene camera with the VGGT service.
//
// usage: vggt_camera --frames frames.npz [--interval 1] [--resolution 512] [--gpu]
//                    [--out camera.npz]
//
// `frames.npz` holds uint8 BGR frames. Views are sampled every `interval` frames
// plus the last one, solved by the resident service, then filled back to every
// frame the same way the pipeline does.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/services.h"
#include "../src/vggt.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string frames_text = option(argc, argv, "--frames");
    const std::string out_text = option(argc, argv, "--out");
    if (frames_text.empty()) {
        std::fprintf(stderr, "usage: vggt_camera --frames frames.npz [--interval 1] "
                             "[--resolution 512] [--gpu] [--out camera.npz]\n");
        return 2;
    }
    const std::string interval_text = option(argc, argv, "--interval");
    const int interval = interval_text.empty() ? 1 : std::stoi(interval_text);
    const std::string resolution_text = option(argc, argv, "--resolution");
    const int resolution = resolution_text.empty() ? 512 : std::stoi(resolution_text);
    std::string error;

    artifacts::Archive frame_archive;
    if (!artifacts::load_any(frames_text, frame_archive, error)) {
        std::fprintf(stderr, "error: frames: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* frames = frame_archive.find("frames");
    if (frames == nullptr || frames->shape.size() != 4) {
        std::fprintf(stderr, "error: expected (N, H, W, 3) frames\n");
        return 1;
    }
    const int count = static_cast<int>(frames->shape[0]);
    const int height = static_cast<int>(frames->shape[1]);
    const int width = static_cast<int>(frames->shape[2]);

    std::vector<int64_t> sample_indices;
    if (const artifacts::Array* stored = frame_archive.find("sample_indices")) {
        sample_indices.assign(stored->i64(), stored->i64() + stored->count());
    } else {
        for (int frame = 0; frame < count; frame += interval) sample_indices.push_back(frame);
        if (!sample_indices.empty() && sample_indices.back() != count - 1)
            sample_indices.push_back(count - 1);
    }
    const int samples = static_cast<int>(sample_indices.size());

    const vggt::ViewShape shape = vggt::target_shape(height, width, resolution);
    const size_t image_floats =
        3ull * static_cast<size_t>(shape.height) * static_cast<size_t>(shape.width);
    std::vector<float> images(image_floats * static_cast<size_t>(samples));
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    for (int index = 0; index < samples; ++index) {
        const uint8_t* frame =
            frames->u8() + frame_bytes * static_cast<size_t>(sample_indices[index]);
        if (!vggt::preprocess(frame, width, height, shape,
                              images.data() + image_floats * static_cast<size_t>(index), error)) {
            std::fprintf(stderr, "error: view %d: %s\n", index, error.c_str());
            return 1;
        }
    }

    const std::string root_text = option(argc, argv, "--root");
    const std::string root =
        root_text.empty() ? services::app_root() : root_text;
    services::Vggt service;
    if (!service.start(root, flag(argc, argv, "--gpu"), error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> pose_encoding;
    int dimension = 0;
    const bool solved = service.pose_encoding(images.data(), samples, shape.height, shape.width,
                                             pose_encoding, dimension, error);
    service.stop();
    if (!solved) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (dimension != 9) {
        std::fprintf(stderr, "error: expected 9 pose values per view, got %d\n", dimension);
        return 1;
    }

    std::vector<float> extrinsic, intrinsic, full_extrinsic, full_intrinsic;
    if (!vggt::decode(pose_encoding.data(), samples, height, width, extrinsic, intrinsic, error) ||
        !vggt::interpolate(extrinsic.data(), intrinsic.data(), sample_indices, count,
                           full_extrinsic, full_intrinsic, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> camera_rt(static_cast<size_t>(count) * 16, 0.0f);
    for (int frame = 0; frame < count; ++frame) {
        float* matrix = camera_rt.data() + static_cast<size_t>(frame) * 16;
        for (int index = 0; index < 16; ++index) matrix[index] = index % 5 == 0 ? 1.0f : 0.0f;
        std::memcpy(matrix, full_extrinsic.data() + static_cast<size_t>(frame) * 12,
                    12 * sizeof(float));
    }
    std::vector<float> yup;
    vggt::to_yup(camera_rt.data(), count, yup);
    std::printf("frames=%d views=%d view_size=%dx%d\n", count, samples, shape.width, shape.height);

    if (!out_text.empty()) {
        artifacts::Archive archive;
        const auto add = [&archive](const char* name, const std::vector<float>& values,
                                    std::vector<int64_t> shape_out) {
            artifacts::Array array = artifacts::Array::make_f32(name, std::move(shape_out));
            std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
            archive.add(std::move(array));
        };
        add("camera_RT", camera_rt, {count, 4, 4});
        add("RT", camera_rt, {count, 4, 4});
        add("RT_vggt", camera_rt, {count, 4, 4});
        add("camera_RT_yup", yup, {count, 4, 4});
        add("K", full_intrinsic, {count, 3, 3});
        const int64_t source_size[2] = {height, width};
        artifacts::Array sizes = artifacts::Array::make_i64("image_size_hw", {2});
        std::memcpy(sizes.bytes.data(), source_size, sizeof(source_size));
        archive.add(std::move(sizes));
        const int64_t view_size[2] = {shape.height, shape.width};
        artifacts::Array view_sizes = artifacts::Array::make_i64("vggt_image_size_hw", {2});
        std::memcpy(view_sizes.bytes.data(), view_size, sizeof(view_size));
        archive.add(std::move(view_sizes));
        artifacts::Array samples_array =
            artifacts::Array::make_i64("camera_sample_indices", {samples});
        std::memcpy(samples_array.bytes.data(), sample_indices.data(),
                    sample_indices.size() * sizeof(int64_t));
        archive.add(std::move(samples_array));
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
