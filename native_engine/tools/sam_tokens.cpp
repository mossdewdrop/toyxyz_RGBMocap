// FlowHMR token extraction through the SAM service.
//
// usage: sam_tokens --frames frames.npz --boxes boxes.npz [--gpu] [--out tokens.npz]
//
// `frames.npz` holds uint8 BGR frames and `boxes.npz` one (x1, y1, x2, y2) box per
// frame. The intrinsics follow the pipeline's fixed heuristic: focal length is the
// frame diagonal and the principal point is the centre.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/services.h"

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
    const std::string boxes_text = option(argc, argv, "--boxes");
    const std::string out_text = option(argc, argv, "--out");
    if (frames_text.empty() || boxes_text.empty()) {
        std::fprintf(stderr, "usage: sam_tokens --frames frames.npz --boxes boxes.npz [--gpu] "
                             "[--out tokens.npz]\n");
        return 2;
    }
    std::string error;
    artifacts::Archive frame_archive, box_archive;
    if (!artifacts::load_any(frames_text, frame_archive, error)) {
        std::fprintf(stderr, "error: frames: %s\n", error.c_str());
        return 1;
    }
    if (!artifacts::load_any(boxes_text, box_archive, error)) {
        std::fprintf(stderr, "error: boxes: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* frames = frame_archive.find("frames");
    const artifacts::Array* boxes = box_archive.find("boxes");
    if (frames == nullptr || frames->shape.size() != 4 || boxes == nullptr ||
        boxes->shape.size() != 2 || boxes->shape[1] != 4) {
        std::fprintf(stderr, "error: expected (N, H, W, 3) frames and (N, 4) boxes\n");
        return 1;
    }
    const int count = static_cast<int>(frames->shape[0]);
    const int height = static_cast<int>(frames->shape[1]);
    const int width = static_cast<int>(frames->shape[2]);
    if (boxes->shape[0] != count) {
        std::fprintf(stderr, "error: boxes and frames disagree on the frame count\n");
        return 1;
    }
    const float focal = std::hypot(static_cast<float>(width), static_cast<float>(height));
    const float intrinsic[9] = {focal, 0.0f, width / 2.0f, 0.0f, focal, height / 2.0f,
                                0.0f, 0.0f, 1.0f};

    const std::string root_text = option(argc, argv, "--root");
    const std::string root =
        root_text.empty() ? services::app_root() : root_text;
    services::Sam sam;
    if (!sam.start(root, flag(argc, argv, "--gpu"), error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    std::vector<float> tokens(static_cast<size_t>(count) * services::Sam::kTokenDim, 0.0f);
    std::vector<float> cam_t(static_cast<size_t>(count) * 3, 0.0f);
    std::vector<float> hips(static_cast<size_t>(count) * 6, 0.0f);
    std::vector<float> hands(static_cast<size_t>(count) * 8, 0.0f);
    std::vector<float> result;
    for (int index = 0; index < count; ++index) {
        const uint8_t* frame = frames->u8() + frame_bytes * static_cast<size_t>(index);
        if (!sam.token(frame, width, height, boxes->f32() + static_cast<size_t>(index) * 4,
                       intrinsic, result, error)) {
            std::fprintf(stderr, "error: frame %d: %s\n", index, error.c_str());
            sam.stop();
            return 1;
        }
        std::memcpy(tokens.data() + static_cast<size_t>(index) * services::Sam::kTokenDim,
                    result.data(), services::Sam::kTokenDim * sizeof(float));
        std::memcpy(cam_t.data() + static_cast<size_t>(index) * 3,
                    result.data() + services::Sam::kTokenDim, 3 * sizeof(float));
        std::memcpy(hips.data() + static_cast<size_t>(index) * 6,
                    result.data() + services::Sam::kTokenDim + 3, 6 * sizeof(float));
        std::memcpy(hands.data() + static_cast<size_t>(index) * 8,
                    result.data() + services::Sam::kTokenDim + 9, 8 * sizeof(float));
    }
    sam.stop();
    std::printf("frames=%d token_dim=%d\n", count, services::Sam::kTokenDim);

    if (!out_text.empty()) {
        artifacts::Archive archive;
        artifacts::Array token_array = artifacts::Array::make_f32(
            "tokens", {count, services::Sam::kTokenDim});
        std::memcpy(token_array.bytes.data(), tokens.data(), tokens.size() * sizeof(float));
        archive.add(std::move(token_array));
        artifacts::Array translation = artifacts::Array::make_f32("cam_t", {count, 3});
        std::memcpy(translation.bytes.data(), cam_t.data(), cam_t.size() * sizeof(float));
        archive.add(std::move(translation));
        artifacts::Array pelvis = artifacts::Array::make_f32("hips", {count, 2, 3});
        std::memcpy(pelvis.bytes.data(), hips.data(), hips.size() * sizeof(float));
        archive.add(std::move(pelvis));
        artifacts::Array hand_boxes = artifacts::Array::make_f32("hand_boxes", {count, 2, 4});
        std::memcpy(hand_boxes.bytes.data(), hands.data(), hands.size() * sizeof(float));
        archive.add(std::move(hand_boxes));
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
