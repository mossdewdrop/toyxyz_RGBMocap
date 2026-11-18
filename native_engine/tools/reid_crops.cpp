// Appearance embeddings for cached detections.
//
// usage: reid_crops --frames frames.npz --detections boxes.npz [--gpu]
//                   [--batch 16] [--dump-crops crops.npz] [--out features.npz]
//
// `frames.npz` holds uint8 BGR frames; `boxes.npz` is the detector output. Crops
// are cut, resized to 128 x 256, flipped to RGB and sent to the OSNet service.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/image.h"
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
    const std::string detections_text = option(argc, argv, "--detections");
    const std::string out_text = option(argc, argv, "--out");
    const std::string dump_text = option(argc, argv, "--dump-crops");
    if (frames_text.empty() || detections_text.empty()) {
        std::fprintf(stderr,
                     "usage: reid_crops --frames frames.npz --detections boxes.npz [--gpu] "
                     "[--batch 16] [--dump-crops crops.npz] [--out features.npz]\n");
        return 2;
    }
    const int batch = option(argc, argv, "--batch").empty()
                          ? 16
                          : std::stoi(option(argc, argv, "--batch"));
    std::string error;
    artifacts::Archive frame_archive, box_archive;
    if (!artifacts::load_any(frames_text, frame_archive, error)) {
        std::fprintf(stderr, "error: frames: %s\n", error.c_str());
        return 1;
    }
    if (!artifacts::load_any(detections_text, box_archive, error)) {
        std::fprintf(stderr, "error: detections: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* frames = frame_archive.find("frames");
    const artifacts::Array* rows = box_archive.find("detections");
    const artifacts::Array* counts = box_archive.find("counts");
    if (frames == nullptr || frames->shape.size() != 4 || rows == nullptr || counts == nullptr) {
        std::fprintf(stderr, "error: expected (N, H, W, 3) frames and (M, 6) detections\n");
        return 1;
    }
    const int height = static_cast<int>(frames->shape[1]);
    const int width = static_cast<int>(frames->shape[2]);
    const int total = static_cast<int>(rows->shape[0]);

    services::Reid reid;
    const std::string root_text = option(argc, argv, "--root");
    const std::string root =
        root_text.empty() ? services::app_root() : root_text;
    if (!reid.start(root, flag(argc, argv, "--gpu"), error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    const size_t crop_bytes =
        static_cast<size_t>(services::Reid::kCropHeight) * services::Reid::kCropWidth * 3;
    std::vector<float> features;
    int dimension = 0;
    artifacts::Archive crop_archive;
    std::vector<uint8_t> crops;
    if (!dump_text.empty()) {
        crops.resize(crop_bytes * static_cast<size_t>(total));
    }

    int frame = 0;
    int index_in_frame = 0;
    int index = 0;
    std::vector<uint8_t> batch_crops(static_cast<size_t>(batch) * crop_bytes);
    std::vector<uint8_t> cropped;
    std::vector<uint8_t> resized(crop_bytes);
    int pending = 0;
    const auto flush = [&]() -> bool {
        if (pending == 0) return true;
        std::vector<float> block;
        if (!reid.embed(batch_crops.data(), pending, block, dimension, error)) return false;
        features.insert(features.end(), block.begin(), block.end());
        pending = 0;
        return true;
    };
    for (; index < total; ++index) {
        while (frame < static_cast<int>(counts->count()) &&
               index_in_frame >= static_cast<int>(counts->i64()[frame])) {
            index_in_frame = 0;
            ++frame;
        }
        const float* row = rows->f32() + static_cast<size_t>(index) * 6;
        const uint8_t* source =
            frames->u8() + static_cast<size_t>(frame) * height * width * 3;
        const image::Rect rect =
            image::clip_rect(row[0], row[1], row[2], row[3], width, height);
        const bool empty = rect.width <= 0 || rect.height <= 0;
        if (empty) {
            std::memset(resized.data(), 0, crop_bytes);
        } else {
            cropped.resize(static_cast<size_t>(rect.width) * rect.height * 3);
            image::copy_rect(source, width, height, 3, rect, cropped.data());
            image::resize_bilinear(cropped.data(), rect.width, rect.height, resized.data(),
                                   services::Reid::kCropWidth, services::Reid::kCropHeight, 3);
        }
        // The encoder takes RGB; the frames are BGR.
        uint8_t* target = batch_crops.data() + static_cast<size_t>(pending) * crop_bytes;
        const uint8_t* input = resized.data();
        for (int pixel = 0; pixel < services::Reid::kCropWidth * services::Reid::kCropHeight;
             ++pixel) {
            target[pixel * 3 + 0] = input[pixel * 3 + 2];
            target[pixel * 3 + 1] = input[pixel * 3 + 1];
            target[pixel * 3 + 2] = input[pixel * 3 + 0];
        }
        if (!dump_text.empty())
            std::memcpy(crops.data() + crop_bytes * static_cast<size_t>(index), target, crop_bytes);
        ++pending;
        ++index_in_frame;
        if (pending == batch && !flush()) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            reid.stop();
            return 1;
        }
    }
    if (!flush()) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        reid.stop();
        return 1;
    }
    reid.stop();
    std::printf("detections=%d dimension=%d\n", total, dimension);

    if (!out_text.empty()) {
        artifacts::Archive archive;
        artifacts::Array array = artifacts::Array::make_f32(
            "features", {total, dimension == 0 ? 0 : dimension});
        std::memcpy(array.bytes.data(), features.data(), features.size() * sizeof(float));
        archive.add(std::move(array));
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    if (!dump_text.empty()) {
        artifacts::Array array = artifacts::Array::make_u8(
            "crops", {total, services::Reid::kCropHeight, services::Reid::kCropWidth, 3});
        std::memcpy(array.bytes.data(), crops.data(), crops.size());
        crop_archive.add(std::move(array));
        if (!artifacts::save_npz(dump_text, crop_archive, error)) {
            std::fprintf(stderr, "error: write crops: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
