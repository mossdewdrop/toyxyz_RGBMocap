// Detect people in a clip through the resident YOLO service.
//
// usage: detect_video <clip> [--root <dir>] [--gpu] [--first 0] [--count all]
//                     [--conf 0.35] [--iou 0.7] [--imgsz 640] [--out boxes.npz]
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/services.h"
#include "../src/video.h"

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
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: detect_video <clip> [--root <dir>] [--gpu] [--first 0] "
                     "[--count all] [--out boxes.npz]\n");
        return 2;
    }
    const std::string clip = argv[1];
    const std::string root_text = option(argc, argv, "--root");
    const std::string root =
        root_text.empty() ? services::app_root() : root_text;
    const std::string out_text = option(argc, argv, "--out");
    const std::string count_text = option(argc, argv, "--count");
    const bool gpu = flag(argc, argv, "--gpu");

    std::string error;
    // `--frames` feeds a decoded clip instead of opening one, so the detector can
    // be diffed against the Python path on identical pixels.
    const std::string frames_text = option(argc, argv, "--frames");
    video::Reader reader;
    artifacts::Archive supplied;
    int width = 0, height = 0;
    int count = 0;
    const int first = option(argc, argv, "--first").empty()
                          ? 0
                          : std::stoi(option(argc, argv, "--first"));
    if (!frames_text.empty()) {
        if (!artifacts::load_any(frames_text, supplied, error)) {
            std::fprintf(stderr, "error: frames: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* array = supplied.find("frames");
        if (array == nullptr || array->shape.size() != 4 || array->dtype != artifacts::Dtype::U8) {
            std::fprintf(stderr, "error: frames must be (N, H, W, 3) uint8\n");
            return 1;
        }
        count = static_cast<int>(array->shape[0]);
        height = static_cast<int>(array->shape[1]);
        width = static_cast<int>(array->shape[2]);
    } else {
        if (!reader.open(clip, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        width = reader.width();
        height = reader.height();
        count = count_text.empty() || count_text == "all"
                    ? static_cast<int>(reader.frames()) - first
                    : std::stoi(count_text);
    }
    if (count <= 0) {
        std::fprintf(stderr, "error: nothing to detect\n");
        return 1;
    }

    services::Detector::Options options;
    const std::string confidence = option(argc, argv, "--conf");
    if (!confidence.empty()) options.confidence = std::stof(confidence);
    const std::string iou = option(argc, argv, "--iou");
    if (!iou.empty()) options.iou = std::stof(iou);
    if (!option(argc, argv, "--imgsz").empty())
        options.image_size = std::stoi(option(argc, argv, "--imgsz"));

    services::Detector detector;
    if (!detector.start(root, gpu, options, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    // Detections are ragged across frames; keep flat arrays plus a per-frame count.
    std::vector<float> detections;
    std::vector<int64_t> counts(static_cast<size_t>(count), 0);
    std::vector<uint8_t> frame;
    const size_t frame_size = static_cast<size_t>(width) * height * 3;
    int frames_with_people = 0;
    for (int index = 0; index < count; ++index) {
        if (frames_text.empty()) {
            if (!reader.read(first + index, 1, frame, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                detector.stop();
                return 1;
            }
        } else {
            const artifacts::Array* array = supplied.find("frames");
            frame.assign(array->u8() + frame_size * static_cast<size_t>(index),
                         array->u8() + frame_size * static_cast<size_t>(index + 1));
        }
        std::vector<float> found;
        if (!detector.detect(first + index, frame.data(), width, height, found, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            detector.stop();
            return 1;
        }
        counts[static_cast<size_t>(index)] = static_cast<int64_t>(found.size() / 6);
        if (!found.empty()) ++frames_with_people;
        detections.insert(detections.end(), found.begin(), found.end());
    }
    detector.stop();
    std::printf("frames=%d frames_with_people=%d detections=%d\n", count, frames_with_people,
                static_cast<int>(detections.size() / 6));

    if (!out_text.empty()) {
        artifacts::Archive archive;
        artifacts::Array rows =
            artifacts::Array::make_f32("detections", {static_cast<int64_t>(detections.size() / 6), 6});
        std::memcpy(rows.bytes.data(), detections.data(), detections.size() * sizeof(float));
        archive.add(std::move(rows));
        artifacts::Array per_frame =
            artifacts::Array::make_i64("counts", {static_cast<int64_t>(count)});
        std::memcpy(per_frame.bytes.data(), counts.data(), counts.size() * sizeof(int64_t));
        archive.add(std::move(per_frame));
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
