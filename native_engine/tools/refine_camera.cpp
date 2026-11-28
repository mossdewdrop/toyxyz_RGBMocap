// Background rotation refinement of a project's camera track.
//
// usage: refine_camera --clip <input.mp4> --camera <flow_camera.npz>
//                      [--tracking <tracking.npz>] [--width 960] [--out <npz>]
//
// Decodes the clip at a bounded width, converts each frame to grey, and runs the background
// rotation search against the camera track the solve already wrote. The corrected track is
// written beside it — the source artifact is left untouched, because a take's camera is
// consumed by several stages and rewriting it in place is a decision, not an optimisation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/camera_refine.h"
#include "../src/video.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

void read_values(const artifacts::Archive& archive, const char* name,
                 std::vector<double>& out) {
    out.clear();
    const artifacts::Array* array = archive.find(name);
    if (array == nullptr) return;
    if (array->dtype == artifacts::Dtype::F32) {
        for (size_t index = 0; index < array->count(); ++index) out.push_back(array->f32()[index]);
    } else if (array->dtype == artifacts::Dtype::F64) {
        for (size_t index = 0; index < array->count(); ++index) out.push_back(array->f64()[index]);
    } else if (array->dtype == artifacts::Dtype::I64) {
        for (size_t index = 0; index < array->count(); ++index)
            out.push_back(static_cast<double>(array->i64()[index]));
    } else if (array->dtype == artifacts::Dtype::I32) {
        for (size_t index = 0; index < array->count(); ++index)
            out.push_back(static_cast<double>(array->i32()[index]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string clip_text = option(argc, argv, "--clip");
    const std::string camera_text = option(argc, argv, "--camera");
    const std::string tracking_text = option(argc, argv, "--tracking");
    const std::string out_text = option(argc, argv, "--out");
    const std::string width_text = option(argc, argv, "--width");
    if (clip_text.empty() || camera_text.empty()) {
        std::fprintf(stderr, "usage: refine_camera --clip <input.mp4> --camera "
                             "<flow_camera.npz> [--tracking <tracking.npz>] [--width 960] "
                             "[--out <npz>]\n");
        return 2;
    }
    const int width = width_text.empty() ? 960 : std::atoi(width_text.c_str());
    std::string error;

    artifacts::Archive camera;
    if (!artifacts::load_any(camera_text, camera, error)) {
        std::fprintf(stderr, "error: camera: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rt_values, k_values, size_values;
    read_values(camera, "RT", rt_values);
    read_values(camera, "K", k_values);
    read_values(camera, "image_size_hw", size_values);
    if (rt_values.empty() || rt_values.size() % 16 != 0 || k_values.size() < 9) {
        std::fprintf(stderr, "error: the camera artifact has no RT or K\n");
        return 1;
    }
    const size_t frames = rt_values.size() / 16;

    video::Reader reader;
    if (!reader.open(clip_text, error)) {
        std::fprintf(stderr, "error: clip: %s\n", error.c_str());
        return 1;
    }
    const int source_height = size_values.size() >= 2 ? static_cast<int>(size_values[0])
                                                      : reader.height();
    const int source_width = size_values.size() >= 2 ? static_cast<int>(size_values[1])
                                                     : reader.width();
    if (static_cast<int64_t>(frames) != reader.frames()) {
        std::fprintf(stderr, "error: the camera artifact covers %zu frames but the clip has "
                             "%lld\n", frames, static_cast<long long>(reader.frames()));
        return 1;
    }

    camera_refine::RefineInput request;
    request.width = width;
    request.height = std::max(1, static_cast<int>(std::lround(
        static_cast<double>(source_height) * width / std::max(1, source_width))));
    request.frames = static_cast<int>(frames);
    request.fps = reader.fps();
    request.source_width = source_width;
    // The intrinsics scale with the preview, exactly as the reference scales them.
    const double scale = static_cast<double>(width) / std::max(1, source_width);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            request.intrinsics[static_cast<size_t>(row * 3 + column)] =
                k_values[static_cast<size_t>(row * 3 + column)] * (row < 2 ? scale : 1.0);
    request.rotations.resize(frames);
    for (size_t frame = 0; frame < frames; ++frame)
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                request.rotations[frame][static_cast<size_t>(row * 3 + column)] =
                    rt_values[frame * 16 + static_cast<size_t>(row * 4 + column)];
    if (!tracking_text.empty()) {
        artifacts::Archive tracking;
        if (!artifacts::load_any(tracking_text, tracking, error)) {
            std::fprintf(stderr, "error: tracking: %s\n", error.c_str());
            return 1;
        }
        std::vector<double> boxes;
        read_values(tracking, "boxes", boxes);
        if (boxes.size() >= frames * 4) {
            camera_refine::BoxTrack track;
            track.start = 0;
            for (size_t frame = 0; frame < frames; ++frame)
                track.boxes.push_back({boxes[frame * 4], boxes[frame * 4 + 1],
                                       boxes[frame * 4 + 2], boxes[frame * 4 + 3]});
            request.boxes.push_back(std::move(track));
        }
    }

    std::vector<uint8_t> pixels;
    const auto frame = [&](int index, std::vector<uint8_t>& grey) {
        if (index < 0 || index >= static_cast<int>(frames)) return false;
        if (!reader.read(index, 1, pixels, error)) return false;
        camera_refine::grey_preview(pixels, reader.width(), reader.height(), width, grey);
        return true;
    };
    std::vector<camera_refine::Mat3> rotations;
    const camera_refine::RefineReport report = camera_refine::refine(request, frame, rotations);
    std::printf("refine_camera frames=%zu samples=%d accepted=%d before=%.3f after=%.3f "
                "correction=%.3f reason=%s\n",
                frames, report.samples, report.accepted, report.before_px, report.after_px,
                report.correction_degrees, report.reason.c_str());
    if (out_text.empty()) return 0;

    std::vector<double> written = rt_values;
    for (size_t index = 0; index < rotations.size(); ++index)
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                written[index * 16 + static_cast<size_t>(row * 4 + column)] =
                    rotations[index][static_cast<size_t>(row * 3 + column)];
    artifacts::Archive archive;
    {
        artifacts::Array array = artifacts::Array::make_f64(
            "RT", {static_cast<int64_t>(frames), 4, 4});
        std::memcpy(array.bytes.data(), written.data(), written.size() * sizeof(double));
        archive.add(std::move(array));
    }
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}
