// Track people across a clip from cached detections.
//
// usage: track_boxes --detections boxes.npz [--features feats.npz] [--fps 30]
//                    [--no-reid] [--out tracks.npz]
//
// `boxes.npz` holds `detections` (N, 6) rows of (x1, y1, x2, y2, score, cls) and
// per-frame `counts`; `feats.npz` holds one (512,) embedding per detection row.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/tracker.h"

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
    const std::string detections_text = option(argc, argv, "--detections");
    const std::string features_text = option(argc, argv, "--features");
    const std::string out_text = option(argc, argv, "--out");
    if (detections_text.empty()) {
        std::fprintf(stderr,
                     "usage: track_boxes --detections boxes.npz [--features feats.npz] "
                     "[--fps 30] [--no-reid] [--out tracks.npz]\n");
        return 2;
    }
    const double fps = option(argc, argv, "--fps").empty() ? 30.0
                                                          : std::stod(option(argc, argv, "--fps"));
    std::string error;
    artifacts::Archive source;
    if (!artifacts::load_any(detections_text, source, error)) {
        std::fprintf(stderr, "error: detections: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* rows = source.find("detections");
    const artifacts::Array* counts = source.find("counts");
    if (rows == nullptr || counts == nullptr || rows->shape.size() != 2 || rows->shape[1] != 6) {
        std::fprintf(stderr, "error: detections must be (N, 6) plus per-frame counts\n");
        return 1;
    }
    const int frames = static_cast<int>(counts->count());

    artifacts::Archive feature_archive;
    const artifacts::Array* features = nullptr;
    size_t feature_dim = 0;
    if (!features_text.empty()) {
        if (!artifacts::load_any(features_text, feature_archive, error)) {
            std::fprintf(stderr, "error: features: %s\n", error.c_str());
            return 1;
        }
        features = feature_archive.find("features");
        if (features == nullptr || features->shape.size() != 2 ||
            features->shape[0] != rows->shape[0]) {
            std::fprintf(stderr, "error: features must match the detection rows\n");
            return 1;
        }
        feature_dim = static_cast<size_t>(features->shape[1]);
    }

    track::Options options;
    options.with_reid = !flag(argc, argv, "--no-reid") && features != nullptr;
    track::Tracker tracker(options, fps);
    if (features != nullptr) tracker.set_feature_dim(feature_dim);

    // Feed the tracker the detector's (x1, y1, w, h, idx) convention.
    std::vector<float> staged;
    std::vector<float> scores;
    std::vector<float> classes;
    std::vector<int64_t> output_counts;
    std::vector<float> output;
    int64_t offset = 0;
    for (int frame = 0; frame < frames; ++frame) {
        const int count = static_cast<int>(counts->i64()[frame]);
        staged.assign(static_cast<size_t>(count) * 5, 0.0f);
        scores.assign(static_cast<size_t>(count), 0.0f);
        classes.assign(static_cast<size_t>(count), 0.0f);
        for (int index = 0; index < count; ++index) {
            const float* row = rows->f32() + (offset + index) * 6;
            staged[static_cast<size_t>(index) * 5 + 0] = row[0];
            staged[static_cast<size_t>(index) * 5 + 1] = row[1];
            staged[static_cast<size_t>(index) * 5 + 2] = row[2] - row[0];
            staged[static_cast<size_t>(index) * 5 + 3] = row[3] - row[1];
            staged[static_cast<size_t>(index) * 5 + 4] = static_cast<float>(index);
            scores[static_cast<size_t>(index)] = row[4];
            classes[static_cast<size_t>(index)] = row[5];
        }
        const float* feature_rows = features == nullptr
                                        ? nullptr
                                        : features->f32() + static_cast<size_t>(offset) * feature_dim;
        const std::vector<float> frame_rows =
            tracker.update(staged.data(), scores.data(), classes.data(), feature_rows, count);
        if (flag(argc, argv, "--trace")) {
            for (const auto& track : tracker.tracked_tracks()) {
                double box[4];
                track->xyxy(box);
                std::printf("frame %d id %d xyxy %.6f %.6f %.6f %.6f velocity %.6f %.6f %.6f %.6f\n",
                            frame, track->track_id(), box[0], box[1], box[2], box[3],
                            track->mean()[4], track->mean()[5], track->mean()[6],
                            track->mean()[7]);
            }
        }
        output_counts.push_back(static_cast<int64_t>(frame_rows.size() / 8));
        output.insert(output.end(), frame_rows.begin(), frame_rows.end());
        offset += count;
    }
    std::printf("frames=%d tracks=%d\n", frames, static_cast<int>(output.size() / 8));

    if (!out_text.empty()) {
        artifacts::Archive result;
        artifacts::Array tracked =
            artifacts::Array::make_f32("tracks", {static_cast<int64_t>(output.size() / 8), 8});
        std::memcpy(tracked.bytes.data(), output.data(), output.size() * sizeof(float));
        result.add(std::move(tracked));
        artifacts::Array per_frame =
            artifacts::Array::make_i64("counts", {static_cast<int64_t>(frames)});
        std::memcpy(per_frame.bytes.data(), output_counts.data(),
                    output_counts.size() * sizeof(int64_t));
        result.add(std::move(per_frame));
        if (!artifacts::save_npz(out_text, result, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
