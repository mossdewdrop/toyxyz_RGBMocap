// Identity helpers probe: colour signatures and the tracker-to-person registry.
//
// usage:
//   identity_probe color --frames frames.npz --boxes boxes.npz --out signatures.npz
//   identity_probe sequence --sequence script.npz --out result.npz
//
// The sequence script holds one row per call: `steps` (N, 4) of
// (track_id, frame, occupied_mask, kind) with kind 0 = identify and 1 = observe,
// plus `boxes` (N, 4), `features` (N, D) and `colors` (N, 144).
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/identity.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::vector<float> row_of(const artifacts::Array* array, int index, int width) {
    const float* start = array->f32() + static_cast<size_t>(index) * width;
    return std::vector<float>(start, start + width);
}

int run_color(int argc, char** argv) {
    std::string error;
    artifacts::Archive frame_archive, box_archive;
    const std::string frames_text = option(argc, argv, "--frames");
    const std::string boxes_text = option(argc, argv, "--boxes");
    const std::string out_text = option(argc, argv, "--out");
    if (!artifacts::load_any(frames_text, frame_archive, error) ||
        !artifacts::load_any(boxes_text, box_archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* frames = frame_archive.find("frames");
    const artifacts::Array* boxes = box_archive.find("boxes");
    if (frames == nullptr || boxes == nullptr || frames->shape.size() != 4 ||
        boxes->shape.size() != 2 || boxes->shape[1] != 4) {
        std::fprintf(stderr, "error: expected (N, H, W, 3) frames and (N, 4) boxes\n");
        return 1;
    }
    const int count = static_cast<int>(frames->shape[0]);
    const int height = static_cast<int>(frames->shape[1]);
    const int width = static_cast<int>(frames->shape[2]);
    if (boxes->shape[0] != count) {
        std::fprintf(stderr, "error: boxes and frames disagree\n");
        return 1;
    }
    artifacts::Archive archive;
    artifacts::Array signatures =
        artifacts::Array::make_f32("signatures", {count, identity::kColorBins});
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    for (int index = 0; index < count; ++index) {
        const std::vector<float> box = row_of(boxes, index, 4);
        identity::color_signature(frames->u8() + frame_bytes * static_cast<size_t>(index), width,
                                  height, box.data(),
                                  signatures.f32() + static_cast<size_t>(index) * identity::kColorBins);
    }
    archive.add(std::move(signatures));
    std::printf("signatures=%d bins=%d\n", count, identity::kColorBins);
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

int run_sequence(int argc, char** argv) {
    std::string error;
    artifacts::Archive input;
    const std::string sequence_text = option(argc, argv, "--sequence");
    const std::string out_text = option(argc, argv, "--out");
    if (!artifacts::load_any(sequence_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* steps = input.find("steps");
    const artifacts::Array* boxes = input.find("boxes");
    const artifacts::Array* features = input.find("features");
    const artifacts::Array* colors = input.find("colors");
    if (steps == nullptr || boxes == nullptr || features == nullptr || colors == nullptr) {
        std::fprintf(stderr, "error: script needs steps, boxes, features and colors\n");
        return 1;
    }
    const int count = static_cast<int>(steps->shape[0]);
    const int dimension = static_cast<int>(features->shape[1]);
    identity::Registry registry(30.0);

    std::vector<int32_t> person_of_step(static_cast<size_t>(count), 0);
    for (int index = 0; index < count; ++index) {
        const int64_t* step = steps->i64() + static_cast<size_t>(index) * 4;
        const int track_id = static_cast<int>(step[0]);
        const int frame = static_cast<int>(step[1]);
        const int64_t mask = step[2];
        const int kind = static_cast<int>(step[3]);
        std::vector<int> occupied;
        for (int ident = 1; ident <= 32; ++ident)
            if (mask & (int64_t{1} << ident)) occupied.push_back(ident);
        const std::vector<float> box = row_of(boxes, index, 4);
        const std::vector<float> feature = row_of(features, index, dimension);
        const float* color = colors->f32() + static_cast<size_t>(index) * identity::kColorBins;
        if (kind == 0) {
            const int ident = registry.identify(track_id, frame, box.data(), feature, occupied, color);
            person_of_step[static_cast<size_t>(index)] = ident;
        } else {
            registry.observe(track_id, frame, feature, mask == 0, color, box.data());
            person_of_step[static_cast<size_t>(index)] = track_id;
        }
    }

    artifacts::Archive archive;
    artifacts::Array people = artifacts::Array::make_i64("people", {count});
    for (int index = 0; index < count; ++index) {
        const int64_t value = person_of_step[static_cast<size_t>(index)];
        std::memcpy(people.bytes.data() + static_cast<size_t>(index) * sizeof(int64_t), &value,
                    sizeof(int64_t));
    }
    archive.add(std::move(people));
    const std::vector<identity::Registry::Decision>& decisions = registry.decisions();
    artifacts::Array rows = artifacts::Array::make_f64(
        "decisions", {static_cast<int64_t>(decisions.size()), 10});
    for (size_t index = 0; index < decisions.size(); ++index) {
        const identity::Registry::Decision& decision = decisions[index];
        const double values[10] = {static_cast<double>(decision.frame),
                                   static_cast<double>(decision.tracker),
                                   static_cast<double>(decision.candidate),
                                   decision.similarity,
                                   static_cast<double>(decision.gap),
                                   decision.color,
                                   decision.competing_color,
                                   decision.distance,
                                   decision.height,
                                   decision.recovered ? 1.0 : 0.0};
        std::memcpy(rows.bytes.data() + index * 10 * sizeof(double), values, sizeof(values));
    }
    archive.add(std::move(rows));
    std::printf("steps=%d people=%d decisions=%d\n", count, registry.people() - 1,
                static_cast<int>(decisions.size()));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: identity_probe color --frames f.npz --boxes b.npz --out s.npz\n"
                     "       identity_probe sequence --sequence s.npz --out r.npz\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "color") return run_color(argc, argv);
    if (mode == "sequence") return run_sequence(argc, argv);
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
