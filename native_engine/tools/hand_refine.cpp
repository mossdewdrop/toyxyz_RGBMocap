// The optional HaMeR finger pass, without Python.
//
// usage: hand_refine --project <dir> [--root <dir>] [--gpu] [--batch 8]
//
// Crops both hands from every frame with the boxes the SAM stage saved,
// normalises them here, sends them to the resident HaMeR service, mirrors the
// left hand back, smooths each run of valid frames along time and writes
// `flow_hamer_hands.npz`. When the FlowHMR prediction is present the finger
// rotations are merged into `flow_hamer_prediction.npz`, which is what the
// correction stage consumes when hand refinement is enabled.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/progress.h"
#include "../src/artifacts.h"
#include "../src/hand_crop.h"
#include "../src/json.h"
#include "../src/services.h"
#include "../src/frame_queue.h"
#include "../src/video.h"

namespace fs = std::filesystem;
using jsonlite::Value;

namespace {

constexpr int kSides = 2;
constexpr int kFingersPerSide = 15;
constexpr int kLeftOffset = 22;
constexpr int kRightOffset = 37;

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

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// A box is usable when it is finite, has area, and mostly lands inside the frame.
bool usable(const float* box, int width, int height) {
    if (!std::isfinite(box[0]) || !std::isfinite(box[1]) || !std::isfinite(box[2]) ||
        !std::isfinite(box[3]))
        return false;
    const double size_x = static_cast<double>(box[2]) - box[0];
    const double size_y = static_cast<double>(box[3]) - box[1];
    if (std::min(size_x, size_y) <= 2.0) return false;
    const double clipped_x = std::min<double>(box[2], width) - std::max<double>(box[0], 0.0);
    const double clipped_y = std::min<double>(box[3], height) - std::max<double>(box[1], 0.0);
    if (clipped_x < 4.0 || clipped_y < 4.0) return false;
    return clipped_x * clipped_y >= 0.1 * size_x * size_y;
}

// The left hand is mirrored into the crop, so every joint comes back mirrored.
void unmirror(float* rotation) {
    for (int finger = 0; finger < kFingersPerSide; ++finger) {
        float* matrix = rotation + finger * 9;
        // diag(-1, 1, 1) * R * diag(-1, 1, 1): flip the first row and column.
        for (int column = 0; column < 3; ++column) matrix[column] = -matrix[column];
        for (int row = 0; row < 3; ++row) matrix[row * 3] = -matrix[row * 3];
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string project_text = option(argc, argv, "--project");
    const std::string root_text = option(argc, argv, "--root");
    const std::string batch_text = option(argc, argv, "--batch");
    if (project_text.empty()) {
        std::fprintf(stderr, "usage: hand_refine --project <dir> [--root <dir>] [--gpu]\n");
        return 2;
    }
    const fs::path project(project_text);
    const std::string root = root_text.empty() ? services::app_root() : root_text;
    const bool gpu = flag(argc, argv, "--gpu");
    const int batch = batch_text.empty() ? 8 : std::max(1, std::atoi(batch_text.c_str()));
    // Per-person results can live in their own folder beside the clip.
    const std::string out_dir_text = option(argc, argv, "--out-dir");
    const fs::path out_folder = out_dir_text.empty() ? project : fs::path(out_dir_text);

    Value state;
    std::string error;
    if (!Value::parse(read_text(project / "project.json"), state, error)) {
        std::fprintf(stderr, "error: project.json: %s\n", error.c_str());
        return 1;
    }
    int frames = static_cast<int>(state.find("frames") ? state.find("frames")->integer64() : 0);
    const int width = static_cast<int>(state.find("width") ? state.find("width")->integer64() : 0);
    const int height = static_cast<int>(state.find("height") ? state.find("height")->integer64() : 0);
    // A take covers one window of the shared clip; `person_frames` names it, and
    // the clip in the take folder is still the whole video.
    int first = 0;
    if (const Value* take = state.find("person_frames")) {
        const auto& bounds = take->items();
        if (bounds.size() == 2 && bounds[1].integer() > bounds[0].integer() &&
            bounds[0].integer() >= 0) {
            first = bounds[0].integer();
            frames = bounds[1].integer() - first;
        }
    }
    if (frames < 1 || width < 1 || height < 1) {
        std::fprintf(stderr, "error: project.json has no clip geometry\n");
        return 1;
    }

    std::vector<artifacts::Array> loaded;
    if (!artifacts::load_npy((out_folder / "flow_hand_boxes.npy").generic_string(), loaded, error)) {
        std::fprintf(stderr, "error: hand boxes: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* boxes = nullptr;
    for (const artifacts::Array& array : loaded)
        if (array.shape.size() == 3 && array.shape[1] == kSides && array.shape[2] == 4)
            boxes = &array;
    if (boxes == nullptr || boxes->shape[0] != frames || boxes->dtype != artifacts::Dtype::F32) {
        std::fprintf(stderr, "error: flow_hand_boxes.npy does not match the clip\n");
        return 1;
    }

    std::vector<uint8_t> valid(static_cast<size_t>(frames) * kSides, 0);
    int requested = 0;
    for (int frame = 0; frame < frames; ++frame)
        for (int side = 0; side < kSides; ++side)
            if (usable(boxes->f32() + (static_cast<size_t>(frame) * kSides + side) * 4, width,
                       height)) {
                valid[static_cast<size_t>(frame) * kSides + side] = 1;
                ++requested;
            }

    std::vector<float> rotations(static_cast<size_t>(frames) * kSides * kFingersPerSide * 9, 0.0f);
    for (size_t index = 0; index < static_cast<size_t>(frames) * kSides; ++index)
        for (int finger = 0; finger < kFingersPerSide; ++finger)
            for (int axis = 0; axis < 3; ++axis)
                rotations[(index * kFingersPerSide + finger) * 9 + axis * 4] = 1.0f;

    video::Reader reader;
    if (requested > 0) {
        if (!reader.open((project / "input.mp4").generic_string(), error)) {
            std::fprintf(stderr, "error: clip: %s\n", error.c_str());
            return 1;
        }
        if (reader.frames() < static_cast<long long>(first) + frames) {
            std::fprintf(stderr, "error: the clip has %lld frames, the project %d\n",
                         static_cast<long long>(reader.frames()), frames);
            return 1;
        }
        // The HaMeR round trips are batched and leave the card idle, so the decoder
        // runs ahead on its own thread. It starts before the service so the model
        // load overlaps the first frames' decode.
        video::FrameQueue decoded(reader, first, frames, reader.frame_bytes());
        services::Hamer hamer;
        if (!hamer.start(root, gpu, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        std::vector<uint8_t> frame_buffer;
        std::vector<float> pending, poses, patch;
        std::vector<std::array<int, 2>> pending_meta;
        const auto flush = [&]() {
            if (pending.empty()) return true;
            const int real = static_cast<int>(pending_meta.size());
            // The service captures its graph with one fixed batch, so a short final
            // batch is padded with a repeat of its last crop and the extra results
            // are dropped.
            if (real < batch) {
                const size_t stride = pending.size() / static_cast<size_t>(real);
                const std::vector<float> tail(pending.end() - static_cast<long>(stride),
                                              pending.end());
                while (static_cast<int>(pending_meta.size()) < batch) {
                    pending.insert(pending.end(), tail.begin(), tail.end());
                    pending_meta.push_back(pending_meta.back());
                }
            }
            const int count = batch;
            if (!hamer.pose(pending.data(), count, poses, error)) return false;
            for (int index = 0; index < real; ++index) {
                float* rotation = &poses[static_cast<size_t>(index) * services::Hamer::kPoseDim];
                if (pending_meta[static_cast<size_t>(index)][1] == 0) unmirror(rotation);
                std::memcpy(&rotations[(static_cast<size_t>(pending_meta[static_cast<size_t>(index)][0]) *
                                            kSides +
                                        static_cast<size_t>(pending_meta[static_cast<size_t>(index)][1])) *
                                       kFingersPerSide * 9],
                            rotation, services::Hamer::kPoseDim * sizeof(float));
            }
            pending.clear();
            pending_meta.clear();
            return true;
        };
        for (int frame = 0; frame < frames; ++frame) {
            progress::report(frame, frames, "hands");
            const std::vector<uint8_t>* pixels = decoded.get(frame, error);
            if (pixels == nullptr) {
                std::fprintf(stderr, "error: frame %d: %s\n", frame, error.c_str());
                hamer.stop();
                return 1;
            }
            for (int side = 0; side < kSides; ++side) {
                if (!valid[static_cast<size_t>(frame) * kSides + side]) continue;
                const float* box = boxes->f32() + (static_cast<size_t>(frame) * kSides + side) * 4;
                const double corners[4] = {box[0], box[1], box[2], box[3]};
                hand_crop::prepare(pixels->data(), width, height, corners, side, patch);
                pending.insert(pending.end(), patch.begin(), patch.end());
                pending_meta.push_back({frame, side});
                if (static_cast<int>(pending_meta.size()) >= batch && !flush()) {
                    std::fprintf(stderr, "error: %s\n", error.c_str());
                    hamer.stop();
                    return 1;
                }
            }
            decoded.release(frame);
        }
        progress::report(frames, frames, "hands");
        if (!flush()) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            hamer.stop();
            return 1;
        }
        hamer.stop();
    }

    // Smooth each run of valid frames; unavailable crops keep the identity.
    for (int side = 0; side < kSides; ++side) {
        int frame = 0;
        while (frame < frames) {
            if (!valid[static_cast<size_t>(frame) * kSides + side]) {
                ++frame;
                continue;
            }
            int stop = frame;
            while (stop < frames && valid[static_cast<size_t>(stop) * kSides + side]) ++stop;
            const int run = stop - frame;
            std::vector<float> block(static_cast<size_t>(run) * kFingersPerSide * 9);
            for (int index = 0; index < run; ++index)
                std::memcpy(&block[static_cast<size_t>(index) * kFingersPerSide * 9],
                            &rotations[((static_cast<size_t>(frame + index) * kSides + side) *
                                        kFingersPerSide) * 9],
                            static_cast<size_t>(kFingersPerSide) * 9 * sizeof(float));
            for (int finger = 0; finger < kFingersPerSide; ++finger) {
                std::vector<float> sequence(static_cast<size_t>(run) * 9);
                for (int index = 0; index < run; ++index)
                    std::memcpy(&sequence[static_cast<size_t>(index) * 9],
                                &block[(static_cast<size_t>(index) * kFingersPerSide +
                                        finger) * 9],
                                9 * sizeof(float));
                hand_crop::smooth_rotations(sequence, run, 1.0);
                for (int index = 0; index < run; ++index)
                    std::memcpy(&block[(static_cast<size_t>(index) * kFingersPerSide + finger) * 9],
                                &sequence[static_cast<size_t>(index) * 9], 9 * sizeof(float));
            }
            for (int index = 0; index < run; ++index)
                std::memcpy(&rotations[((static_cast<size_t>(frame + index) * kSides + side) *
                                        kFingersPerSide) * 9],
                            &block[static_cast<size_t>(index) * kFingersPerSide * 9],
                            static_cast<size_t>(kFingersPerSide) * 9 * sizeof(float));
            frame = stop;
        }
    }

    {
        artifacts::Archive archive;
        artifacts::Array hands = artifacts::Array::make_f32(
            "rotations", {frames, kSides, kFingersPerSide, 3, 3});
        std::memcpy(hands.bytes.data(), rotations.data(), rotations.size() * sizeof(float));
        archive.add(std::move(hands));
        artifacts::Array mask = artifacts::Array::make_bool("valid", {frames, kSides});
        for (size_t index = 0; index < valid.size(); ++index)
            mask.bytes[index] = valid[index] ? 1 : 0;
        archive.add(std::move(mask));
        if (!artifacts::save_npz((out_folder / "flow_hamer_hands.npz").generic_string(), archive,
                                 error)) {
            std::fprintf(stderr, "error: write hands: %s\n", error.c_str());
            return 1;
        }
    }
    int left = 0, right = 0;
    for (int frame = 0; frame < frames; ++frame) {
        left += valid[static_cast<size_t>(frame) * kSides];
        right += valid[static_cast<size_t>(frame) * kSides + 1];
    }
    std::printf("hands: %d/%d left, %d/%d right frames\n", left, frames, right, frames);

    // -- merge into the FlowHMR prediction ---------------------------------
    artifacts::Archive prediction;
    if (artifacts::load_npz((project / "flow_prediction.npz").generic_string(), prediction,
                            error)) {
        artifacts::Array* rot6d = prediction.find("rot6d");
        if (rot6d != nullptr && rot6d->shape.size() == 4 && rot6d->shape[2] == 52 &&
            rot6d->shape[3] == 6) {
            float* values = rot6d->f32();
            for (int side = 0; side < kSides; ++side) {
                const int offset = side == 0 ? kLeftOffset : kRightOffset;
                for (int frame = 0; frame < frames; ++frame) {
                    if (!valid[static_cast<size_t>(frame) * kSides + side]) continue;
                    for (int finger = 0; finger < kFingersPerSide; ++finger) {
                        const float* matrix =
                            &rotations[((static_cast<size_t>(frame) * kSides + side) *
                                            kFingersPerSide +
                                        static_cast<size_t>(finger)) *
                                       9];
                        float* target = values + ((static_cast<size_t>(frame) * 52 +
                                                   static_cast<size_t>(offset + finger)) * 6);
                        target[0] = matrix[0];
                        target[1] = matrix[1];
                        target[2] = matrix[3];
                        target[3] = matrix[4];
                        target[4] = matrix[6];
                        target[5] = matrix[7];
                    }
                }
            }
            if (artifacts::Array* body = prediction.find("body_rot6d")) {
                const int64_t rows = rot6d->count() / (52 * 6);
                if (body->shape.size() == 4 && body->shape[2] == 51 && body->shape[3] == 6 &&
                    body->count() == rows * 51 * 6)
                    for (int64_t row = 0; row < rows; ++row)
                        std::memcpy(body->f32() + row * 51 * 6,
                                    rot6d->f32() + row * 52 * 6 + 6, 51 * 6 * sizeof(float));
            }
            // The decoded joint positions no longer describe these fingers.
            artifacts::Archive output;
            for (const artifacts::Array& array : prediction.arrays) {
                if (array.name == "local_joints_positions") continue;
                if (array.name.rfind("__flowhmr_", 0) == 0) continue;
                output.add(array);
            }
            if (!artifacts::save_npz((out_folder / "flow_hamer_prediction.npz").generic_string(),
                                     output, error)) {
                std::fprintf(stderr, "error: write prediction: %s\n", error.c_str());
                return 1;
            }
            std::printf("merged %d finger rotations into flow_hamer_prediction.npz\n",
                        kFingersPerSide * 2);
        }
    }
    return 0;
}
