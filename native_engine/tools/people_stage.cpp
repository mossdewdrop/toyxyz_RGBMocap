// Find people in a clip: detect, track and reconnect ids.
//
// usage: people_stage --frames frames.npz [--root <dir>] [--conf 0.1] [--max-det 128]
//                     [--gpu] [--out people.npz]
//        people_stage --project <dir> [--root <dir>] [--gpu] [--write]
//
// The first form runs on a decoded batch and prints observations; the second
// streams the project's own clip and, with `--write`, lays out the person folders
// and `people.json` the later stages read.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "../src/progress.h"
#include "../src/artifacts.h"
#include "../src/identity.h"
#include "../src/project.h"
#include "../src/image.h"
#include "../src/json.h"
#include "../src/services.h"
#include "../src/tracker.h"
#include "../src/frame_queue.h"
#include "../src/video.h"

namespace fs = std::filesystem;
using jsonlite::Value;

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

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

bool write_text(const fs::path& path, const std::string& text) {
    std::error_code code;
    fs::create_directories(path.parent_path(), code);
    std::ofstream stream(path, std::ios::binary);
    if (!stream) return false;
    stream << text;
    return stream.good();
}

// Overlap test the registry uses to decide whether a box is unoccluded.
bool is_clear(const std::vector<float>& rows, int self, const float* box) {
    const float self_area = (box[2] - box[0]) * (box[3] - box[1]);
    for (int index = 0; index + 7 < static_cast<int>(rows.size()); index += 8) {
        if (index / 8 == self) continue;
        const float* other = rows.data() + index;
        const float width = std::max(0.0f, std::min(other[2], box[2]) - std::max(other[0], box[0]));
        const float height = std::max(0.0f, std::min(other[3], box[3]) - std::max(other[1], box[1]));
        const float overlap = width * height;
        const float other_area = (other[2] - other[0]) * (other[3] - other[1]);
        const float smaller = std::min(self_area, other_area);
        if (overlap / std::max(1.0f, smaller) >= 0.15f) return false;
    }
    return true;
}

struct Observation {
    int person = 0;
    int frame = 0;
    float box[4] = {0, 0, 0, 0};
};

// Thumbnail candidates: the best-scoring clean observation wins.
struct Candidate {
    double quality = 0.0;
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
};

const char* kPalette[] = {"#b5b5b5", "#4e79a7", "#f28e2b", "#59a14f", "#b07aa1", "#edc948"};

}  // namespace

int main(int argc, char** argv) {
    const std::string frames_text = option(argc, argv, "--frames");
    const std::string project_text = option(argc, argv, "--project");
    const std::string out_text = option(argc, argv, "--out");
    if (frames_text.empty() && project_text.empty()) {
        std::fprintf(stderr, "usage: people_stage --frames frames.npz | --project <dir> "
                             "[--root <dir>] [--conf 0.1] [--max-det 128] [--gpu] "
                             "[--write] [--out people.npz]\n");
        return 2;
    }
    const std::string root_text = option(argc, argv, "--root");
    const std::string root =
        root_text.empty() ? services::app_root() : root_text;
    const bool gpu = flag(argc, argv, "--gpu");
    const bool write = flag(argc, argv, "--write");
    std::string error;

    // Either a decoded batch or the project's own clip.
    artifacts::Archive frame_archive;
    const artifacts::Array* frames = nullptr;
    video::Reader reader;
    std::vector<uint8_t> streamed;
    int count = 0, width = 0, height = 0, first = 0;
    double fps = 30.0;
    fs::path project;
    if (!project_text.empty()) {
        project = fs::path(project_text);
        Value state;
        if (!Value::parse(read_text(project / "project.json"), state, error)) {
            std::fprintf(stderr, "error: project.json: %s\n", error.c_str());
            return 1;
        }
        count = state.find("frames") ? state.find("frames")->integer() : 0;
        fps = state.find("fps") ? state.find("fps")->number() : 30.0;
        // A take covers one window of the shared clip; `person_frames` names it.
        if (const Value* take = state.find("person_frames")) {
            const auto& bounds = take->items();
            if (bounds.size() == 2 && bounds[1].integer() > bounds[0].integer() &&
                bounds[0].integer() >= 0) {
                first = bounds[0].integer();
                count = bounds[1].integer() - first;
            }
        }
        if (!reader.open((project / "input.mp4").generic_string(), error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        width = reader.width();
        height = reader.height();
        if (count <= 0) count = static_cast<int>(reader.frames()) - first;
    } else {
        if (!artifacts::load_any(frames_text, frame_archive, error)) {
            std::fprintf(stderr, "error: frames: %s\n", error.c_str());
            return 1;
        }
        frames = frame_archive.find("frames");
        if (frames == nullptr || frames->shape.size() != 4) {
            std::fprintf(stderr, "error: expected (N, H, W, 3) frames\n");
            return 1;
        }
        count = static_cast<int>(frames->shape[0]);
        height = static_cast<int>(frames->shape[1]);
        width = static_cast<int>(frames->shape[2]);
    }
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;

    services::Detector::Options detection;
    detection.confidence = 0.1f;
    const std::string confidence = option(argc, argv, "--conf");
    if (!confidence.empty()) detection.confidence = std::stof(confidence);
    const std::string max_detections = option(argc, argv, "--max-det");
    if (!max_detections.empty()) detection.max_detections = std::stoi(max_detections);

    // Detection is a round trip that leaves the card idle, so the decoder runs
    // ahead on its own thread. It starts before the service so the model load
    // overlaps the first frames' decode.
    std::unique_ptr<video::FrameQueue> decoded;
    if (frames == nullptr)
        decoded = std::make_unique<video::FrameQueue>(reader, first, count, reader.frame_bytes());
    services::Detector detector;
    if (!detector.start(root, gpu, detection, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    services::Reid reid;
    if (!reid.start(root, gpu, error)) {
        detector.stop();
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    track::Tracker tracker{track::Options{}, fps};
    tracker.set_feature_dim(512);
    identity::Registry registry(fps);

    std::vector<Observation> observations;
    std::map<int, Candidate> candidates;
    std::vector<uint8_t> crop(static_cast<size_t>(services::Reid::kCropHeight) *
                              services::Reid::kCropWidth * 3);
    std::vector<uint8_t> cropped;
    std::vector<float> color(identity::kColorBins);

    // The request for frame N goes out before the response for N-1 is read, so the
    // 6 MB copy overlaps the previous detection instead of splitting two of them.
    // The frame body therefore runs one frame behind, and the decoder slot is held
    // until it has been processed.
    const uint8_t* held = nullptr;
    for (int step = 0; step <= count; ++step) {
        const uint8_t* current = nullptr;
        if (step < count) {
            if (frames != nullptr) {
                current = frames->u8() + frame_bytes * static_cast<size_t>(step);
            } else {
                const std::vector<uint8_t>* pixels = decoded->get(step, error);
                if (pixels == nullptr) {
                    std::fprintf(stderr, "error: %s\n", error.c_str());
                    detector.stop();
                    reid.stop();
                    return 1;
                }
                current = pixels->data();
            }
            if (!detector.submit(step, current, width, height, error)) {
                std::fprintf(stderr, "error: frame %d: %s\n", step, error.c_str());
                detector.stop();
                reid.stop();
                return 1;
            }
        }
        if (step == 0) {
            held = current;
            continue;
        }
        const int frame = step - 1;
        const uint8_t* image = held;
        std::vector<float> found;
        if (!detector.collect(frame, found, error)) {
            std::fprintf(stderr, "error: frame %d: %s\n", frame, error.c_str());
            detector.stop();
            reid.stop();
            return 1;
        }
        progress::report(frame + 1, count, "people");
        const int detections = static_cast<int>(found.size() / 6);
        std::vector<float> staged(static_cast<size_t>(detections) * 5, 0.0f);
        std::vector<float> scores(static_cast<size_t>(detections), 0.0f);
        std::vector<float> classes(static_cast<size_t>(detections), 0.0f);
        for (int index = 0; index < detections; ++index) {
            const float* row = found.data() + index * 6;
            staged[index * 5 + 0] = row[0];
            staged[index * 5 + 1] = row[1];
            staged[index * 5 + 2] = row[2] - row[0];
            staged[index * 5 + 3] = row[3] - row[1];
            staged[index * 5 + 4] = static_cast<float>(index);
            scores[static_cast<size_t>(index)] = row[4];
            classes[static_cast<size_t>(index)] = row[5];
        }

        std::vector<float> features;
        int dimension = 0;
        if (detections > 0) {
            std::vector<uint8_t> batch(static_cast<size_t>(detections) * crop.size());
            for (int index = 0; index < detections; ++index) {
                const float* row = found.data() + index * 6;
                const image::Rect rect =
                    image::clip_rect(row[0], row[1], row[2], row[3], width, height);
                if (rect.width <= 0 || rect.height <= 0) {
                    std::memset(crop.data(), 0, crop.size());
                } else {
                    cropped.resize(static_cast<size_t>(rect.width) * rect.height * 3);
                    image::copy_rect(image, width, height, 3, rect, cropped.data());
                    image::resize_bilinear(cropped.data(), rect.width, rect.height, crop.data(),
                                           services::Reid::kCropWidth, services::Reid::kCropHeight,
                                           3);
                }
                uint8_t* target = batch.data() + static_cast<size_t>(index) * crop.size();
                for (int pixel = 0; pixel < services::Reid::kCropWidth * services::Reid::kCropHeight;
                     ++pixel) {
                    target[pixel * 3 + 0] = crop[pixel * 3 + 2];
                    target[pixel * 3 + 1] = crop[pixel * 3 + 1];
                    target[pixel * 3 + 2] = crop[pixel * 3 + 0];
                }
            }
            if (!reid.embed(batch.data(), detections, features, dimension, error)) {
                std::fprintf(stderr, "error: frame %d: %s\n", frame, error.c_str());
                detector.stop();
                reid.stop();
                return 1;
            }
        }

        const std::vector<float> rows =
            tracker.update(staged.data(), scores.data(), classes.data(),
                           features.empty() ? nullptr : features.data(), detections);
        std::vector<int> occupied;
        for (int index = 0; index + 7 < static_cast<int>(rows.size()); index += 8) {
            const int alias = registry.alias(static_cast<int>(rows[static_cast<size_t>(index) + 4]));
            if (alias != 0) occupied.push_back(alias);
        }
        int row_index = 0;
        for (int index = 0; index + 7 < static_cast<int>(rows.size()); index += 8, ++row_index) {
            const float* row = rows.data() + index;
            const int track_id = static_cast<int>(row[4]);
            const track::Track* source = nullptr;
            for (const auto& candidate : tracker.tracked_tracks())
                if (candidate->track_id() == track_id) source = candidate.get();
            if (source == nullptr || source->smooth_feature().empty()) continue;

            identity::color_signature(image, width, height, row, color.data());
            const int ident = registry.identify(track_id, frame, row, source->smooth_feature(),
                                                occupied, color.data());
            if (ident < 0) {
                std::fprintf(stderr, "error: too many people\n");
                detector.stop();
                reid.stop();
                return 1;
            }
            registry.observe(ident, frame, source->smooth_feature(), is_clear(rows, row_index, row),
                             color.data(), row);
            occupied.push_back(ident);

            // Stored boxes are clipped to the frame and degenerate ones dropped.
            const float left = std::max(0.0f, row[0]);
            const float top = std::max(0.0f, row[1]);
            const float right = std::min(static_cast<float>(width), row[2]);
            const float bottom = std::min(static_cast<float>(height), row[3]);
            if (right - left < 2.0f || bottom - top < 2.0f) continue;
            // Keep the best-looking crop for this person's thumbnail.
            const bool clear = is_clear(rows, row_index, row);
            const double quality =
                static_cast<double>(row[5]) * (bottom - top) * (clear ? 1.0 : 0.25);
            Candidate& best = candidates[ident];
            if (quality > best.quality) {
                const image::Rect rect =
                    image::clip_rect(left, top, right, bottom, width, height);
                if (rect.width > 0 && rect.height > 0) {
                    const double scale =
                        std::min(96.0 / rect.width, 144.0 / rect.height);
                    const int thumb_width =
                        std::max(1, static_cast<int>(std::lround(rect.width * scale)));
                    const int thumb_height =
                        std::max(1, static_cast<int>(std::lround(rect.height * scale)));
                    std::vector<uint8_t> crop(static_cast<size_t>(rect.width) * rect.height * 3);
                    image::copy_rect(image, width, height, 3, rect, crop.data());
                    best.rgb.assign(static_cast<size_t>(thumb_width) * thumb_height * 3, 0);
                    image::resize_bilinear(crop.data(), rect.width, rect.height, best.rgb.data(),
                                           thumb_width, thumb_height, 3);
                    for (size_t pixel = 0; pixel + 2 < best.rgb.size(); pixel += 3)
                        std::swap(best.rgb[pixel], best.rgb[pixel + 2]);
                    best.width = thumb_width;
                    best.height = thumb_height;
                    best.quality = quality;
                }
            }

            Observation observation;
            observation.person = ident;
            observation.frame = frame;
            observation.box[0] = left;
            observation.box[1] = top;
            observation.box[2] = right;
            observation.box[3] = bottom;
            observations.push_back(observation);
        }
        if (decoded) decoded->release(frame);
        held = current;
    }
    detector.stop();
    reid.stop();
    reader.close();

    std::printf("frames=%d people=%d observations=%d\n", count, registry.people() - 1,
                static_cast<int>(observations.size()));

    if (!out_text.empty()) {
        artifacts::Archive archive;
        const int observed = static_cast<int>(observations.size());
        artifacts::Array people = artifacts::Array::make_i64("person", {observed});
        artifacts::Array frame_index = artifacts::Array::make_i64("frame", {observed});
        artifacts::Array boxes = artifacts::Array::make_f32("boxes", {observed, 4});
        for (int index = 0; index < observed; ++index) {
            const int64_t person = observations[static_cast<size_t>(index)].person;
            const int64_t frame = observations[static_cast<size_t>(index)].frame;
            std::memcpy(people.bytes.data() + static_cast<size_t>(index) * sizeof(int64_t), &person,
                        sizeof(int64_t));
            std::memcpy(frame_index.bytes.data() + static_cast<size_t>(index) * sizeof(int64_t),
                        &frame, sizeof(int64_t));
            std::memcpy(boxes.bytes.data() + static_cast<size_t>(index) * 4 * sizeof(float),
                        observations[static_cast<size_t>(index)].box, 4 * sizeof(float));
        }
        archive.add(std::move(people));
        archive.add(std::move(frame_index));
        archive.add(std::move(boxes));
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }

    if (!write) return 0;
    if (project.empty()) {
        std::fprintf(stderr, "error: --write needs --project\n");
        return 2;
    }

    // Persons seen on at least three frames keep their slot; the rest were ghosts.
    std::map<int, int> seen;
    for (const Observation& observation : observations) ++seen[observation.person];
    std::map<int, int> order;
    for (const Observation& observation : observations) {
        if (seen[observation.person] < 3) continue;
        if (!order.count(observation.person)) order[observation.person] = static_cast<int>(order.size()) + 1;
    }
    if (order.empty()) {
        std::fprintf(stderr, "error: no stable person was found\n");
        return 1;
    }

    const float focal = static_cast<float>(std::hypot(width, height));
    Value people = Value::array();
    std::vector<int> slots;  // slot -> observation person id, for the observation dump
    for (const auto& entry : order) {
        const int person = entry.first;
        const int slot = entry.second;
        const std::string name = "person_" + (slot < 10 ? std::string("000") : std::string("00")) +
                                 std::to_string(slot);
        const fs::path folder = project / "people" / name;
        std::error_code code;
        fs::create_directories(folder, code);

        std::vector<float> boxes(static_cast<size_t>(count) * 4,
                                 std::numeric_limits<float>::quiet_NaN());
        std::vector<uint8_t> observed(static_cast<size_t>(count), 0);
        int first = count, last = -1, total = 0;
        for (const Observation& observation : observations) {
            if (observation.person != person) continue;
            std::memcpy(boxes.data() + static_cast<size_t>(observation.frame) * 4, observation.box,
                        4 * sizeof(float));
            observed[static_cast<size_t>(observation.frame)] = 1;
            first = std::min(first, observation.frame);
            last = std::max(last, observation.frame + 1);
            ++total;
        }
        artifacts::Archive tracking;
        artifacts::Array box_array = artifacts::Array::make_f32("boxes", {count, 4});
        std::memcpy(box_array.bytes.data(), boxes.data(), boxes.size() * sizeof(float));
        tracking.add(std::move(box_array));
        artifacts::Array observed_array = artifacts::Array::make_bool("observed", {count});
        std::memcpy(observed_array.bytes.data(), observed.data(), observed.size());
        tracking.add(std::move(observed_array));
        artifacts::Array intrinsic = artifacts::Array::make_f32("K", {3, 3});
        const float values[9] = {focal, 0.0f, width / 2.0f, 0.0f, focal, height / 2.0f, 0.0f, 0.0f,
                                 1.0f};
        std::memcpy(intrinsic.bytes.data(), values, sizeof(values));
        tracking.add(std::move(intrinsic));
        if (!artifacts::save_npz((folder / "tracking.npz").generic_string(), tracking, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }

        Value manifest = Value::object();
        manifest.set("frames", count);
        manifest.set("fps", fps);
        manifest.set("width", width);
        manifest.set("height", height);
        manifest.set("person_id", slot);
        manifest.set("person_preview", true);
        manifest.set("people_root", "../..");
        Value pipeline = Value::object();
        pipeline.set("model", "flowhmr");
        manifest.set("pipeline", pipeline);
        if (!write_text(folder / "project.json", manifest.dump())) {
            std::fprintf(stderr, "error: cannot write %s\n", folder.generic_string().c_str());
            return 1;
        }

        const auto best = candidates.find(person);
        if (best != candidates.end() && !best->second.rgb.empty()) {
            if (!image::write_png((folder / "thumbnail.png").generic_string(),
                                  best->second.rgb.data(), best->second.width,
                                  best->second.height, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
        }

        Value person_state = Value::object();
        person_state.set("id", slot);
        person_state.set("name", std::string("Person ") + std::to_string(slot));
        person_state.set("color", std::string(kPalette[(slot - 1) % 6]));
        person_state.set("checked", slot == 1);
        person_state.set("first", first);
        person_state.set("last", last);
        person_state.set("observations", total);
        person_state.set("preview", std::string("people/") + name);
        person_state.set("takes", Value::array());
        people.push(std::move(person_state));
        slots.push_back(person);
    }

    Value state = Value::object();
    state.set("version", 1);
    // The clip receipt ties this manifest to the video it was built from.
    project::Stat receipt;
    if (project::media_receipt(project.generic_string(), receipt)) {
        Value input = Value::array();
        input.push(Value(receipt.size));
        input.push(Value(receipt.modified));
        state.set("input", std::move(input));
    }
    state.set("people", std::move(people));
    state.set("observations", std::string("people/observations.npz"));
    state.set("active", 1);
    state.set("method", std::string("BoT-SORT + OSNet x0.25 MSMT17"));
    state.set("max_gap_seconds", 0.5);
    if (!write_text(project / "people.json", state.dump())) {
        std::fprintf(stderr, "error: cannot write people.json\n");
        return 1;
    }

    // The observation table in person slots, so nothing has to query a database.
    std::vector<Observation> kept;
    for (const Observation& observation : observations) {
        if (seen[observation.person] < 3) continue;
        Observation mapped = observation;
        mapped.person = order[observation.person];
        kept.push_back(mapped);
    }
    artifacts::Archive table;
    const int total = static_cast<int>(kept.size());
    artifacts::Array person_array = artifacts::Array::make_i64("person", {total});
    artifacts::Array frame_array = artifacts::Array::make_i64("frame", {total});
    artifacts::Array box_array = artifacts::Array::make_f32("boxes", {total, 4});
    for (int index = 0; index < total; ++index) {
        const int64_t person = kept[static_cast<size_t>(index)].person;
        const int64_t frame = kept[static_cast<size_t>(index)].frame;
        std::memcpy(person_array.bytes.data() + static_cast<size_t>(index) * sizeof(int64_t),
                    &person, sizeof(int64_t));
        std::memcpy(frame_array.bytes.data() + static_cast<size_t>(index) * sizeof(int64_t), &frame,
                    sizeof(int64_t));
        std::memcpy(box_array.bytes.data() + static_cast<size_t>(index) * 4 * sizeof(float),
                    kept[static_cast<size_t>(index)].box, 4 * sizeof(float));
    }
    table.add(std::move(person_array));
    table.add(std::move(frame_array));
    table.add(std::move(box_array));
    if (!artifacts::save_npz((project / "people" / "observations.npz").generic_string(), table,
                             error)) {
        std::fprintf(stderr, "error: write: %s\n", error.c_str());
        return 1;
    }
    std::printf("wrote %d people to %s\n", static_cast<int>(slots.size()),
                (project / "people.json").generic_string().c_str());
    return 0;
}
