// Background rotation fit, for the checks.
//
// usage: camera_refine_probe --in fit.npz [--out result.npz]
//
// `fit.npz` holds `a` (N, 2) and `b` (N, 2) — background matches from the reference frame
// to the sampled one — plus `k` (9), `saved` (9), `width` and `height`. Prints the report
// the pipeline records and, with `--out`, writes the fitted rotation and the numbers.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/camera_refine.h"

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
        // Python's default integer is 32-bit on Windows, so a size array written by a
        // check arrives as int32 even when the tool's own writers use int64.
        for (size_t index = 0; index < array->count(); ++index)
            out.push_back(static_cast<double>(array->i32()[index]));
    } else if (array->dtype == artifacts::Dtype::U8) {
        for (size_t index = 0; index < array->count(); ++index)
            out.push_back(static_cast<double>(array->u8()[index]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string input_text = option(argc, argv, "--in");
    const std::string out_text = option(argc, argv, "--out");
    bool mask_mode = false;
    bool stride_mode = false;
    bool corners_mode = false;
    bool refine_mode = false;
    bool flow_mode = false;
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--mask") == 0) mask_mode = true;
        if (std::strcmp(argv[index], "--stride") == 0) stride_mode = true;
        if (std::strcmp(argv[index], "--corners") == 0) corners_mode = true;
        if (std::strcmp(argv[index], "--refine") == 0) refine_mode = true;
        if (std::strcmp(argv[index], "--flow") == 0) flow_mode = true;
    }
    if (stride_mode) {
        const std::string fps_text = option(argc, argv, "--fps");
        const std::string frames_text = option(argc, argv, "--frames");
        if (fps_text.empty() || frames_text.empty()) {
            std::fprintf(stderr, "usage: camera_refine_probe --stride --fps 30 --frames 12\n");
            return 2;
        }
        std::printf("camera_stride stride=%d\n",
                    camera_refine::sample_stride(std::atof(fps_text.c_str()),
                                                 std::atoi(frames_text.c_str())));
        return 0;
    }
    if (input_text.empty()) {
        std::fprintf(stderr, "usage: camera_refine_probe --in fit.npz [--out result.npz]\n"
                             "       camera_refine_probe --mask --in boxes.npz "
                             "[--out mask.npz]\n");
        return 2;
    }
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (refine_mode) {
        std::vector<double> frame_values, width_values, height_values, fps_values, k_values,
            rotation_values, boxes_values, count_values, start_values, begin_values,
            source_values;
        read_values(input, "frames", frame_values);
        read_values(input, "width", width_values);
        read_values(input, "height", height_values);
        read_values(input, "fps", fps_values);
        read_values(input, "k", k_values);
        read_values(input, "rotations", rotation_values);
        read_values(input, "boxes", boxes_values);
        read_values(input, "counts", count_values);
        read_values(input, "starts", start_values);
        read_values(input, "begin", begin_values);
        read_values(input, "source_width", source_values);
        if (frame_values.empty() || width_values.empty() || height_values.empty() ||
            k_values.size() != 9 || rotation_values.empty() ||
            rotation_values.size() % 9 != 0) {
            std::fprintf(stderr, "error: expected frames, width, height, k and rotations\n");
            return 1;
        }
        const int width = static_cast<int>(width_values[0]);
        const int height = static_cast<int>(height_values[0]);
        const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t frames = frame_values.size() / pixels;
        camera_refine::RefineInput request;
        request.width = width;
        request.height = height;
        request.frames = static_cast<int>(frames);
        request.fps = fps_values.empty() ? 30.0 : fps_values[0];
        std::copy(k_values.begin(), k_values.end(), request.intrinsics.begin());
        request.rotations.resize(frames);
        for (size_t frame = 0; frame < frames; ++frame)
            for (int cell = 0; cell < 9; ++cell)
                request.rotations[frame][static_cast<size_t>(cell)] =
                    rotation_values[frame * 9 + static_cast<size_t>(cell)];
        if (!count_values.empty()) {
            size_t cursor = 0;
            for (size_t track = 0; track < count_values.size(); ++track) {
                camera_refine::BoxTrack entry;
                entry.start = static_cast<int>(start_values[std::min(track,
                                                                     start_values.size() ? start_values.size() - 1 : 0)]);
                for (int index = 0; index < static_cast<int>(count_values[track]); ++index) {
                    if (cursor + 3 >= boxes_values.size()) break;
                    entry.boxes.push_back({boxes_values[cursor], boxes_values[cursor + 1],
                                           boxes_values[cursor + 2], boxes_values[cursor + 3]});
                    cursor += 4;
                }
                request.boxes.push_back(std::move(entry));
            }
        }
        request.begin = begin_values.empty() ? 0 : static_cast<int>(begin_values[0]);
        request.source_width = source_values.empty() ? width : static_cast<int>(source_values[0]);
        std::vector<uint8_t> storage(static_cast<size_t>(frame_values.size()));
        for (size_t index = 0; index < storage.size(); ++index)
            storage[index] = static_cast<uint8_t>(
                std::max(0.0, std::min(255.0, frame_values[index])));
        const auto frame = [&](int index, std::vector<uint8_t>& grey) {
            if (index < 0 || index >= request.frames) return false;
            grey.assign(storage.begin() + static_cast<long long>(index) * pixels,
                        storage.begin() + static_cast<long long>(index + 1) * pixels);
            return true;
        };
        std::vector<camera_refine::Mat3> out;
        const camera_refine::RefineReport report = camera_refine::refine(request, frame, out);
        std::printf("camera_refined samples=%d accepted=%d before=%.3f after=%.3f "
                    "correction=%.3f reason=%s\n",
                    report.samples, report.accepted, report.before_px, report.after_px,
                    report.correction_degrees, report.reason.c_str());
        if (!out_text.empty()) {
            artifacts::Archive archive;
            artifacts::Array array = artifacts::Array::make_f64(
                "rotations", {static_cast<int64_t>(out.size()), 9});
            double* data = array.f64();
            for (size_t frame = 0; frame < out.size(); ++frame)
                for (int cell = 0; cell < 9; ++cell)
                    data[frame * 9 + static_cast<size_t>(cell)] =
                        out[frame][static_cast<size_t>(cell)];
            archive.add(std::move(array));
            if (!artifacts::save_npz(out_text, archive, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
        }
        return 0;
    }
    if (corners_mode) {
        std::vector<double> grey_values, width_values, height_values, mask_values,
            maximum_values, quality_values, distance_values;
        read_values(input, "grey", grey_values);
        read_values(input, "width", width_values);
        read_values(input, "height", height_values);
        read_values(input, "mask", mask_values);
        read_values(input, "maximum", maximum_values);
        read_values(input, "quality", quality_values);
        read_values(input, "distance", distance_values);
        if (grey_values.empty() || width_values.empty() || height_values.empty()) {
            std::fprintf(stderr, "error: expected grey, width and height\n");
            return 1;
        }
        std::vector<uint8_t> grey(grey_values.size());
        for (size_t index = 0; index < grey_values.size(); ++index)
            grey[index] = static_cast<uint8_t>(
                std::max(0.0, std::min(255.0, grey_values[index])));
        std::vector<uint8_t> mask(mask_values.size());
        for (size_t index = 0; index < mask_values.size(); ++index)
            mask[index] = mask_values[index] != 0.0 ? 255 : 0;
        const std::vector<std::array<double, 2>> corners = camera_refine::background_corners(
            grey, static_cast<int>(width_values[0]), static_cast<int>(height_values[0]), mask,
            maximum_values.empty() ? camera_refine::kMaximumCorners
                                   : static_cast<int>(maximum_values[0]),
            quality_values.empty() ? camera_refine::kCornerQuality : quality_values[0],
            distance_values.empty() ? camera_refine::kCornerDistance : distance_values[0]);
        std::printf("camera_corners count=%zu\n", corners.size());
        if (!out_text.empty()) {
            artifacts::Archive archive;
            artifacts::Array array = artifacts::Array::make_f64(
                "corners", {static_cast<int64_t>(corners.size()), 2});
            double* data = array.f64();
            for (size_t index = 0; index < corners.size(); ++index) {
                data[index * 2] = corners[index][0];
                data[index * 2 + 1] = corners[index][1];
            }
            archive.add(std::move(array));
            if (!artifacts::save_npz(out_text, archive, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
        }
        return 0;
    }
    if (flow_mode) {
        std::vector<double> first_values, second_values, width_values, height_values,
            point_values;
        read_values(input, "first", first_values);
        read_values(input, "second", second_values);
        read_values(input, "width", width_values);
        read_values(input, "height", height_values);
        read_values(input, "points", point_values);
        if (first_values.empty() || second_values.size() != first_values.size() ||
            width_values.empty() || height_values.empty() || point_values.size() % 2 != 0) {
            std::fprintf(stderr, "error: expected first, second, width, height and points\n");
            return 1;
        }
        const auto bytes = [](const std::vector<double>& values) {
            std::vector<uint8_t> out(values.size());
            for (size_t index = 0; index < values.size(); ++index)
                out[index] = static_cast<uint8_t>(
                    std::max(0.0, std::min(255.0, values[index])));
            return out;
        };
        std::vector<std::array<double, 2>> points(point_values.size() / 2);
        for (size_t index = 0; index < points.size(); ++index)
            points[index] = {point_values[index * 2], point_values[index * 2 + 1]};
        const camera_refine::Flow flow = camera_refine::track(
            bytes(first_values), bytes(second_values), static_cast<int>(width_values[0]),
            static_cast<int>(height_values[0]), points);
        size_t tracked = 0;
        for (uint8_t value : flow.status) tracked += value != 0 ? 1 : 0;
        std::printf("camera_flow points=%zu tracked=%zu\n", points.size(), tracked);
        if (!out_text.empty()) {
            artifacts::Archive archive;
            artifacts::Array to = artifacts::Array::make_f64(
                "to", {static_cast<int64_t>(flow.to.size()), 2});
            double* data = to.f64();
            for (size_t index = 0; index < flow.to.size(); ++index) {
                data[index * 2] = flow.to[index][0];
                data[index * 2 + 1] = flow.to[index][1];
            }
            archive.add(std::move(to));
            artifacts::Array status = artifacts::Array::make_u8(
                "status", {static_cast<int64_t>(flow.status.size())});
            std::memcpy(status.bytes.data(), flow.status.data(), flow.status.size());
            archive.add(std::move(status));
            if (!artifacts::save_npz(out_text, archive, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
        }
        return 0;
    }
    if (mask_mode) {
        // `counts` gives the box count per track, `starts` each track's first frame on the
        // clip's timeline, and `boxes` holds them all, flattened. One track is the common
        // case and needs neither.
        std::vector<double> boxes_values, count_values, start_values, width_values,
            height_values, source_values, begin_values, index_values;
        read_values(input, "boxes", boxes_values);
        read_values(input, "counts", count_values);
        read_values(input, "starts", start_values);
        read_values(input, "width", width_values);
        read_values(input, "height", height_values);
        read_values(input, "source_width", source_values);
        read_values(input, "begin", begin_values);
        read_values(input, "index", index_values);
        if (boxes_values.size() % 4 != 0 || width_values.empty() || height_values.empty() ||
            source_values.empty()) {
            std::fprintf(stderr, "error: expected boxes, width, height and source_width\n");
            return 1;
        }
        if (count_values.empty()) count_values.push_back(
            static_cast<double>(boxes_values.size() / 4));
        if (start_values.empty()) start_values.push_back(0.0);
        std::vector<camera_refine::BoxTrack> tracks;
        size_t cursor = 0;
        for (size_t track = 0; track < count_values.size(); ++track) {
            camera_refine::BoxTrack entry;
            entry.start = start_values[std::min(track, start_values.size() - 1)] >= 0.0
                              ? static_cast<int>(start_values[std::min(track,
                                                                       start_values.size() - 1)])
                              : 0;
            for (int index = 0; index < static_cast<int>(count_values[track]); ++index) {
                if (cursor + 3 >= boxes_values.size()) break;
                entry.boxes.push_back({boxes_values[cursor], boxes_values[cursor + 1],
                                       boxes_values[cursor + 2], boxes_values[cursor + 3]});
                cursor += 4;
            }
            tracks.push_back(std::move(entry));
        }
        camera_refine::MaskSpec spec;
        spec.width = static_cast<int>(width_values[0]);
        spec.height = static_cast<int>(height_values[0]);
        spec.source_width = static_cast<int>(source_values[0]);
        spec.begin = begin_values.empty() ? 0 : static_cast<int>(begin_values[0]);
        const int index = index_values.empty() ? 0 : static_cast<int>(index_values[0]);
        const std::vector<uint8_t> mask =
            camera_refine::background_mask(tracks, index, spec);
        size_t hidden = 0;
        for (uint8_t value : mask) hidden += value == 0 ? 1 : 0;
        std::printf("camera_mask width=%d height=%d masked=%zu visible=%zu\n", spec.width,
                    spec.height, hidden, mask.size() - hidden);
        if (!out_text.empty()) {
            artifacts::Archive archive;
            artifacts::Array array = artifacts::Array::make_u8(
                "mask", {static_cast<int64_t>(spec.height), static_cast<int64_t>(spec.width)});
            std::memcpy(array.bytes.data(), mask.data(), mask.size());
            archive.add(std::move(array));
            if (!artifacts::save_npz(out_text, archive, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
        }
        return 0;
    }
    std::vector<double> a_values, b_values, k_values, saved_values, width_values,
        height_values;
    read_values(input, "a", a_values);
    read_values(input, "b", b_values);
    read_values(input, "k", k_values);
    read_values(input, "saved", saved_values);
    read_values(input, "width", width_values);
    read_values(input, "height", height_values);
    if (a_values.size() % 2 != 0 || b_values.size() != a_values.size() ||
        k_values.size() != 9 || saved_values.size() != 9 || width_values.empty() ||
        height_values.empty()) {
        std::fprintf(stderr, "error: expected a, b, k (9), saved (9), width and height "
                             "(got a=%zu b=%zu k=%zu saved=%zu width=%zu height=%zu)\n",
                     a_values.size(), b_values.size(), k_values.size(), saved_values.size(),
                     width_values.size(), height_values.size());
        for (const artifacts::Array& array : input.arrays)
            std::fprintf(stderr, "  found: %s dtype=%s count=%zu\n", array.name.c_str(),
                         artifacts::dtype_name(array.dtype), array.count());
        return 1;
    }
    std::vector<std::array<double, 2>> a(a_values.size() / 2);
    std::vector<std::array<double, 2>> b(b_values.size() / 2);
    for (size_t index = 0; index < a.size(); ++index) {
        a[index] = {a_values[index * 2], a_values[index * 2 + 1]};
        b[index] = {b_values[index * 2], b_values[index * 2 + 1]};
    }
    camera_refine::Mat3 k{};
    camera_refine::Mat3 saved{};
    std::copy(k_values.begin(), k_values.end(), k.begin());
    std::copy(saved_values.begin(), saved_values.end(), saved.begin());

    const camera_refine::Fit fit =
        camera_refine::fit_rotation(a, b, k, saved, static_cast<int>(width_values[0]),
                                    static_cast<int>(height_values[0]));
    std::printf("camera_refine accepted=%d matches=%d before=%.3f after=%.3f p90=%.3f "
                "correction=%.3f reason=%s\n",
                fit.accepted ? 1 : 0, fit.matches, fit.before_px, fit.after_px, fit.p90_px,
                fit.correction_degrees, fit.reason.c_str());
    if (!out_text.empty()) {
        artifacts::Archive archive;
        {
            // "Rejected observations retain the saved rotation": the fit is only written
            // when it was accepted on the held-out matches, so a caller that just copies
            // this array cannot apply a rejected correction by accident.
            artifacts::Array rotation = artifacts::Array::make_f64("rotation", {9});
            const camera_refine::Mat3& chosen = fit.accepted ? fit.rotation : saved;
            std::memcpy(rotation.bytes.data(), chosen.data(), sizeof(double) * 9);
            archive.add(std::move(rotation));
        }
        {
            artifacts::Array numbers = artifacts::Array::make_f64("numbers", {5});
            double* data = numbers.f64();
            data[0] = fit.accepted ? 1.0 : 0.0;
            data[1] = static_cast<double>(fit.matches);
            data[2] = fit.before_px;
            data[3] = fit.after_px;
            data[4] = fit.correction_degrees;
            archive.add(std::move(numbers));
        }
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
