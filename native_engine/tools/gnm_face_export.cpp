// GNM expression output as the project's face artifacts.
//
// usage: gnm_face_export --in <gnm_result.npz> --out <face_params.npz>
//                          [--fps N] [--arkit <face_gnm_arkit.npz>]
//
// The input is one frame-major `.npz` the GNM prediction side produces:
//   openxr     (frames, 68)   OpenXR weights in gnm_openxr::names() order
//   rotations  (frames, 4, 3) optional; GNM joint axis-angle radians in the
//                             order neck, head, left_eye, right_eye. The two
//                             eye rotations fill the eyes_look_* channels the
//                             mapper leaves at zero; head pose stays with the
//                             head joint, not with face::Params.
// The output `face_params.npz` has the schema `face_track` writes (`version`,
// `fps`, `frames`, `values` (frames,24), `valid`), so every existing face sink
// (face_bones, face_points, face_rig, face_arkit_export, face_blend) reads it
// unchanged. gaze_x/gaze_y are derived from the filled eyes_look_* channels.
// `--arkit` also writes the 52 ARKit weights in face_arkit::canonical() order.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_arkit.h"
#include "../src/face_params.h"
#include "../src/gnm_openxr.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string in_path = option(argc, argv, "--in");
    const std::string out_path = option(argc, argv, "--out");
    const std::string arkit_path = option(argc, argv, "--arkit");
    if (in_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: gnm_face_export --in <gnm_result.npz> --out <face_params.npz>\n"
                     "         [--fps N] [--arkit <face_gnm_arkit.npz>]\n");
        return 2;
    }
    const std::string fps_text = option(argc, argv, "--fps");
    const double fps = fps_text.empty() ? 30.0 : std::atof(fps_text.c_str());

    artifacts::Archive input;
    std::string error;
    if (!artifacts::load_npz(in_path, input, error)) {
        std::fprintf(stderr, "error: in: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* openxr = input.find("openxr");
    if (!openxr || openxr->dtype != artifacts::Dtype::F32 || openxr->shape.size() != 2 ||
        openxr->shape[1] != gnm_openxr::kCount) {
        std::fprintf(stderr, "error: in has no openxr (frames, %d) float32 array\n",
                     gnm_openxr::kCount);
        return 1;
    }
    const int frames = static_cast<int>(openxr->shape[0]);
    const artifacts::Array* rotations = input.find("rotations");
    const bool has_rotations =
        rotations && rotations->dtype == artifacts::Dtype::F32 &&
        rotations->shape.size() == 3 && rotations->shape[0] == frames &&
        rotations->shape[1] == 4 && rotations->shape[2] == 3;

    const std::vector<std::string>& param_names = face::names();
    const int channels = static_cast<int>(param_names.size());
    std::vector<float> values(static_cast<size_t>(frames) * channels, 0.0f);
    std::vector<float> arkit(static_cast<size_t>(frames) * gnm_openxr::kArkitCount, 0.0f);
    const int look_left_l = gnm_openxr::index_of("eyes_look_left_l");
    const int look_left_r = gnm_openxr::index_of("eyes_look_left_r");
    const int look_right_l = gnm_openxr::index_of("eyes_look_right_l");
    const int look_right_r = gnm_openxr::index_of("eyes_look_right_r");
    const int look_up_l = gnm_openxr::index_of("eyes_look_up_l");
    const int look_up_r = gnm_openxr::index_of("eyes_look_up_r");
    const int look_down_l = gnm_openxr::index_of("eyes_look_down_l");
    const int look_down_r = gnm_openxr::index_of("eyes_look_down_r");
    for (int frame = 0; frame < frames; ++frame) {
        std::vector<float> weights(
            openxr->f32() + static_cast<size_t>(frame) * gnm_openxr::kCount,
            openxr->f32() + static_cast<size_t>(frame + 1) * gnm_openxr::kCount);
        if (has_rotations) {
            const float* joint =
                rotations->f32() + static_cast<size_t>(frame) * 4 * 3;
            gnm_openxr::fill_eye_look(weights.data(), joint + 2 * 3, joint + 3 * 3);
        }
        face::Params params = gnm_openxr::to_params(weights.data());
        params.gaze_x = 0.5 * (weights[look_left_l] + weights[look_left_r]) -
                        0.5 * (weights[look_right_l] + weights[look_right_r]);
        params.gaze_y = 0.5 * (weights[look_up_l] + weights[look_up_r]) -
                        0.5 * (weights[look_down_l] + weights[look_down_r]);
        const double table[24] = {
            params.jaw_open, params.jaw_side, params.jaw_forward,
            params.blink_left, params.blink_right, params.squint_left,
            params.squint_right, params.brow_up_left, params.brow_up_right,
            params.brow_inner_left, params.brow_inner_right,
            params.mouth_corner_up_left, params.mouth_corner_up_right,
            params.mouth_wide, params.lip_pucker, params.lip_roll_upper,
            params.lip_roll_lower, params.cheek_up_left, params.cheek_up_right,
            params.gaze_x, params.gaze_y, params.head_yaw, params.head_pitch,
            params.head_roll};
        for (int index = 0; index < channels && index < 24; ++index)
            values[static_cast<size_t>(frame) * channels + index] =
                static_cast<float>(table[index]);
        const std::vector<float> arkit_row = gnm_openxr::to_arkit(weights.data());
        std::memcpy(arkit.data() + static_cast<size_t>(frame) * gnm_openxr::kArkitCount,
                    arkit_row.data(), arkit_row.size() * sizeof(float));
    }

    artifacts::Archive out;
    {
        artifacts::Array version = artifacts::Array::make_i64("version", {});
        const int64_t one = 1;
        std::memcpy(version.bytes.data(), &one, sizeof(one));
        out.add(std::move(version));
    }
    {
        artifacts::Array rate = artifacts::Array::make_f32("fps", {});
        rate.f32()[0] = static_cast<float>(fps);
        out.add(std::move(rate));
    }
    {
        artifacts::Array count = artifacts::Array::make_i64("frames", {});
        const int64_t total = frames;
        std::memcpy(count.bytes.data(), &total, sizeof(total));
        out.add(std::move(count));
    }
    {
        artifacts::Array table = artifacts::Array::make_f32("values", {frames, channels});
        std::memcpy(table.bytes.data(), values.data(), values.size() * sizeof(float));
        out.add(std::move(table));
    }
    {
        artifacts::Array valid = artifacts::Array::make_u8("valid", {frames});
        std::memset(valid.bytes.data(), 1, valid.bytes.size());
        out.add(std::move(valid));
    }
    if (!artifacts::save_npz(out_path, out, error)) {
        std::fprintf(stderr, "error: out: %s\n", error.c_str());
        return 1;
    }
    if (!arkit_path.empty()) {
        artifacts::Archive arkit_archive;
        artifacts::Array table = artifacts::Array::make_f32(
            "arkit", {frames, gnm_openxr::kArkitCount});
        std::memcpy(table.bytes.data(), arkit.data(), arkit.size() * sizeof(float));
        arkit_archive.add(std::move(table));
        if (!artifacts::save_npz(arkit_path, arkit_archive, error)) {
            std::fprintf(stderr, "error: arkit: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
