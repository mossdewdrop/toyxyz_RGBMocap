// One per-frame face track: the ARKit-52 weights, the head pose in degrees, and a
// reference to the FLAME coefficients, from a single capture.
//
// usage: face_track_export --face face_params.npz --out face_track.json
//                          [--flame flame_coeff.npz]
//
// The face stage writes two representations of one performance: the ARKit weight track
// (via face_arkit, the same 28-of-52 mapping face_arkit_export uses) and, when the SMIRK
// backend ran, the FLAME coefficients. This document puts both — plus the head pose, which
// face_arkit.json names but does not carry — into one file, so a rig consumer, an ARKit
// blendshape head and the native FLAME head all read the same source. The FLAME block is a
// reference (the coefficients stay in flame_coeff.npz beside it), not a copy.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_arkit.h"
#include "../src/face_params.h"
#include "../src/json.h"

using jsonlite::Value;

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

double number_at(const artifacts::Array* array, size_t index) {
    switch (array->dtype) {
        case artifacts::Dtype::F64:
            return array->f64()[index];
        case artifacts::Dtype::I64:
            return static_cast<double>(array->i64()[index]);
        case artifacts::Dtype::I32:
            return static_cast<double>(array->i32()[index]);
        case artifacts::Dtype::U8:
            return static_cast<double>(array->u8()[index]);
        default:
            return array->f32()[index];
    }
}

int name_index(const std::string& wanted) {
    const std::vector<std::string>& names = face::names();
    for (size_t index = 0; index < names.size(); ++index)
        if (names[index] == wanted) return static_cast<int>(index);
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string face_path = option(argc, argv, "--face");
    const std::string out_path = option(argc, argv, "--out");
    const std::string flame_flag = option(argc, argv, "--flame");
    if (face_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: face_track_export --face <face_params.npz> --out <face_track.json>\n"
                     "                          [--flame <flame_coeff.npz>]\n");
        return 2;
    }

    std::string error;
    artifacts::Archive face;
    if (!artifacts::load_any(face_path, face, error)) {
        std::fprintf(stderr, "face_track_export: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* values = face.find("values");
    const size_t channels = face::names().size();
    if (values == nullptr || values->shape.size() != 2 ||
        values->shape[1] != static_cast<int64_t>(channels)) {
        std::fprintf(stderr, "face_track_export: values must be frames x %zu\n", channels);
        return 1;
    }
    const int64_t frames = values->shape[0];

    double fps = 30.0;
    if (const artifacts::Array* rate = face.find("fps"))
        if (rate->count() > 0) fps = number_at(rate, 0);

    // The face stage's 24 channels, frame-major, as the ARKit compute expects.
    std::vector<float> table(static_cast<size_t>(frames) * channels, 0.0f);
    for (size_t index = 0; index < table.size(); ++index)
        table[index] = static_cast<float>(number_at(values, index));

    // Which driven weight fills each canonical name; -1 is a name this stage leaves at
    // zero. Identical resolution to face_arkit_export, so the weights match that file.
    const std::vector<std::string>& canonical = face_arkit::canonical();
    const std::vector<face_arkit::Weight>& weights = face_arkit::weights();
    std::vector<int> source(canonical.size(), -1);
    for (size_t slot = 0; slot < canonical.size(); ++slot)
        for (size_t index = 0; index < weights.size(); ++index)
            if (face_arkit::key(canonical[slot]) == face_arkit::key(weights[index].name)) {
                source[slot] = static_cast<int>(index);
                break;
            }
    const std::vector<float> driven = face_arkit::compute(table, frames);
    const size_t driven_table = weights.size();

    // The FLAME coefficients: located beside the parameters unless named. Present-only if
    // the file loads; its arrays give the true widths (350 betas, 15 pose).
    std::string flame_path = flame_flag;
    if (flame_path.empty()) {
        const std::string parent = face_path.substr(0, face_path.find_last_of("/\\") + 1);
        flame_path = parent + "flame_coeff.npz";
    }
    bool flame_present = false;
    int betas_width = 350;
    int pose_width = 15;
    {
        artifacts::Archive coeff;
        std::string flame_error;
        if (artifacts::load_npz(flame_path, coeff, flame_error)) {
            flame_present = true;
            if (const artifacts::Array* betas = coeff.find("betas"))
                if (betas->shape.size() == 2) betas_width = static_cast<int>(betas->shape[1]);
            if (const artifacts::Array* pose = coeff.find("pose"))
                if (pose->shape.size() == 2) pose_width = static_cast<int>(pose->shape[1]);
        }
    }

    // The backend, from the artifact itself: SMIRK wrote a coefficient file and left a
    // source==2 (smirk-tracked) frame. Otherwise the landmark path drove everything.
    bool smirk = flame_present;
    if (const artifacts::Array* from = face.find("source")) {
        smirk = false;
        for (int64_t frame = 0; frame < frames && smirk == false; ++frame)
            if (frame < from->count() && from->u8()[frame] == 2) smirk = true;
        smirk = smirk && flame_present;
    }

    // Head pose: the yaw/pitch/roll channels, in degrees, which face_arkit.json only names.
    const int yaw_slot = name_index("head_yaw");
    const int pitch_slot = name_index("head_pitch");
    const int roll_slot = name_index("head_roll");

    Value document = Value::object();
    document.set("schema", Value(std::string("rgbmocap.facetrack/1")));
    document.set("version", Value(int64_t{1}));
    document.set("fps", Value(fps));
    document.set("frames", Value(frames));
    document.set("backend", Value(std::string(smirk ? "smirk" : "mediapipe")));

    Value arkit = Value::object();
    Value arkit_names = Value::array();
    for (const std::string& name : canonical) arkit_names.push(Value(name));
    arkit.set("names", std::move(arkit_names));
    Value arkit_rows = Value::array();
    for (int64_t frame = 0; frame < frames; ++frame) {
        Value row = Value::array();
        for (size_t slot = 0; slot < canonical.size(); ++slot) {
            double value = 0.0;
            if (source[slot] >= 0)
                value = driven[static_cast<size_t>(frame) * driven_table +
                               static_cast<size_t>(source[slot])];
            row.push(Value(value));
        }
        arkit_rows.push(std::move(row));
    }
    arkit.set("weights", std::move(arkit_rows));
    document.set("arkit", std::move(arkit));

    Value pose = Value::object();
    Value pose_names = Value::array();
    for (const std::string& name : face_arkit::pose_channels()) pose_names.push(Value(name));
    pose.set("names", std::move(pose_names));
    Value pose_rows = Value::array();
    for (int64_t frame = 0; frame < frames; ++frame) {
        Value row = Value::array();
        const size_t base = static_cast<size_t>(frame) * channels;
        for (const int slot : {yaw_slot, pitch_slot, roll_slot})
            row.push(Value(slot >= 0 ? static_cast<double>(table[base + static_cast<size_t>(slot)])
                                     : 0.0));
        pose_rows.push(std::move(row));
    }
    pose.set("values", std::move(pose_rows));
    document.set("pose", std::move(pose));

    Value flame = Value::object();
    flame.set("present", Value(flame_present));
    flame.set("file", Value(std::string(flame_present ? "flame_coeff.npz" : "")));
    flame.set("betas_width", Value(int64_t{betas_width}));
    flame.set("pose_width", Value(int64_t{pose_width}));
    document.set("flame", std::move(flame));

    std::ofstream file(out_path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "face_track_export: cannot write %s\n", out_path.c_str());
        return 1;
    }
    file << document.dump();
    std::printf("frames=%lld fps=%.3f backend=%s arkit=%zu flame=%s\n",
                static_cast<long long>(frames), fps, smirk ? "smirk" : "mediapipe",
                canonical.size(), flame_present ? "present" : "absent");
    std::printf("wrote %s\n", out_path.c_str());
    return 0;
}
