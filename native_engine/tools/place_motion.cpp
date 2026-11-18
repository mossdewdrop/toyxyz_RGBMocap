// Rigid placement of one actor into the shared scene.
//
// usage: place_motion --project <dir> --root <dir> --person <slot>
//                     --out-dir <dir> --prediction <npz> --model <npz>
//                     [--scene-camera <npz>] [--dry-run]
//
// Mirrors `mocap/flow_placement.py`: the take's WV heading is transported into
// the scene heading, a constant offset is fitted from the SAM pelvis anchors, and
// the camera height comes from the same fit. The prediction stays as it is; the
// placed motion and its record are written beside it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/json.h"
#include "../src/placement.h"
#include "../src/project.h"
#include "../src/smpl.h"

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

// The intrinsics are the tracking camera's, in the original frame: three rows of
// three, finite, with a positive focal length and (0, 0, 1) as the last row.
bool read_intrinsics(const Value* value, std::vector<double>& out, std::string& error) {
    out.clear();
    if (value == nullptr || !value->is_array() || value->items().size() != 3) {
        error = "invalid original-frame SAM camera intrinsics";
        return false;
    }
    for (const Value& row : value->items()) {
        if (!row.is_array() || row.items().size() != 3) {
            error = "invalid original-frame SAM camera intrinsics";
            return false;
        }
        for (const Value& number : row.items()) {
            if (!number.is_number() || !std::isfinite(number.number())) {
                error = "invalid original-frame SAM camera intrinsics";
                return false;
            }
            out.push_back(number.number());
        }
    }
    if (out[0] <= 0.0 || out[4] <= 0.0 || std::abs(out[6]) > 1e-5 ||
        std::abs(out[7]) > 1e-5 || std::abs(out[8] - 1.0) > 1e-5) {
        error = "invalid original-frame SAM camera intrinsics";
        return false;
    }
    return true;
}

// `camera_pelvis` rows are [frame, x, y, z] in metres, original camera frame.
bool read_anchors(const Value* value, std::vector<float>& out, std::string& error) {
    if (value == nullptr || !value->is_array() || value->items().empty() ||
        value->items().size() > static_cast<size_t>(placement::kAnchorFrames)) {
        error = "no valid SAM placement anchors; reconstruct body features before "
                "preparing the preview";
        return false;
    }
    for (const Value& row : value->items()) {
        if (!row.is_array() || row.items().size() != 4) {
            error = "invalid SAM placement anchor rows";
            return false;
        }
        for (const Value& number : row.items()) {
            if (!number.is_number() || !std::isfinite(number.number())) {
                error = "invalid SAM placement anchor rows";
                return false;
            }
            out.push_back(static_cast<float>(number.number()));
        }
    }
    return true;
}

Value matrix_value(const double* matrix, int rows, int columns) {
    Value out = Value::array();
    for (int row = 0; row < rows; ++row) {
        Value line = Value::array();
        for (int column = 0; column < columns; ++column)
            line.push(Value(matrix[row * columns + column]));
        out.push(std::move(line));
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string project_text = option(argc, argv, "--project");
    const std::string root_text = option(argc, argv, "--root");
    const std::string out_text = option(argc, argv, "--out-dir");
    const std::string prediction_text = option(argc, argv, "--prediction");
    const std::string model_text = option(argc, argv, "--model");
    const std::string scene_text = option(argc, argv, "--scene-camera");
    if (project_text.empty() || out_text.empty() || prediction_text.empty() ||
        model_text.empty()) {
        std::fprintf(stderr,
                     "usage: place_motion --project <dir> --root <dir> --person <slot> "
                     "--out-dir <dir> --prediction <npz> --model <npz> "
                     "[--scene-camera <npz>] [--dry-run]\n");
        return 2;
    }
    const std::string person_text = option(argc, argv, "--person");
    const int person = person_text.empty() ? 0 : std::stoi(person_text);
    const bool dry_run = flag(argc, argv, "--dry-run");
    const fs::path out(out_text);
    // A person's camera and anchors may live beside the project root instead of the
    // folder the placed motion is written to: the root holds the active person's
    // results, and that person can be anyone.
    const std::string source_text = option(argc, argv, "--source-dir");
    const fs::path source = source_text.empty() ? out : fs::path(source_text);
    std::string error;

    // --- the motion this take produced -------------------------------------
    artifacts::Archive prediction;
    if (!artifacts::load_any(prediction_text, prediction, error)) {
        std::fprintf(stderr, "error: prediction: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* rot6d = prediction.find("rot6d");
    const artifacts::Array* trans = prediction.find("trans");
    const artifacts::Array* shapes = prediction.find("shapes");
    if (rot6d == nullptr || rot6d->dtype != artifacts::Dtype::F32 || rot6d->shape.size() != 4 ||
        rot6d->shape[0] != 1 || rot6d->shape[3] != 6 || trans == nullptr ||
        trans->dtype != artifacts::Dtype::F32 || trans->shape.size() != 3 ||
        trans->shape[0] != 1 || trans->shape[2] != 3 || shapes == nullptr ||
        shapes->dtype != artifacts::Dtype::F32) {
        std::fprintf(stderr, "error: the prediction is not a FlowHMR motion\n");
        return 1;
    }
    const int frames = static_cast<int>(trans->shape[1]);
    const int joints = static_cast<int>(rot6d->shape[2]);
    if (frames <= 0 || joints <= 0) {
        std::fprintf(stderr, "error: the prediction has no frames\n");
        return 1;
    }

    // --- the camera this take was reconstructed against --------------------
    artifacts::Archive camera;
    if (!artifacts::load_any((source / "flow_camera.npz").generic_string(), camera, error)) {
        std::fprintf(stderr, "error: no camera track; reconstruct 3D first\n");
        return 1;
    }
    const artifacts::Array* cameras = camera.find("camera_RT_yup");
    if (cameras == nullptr || cameras->dtype != artifacts::Dtype::F32 ||
        cameras->shape.size() != 3 || cameras->shape[0] != frames || cameras->shape[1] != 4 ||
        cameras->shape[2] != 4) {
        std::fprintf(stderr, "error: the camera track does not match the motion\n");
        return 1;
    }
    // The scene heading comes from the scene's own camera, which the anchor
    // person writes at the project root. A lone actor is its own scene.
    double scene_first[9] = {0};
    {
        artifacts::Archive scene;
        std::string scene_error;
        const std::string source =
            scene_text.empty() ? (out / "flow_camera.npz").generic_string() : scene_text;
        if (!artifacts::load_any(source, scene, scene_error)) {
            std::fprintf(stderr, "error: scene camera: %s\n", scene_error.c_str());
            return 1;
        }
        const artifacts::Array* track = scene.find("camera_RT_yup");
        if (track == nullptr || track->dtype != artifacts::Dtype::F32 ||
            track->shape.size() != 3 || track->shape[1] != 4) {
            std::fprintf(stderr, "error: the scene camera is not a camera track\n");
            return 1;
        }
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                scene_first[row * 3 + column] = track->f32()[row * 4 + column];
    }

    // --- the SAM anchors and the original-frame intrinsics ------------------
    if (!fs::is_regular_file(source / "flow_placement.json")) {
        std::fprintf(stderr, "error: no SAM placement anchors; reconstruct the body "
                             "features before preparing the preview\n");
        return 1;
    }
    Value placement_record;
    if (!Value::parse(read_text(source / "flow_placement.json"), placement_record, error)) {
        std::fprintf(stderr, "error: flow_placement.json: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> anchors;
    if (!read_anchors(placement_record.find("camera_pelvis"), anchors, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> intrinsic;
    if (!read_intrinsics(placement_record.find("intrinsics"), intrinsic, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    // --- rest pelvis for this body shape -----------------------------------
    smpl::Model body;
    if (!body.load(model_text, error)) {
        std::fprintf(stderr, "error: model: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> rest;
    body.j_shaped(shapes->f32(), 1, rest);
    if (rest.size() < 3) {
        std::fprintf(stderr, "error: the rest pose has no pelvis\n");
        return 1;
    }
    const double rest_pelvis[3] = {rest[0], rest[1], rest[2]};

    // --- pelvis per frame and the rigid fit --------------------------------
    std::vector<double> pelvis(static_cast<size_t>(frames) * 3, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int axis = 0; axis < 3; ++axis)
            pelvis[static_cast<size_t>(frame) * 3 + axis] =
                static_cast<double>(trans->f32()[static_cast<size_t>(frame) * 3 + axis]) +
                rest_pelvis[axis];
    std::vector<float> camera_track(cameras->f32(), cameras->f32() + cameras->count());
    placement::Fit fit;
    if (!placement::fit(pelvis, camera_track, anchors, scene_first, fit, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("place: person=%d anchors=%d offset=(%.6f %.6f %.6f) height=%.6f "
                "residual mean=%.6f max=%.6f\n",
                person, static_cast<int>(anchors.size() / 4), fit.offset[0], fit.offset[1],
                fit.offset[2], fit.camera_height, fit.residual_mean, fit.residual_max);
    if (dry_run) return 0;

    // --- the placed motion -------------------------------------------------
    std::vector<float> placed_trans;
    placement::place_translation(fit, rest_pelvis, frames, trans->f32(), placed_trans);
    // The root joint is joint 0 of every frame; the rest of the body keeps its
    // local orientation, so multiplying the root rotation is the whole change.
    std::vector<float> root_rot6d(static_cast<size_t>(frames) * 6, 0.0f);
    for (int frame = 0; frame < frames; ++frame)
        for (int index = 0; index < 6; ++index)
            root_rot6d[static_cast<size_t>(frame) * 6 + index] =
                rot6d->f32()[static_cast<size_t>(frame) * joints * 6 + index];
    std::vector<double> root_matrix;
    smpl::rot6d_to_matrix(root_rot6d.data(), frames, root_matrix);
    std::vector<double> placed_root(static_cast<size_t>(frames) * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const double* source = &root_matrix[static_cast<size_t>(frame) * 9];
        double* target = &placed_root[static_cast<size_t>(frame) * 9];
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                double sum = 0.0;
                for (int index = 0; index < 3; ++index)
                    sum += fit.rotation[row * 3 + index] * source[index * 3 + column];
                target[row * 3 + column] = sum;
            }
    }
    std::vector<float> placed_root_rot6d;
    smpl::matrix_to_rot6d(placed_root.data(), frames, placed_root_rot6d);

    artifacts::Archive placed;
    for (const artifacts::Array& array : prediction.arrays) {
        // The take-WV debug fields would contradict the placed motion, exactly as
        // the reference drops them; the transformed members are written below.
        if (array.name == "trans" || array.name == "rot6d" || array.name == "root_rot6d" ||
            array.name == "body_rot6d" || array.name == "local_joints_positions" ||
            array.name == "smooth_root_pos" || array.name == "pelvis_world")
            continue;
        placed.add(array);
    }
    artifacts::Array translation = artifacts::Array::make_f32("trans", {1, frames, 3});
    std::memcpy(translation.bytes.data(), placed_trans.data(),
                placed_trans.size() * sizeof(float));
    placed.add(std::move(translation));
    artifacts::Array rotation = artifacts::Array::make_f32("rot6d", {1, frames, joints, 6});
    std::memcpy(rotation.bytes.data(), rot6d->bytes.data(), rot6d->bytes.size());
    for (int frame = 0; frame < frames; ++frame)
        for (int index = 0; index < 6; ++index)
            rotation.f32()[static_cast<size_t>(frame) * joints * 6 + index] =
                placed_root_rot6d[static_cast<size_t>(frame) * 6 + index];
    placed.add(std::move(rotation));
    artifacts::Array root_only = artifacts::Array::make_f32("root_rot6d", {1, frames, 6});
    for (int frame = 0; frame < frames; ++frame)
        for (int index = 0; index < 6; ++index)
            root_only.f32()[static_cast<size_t>(frame) * 6 + index] =
                placed_root_rot6d[static_cast<size_t>(frame) * 6 + index];
    placed.add(std::move(root_only));
    artifacts::Array body_rot6d =
        artifacts::Array::make_f32("body_rot6d", {1, frames, joints - 1, 6});
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 1; joint < joints; ++joint)
            for (int index = 0; index < 6; ++index)
                body_rot6d.f32()[((static_cast<size_t>(frame) * (joints - 1) +
                                   static_cast<size_t>(joint - 1)) * 6) + index] =
                    rot6d->f32()[((static_cast<size_t>(frame) * joints +
                                   static_cast<size_t>(joint)) * 6) + index];
    placed.add(std::move(body_rot6d));
    artifacts::Array offset = artifacts::Array::make_f32("scene_offset", {3});
    for (int axis = 0; axis < 3; ++axis)
        offset.f32()[axis] = static_cast<float>(fit.offset[axis]);
    placed.add(std::move(offset));
    artifacts::Array version = artifacts::Array::make_i64("placement_version", {1});
    const int64_t placed_version = placement::kVersion;
    std::memcpy(version.bytes.data(), &placed_version, sizeof(placed_version));
    placed.add(std::move(version));

    const std::string placed_text = (out / "placed_prediction.npz").generic_string();
    if (!artifacts::save_npz(placed_text, placed, error)) {
        std::fprintf(stderr, "error: write: %s\n", error.c_str());
        return 1;
    }

    // --- the record the scene camera and the page read ---------------------
    Value record = Value::object();
    record.set("version", Value(int64_t{placement::kVersion}));
    record.set("person", Value(int64_t{person}));
    record.set("frames", Value(int64_t{frames}));
    record.set("prediction", Value(fs::path(prediction_text).filename().generic_string()));
    record.set("camera_height", Value(fit.camera_height));
    record.set("scene_basis", matrix_value(fit.scene_basis, 3, 3));
    record.set("rotation", matrix_value(fit.rotation, 3, 3));
    record.set("offset", matrix_value(fit.offset, 1, 3));
    record.set("intrinsics", matrix_value(intrinsic.data(), 3, 3));
    Value residual = Value::object();
    residual.set("mean", Value(fit.residual_mean));
    residual.set("maximum", Value(fit.residual_max));
    record.set("anchor_residual_m", std::move(residual));
    record.set("method",
               Value("Official WV yaw; shared scene basis; rigid XZ offset; native height "
                     "retained"));
    std::string write_error;
    if (!project::atomic_json((out / "flow_world.json").generic_string(), record, write_error)) {
        std::fprintf(stderr, "error: cannot record the placement: %s\n", write_error.c_str());
        return 1;
    }
    std::printf("place: wrote %s\n", placed_text.c_str());
    return 0;
}
