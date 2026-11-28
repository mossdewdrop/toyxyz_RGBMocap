// Forward kinematics probe for the Mixamo rig, plus the retarget and export stages.
//
// usage: mixamo_probe --input rig.npz --out fk.npz
//        mixamo_probe --skeleton|--source-rig --input rest.npz --out rig.npz
//        mixamo_probe --from-source|--constrain --input pose.npz --out solution.npz
//        mixamo_probe --transport --input poles.npz --out poles.npz
//        mixamo_probe --export-bvh --input pose.npz --out motion.bvh
//
// `rig.npz` holds `parents` (J,), `rest` (J, 3), `root` (3,) and `local` (J, 9).
// `rest.npz` holds `source_rest` (22, 3) and optionally `source_joints` (N, 3)
// and a truthy `source_anchors`.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../src/anatomical_ik.h"
#include "../src/artifacts.h"
#include "../src/contact_arm_plan.h"
#include "../src/palm_tracks.h"
#include "../src/palm_contacts.h"
#include "../src/scene_floor.h"
#include "../src/correction.h"
#include "../src/correction_settings.h"
#include "../src/foot_records.h"
#include "../src/export_bvh.h"
#include "../src/hand_lock.h"
#include "../src/mixamo.h"
#include "../src/source_animation.h"
#include "../src/source_surface.h"
#include "../src/pose_plan.h"
#include "../src/temporal_root.h"

namespace {

// The reader accepts either float width and every integer width, so a checker
// can store scalars however numpy chooses to.
double value_at(const artifacts::Array* array, size_t index) {
    switch (array->dtype) {
        case artifacts::Dtype::F64:
            return array->f64()[index];
        case artifacts::Dtype::I64:
            return static_cast<double>(array->i64()[index]);
        case artifacts::Dtype::I32: {
            int32_t value = 0;
            std::memcpy(&value, array->bytes.data() + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
        case artifacts::Dtype::Bool:
            return array->u8()[index] != 0 ? 1.0 : 0.0;
        default:
            return array->f32()[index];
    }
}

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

bool truthy(const artifacts::Archive& input, const char* name) {
    const artifacts::Array* array = input.find(name);
    if (array == nullptr || array->count() == 0) return false;
    if (array->dtype == artifacts::Dtype::Bool) return array->u8()[0] != 0;
    return value_at(array, 0) != 0.0;
}

bool load_rig(const artifacts::Archive& input, mixamo::Rig& rig) {
    const artifacts::Array* parents = input.find("parents");
    const artifacts::Array* rest = input.find("rest");
    if (parents == nullptr || rest == nullptr) return false;
    const int joints = static_cast<int>(parents->count());
    rig.parents.resize(static_cast<size_t>(joints));
    for (int joint = 0; joint < joints; ++joint)
        rig.parents[static_cast<size_t>(joint)] = static_cast<int>(parents->i64()[joint]);
    rig.rest.resize(static_cast<size_t>(joints));
    for (int joint = 0; joint < joints; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            rig.rest[static_cast<size_t>(joint)][axis] =
                value_at(rest, static_cast<size_t>(joint) * 3 + axis);
    rig.names.resize(static_cast<size_t>(joints));
    rig.ends.resize(static_cast<size_t>(joints));
    return true;
}

// Optional members read into a flat vector; the vector stays empty when absent.
void read_values(const artifacts::Archive& input, const char* name, std::vector<double>& out) {
    const artifacts::Array* array = input.find(name);
    if (array == nullptr) return;
    out.resize(static_cast<size_t>(array->count()));
    for (size_t index = 0; index < out.size(); ++index) out[index] = value_at(array, index);
}

// Writes a skeleton's fitted fields: rest and ends as float32, plus the basis.
bool write_skeleton(const std::string& path, const mixamo::Skeleton& fitted, bool wide) {
    std::string error;
    const int joints = fitted.rig.joints();
    artifacts::Archive archive;
    artifacts::Array rest = wide ? artifacts::Array::make_f64("rest", {joints, 3})
                                 : artifacts::Array::make_f32("rest", {joints, 3});
    artifacts::Array ends = wide ? artifacts::Array::make_f64("ends", {joints, 3})
                                 : artifacts::Array::make_f32("ends", {joints, 3});
    for (int joint = 0; joint < joints; ++joint)
        for (int axis = 0; axis < 3; ++axis) {
            const size_t index = static_cast<size_t>(joint) * 3 + axis;
            const double position = fitted.rig.rest[static_cast<size_t>(joint)][axis];
            const double tip = fitted.rig.ends[static_cast<size_t>(joint)][axis];
            if (wide) {
                rest.f64()[index] = position;
                ends.f64()[index] = tip;
            } else {
                rest.f32()[index] = static_cast<float>(position);
                ends.f32()[index] = static_cast<float>(tip);
            }
        }
    archive.add(std::move(rest));
    archive.add(std::move(ends));
    artifacts::Array alignment = artifacts::Array::make_f64("alignment", {22, 9});
    std::memcpy(alignment.bytes.data(), fitted.alignment.data(),
                fitted.alignment.size() * sizeof(double));
    archive.add(std::move(alignment));
    artifacts::Array parents = artifacts::Array::make_i64("parents", {joints});
    int64_t* parents_data = reinterpret_cast<int64_t*>(parents.bytes.data());
    for (int joint = 0; joint < joints; ++joint)
        parents_data[joint] = fitted.rig.parents[static_cast<size_t>(joint)];
    archive.add(std::move(parents));
    artifacts::Array scale = artifacts::Array::make_f64("scale", {1});
    scale.f64()[0] = fitted.scale;
    archive.add(std::move(scale));
    std::string names;
    for (const std::string& name : fitted.rig.names) {
        if (!names.empty()) names.push_back('\n');
        names += name;
    }
    archive.add(artifacts::Array::make_text("names", names));
    if (!artifacts::save_npz(path, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    return true;
}

// Reads `source_rest` (and the optional anatomy/finger inputs) and fits the rig.
bool build_skeleton(const artifacts::Archive& input, mixamo::Skeleton& fitted) {
    std::vector<double> rest, joints;
    read_values(input, "source_rest", rest);
    read_values(input, "source_joints", joints);
    if (rest.size() != 66) {
        std::fprintf(stderr, "error: expected source_rest with 22 positions\n");
        return false;
    }
    if (!mixamo::skeleton(rest.data(), joints.empty() ? nullptr : joints.data(),
                          static_cast<int>(joints.size() / 3), truthy(input, "source_anchors"),
                          fitted)) {
        std::fprintf(stderr, "error: invalid source rest skeleton\n");
        return false;
    }
    return true;
}

int run_source_rig(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    mixamo::Skeleton fitted, animated;
    std::vector<double> rest;
    read_values(input, "source_rest", rest);
    if (!build_skeleton(input, fitted)) return 1;
    if (!mixamo::source_rig(fitted, rest.data(), animated)) {
        std::fprintf(stderr, "error: a registered limb has zero length\n");
        return 1;
    }
    std::printf("source rig joints=%d scale=%.9f\n", animated.rig.joints(), animated.scale);
    if (out_text.empty()) return 0;
    return write_skeleton(out_text, animated, true) ? 0 : 1;
}

int run_skeleton(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    mixamo::Skeleton fitted;
    if (!build_skeleton(input, fitted)) return 1;
    std::printf("joints=%d scale=%.9f\n", fitted.rig.joints(), fitted.scale);
    if (out_text.empty()) return 0;
    return write_skeleton(out_text, fitted, false) ? 0 : 1;
}

// Writes a `Pose` as local/absolute/points arrays.
bool write_pose(const std::string& path, const mixamo::Pose& pose, int frames, int joints) {
    artifacts::Archive archive;
    artifacts::Array local = artifacts::Array::make_f64("local", {frames, joints, 9});
    std::memcpy(local.bytes.data(), pose.local.data(), pose.local.size() * sizeof(double));
    archive.add(std::move(local));
    artifacts::Array absolute = artifacts::Array::make_f64("absolute", {frames, joints, 9});
    std::memcpy(absolute.bytes.data(), pose.absolute.data(), pose.absolute.size() * sizeof(double));
    archive.add(std::move(absolute));
    artifacts::Array points = artifacts::Array::make_f64("points", {frames, joints, 3});
    for (size_t index = 0; index < pose.points.size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            points.f64()[index * 3 + axis] = pose.points[index][static_cast<size_t>(axis)];
    archive.add(std::move(points));
    std::string error;
    if (!artifacts::save_npz(path, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    return true;
}

int run_from_source(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    mixamo::Rig rig;
    const artifacts::Array* root = input.find("root");
    const artifacts::Array* world = input.find("world");
    const artifacts::Array* alignment = input.find("alignment");
    if (!load_rig(input, rig) || root == nullptr || world == nullptr || alignment == nullptr) {
        std::fprintf(stderr, "error: expected parents, rest, alignment, world and root\n");
        return 1;
    }
    const int joints = rig.joints();
    const int frames = static_cast<int>(root->count() / 3);
    std::vector<double> roots, world_values, alignment_values, landmarks;
    read_values(input, "root", roots);
    read_values(input, "world", world_values);
    read_values(input, "alignment", alignment_values);
    read_values(input, "landmarks", landmarks);
    mixamo::Pose pose;
    if (!mixamo::from_source(rig, alignment_values, roots, world_values, frames,
                             !input.find("constrain") || truthy(input, "constrain"), pose,
                             landmarks.empty() ? nullptr : landmarks.data(),
                             truthy(input, "anatomical_legs"), truthy(input, "anatomical_arms"))) {
        std::fprintf(stderr, "error: from_source rejected the input\n");
        return 1;
    }
    std::printf("from_source frames=%d joints=%d\n", frames, joints);
    if (out_text.empty()) return 0;
    return write_pose(out_text, pose, frames, joints) ? 0 : 1;
}

// Solves the hinge planes for an already-retargeted sequence, so explicit leg and
// arm poles can be exercised directly.
int run_constrain(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    mixamo::Rig rig;
    if (!load_rig(input, rig)) {
        std::fprintf(stderr, "error: expected parents and rest\n");
        return 1;
    }
    const int joints = rig.joints();
    std::vector<double> roots, absolute, points, landmarks, leg_poles, arm_poles;
    read_values(input, "root", roots);
    read_values(input, "absolute", absolute);
    read_values(input, "points", points);
    read_values(input, "landmarks", landmarks);
    read_values(input, "leg_poles", leg_poles);
    read_values(input, "arm_poles", arm_poles);
    const int frames = static_cast<int>(roots.size() / 3);
    if (frames <= 0 || static_cast<int>(absolute.size()) != frames * joints * 9 ||
        static_cast<int>(points.size()) != frames * joints * 3) {
        std::fprintf(stderr, "error: expected root, absolute and points for every frame\n");
        return 1;
    }
    mixamo::Pose pose;
    pose.absolute = absolute;
    pose.points.resize(points.size() / 3);
    for (size_t index = 0; index < pose.points.size(); ++index)
        pose.points[index] = {points[index * 3], points[index * 3 + 1], points[index * 3 + 2]};
    mixamo::constrain_hinges(rig, roots, frames, landmarks.empty() ? nullptr : landmarks.data(),
                             leg_poles.empty() ? nullptr : leg_poles.data(),
                             arm_poles.empty() ? nullptr : arm_poles.data(),
                             truthy(input, "preserve_arms"), pose);
    std::printf("constrain frames=%d joints=%d\n", frames, joints);
    if (out_text.empty()) return 0;
    return write_pose(out_text, pose, frames, joints) ? 0 : 1;
}

int run_transport(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> points, reference, transported;
    read_values(input, "points", points);
    read_values(input, "reference", reference);
    const int frames = static_cast<int>(points.size() / (52 * 3));
    if (frames <= 0 || static_cast<int>(reference.size()) != frames * 12) {
        std::fprintf(stderr,
                     "error: expected points (frames, 52, 3) and reference (frames, 2, 2, 3)\n");
        return 1;
    }
    std::vector<std::array<double, 3>> positions(static_cast<size_t>(frames) * 52);
    for (size_t index = 0; index < positions.size(); ++index)
        positions[index] = {points[index * 3], points[index * 3 + 1], points[index * 3 + 2]};
    mixamo::transport_leg_poles(reference, positions, frames, transported);
    std::printf("transport frames=%d\n", frames);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array result = artifacts::Array::make_f64("transported", {frames, 2, 3});
    std::memcpy(result.bytes.data(), transported.data(), transported.size() * sizeof(double));
    archive.add(std::move(result));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// The export hierarchy's names, in the same order `skeleton()` builds them.
std::vector<std::string> export_names() {
    std::vector<std::string> names = mixamo::body_names();
    static const char* kFingers[5] = {"Thumb", "Index", "Middle", "Ring", "Pinky"};
    for (const char* side : {"Left", "Right"})
        for (int finger = 0; finger < 5; ++finger)
            for (int segment = 1; segment <= 3; ++segment)
                names.push_back(std::string(side) + "Hand" + kFingers[finger] +
                                std::to_string(segment));
    return names;
}

int run_animate(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    mixamo::Rig rig;
    if (!load_rig(input, rig)) {
        std::fprintf(stderr, "error: expected parents and rest\n");
        return 1;
    }
    rig.names = export_names();
    std::vector<double> roots, source_world, goals, alignment, fps_values, samples, ends;
    read_values(input, "root", roots);
    read_values(input, "source_world", source_world);
    read_values(input, "goals", goals);
    read_values(input, "alignment", alignment);
    read_values(input, "fps", fps_values);
    read_values(input, "surface_endpoints", samples);
    read_values(input, "ends", ends);
    if (static_cast<int>(ends.size()) == rig.joints() * 3)
        for (int joint = 0; joint < rig.joints(); ++joint)
            for (int axis = 0; axis < 3; ++axis)
                rig.ends[static_cast<size_t>(joint)][axis] =
                    ends[static_cast<size_t>(joint) * 3 + axis];
    const double fps = fps_values.empty() ? 30.0 : fps_values[0];
    const int frames = static_cast<int>(roots.size() / 3);
    if (frames <= 0 || static_cast<int>(source_world.size()) != frames * 22 * 9 ||
        static_cast<int>(goals.size()) != frames * 22 * 3) {
        std::fprintf(stderr, "error: expected root, source_world (frames, 22, 9) and goals\n");
        return 1;
    }
    std::vector<std::array<double, 3>> endpoints(samples.size() / 3);
    for (size_t index = 0; index < endpoints.size(); ++index)
        endpoints[index] = {samples[index * 3], samples[index * 3 + 1], samples[index * 3 + 2]};
    source_animation::Result animated;
    if (!source_animation::fit(rig, alignment, roots, source_world, goals, frames, fps, animated,
                               error, endpoints)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("animate frames=%d joints=%d fps=%.9f\n", frames, rig.joints(), fps);
    if (out_text.empty()) return 0;
    mixamo::Pose pose;
    pose.local = std::move(animated.local);
    pose.absolute = std::move(animated.world);
    pose.points = std::move(animated.points);
    return write_pose(out_text, pose, frames, rig.joints()) ? 0 : 1;
}

// Samples the eight surface patches from a registered SMPL-X asset and frames.
int run_surface(const std::string& input_text, const std::string& frames_text,
                const std::string& out_text) {
    if (frames_text.empty()) {
        std::fprintf(stderr, "error: --surface needs --frames <frames.npy>\n");
        return 2;
    }
    std::string error;
    std::vector<artifacts::Array> frames;
    if (!artifacts::load_npy(frames_text, frames, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (frames.empty() || frames[0].shape.size() != 2) {
        std::fprintf(stderr, "error: expected a 2-D frame array\n");
        return 1;
    }
    const int count = static_cast<int>(frames[0].shape[0]);
    std::vector<std::array<double, 3>> endpoints;
    if (!source_surface::smplx_endpoints(input_text, frames_text, count, endpoints, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("surface frames=%d samples=%zu\n", count, endpoints.size() / 32);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array result = artifacts::Array::make_f64("endpoints", {count, 8, 4, 3});
    for (size_t index = 0; index < endpoints.size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            result.f64()[index * 3 + axis] = endpoints[index][static_cast<size_t>(axis)];
    archive.add(std::move(result));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Averages an already-evaluated SMPL-H surface (frames, 6890, 3) into patches.
int run_surface_native(const std::string& input_text, const std::string& out_text) {
    std::string error;
    std::vector<artifacts::Array> surface;
    if (!artifacts::load_npy(input_text, surface, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (surface.empty() || surface[0].dtype != artifacts::Dtype::F32 ||
        surface[0].shape.size() != 3 || surface[0].shape[1] != 6890 ||
        surface[0].shape[2] != 3) {
        std::fprintf(stderr, "error: expected a float32 surface (frames, 6890, 3)\n");
        return 1;
    }
    const int frames = static_cast<int>(surface[0].shape[0]);
    std::vector<std::array<double, 3>> endpoints;
    if (!source_surface::native_endpoints(surface[0].f32(), frames, endpoints, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("native surface frames=%d\n", frames);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array result = artifacts::Array::make_f64("endpoints", {frames, 8, 4, 3});
    for (size_t index = 0; index < endpoints.size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            result.f64()[index * 3 + axis] = endpoints[index][static_cast<size_t>(axis)];
    archive.add(std::move(result));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Builds the export rig from the model rest, surface and skinning weights.
int run_target_rig(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> source_rest, joints, vertices, skin;
    read_values(input, "source_rest", source_rest);
    read_values(input, "joints", joints);
    read_values(input, "vertices", vertices);
    read_values(input, "skin", skin);
    if (source_rest.size() != 66 || joints.size() != 52 * 3 || vertices.empty() ||
        skin.size() != vertices.size() / 3 * 52) {
        std::fprintf(stderr, "error: expected source_rest (22,3), joints (52,3), vertices and skin\n");
        return 1;
    }
    mixamo::Skeleton fitted;
    std::vector<int> mapping;
    if (!mixamo::target_rig(source_rest.data(), joints.data(), vertices.data(), skin.data(),
                            static_cast<int>(vertices.size() / 3), fitted, mapping)) {
        std::fprintf(stderr, "error: target rig rejected the input\n");
        return 1;
    }
    std::printf("target rig joints=%d scale=%.9f\n", fitted.rig.joints(), fitted.scale);
    if (out_text.empty()) return 0;
    if (!write_skeleton(out_text, fitted, true)) return 1;
    artifacts::Archive archive;
    if (!artifacts::load_any(out_text, archive, error)) return 1;
    artifacts::Array finger_map = artifacts::Array::make_i64("mapping", {52});
    int64_t* values = reinterpret_cast<int64_t*>(finger_map.bytes.data());
    for (size_t index = 0; index < mapping.size(); ++index)
        values[index] = mapping[index];
    archive.add(std::move(finger_map));
    return artifacts::save_npz(out_text, archive, error) ? 0 : 1;
}

// Contact layer probe: flight detection, stance runs and contact strength.
int run_contacts(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> probe_values, fps_values, segment_values, probability_values;
    read_values(input, "probes", probe_values);
    read_values(input, "fps", fps_values);
    read_values(input, "segments", segment_values);
    read_values(input, "probabilities", probability_values);
    std::string preset_name;
    if (const artifacts::Array* preset_array = input.find("preset"))
        preset_name = preset_array->text();
    const double fps = fps_values.empty() ? 30.0 : fps_values[0];
    const int frames = static_cast<int>(probe_values.size() / 12);
    if (frames <= 0) {
        std::fprintf(stderr, "error: expected probes (frames, 4, 3)\n");
        return 1;
    }
    std::vector<std::array<double, 3>> probes(static_cast<size_t>(frames) * 4);
    for (size_t index = 0; index < probes.size(); ++index)
        probes[index] = {probe_values[index * 3], probe_values[index * 3 + 1],
                         probe_values[index * 3 + 2]};
    std::vector<bool> flight;
    correction::airborne_excursions(probes, frames, fps, flight);
    std::vector<std::array<int, 3>> segments;
    for (size_t index = 0; index + 2 < segment_values.size(); index += 3)
        segments.push_back({static_cast<int>(segment_values[index]),
                            static_cast<int>(segment_values[index + 1]),
                            static_cast<int>(segment_values[index + 2])});
    correction::Preset settings;
    if (!correction::preset(preset_name.empty() ? "normal" : preset_name, settings)) return 1;
    std::vector<std::array<bool, 2>> active;
    correction::stance(probes, probability_values, frames, fps, settings, false, 0.0, active);
    std::vector<double> strength;
    correction::contact_strength(segments, frames, settings, strength);
    const std::vector<std::array<int, 2>> runs = correction::intervals(flight);
    std::printf("contacts frames=%d flight=%d runs=%zu segments=%zu\n", frames,
                static_cast<int>(std::count(flight.begin(), flight.end(), true)), runs.size(),
                segments.size());
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array mask = artifacts::Array::make_i64("flight", {frames});
    int64_t* mask_data = reinterpret_cast<int64_t*>(mask.bytes.data());
    for (int frame = 0; frame < frames; ++frame)
        mask_data[frame] = flight[static_cast<size_t>(frame)] ? 1 : 0;
    archive.add(std::move(mask));
    artifacts::Array strength_array = artifacts::Array::make_f64("strength", {frames, 2});
    std::memcpy(strength_array.bytes.data(), strength.data(), strength.size() * sizeof(double));
    archive.add(std::move(strength_array));
    artifacts::Array runs_array =
        artifacts::Array::make_i64("runs", {static_cast<int64_t>(runs.size()), 2});
    int64_t* runs_data = reinterpret_cast<int64_t*>(runs_array.bytes.data());
    for (size_t index = 0; index < runs.size(); ++index) {
        runs_data[index * 2] = runs[index][0];
        runs_data[index * 2 + 1] = runs[index][1];
    }
    archive.add(std::move(runs_array));
    artifacts::Array active_array = artifacts::Array::make_i64("active", {frames, 2});
    int64_t* active_data = reinterpret_cast<int64_t*>(active_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot)
            active_data[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ? 1 : 0;
    archive.add(std::move(active_array));

    std::vector<std::array<double, 2>> weights;
    correction::support_weights(probes, active, frames, fps, weights);
    std::vector<std::array<std::array<double, 3>, 2>> points;
    correction::support_points(probes, weights, frames, points);
    // Floor exactly as prepare_contacts infers it: the 5% quantile of the
    // supported sole heights, or the lowest sole when nothing is supported.
    std::vector<double> supported;
    double lowest = 0.0;
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
            const double value = std::min(probes[base][1], probes[base + 1][1]);
            lowest = (frame == 0 && foot == 0) ? value : std::min(lowest, value);
            if (active[static_cast<size_t>(frame)][static_cast<size_t>(foot)])
                supported.push_back(value);
        }
    double floor = lowest;
    if (!supported.empty()) {
        std::sort(supported.begin(), supported.end());
        const double position = 0.05 * static_cast<double>(supported.size() - 1);
        const size_t low = static_cast<size_t>(std::floor(position));
        const size_t high = std::min(supported.size() - 1, low + 1);
        floor = supported[low] + (supported[high] - supported[low]) * (position - static_cast<double>(low));
    }
    std::vector<std::array<double, 3>> anchors(static_cast<size_t>(frames) * 2);
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot)
            anchors[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                points[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
    for (int foot = 0; foot < 2; ++foot) {
        const size_t side = static_cast<size_t>(foot);
        std::vector<bool> column(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            column[static_cast<size_t>(frame)] = active[static_cast<size_t>(frame)][side];
        for (const std::array<int, 2>& run : correction::intervals(column)) {
            const size_t count = static_cast<size_t>(run[1] - run[0]);
            std::vector<std::array<std::array<double, 3>, 2>> patches(count);
            std::vector<double> run_weights(count);
            for (size_t index = 0; index < count; ++index)
                run_weights[index] = weights[static_cast<size_t>(run[0]) + index][side];
            for (size_t index = 0; index < count; ++index) {
                const size_t frame = static_cast<size_t>(run[0]) + index;
                const size_t base = frame * 4 + side * 2;
                patches[index] = {probes[base], probes[base + 1]};
            }
            std::vector<std::array<double, 3>> path;
            correction::rolling_anchor(patches, run_weights, floor, path);
            for (size_t index = 0; index < count; ++index)
                anchors[(static_cast<size_t>(run[0]) + index) * 2 + side] = path[index];
        }
    }
    artifacts::Array weights_array = artifacts::Array::make_f64("weights", {frames, 2});
    artifacts::Array points_array = artifacts::Array::make_f64("points", {frames, 2, 3});
    artifacts::Array anchors_array = artifacts::Array::make_f64("anchors", {frames, 2, 3});
    double* weights_data = reinterpret_cast<double*>(weights_array.bytes.data());
    double* points_data = reinterpret_cast<double*>(points_array.bytes.data());
    double* anchors_data = reinterpret_cast<double*>(anchors_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 6 + static_cast<size_t>(foot) * 3;
            for (int axis = 0; axis < 3; ++axis) {
                points_data[slot + static_cast<size_t>(axis)] =
                    points[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                          [static_cast<size_t>(axis)];
                anchors_data[slot + static_cast<size_t>(axis)] =
                    anchors[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)]
                           [static_cast<size_t>(axis)];
            }
            weights_data[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                weights[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
        }
    archive.add(std::move(weights_array));
    archive.add(std::move(points_array));
    archive.add(std::move(anchors_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Whole contact plan: stance, anchored soles, grounding shift and segments.
int run_contact_plan(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> probe_values, fps_values, probability_values, floor_values;
    read_values(input, "probes", probe_values);
    read_values(input, "fps", fps_values);
    read_values(input, "probabilities", probability_values);
    read_values(input, "floor", floor_values);
    std::string preset_name;
    if (const artifacts::Array* preset_array = input.find("preset"))
        preset_name = preset_array->text();
    const double fps = fps_values.empty() ? 30.0 : fps_values[0];
    const int frames = static_cast<int>(probe_values.size() / 12);
    if (frames <= 0) {
        std::fprintf(stderr, "error: expected probes (frames, 4, 3)\n");
        return 1;
    }
    std::vector<std::array<double, 3>> probes(static_cast<size_t>(frames) * 4);
    for (size_t index = 0; index < probes.size(); ++index)
        probes[index] = {probe_values[index * 3], probe_values[index * 3 + 1],
                         probe_values[index * 3 + 2]};
    correction::Preset settings;
    if (!correction::preset(preset_name.empty() ? "normal" : preset_name, settings)) {
        std::fprintf(stderr, "error: unknown preset\n");
        return 1;
    }
    std::string plan_mode;
    if (const artifacts::Array* mode_array = input.find("mode")) plan_mode = mode_array->text();
    // Optional saved timing (counts + ranges, the layout the contacts edit stores). An
    // *empty* pair of tracks is not "no timing": it is an edit that says "lock nothing",
    // and the plan has to come back with no stances rather than with the automatic ones
    // (upstream 4a2e22f). `counts` therefore decides whether the timing is used at all.
    std::vector<double> count_values, range_values;
    read_values(input, "counts", count_values);
    read_values(input, "ranges", range_values);
    std::array<std::vector<std::array<int, 2>>, 2> timing;
    const std::array<std::vector<std::array<int, 2>>, 2>* saved_timing = nullptr;
    if (!count_values.empty()) {
        size_t cursor = 0;
        for (size_t track = 0; track < count_values.size() && track < 2; ++track) {
            for (int index = 0; index < static_cast<int>(count_values[track]); ++index) {
                if (cursor * 2 + 1 >= range_values.size()) break;
                timing[track].push_back({static_cast<int>(range_values[cursor * 2]),
                                         static_cast<int>(range_values[cursor * 2 + 1])});
                ++cursor;
            }
        }
        saved_timing = &timing;
    }
    correction::Plan plan;
    const bool planned =
        (plan_mode == "multi_level")
            ? correction::prepare_levels(probes, probability_values, frames, fps, settings, plan)
            : correction::prepare(probes, probability_values, frames, fps, settings,
                                  !floor_values.empty(),
                                  floor_values.empty() ? 0.0 : floor_values[0], plan,
                                  saved_timing);
    if (!planned) {
        std::fprintf(stderr, "error: contact plan rejected the input\n");
        return 1;
    }
    std::vector<std::array<bool, 2>> handoffs;
    correction::handoff_mask(plan.segments, frames, handoffs);
    int contacts = 0;
    for (int frame = 0; frame < frames; ++frame)
        contacts += (plan.active[static_cast<size_t>(frame)][0] ? 1 : 0) +
                    (plan.active[static_cast<size_t>(frame)][1] ? 1 : 0);
    std::printf("plan frames=%d floor=%.6f segments=%zu contacts=%d\n", frames, plan.floor,
                plan.segments.size(), contacts);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array active_array = artifacts::Array::make_i64("active", {frames, 2});
    artifacts::Array handoff_array = artifacts::Array::make_i64("handoff", {frames, 2});
    artifacts::Array anchors_array = artifacts::Array::make_f64("anchors", {frames, 2, 3});
    artifacts::Array support_array = artifacts::Array::make_f64("support", {frames, 2, 3});
    artifacts::Array shift_array = artifacts::Array::make_f64("shift", {frames, 3});
    int64_t* active_data = reinterpret_cast<int64_t*>(active_array.bytes.data());
    int64_t* handoff_data = reinterpret_cast<int64_t*>(handoff_array.bytes.data());
    double* anchors_data = reinterpret_cast<double*>(anchors_array.bytes.data());
    double* support_data = reinterpret_cast<double*>(support_array.bytes.data());
    double* shift_data = reinterpret_cast<double*>(shift_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame) {
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 6 + static_cast<size_t>(foot) * 3;
            active_data[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                plan.active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ? 1 : 0;
            handoff_data[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                handoffs[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ? 1 : 0;
            for (int axis = 0; axis < 3; ++axis) {
                anchors_data[slot + static_cast<size_t>(axis)] =
                    plan.anchors[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                                [static_cast<size_t>(axis)];
                support_data[slot + static_cast<size_t>(axis)] =
                    plan.support[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                                [static_cast<size_t>(axis)];
            }
        }
        for (int axis = 0; axis < 3; ++axis)
            shift_data[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                plan.shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)];
    }
    archive.add(std::move(active_array));
    archive.add(std::move(handoff_array));
    archive.add(std::move(anchors_array));
    archive.add(std::move(support_array));
    archive.add(std::move(shift_array));
    artifacts::Array floor_array = artifacts::Array::make_f64("floor", {1});
    *reinterpret_cast<double*>(floor_array.bytes.data()) = plan.floor;
    archive.add(std::move(floor_array));
    artifacts::Array segment_array = artifacts::Array::make_f64(
        "segments", {static_cast<int64_t>(plan.segments.size()), 9});
    double* segment_data = reinterpret_cast<double*>(segment_array.bytes.data());
    for (size_t index = 0; index < plan.segments.size(); ++index) {
        const correction::Segment& segment = plan.segments[index];
        double* row = segment_data + index * 9;
        row[0] = static_cast<double>(segment.foot);
        row[1] = static_cast<double>(segment.start);
        row[2] = static_cast<double>(segment.end);
        for (int axis = 0; axis < 3; ++axis) {
            row[3 + axis] = segment.anchor[static_cast<size_t>(axis)];
            row[6 + axis] = segment.anchor_end[static_cast<size_t>(axis)];
        }
    }
    archive.add(std::move(segment_array));

    // The remaining contact machinery: swing carrying, the free blend and the
    // two-patch slip diagnostic. `after` is an optional synthetic solved track.
    std::vector<std::array<int, 3>> blocks;
    for (const correction::Segment& segment : plan.segments)
        blocks.push_back({segment.start, segment.end, segment.foot});
    std::vector<double> strength;
    correction::contact_strength(blocks, frames, settings, strength);
    std::vector<bool> flight;
    correction::airborne_excursions(probes, frames, fps, flight);
    std::vector<std::array<std::array<double, 3>, 2>> offsets;
    std::vector<std::array<bool, 2>> transition;
    correction::contact_offsets(probes, plan.active, plan.anchors, plan.support, plan.shift,
                                plan.segments, frames, fps, strength, flight, offsets, transition);
    std::vector<std::array<double, 2>> follow;
    correction::free_follow_weights(plan.active, transition, frames, follow);
    std::vector<double> after_values;
    read_values(input, "after", after_values);
    std::vector<std::array<double, 2>> weights;
    correction::support_weights(probes, plan.active, frames, fps, weights);
    correction::Slip before_slip, after_slip;
    if (static_cast<int>(after_values.size()) == frames * 12) {
        std::vector<std::array<double, 3>> after(static_cast<size_t>(frames) * 4);
        for (size_t index = 0; index < after.size(); ++index)
            after[index] = {after_values[index * 3], after_values[index * 3 + 1],
                            after_values[index * 3 + 2]};
        correction::material_slip(probes, after, plan.active, weights, frames, fps, before_slip,
                                  after_slip);
    }
    artifacts::Array offsets_array = artifacts::Array::make_f64("offsets", {frames, 2, 3});
    artifacts::Array transition_array = artifacts::Array::make_i64("transition", {frames, 2});
    artifacts::Array follow_array = artifacts::Array::make_f64("follow", {frames, 2});
    double* offsets_data = reinterpret_cast<double*>(offsets_array.bytes.data());
    int64_t* transition_data = reinterpret_cast<int64_t*>(transition_array.bytes.data());
    double* follow_data = reinterpret_cast<double*>(follow_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 6 + static_cast<size_t>(foot) * 3;
            const size_t flat = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
            for (int axis = 0; axis < 3; ++axis)
                offsets_data[slot + static_cast<size_t>(axis)] =
                    offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                           [static_cast<size_t>(axis)];
            transition_data[flat] =
                transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ? 1 : 0;
            follow_data[flat] = follow[static_cast<size_t>(frame)][static_cast<size_t>(foot)];
        }
    archive.add(std::move(offsets_array));
    archive.add(std::move(transition_array));
    archive.add(std::move(follow_array));
    artifacts::Array slip_array = artifacts::Array::make_f64("slip", {4});
    double* slip_data = reinterpret_cast<double*>(slip_array.bytes.data());
    const double missing = std::numeric_limits<double>::quiet_NaN();
    slip_data[0] = before_slip.has_speed ? before_slip.maximum : missing;
    slip_data[1] = before_slip.has_speed ? before_slip.p95 : missing;
    slip_data[2] = after_slip.has_speed ? after_slip.maximum : missing;
    slip_data[3] = after_slip.has_speed ? after_slip.p95 : missing;
    archive.add(std::move(slip_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Anatomical reach model: per-frame leg lengths and the pelvis drop/lift they
// allow. Optional `hips`/`targets`/`active` inputs switch on the second half.
int run_anatomical(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rest_values, world_values, hips_values, target_values, active_values;
    read_values(input, "rest", rest_values);
    read_values(input, "world", world_values);
    read_values(input, "hips", hips_values);
    read_values(input, "targets", target_values);
    read_values(input, "active", active_values);
    if (rest_values.size() < 66 || world_values.empty() || world_values.size() % (22 * 9) != 0) {
        std::fprintf(stderr, "error: expected rest (22, 3) and world (frames, 22, 9)\n");
        return 1;
    }
    std::vector<std::array<double, 3>> rest(22);
    for (size_t joint = 0; joint < rest.size(); ++joint)
        rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                       rest_values[joint * 3 + 2]};
    const int frames = static_cast<int>(world_values.size() / (22 * 9));
    std::vector<double> lengths, minimum;
    anatomical::reach_lengths(rest, world_values, frames, lengths);
    anatomical::minimum_reach_lengths(rest, world_values, frames, minimum);
    std::vector<double> drop, lift;
    const bool pelvis = static_cast<int>(hips_values.size()) == frames * 6 &&
                        static_cast<int>(target_values.size()) == frames * 6 &&
                        static_cast<int>(active_values.size()) == frames * 2;
    if (pelvis) {
        std::vector<std::array<double, 3>> hips(static_cast<size_t>(frames) * 2);
        std::vector<std::array<double, 3>> targets(static_cast<size_t>(frames) * 2);
        std::vector<std::array<bool, 2>> active(static_cast<size_t>(frames));
        for (size_t slot = 0; slot < hips.size(); ++slot) {
            hips[slot] = {hips_values[slot * 3], hips_values[slot * 3 + 1],
                          hips_values[slot * 3 + 2]};
            targets[slot] = {target_values[slot * 3], target_values[slot * 3 + 1],
                             target_values[slot * 3 + 2]};
        }
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot)
                active[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                    active_values[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] !=
                    0.0;
        anatomical::reachable_drop(hips, targets, lengths, active, frames, drop);
        anatomical::reachable_lift(hips, targets, minimum, lengths, active, frames, lift);
    }
    double high = 0.0, low = 0.0;
    for (double value : lengths) high = std::max(high, value);
    for (double value : minimum) low = low == 0.0 ? value : std::min(low, value);
    std::printf("anatomical frames=%d reach=%.6f..%.6f minimum=%.6f pelvis=%d\n", frames, low,
                high, low, pelvis ? 1 : 0);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array lengths_array = artifacts::Array::make_f64("lengths", {frames, 2});
    artifacts::Array minimum_array = artifacts::Array::make_f64("minimum", {frames, 2});
    std::memcpy(lengths_array.bytes.data(), lengths.data(), lengths.size() * sizeof(double));
    std::memcpy(minimum_array.bytes.data(), minimum.data(), minimum.size() * sizeof(double));
    archive.add(std::move(lengths_array));
    archive.add(std::move(minimum_array));
    artifacts::Array drop_array = artifacts::Array::make_f64("drop", {frames});
    artifacts::Array lift_array = artifacts::Array::make_f64("lift", {frames});
    std::memcpy(drop_array.bytes.data(), drop.data(), drop.size() * sizeof(double));
    std::memcpy(lift_array.bytes.data(), lift.data(), lift.size() * sizeof(double));
    archive.add(std::move(drop_array));
    archive.add(std::move(lift_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Temporal root plan: the bounded warm start the contact pose planner refines.
int run_temporal_root(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rest_values, root_values, quat_values, probe_values, shift_values;
    std::vector<double> target_values, offset_values, active_values, transition_values;
    std::vector<double> flight_values, floor_values, fps_values;
    read_values(input, "rest", rest_values);
    read_values(input, "roots", root_values);
    read_values(input, "quats", quat_values);
    read_values(input, "probes", probe_values);
    read_values(input, "shift", shift_values);
    read_values(input, "target_shift", target_values);
    read_values(input, "offsets", offset_values);
    read_values(input, "active", active_values);
    read_values(input, "transition", transition_values);
    read_values(input, "flight", flight_values);
    read_values(input, "floor", floor_values);
    read_values(input, "fps", fps_values);
    const int frames = static_cast<int>(root_values.size() / 3);
    if (frames <= 0 || rest_values.size() < 66 ||
        static_cast<int>(quat_values.size()) != frames * 22 * 4 ||
        static_cast<int>(probe_values.size()) != frames * 12) {
        std::fprintf(stderr,
                     "error: expected rest (22,3), roots (T,3), quats (T,22,4), probes (T,4,3)\n");
        return 1;
    }
    temporal_root::Request request;
    request.rest.resize(22);
    for (size_t joint = 0; joint < 22; ++joint)
        request.rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                               rest_values[joint * 3 + 2]};
    request.roots.assign(root_values.begin(), root_values.end());
    request.quats.assign(quat_values.begin(), quat_values.end());
    request.probes.resize(static_cast<size_t>(frames));
    request.shift.resize(static_cast<size_t>(frames));
    request.target_shift.resize(static_cast<size_t>(frames));
    request.offsets.resize(static_cast<size_t>(frames));
    request.active.resize(static_cast<size_t>(frames));
    request.transition.resize(static_cast<size_t>(frames));
    request.flight.resize(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame);
        for (int foot = 0; foot < 2; ++foot)
            for (int patch = 0; patch < 2; ++patch) {
                const size_t slot = base * 12 + static_cast<size_t>(foot * 2 + patch) * 3;
                request.probes[base][static_cast<size_t>(foot)][static_cast<size_t>(patch)] = {
                    {probe_values[slot], probe_values[slot + 1], probe_values[slot + 2]}};
            }
        request.shift[base] = {shift_values[base * 3], shift_values[base * 3 + 1],
                               shift_values[base * 3 + 2]};
        request.target_shift[base] = {target_values[base * 3], target_values[base * 3 + 1],
                                      target_values[base * 3 + 2]};
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = base * 6 + static_cast<size_t>(foot) * 3;
            request.offsets[base][static_cast<size_t>(foot)] = {
                offset_values[slot], offset_values[slot + 1], offset_values[slot + 2]};
            request.active[base][static_cast<size_t>(foot)] =
                active_values[base * 2 + static_cast<size_t>(foot)] != 0.0;
            request.transition[base][static_cast<size_t>(foot)] =
                transition_values[base * 2 + static_cast<size_t>(foot)] != 0.0;
        }
        request.flight[base] = flight_values[base] != 0.0;
    }
    request.floor = floor_values.empty() ? 0.0 : floor_values[0];
    request.fps = fps_values.empty() ? 30.0 : fps_values[0];
    temporal_root::Report report;
    if (!temporal_root::optimise(request, request.shift, report, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("temporal-root frames=%d cost=%.6f->%.6f iterations=%d frozen=%d extra=%.6f\n",
                frames, report.cost_before, report.cost_after, report.iterations, report.frozen,
                report.extra_max);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array shift_array = artifacts::Array::make_f64("shift", {frames, 3});
    double* shift_data = reinterpret_cast<double*>(shift_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame)
        for (int axis = 0; axis < 3; ++axis)
            shift_data[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                request.shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)];
    archive.add(std::move(shift_array));
    artifacts::Array report_array = artifacts::Array::make_f64("report", {5});
    double* report_data = reinterpret_cast<double*>(report_array.bytes.data());
    report_data[0] = report.cost_before;
    report_data[1] = report.cost_after;
    report_data[2] = static_cast<double>(report.iterations);
    report_data[3] = report.extra_max;
    report_data[4] = static_cast<double>(report.frozen);
    archive.add(std::move(report_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Contact pose plan: bounded root heights plus per-transition target extras.
int run_pose_plan(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rest_values, root_values, quat_values, probe_values, shift_values;
    std::vector<double> target_values, offset_values, active_values, transition_values;
    std::vector<double> flight_values, floor_values, fps_values;
    read_values(input, "rest", rest_values);
    read_values(input, "roots", root_values);
    read_values(input, "quats", quat_values);
    read_values(input, "probes", probe_values);
    read_values(input, "shift", shift_values);
    read_values(input, "target_shift", target_values);
    read_values(input, "offsets", offset_values);
    read_values(input, "active", active_values);
    read_values(input, "transition", transition_values);
    read_values(input, "flight", flight_values);
    read_values(input, "floor", floor_values);
    read_values(input, "fps", fps_values);
    const int frames = static_cast<int>(root_values.size() / 3);
    if (frames <= 0 || rest_values.size() < 66 ||
        static_cast<int>(quat_values.size()) != frames * 22 * 4 ||
        static_cast<int>(probe_values.size()) != frames * 12) {
        std::fprintf(stderr,
                     "error: expected rest (22,3), roots (T,3), quats (T,22,4), probes (T,4,3)\n");
        return 1;
    }
    pose_plan::Request request;
    request.rest.resize(22);
    for (size_t joint = 0; joint < 22; ++joint)
        request.rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                               rest_values[joint * 3 + 2]};
    request.roots.assign(root_values.begin(), root_values.end());
    request.quats.assign(quat_values.begin(), quat_values.end());
    request.probes.resize(static_cast<size_t>(frames));
    request.shift.resize(static_cast<size_t>(frames));
    request.target_shift.resize(static_cast<size_t>(frames));
    request.offsets.resize(static_cast<size_t>(frames));
    request.active.resize(static_cast<size_t>(frames));
    request.transition.resize(static_cast<size_t>(frames));
    request.flight.resize(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame);
        for (int foot = 0; foot < 2; ++foot)
            for (int patch = 0; patch < 2; ++patch) {
                const size_t slot = base * 12 + static_cast<size_t>(foot * 2 + patch) * 3;
                request.probes[base][static_cast<size_t>(foot)][static_cast<size_t>(patch)] = {
                    {probe_values[slot], probe_values[slot + 1], probe_values[slot + 2]}};
            }
        request.shift[base] = {shift_values[base * 3], shift_values[base * 3 + 1],
                               shift_values[base * 3 + 2]};
        request.target_shift[base] = {target_values[base * 3], target_values[base * 3 + 1],
                                      target_values[base * 3 + 2]};
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = base * 6 + static_cast<size_t>(foot) * 3;
            request.offsets[base][static_cast<size_t>(foot)] = {
                offset_values[slot], offset_values[slot + 1], offset_values[slot + 2]};
            request.active[base][static_cast<size_t>(foot)] =
                active_values[base * 2 + static_cast<size_t>(foot)] != 0.0;
            request.transition[base][static_cast<size_t>(foot)] =
                transition_values[base * 2 + static_cast<size_t>(foot)] != 0.0;
        }
        request.flight[base] = flight_values[base] != 0.0;
    }
    request.floor = floor_values.empty() ? 0.0 : floor_values[0];
    request.fps = fps_values.empty() ? 30.0 : fps_values[0];
    pose_plan::Report report;
    if (!pose_plan::optimise(request, report, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf(
        "pose-plan frames=%d cost=%.6f->%.6f iterations=%d extras=%d frozen=%d clearance=%d\n",
        frames, report.cost_before, report.cost_after, report.iterations,
        report.transition_variables, report.frozen, report.clearance_frames);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array shift_array = artifacts::Array::make_f64("shift", {frames, 3});
    artifacts::Array offset_array = artifacts::Array::make_f64("offsets", {frames, 2, 3});
    artifacts::Array transition_array = artifacts::Array::make_i64("transition", {frames, 2});
    double* shift_data = reinterpret_cast<double*>(shift_array.bytes.data());
    double* offset_data = reinterpret_cast<double*>(offset_array.bytes.data());
    int64_t* transition_data = reinterpret_cast<int64_t*>(transition_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame) {
        for (int axis = 0; axis < 3; ++axis)
            shift_data[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                request.shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)];
        for (int foot = 0; foot < 2; ++foot) {
            const size_t slot = static_cast<size_t>(frame) * 6 + static_cast<size_t>(foot) * 3;
            for (int axis = 0; axis < 3; ++axis)
                offset_data[slot + static_cast<size_t>(axis)] =
                    request.offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                                   [static_cast<size_t>(axis)];
            transition_data[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)] =
                request.transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)] ? 1 : 0;
        }
    }
    archive.add(std::move(shift_array));
    archive.add(std::move(offset_array));
    archive.add(std::move(transition_array));
    artifacts::Array lower_array = artifacts::Array::make_f64("lower", {frames});
    artifacts::Array upper_array = artifacts::Array::make_f64("upper", {frames});
    artifacts::Array frozen_array = artifacts::Array::make_i64("frozen", {frames});
    std::memcpy(lower_array.bytes.data(), request.debug_lower.data(),
                request.debug_lower.size() * sizeof(double));
    std::memcpy(upper_array.bytes.data(), request.debug_upper.data(),
                request.debug_upper.size() * sizeof(double));
    for (int frame = 0; frame < frames; ++frame)
        reinterpret_cast<int64_t*>(frozen_array.bytes.data())[frame] =
            request.debug_frozen[static_cast<size_t>(frame)];
    archive.add(std::move(lower_array));
    archive.add(std::move(upper_array));
    archive.add(std::move(frozen_array));
    artifacts::Array x0_root_array = artifacts::Array::make_f64(
        "x0_root", {static_cast<int64_t>(request.debug_x0_root.size())});
    std::memcpy(x0_root_array.bytes.data(), request.debug_x0_root.data(),
                request.debug_x0_root.size() * sizeof(double));
    archive.add(std::move(x0_root_array));
    artifacts::Array world_array = artifacts::Array::make_f64(
        "world", {static_cast<int64_t>(request.debug_world.size())});
    std::memcpy(world_array.bytes.data(), request.debug_world.data(),
                request.debug_world.size() * sizeof(double));
    archive.add(std::move(world_array));
    artifacts::Array state_array = artifacts::Array::make_f64(
        "state0", {static_cast<int64_t>(request.debug_state.size())});
    std::memcpy(state_array.bytes.data(), request.debug_state.data(),
                request.debug_state.size() * sizeof(double));
    archive.add(std::move(state_array));
    artifacts::Array x0_extra_array = artifacts::Array::make_f64(
        "x0_extra", {static_cast<int64_t>(request.debug_x0_extra.size())});
    std::memcpy(x0_extra_array.bytes.data(), request.debug_x0_extra.data(),
                request.debug_x0_extra.size() * sizeof(double));
    archive.add(std::move(x0_extra_array));
    artifacts::Array report_array = artifacts::Array::make_f64("report", {8});
    double* report_data = reinterpret_cast<double*>(report_array.bytes.data());
    report_data[0] = report.cost_before;
    report_data[1] = report.cost_after;
    report_data[2] = static_cast<double>(report.iterations);
    report_data[3] = static_cast<double>(report.transition_variables);
    report_data[4] = static_cast<double>(report.frozen);
    report_data[5] = static_cast<double>(report.clearance_frames);
    report_data[6] = report.extra_max;
    report_data[7] = report.root_extra_max;
    archive.add(std::move(report_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Palm contact timing: the plan that feeds the arm solve.
int run_hand_plan(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> point_values, joint_values, fps_values, floor_values, mode_values;
    read_values(input, "points", point_values);
    read_values(input, "joints", joint_values);
    read_values(input, "fps", fps_values);
    read_values(input, "floor", floor_values);
    read_values(input, "flat", mode_values);
    const int frames = static_cast<int>(point_values.size() / 6);
    if (frames <= 0 || static_cast<int>(joint_values.size()) != frames * 66) {
        std::fprintf(stderr, "error: expected points (T,2,3) and joints (T,22,3)\n");
        return 1;
    }
    std::vector<std::array<double, 3>> points(static_cast<size_t>(frames) * 2);
    std::vector<std::array<double, 3>> joints(static_cast<size_t>(frames) * 22);
    for (int frame = 0; frame < frames; ++frame)
        for (int hand = 0; hand < 2; ++hand) {
            const size_t slot = static_cast<size_t>(frame) * 6 + static_cast<size_t>(hand) * 3;
            points[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)] = {
                point_values[slot], point_values[slot + 1], point_values[slot + 2]};
        }
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < 22; ++joint) {
            const size_t slot = static_cast<size_t>(frame) * 66 + static_cast<size_t>(joint) * 3;
            joints[static_cast<size_t>(frame) * 22 + static_cast<size_t>(joint)] = {
                joint_values[slot], joint_values[slot + 1], joint_values[slot + 2]};
        }
    const double fps = fps_values.empty() ? 30.0 : fps_values[0];
    const double floor = floor_values.empty() ? 0.0 : floor_values[0];
    const bool flat = truthy(input, "flat");
    const bool weak = truthy(input, "weak");
    std::vector<std::array<bool, 2>> active;
    std::vector<std::array<double, 3>> anchors;
    std::vector<hand_lock::Segment> segments;
    std::array<std::vector<std::array<int, 2>>, 2> automatic;
    hand_lock::plan(points, joints, frames, fps, flat, floor, weak, active, anchors, segments,
                    automatic);
    int contacts = 0;
    for (const std::array<bool, 2>& pair : active)
        contacts += (pair[0] ? 1 : 0) + (pair[1] ? 1 : 0);
    std::printf("hand-plan frames=%d contacts=%d segments=%zu automatic=%zu/%zu\n", frames,
                contacts, segments.size(), automatic[0].size(), automatic[1].size());
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array active_array = artifacts::Array::make_i64("active", {frames, 2});
    artifacts::Array anchor_array = artifacts::Array::make_f64("anchors", {frames, 2, 3});
    int64_t* active_data = reinterpret_cast<int64_t*>(active_array.bytes.data());
    double* anchor_data = reinterpret_cast<double*>(anchor_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame)
        for (int hand = 0; hand < 2; ++hand) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand);
            active_data[slot] = active[static_cast<size_t>(frame)][static_cast<size_t>(hand)] ? 1 : 0;
            for (int axis = 0; axis < 3; ++axis)
                anchor_data[slot * 3 + static_cast<size_t>(axis)] =
                    anchors[slot][static_cast<size_t>(axis)];
        }
    archive.add(std::move(active_array));
    archive.add(std::move(anchor_array));
    artifacts::Array segment_array = artifacts::Array::make_f64(
        "segments", {static_cast<int64_t>(segments.size()), 6});
    double* segment_data = reinterpret_cast<double*>(segment_array.bytes.data());
    for (size_t index = 0; index < segments.size(); ++index) {
        double* row = segment_data + index * 6;
        row[0] = static_cast<double>(segments[index].hand);
        row[1] = static_cast<double>(segments[index].start);
        row[2] = static_cast<double>(segments[index].end);
        for (int axis = 0; axis < 3; ++axis)
            row[3 + axis] = segments[index].anchor[static_cast<size_t>(axis)];
    }
    archive.add(std::move(segment_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Arm-only solve towards palm targets.
int run_hand_solve(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rest_values, root_values, quat_values, target_values, active_values;
    read_values(input, "rest", rest_values);
    read_values(input, "roots", root_values);
    read_values(input, "quats", quat_values);
    read_values(input, "targets", target_values);
    read_values(input, "active", active_values);
    const int frames = static_cast<int>(root_values.size() / 3);
    if (frames <= 0 || rest_values.size() != 66 ||
        static_cast<int>(quat_values.size()) != frames * 88 ||
        static_cast<int>(target_values.size()) != frames * 6 ||
        static_cast<int>(active_values.size()) != frames * 2) {
        std::fprintf(stderr, "error: expected rest (22,3), roots (T,3), quats (T,22,4), "
                             "targets (T,2,3), active (T,2)\n");
        return 1;
    }
    std::vector<std::array<double, 3>> rest(22);
    for (size_t joint = 0; joint < 22; ++joint)
        rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                       rest_values[joint * 3 + 2]};
    std::vector<std::array<double, 3>> targets(static_cast<size_t>(frames) * 2);
    std::vector<std::array<bool, 2>> active(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame)
        for (int hand = 0; hand < 2; ++hand) {
            const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand);
            for (int axis = 0; axis < 3; ++axis)
                targets[slot][static_cast<size_t>(axis)] =
                    target_values[static_cast<size_t>(frame) * 6 +
                                  static_cast<size_t>(hand) * 3 + static_cast<size_t>(axis)];
            active[static_cast<size_t>(frame)][static_cast<size_t>(hand)] =
                active_values[slot] != 0.0;
        }
    std::vector<float> roots(root_values.begin(), root_values.end());
    std::vector<float> quats(quat_values.begin(), quat_values.end());
    std::vector<float> solved;
    if (!hand_lock::solve(rest, roots, quats, frames, targets, active, solved, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    double change = 0.0;
    for (size_t index = 0; index < solved.size(); ++index)
        change = std::max(change, std::fabs(static_cast<double>(solved[index]) -
                                            static_cast<double>(quats[index])));
    std::printf("hand-solve frames=%d max|diff|=%.6f\n", frames, change);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array quat_array = artifacts::Array::make_f32("quats", {frames, 22, 4});
    std::memcpy(quat_array.bytes.data(), solved.data(), solved.size() * sizeof(float));
    archive.add(std::move(quat_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Correction settings and foot-lock interval normalisation.
int run_contact_tools(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> range_values, count_values, frames_values;
    std::vector<double> auto_values, floor_values, pelvis_values, foot_values, hand_values;
    read_values(input, "ranges", range_values);
    read_values(input, "counts", count_values);
    read_values(input, "frames", frames_values);
    read_values(input, "auto_floor", auto_values);
    read_values(input, "floor", floor_values);
    read_values(input, "pelvis_offset", pelvis_values);
    read_values(input, "foot_lock", foot_values);
    read_values(input, "hand_lock", hand_values);
    const int frames = frames_values.empty() ? 0 : static_cast<int>(frames_values[0]);

    correction_settings::Request request;
    if (const artifacts::Array* mode = input.find("mode")) {
        request.has_mode = true;
        request.mode = mode->text();
    }
    if (const artifacts::Array* preset = input.find("preset")) {
        request.has_preset = true;
        request.preset = preset->text();
    }
    if (!auto_values.empty()) {
        request.has_auto_floor = true;
        request.auto_floor = auto_values[0] != 0.0;
    }
    if (!floor_values.empty()) {
        request.has_floor = true;
        request.floor = floor_values[0];
    }
    if (!pelvis_values.empty()) {
        request.has_pelvis_offset = true;
        request.pelvis_offset = pelvis_values[0];
    }
    if (!foot_values.empty()) {
        request.has_foot_lock = true;
        request.foot_lock = foot_values[0] != 0.0;
    }
    if (!hand_values.empty()) {
        request.has_hand_lock = true;
        request.hand_lock = hand_values[0] != 0.0;
    }
    correction_settings::Options options;
    if (!correction_settings::options(request, options, error)) {
        std::printf("settings rejected: %s\n", error.c_str());
        return 0;
    }
    std::printf("settings preset=%s mode=%s auto_floor=%d floor=%.6f pelvis=%.6f foot=%d hand=%d\n",
                options.preset.c_str(), options.mode.c_str(), options.auto_floor ? 1 : 0,
                options.floor, options.pelvis_offset, options.foot_lock ? 1 : 0,
                options.hand_lock ? 1 : 0);

    std::vector<std::vector<std::array<int, 2>>> ranges(count_values.size());
    size_t cursor = 0;
    for (size_t track = 0; track < count_values.size(); ++track) {
        const size_t count = static_cast<size_t>(count_values[track]);
        for (size_t index = 0; index < count; ++index) {
            if (cursor * 2 + 1 >= range_values.size()) {
                std::printf("ranges rejected: invalid layout\n");
                return 0;
            }
            ranges[track].push_back({static_cast<int>(range_values[cursor * 2]),
                                     static_cast<int>(range_values[cursor * 2 + 1])});
            ++cursor;
        }
    }
    std::vector<std::vector<std::array<int, 2>>> normalized;
    if (!foot_contacts::normalize(ranges, frames, normalized, error)) {
        std::printf("ranges rejected: %s\n", error.c_str());
        return 0;
    }
    size_t total = 0;
    for (const std::vector<std::array<int, 2>>& track : normalized) total += track.size();
    std::printf("ranges tracks=%zu pairs=%zu\n", normalized.size(), total);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array out_ranges = artifacts::Array::make_i64("ranges",
                                                            {static_cast<int64_t>(total), 2});
    artifacts::Array out_counts = artifacts::Array::make_i64(
        "counts", {static_cast<int64_t>(normalized.size())});
    int64_t* range_data = reinterpret_cast<int64_t*>(out_ranges.bytes.data());
    int64_t* count_data = reinterpret_cast<int64_t*>(out_counts.bytes.data());
    size_t index = 0;
    for (size_t track = 0; track < normalized.size(); ++track) {
        count_data[track] = static_cast<int64_t>(normalized[track].size());
        for (const std::array<int, 2>& pair : normalized[track]) {
            range_data[index * 2] = pair[0];
            range_data[index * 2 + 1] = pair[1];
            ++index;
        }
    }
    archive.add(std::move(out_ranges));
    archive.add(std::move(out_counts));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Arm planning primitives: batched alignment and the reach gap.
int run_arm_plan(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    artifacts::Archive archive;
    std::vector<double> from_values, to_values;
    read_values(input, "from", from_values);
    read_values(input, "to", to_values);
    if (!from_values.empty() && from_values.size() == to_values.size() &&
        from_values.size() % 3 == 0) {
        const size_t count = from_values.size() / 3;
        std::vector<std::array<double, 3>> from(count), to(count);
        for (size_t index = 0; index < count; ++index) {
            from[index] = {from_values[index * 3], from_values[index * 3 + 1],
                           from_values[index * 3 + 2]};
            to[index] = {to_values[index * 3], to_values[index * 3 + 1], to_values[index * 3 + 2]};
        }
        std::vector<double> matrices;
        arm_plan::align_many(from, to, matrices);
        // The alignment matches directions, so compare unit vectors.
        double residual = 0.0;
        for (size_t index = 0; index < count; ++index) {
            const double length_from = std::sqrt(
                from[index][0] * from[index][0] + from[index][1] * from[index][1] +
                from[index][2] * from[index][2]);
            const double length_to = std::sqrt(
                to[index][0] * to[index][0] + to[index][1] * to[index][1] +
                to[index][2] * to[index][2]);
            if (!(length_from > 0.0) || !(length_to > 0.0)) continue;
            for (int row = 0; row < 3; ++row) {
                double value = 0.0;
                const double* matrix = matrices.data() + index * 9;
                for (int inner = 0; inner < 3; ++inner)
                    value += matrix[row * 3 + inner] * from[index][static_cast<size_t>(inner)] /
                             length_from;
                residual = std::max(
                    residual,
                    std::fabs(value - to[index][static_cast<size_t>(row)] / length_to));
            }
        }
        std::printf("align count=%zu residual=%.6e\n", count, residual);
        artifacts::Array align_array = artifacts::Array::make_f64(
            "matrices", {static_cast<int64_t>(count), 9});
        std::memcpy(align_array.bytes.data(), matrices.data(), matrices.size() * sizeof(double));
        archive.add(std::move(align_array));
    }
    std::vector<double> rest_values, joint_values, world_values, local_values;
    std::vector<double> target_values, sample_values, hand_values, collar_values, elbow_values;
    read_values(input, "rest", rest_values);
    read_values(input, "joints", joint_values);
    read_values(input, "world", world_values);
    read_values(input, "local", local_values);
    read_values(input, "targets", target_values);
    read_values(input, "sample", sample_values);
    read_values(input, "hand", hand_values);
    read_values(input, "collar", collar_values);
    read_values(input, "elbow", elbow_values);
    if (rest_values.size() == 66) {
        const int frames = static_cast<int>(joint_values.size() / 66);
        if (frames <= 0 || static_cast<int>(world_values.size()) != frames * 198 ||
            static_cast<int>(local_values.size()) != frames * 198 ||
            static_cast<int>(target_values.size()) != frames * 3 ||
            static_cast<int>(sample_values.size()) != frames * 3) {
            std::fprintf(stderr, "error: expected joints (T,22,3), world (T,22,9), "
                                 "local (T,22,9), targets (T,3), sample (T,3)\n");
            return 1;
        }
        std::vector<std::array<double, 3>> rest(22), joints(static_cast<size_t>(frames) * 22);
        std::vector<std::array<double, 3>> target(static_cast<size_t>(frames));
        std::vector<std::array<double, 3>> sample(static_cast<size_t>(frames));
        for (size_t joint = 0; joint < 22; ++joint)
            rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                           rest_values[joint * 3 + 2]};
        for (size_t slot = 0; slot < joints.size(); ++slot)
            joints[slot] = {joint_values[slot * 3], joint_values[slot * 3 + 1],
                            joint_values[slot * 3 + 2]};
        for (size_t frame = 0; frame < static_cast<size_t>(frames); ++frame) {
            target[frame] = {target_values[frame * 3], target_values[frame * 3 + 1],
                             target_values[frame * 3 + 2]};
            sample[frame] = {sample_values[frame * 3], sample_values[frame * 3 + 1],
                             sample_values[frame * 3 + 2]};
        }
        std::vector<double> gap;
        arm_plan::reach_gap(rest, joints, world_values, local_values, frames,
                            hand_values.empty() ? 0 : static_cast<int>(hand_values[0]), target,
                            sample, collar_values.empty() ? 15.0 : collar_values[0],
                            elbow_values.empty() ? 60.0 : elbow_values[0], gap);
        double maximum = 0.0;
        for (double value : gap) maximum = std::max(maximum, value);
        std::printf("reach-gap frames=%d max=%.6f\n", frames, maximum);
        artifacts::Array gap_array = artifacts::Array::make_f64("gap", {frames});
        std::memcpy(gap_array.bytes.data(), gap.data(), gap.size() * sizeof(double));
        archive.add(std::move(gap_array));
    }
    if (out_text.empty()) return 0;
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Palm support phases and the window target built from them.
int run_palm_tracks(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> point_values, count_values, range_values;
    std::vector<double> floor_values, flat_values, window_values, hand_values;
    std::vector<double> key_values, weight_values;
    read_values(input, "points", point_values);
    read_values(input, "counts", count_values);
    read_values(input, "ranges", range_values);
    read_values(input, "floor", floor_values);
    read_values(input, "flat", flat_values);
    read_values(input, "window", window_values);
    read_values(input, "hand", hand_values);
    read_values(input, "weight_keys", key_values);
    read_values(input, "weight_values", weight_values);
    const int frames = static_cast<int>(point_values.size() / 6);
    if (frames <= 0 || count_values.size() != 2) {
        std::fprintf(stderr, "error: expected points (T,2,3) and two range counts\n");
        return 1;
    }
    std::vector<std::array<double, 3>> points(static_cast<size_t>(frames) * 2);
    for (int frame = 0; frame < frames; ++frame)
        for (int hand = 0; hand < 2; ++hand) {
            const size_t slot = static_cast<size_t>(frame) * 6 + static_cast<size_t>(hand) * 3;
            points[static_cast<size_t>(frame) * 2 + static_cast<size_t>(hand)] = {
                point_values[slot], point_values[slot + 1], point_values[slot + 2]};
        }
    std::array<std::vector<std::array<int, 2>>, 2> ranges;
    size_t cursor = 0;
    for (size_t track = 0; track < 2; ++track) {
        const size_t count = static_cast<size_t>(count_values[track]);
        for (size_t index = 0; index < count; ++index) {
            if (cursor * 2 + 1 >= range_values.size()) {
                std::fprintf(stderr, "error: ranges layout is invalid\n");
                return 1;
            }
            ranges[track].push_back({static_cast<int>(range_values[cursor * 2]),
                                     static_cast<int>(range_values[cursor * 2 + 1])});
            ++cursor;
        }
    }
    const int hand = hand_values.empty() ? 0 : static_cast<int>(hand_values[0]);
    const int first = window_values.empty() ? 0 : static_cast<int>(window_values[0]);
    const int last = (window_values.size() < 2) ? frames : static_cast<int>(window_values[1]);
    palm_tracks::Tracks tracks;
    tracks.build(points, frames, ranges, floor_values.empty() ? 0.0 : floor_values[0],
                 !flat_values.empty() && flat_values[0] != 0.0);
    std::map<int, std::vector<double>> weights;
    if (!key_values.empty() && last > first) {
        const size_t span = static_cast<size_t>(last - first);
        for (size_t row = 0; row < key_values.size(); ++row) {
            std::vector<double> values(span, 0.0);
            for (size_t index = 0; index < span && row * span + index < weight_values.size(); ++index)
                values[index] = weight_values[row * span + index];
            weights[static_cast<int>(key_values[row])] = std::move(values);
        }
    }
    std::vector<std::array<double, 3>> target;
    tracks.window(hand, first, last, weights, target);
    std::printf("palm-tracks frames=%d phases=%zu/%zu window=%d..%d targets=%zu\n", frames,
                tracks.phases(0).size(), tracks.phases(1).size(), first, last, target.size());
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    size_t phase_count = tracks.phases(0).size() + tracks.phases(1).size();
    artifacts::Array phase_array = artifacts::Array::make_f64(
        "phases", {static_cast<int64_t>(phase_count), 6});
    double* phase_data = reinterpret_cast<double*>(phase_array.bytes.data());
    size_t row = 0;
    for (int side = 0; side < 2; ++side)
        for (const palm_tracks::Phase& phase : tracks.phases(side)) {
            double* slot = phase_data + row * 6;
            slot[0] = static_cast<double>(side);
            slot[1] = static_cast<double>(phase.start);
            slot[2] = static_cast<double>(phase.end);
            for (int axis = 0; axis < 3; ++axis)
                slot[3 + axis] = phase.anchor[static_cast<size_t>(axis)];
            ++row;
        }
    archive.add(std::move(phase_array));
    artifacts::Array target_array = artifacts::Array::make_f64(
        "target", {static_cast<int64_t>(target.size()), 3});
    double* target_data = reinterpret_cast<double*>(target_array.bytes.data());
    for (size_t index = 0; index < target.size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            target_data[index * 3 + static_cast<size_t>(axis)] =
                target[index][static_cast<size_t>(axis)];
    archive.add(std::move(target_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Foot-lock timing records: save or read the project's edit files.
int run_foot_records(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::string project, base, mode, sources;
    if (const artifacts::Array* value = input.find("project")) project = value->text();
    if (const artifacts::Array* value = input.find("base")) base = value->text();
    if (const artifacts::Array* value = input.find("mode")) mode = value->text();
    if (const artifacts::Array* value = input.find("sources")) sources = value->text();
    std::vector<double> frames_values, fps_values, count_values, range_values;
    read_values(input, "frames", frames_values);
    read_values(input, "fps", fps_values);
    read_values(input, "counts", count_values);
    read_values(input, "ranges", range_values);
    if (project.empty() || base.empty()) {
        std::fprintf(stderr, "error: expected project and base\n");
        return 1;
    }
    foot_records::Context context;
    context.frames = frames_values.empty() ? 0 : static_cast<int>(frames_values[0]);
    context.fps = fps_values.empty() ? 30.0 : fps_values[0];
    context.sources = sources;
    if (mode == "save") {
        std::vector<std::vector<std::array<int, 2>>> ranges(count_values.size());
        size_t cursor = 0;
        for (size_t track = 0; track < count_values.size(); ++track) {
            const size_t count = static_cast<size_t>(count_values[track]);
            for (size_t index = 0; index < count; ++index) {
                ranges[track].push_back({static_cast<int>(range_values[cursor * 2]),
                                         static_cast<int>(range_values[cursor * 2 + 1])});
                ++cursor;
            }
        }
        foot_records::State state;
        const std::vector<std::vector<std::array<int, 2>>>* payload =
            count_values.empty() ? nullptr : &ranges;
        if (!foot_records::save_edit(project, base, payload, context, state, error)) {
            std::printf("save rejected: %s\n", error.c_str());
            return 0;
        }
        std::printf("saved revision=%zu manual=%d file=%s\n", state.revision.size(),
                    state.manual ? 1 : 0, state.file.c_str());
        return 0;
    }
    std::vector<std::vector<std::array<int, 2>>> ranges;
    std::string revision, warning;
    if (!foot_records::read_edit(project, base, context, ranges, revision, warning, error)) {
        std::printf("read rejected: %s\n", error.c_str());
        return 0;
    }
    size_t total = 0;
    for (const std::vector<std::array<int, 2>>& track : ranges) total += track.size();
    std::printf("read tracks=%zu pairs=%zu revision=%zu warning=%s\n", ranges.size(), total,
                revision.size(), warning.empty() ? "none" : "stale");
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array range_array = artifacts::Array::make_i64(
        "ranges", {static_cast<int64_t>(total), 2});
    int64_t* range_data = reinterpret_cast<int64_t*>(range_array.bytes.data());
    size_t index = 0;
    for (const std::vector<std::array<int, 2>>& track : ranges)
        for (const std::array<int, 2>& pair : track) {
            range_data[index * 2] = pair[0];
            range_data[index * 2 + 1] = pair[1];
            ++index;
        }
    archive.add(std::move(range_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

// Palm contact arm solve over one bounded window.
int run_arm_solve(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rest_values, root_values, quat_values, take_values, point_values;
    std::vector<double> offset_values, floor_values, flat_values, fps_values, strength_values;
    std::vector<double> first_values, count_values, range_values;
    read_values(input, "rest", rest_values);
    read_values(input, "roots", root_values);
    read_values(input, "quats", quat_values);
    read_values(input, "take_quats", take_values);
    read_values(input, "points", point_values);
    read_values(input, "palm_offsets", offset_values);
    read_values(input, "floor", floor_values);
    read_values(input, "flat", flat_values);
    read_values(input, "fps", fps_values);
    read_values(input, "strength", strength_values);
    read_values(input, "first", first_values);
    read_values(input, "counts", count_values);
    read_values(input, "ranges", range_values);
    const int frames = static_cast<int>(root_values.size() / 3);
    const int take_frames = static_cast<int>(take_values.size() / 88);
    if (frames <= 0 || rest_values.size() != 66 ||
        static_cast<int>(quat_values.size()) != frames * 88 || take_frames <= 0 ||
        static_cast<int>(point_values.size()) != take_frames * 6 ||
        offset_values.size() != 6 || count_values.size() != 2) {
        std::fprintf(stderr, "error: expected rest, roots, quats, take_quats, points, "
                             "palm_offsets and two range counts\n");
        return 1;
    }
    arm_plan::SolveRequest request;
    request.rest.resize(22);
    for (size_t joint = 0; joint < 22; ++joint)
        request.rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                               rest_values[joint * 3 + 2]};
    request.roots.assign(root_values.begin(), root_values.end());
    request.quats.assign(quat_values.begin(), quat_values.end());
    request.take_quats.assign(take_values.begin(), take_values.end());
    request.palm_offsets.resize(2);
    for (int hand = 0; hand < 2; ++hand)
        request.palm_offsets[static_cast<size_t>(hand)] = {
            offset_values[hand * 3], offset_values[hand * 3 + 1], offset_values[hand * 3 + 2]};
    size_t cursor = 0;
    for (size_t track = 0; track < 2; ++track) {
        const size_t count = static_cast<size_t>(count_values[track]);
        for (size_t index = 0; index < count; ++index) {
            request.ranges[track].push_back({static_cast<int>(range_values[cursor * 2]),
                                             static_cast<int>(range_values[cursor * 2 + 1])});
            ++cursor;
        }
    }
    request.fps = fps_values.empty() ? 30.0 : fps_values[0];
    request.strength = strength_values.empty() ? 1.0 : strength_values[0];
    request.first = first_values.empty() ? 0 : static_cast<int>(first_values[0]);
    std::vector<std::array<double, 3>> points(static_cast<size_t>(take_frames) * 2);
    for (size_t index = 0; index < points.size(); ++index)
        points[index] = {point_values[index * 3], point_values[index * 3 + 1],
                         point_values[index * 3 + 2]};
    request.tracks.build(points, take_frames, request.ranges,
                         floor_values.empty() ? 0.0 : floor_values[0],
                         !flat_values.empty() && flat_values[0] != 0.0);

    std::vector<float> solved;
    std::vector<arm_plan::SolveReport> reports;
    std::vector<arm_plan::Contact> contacts;
    if (!arm_plan::solve(request, solved, reports, contacts, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    for (const arm_plan::SolveReport& report : reports)
        std::printf("arm hand=%d contacts=%d bypassed=%d cost=%.6f->%.6f iterations=%d "
                    "error=%.6f unresolved=%d elbow_limit=%.1f collar=%.3f swivel=%.3f "
                    "added=%.3f shoulder=%.6f\n",
                    report.hand, report.contacts, report.bypassed ? 1 : 0, report.cost_before,
                    report.cost_after, report.iterations, report.surface_contact_error_max,
                    report.unresolved_full_contact_frames, report.selected_elbow_limit_deg,
                    report.collar_depression_max_deg, report.arm_swivel_max_deg,
                    report.max_added_elbow_deg, report.shoulder_position_change_max_m);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array quat_array = artifacts::Array::make_f32("quats", {frames, 22, 4});
    std::memcpy(quat_array.bytes.data(), solved.data(), solved.size() * sizeof(float));
    archive.add(std::move(quat_array));
    artifacts::Array report_array = artifacts::Array::make_f64(
        "reports", {static_cast<int64_t>(reports.size()), 8});
    double* report_data = reinterpret_cast<double*>(report_array.bytes.data());
    for (size_t index = 0; index < reports.size(); ++index) {
        double* row = report_data + index * 8;
        row[0] = reports[index].cost_before;
        row[1] = reports[index].cost_after;
        row[2] = static_cast<double>(reports[index].iterations);
        row[3] = reports[index].surface_contact_error_max;
        row[4] = static_cast<double>(reports[index].unresolved_full_contact_frames);
        row[5] = reports[index].selected_elbow_limit_deg;
        row[6] = reports[index].collar_depression_max_deg;
        row[7] = reports[index].arm_swivel_max_deg;
    }
    archive.add(std::move(report_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

int run_palm_apply(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rest_values, root_values, source_root_values, quat_values;
    std::vector<double> source_quat_values, offset_values, floor_values, flat_values, fps_values;
    std::vector<double> weak_values, strength_values, manual_values, count_values, range_values;
    read_values(input, "rest", rest_values);
    read_values(input, "roots", root_values);
    read_values(input, "source_roots", source_root_values);
    read_values(input, "quats", quat_values);
    read_values(input, "source_quats", source_quat_values);
    read_values(input, "palm_offsets", offset_values);
    read_values(input, "floor", floor_values);
    read_values(input, "flat", flat_values);
    read_values(input, "fps", fps_values);
    read_values(input, "weak", weak_values);
    read_values(input, "strength", strength_values);
    read_values(input, "manual", manual_values);
    read_values(input, "counts", count_values);
    read_values(input, "ranges", range_values);
    const int frames = static_cast<int>(root_values.size() / 3);
    if (frames < 1 || rest_values.size() != 66 ||
        static_cast<int>(source_root_values.size()) != frames * 3 ||
        static_cast<int>(quat_values.size()) != frames * 88 ||
        static_cast<int>(source_quat_values.size()) != frames * 88 ||
        offset_values.size() != 6) {
        std::fprintf(stderr, "error: expected rest, roots, source_roots, quats, source_quats and "
                             "palm_offsets\n");
        return 1;
    }
    palm_contacts::Request request;
    request.rest.resize(22);
    for (size_t joint = 0; joint < 22; ++joint)
        request.rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                               rest_values[joint * 3 + 2]};
    request.roots.assign(root_values.begin(), root_values.end());
    request.source_roots.assign(source_root_values.begin(), source_root_values.end());
    request.quats.assign(quat_values.begin(), quat_values.end());
    request.source_quats.assign(source_quat_values.begin(), source_quat_values.end());
    request.offsets.resize(2);
    for (int hand = 0; hand < 2; ++hand)
        request.offsets[static_cast<size_t>(hand)] = {
            offset_values[hand * 3], offset_values[hand * 3 + 1], offset_values[hand * 3 + 2]};
    request.floor = floor_values.empty() ? 0.0 : floor_values[0];
    request.flat = flat_values.empty() || flat_values[0] != 0.0;
    request.fps = fps_values.empty() ? 30.0 : fps_values[0];
    request.weak = !weak_values.empty() && weak_values[0] != 0.0;
    request.strength = strength_values.empty() ? 1.0 : strength_values[0];
    request.enabled = true;
    request.manual = !manual_values.empty() && manual_values[0] != 0.0;
    if (request.manual) {
        if (count_values.size() != 2) {
            std::fprintf(stderr, "error: manual timing needs two range counts\n");
            return 1;
        }
        size_t cursor = 0;
        for (size_t track = 0; track < 2; ++track) {
            const size_t count = static_cast<size_t>(count_values[track]);
            for (size_t index = 0; index < count; ++index) {
                if (cursor * 2 + 1 >= range_values.size()) {
                    std::fprintf(stderr, "error: ranges layout is invalid\n");
                    return 1;
                }
                request.ranges[track].push_back({static_cast<int>(range_values[cursor * 2]),
                                                 static_cast<int>(range_values[cursor * 2 + 1])});
                ++cursor;
            }
        }
    }
    palm_contacts::Report report;
    if (!palm_contacts::run(request, report, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("palm-apply contacts=%d tiles=%d error=%.6f partial=%.6f limited=%d "
                "speed=%.6f/%.6f wrist=%.6f segments=%zu warning=%s\n",
                report.contacts, report.tiles, report.full_lock_palm_error_max_m,
                report.partial_lock_palm_error_max_m, report.limited_frames,
                report.palm_speed_before_p95_mps, report.palm_speed_after_p95_mps,
                report.wrist_rotation_max_deg, report.segments.size(), report.warning.c_str());
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array quat_array = artifacts::Array::make_f32("quats", {frames, 22, 4});
    std::memcpy(quat_array.bytes.data(), request.quats.data(),
                request.quats.size() * sizeof(float));
    archive.add(std::move(quat_array));
    artifacts::Array segment_array = artifacts::Array::make_f64(
        "segments", {static_cast<int64_t>(report.segments.size()), 6});
    double* segment_data = reinterpret_cast<double*>(segment_array.bytes.data());
    for (size_t index = 0; index < report.segments.size(); ++index) {
        double* row = segment_data + index * 6;
        row[0] = report.segments[index].hand;
        row[1] = report.segments[index].start;
        row[2] = report.segments[index].end;
        for (int axis = 0; axis < 3; ++axis)
            row[3 + axis] = report.segments[index].anchor[static_cast<size_t>(axis)];
    }
    archive.add(std::move(segment_array));
    size_t automatic_count = report.automatic[0].size() + report.automatic[1].size();
    artifacts::Array automatic_array =
        artifacts::Array::make_f64("automatic", {static_cast<int64_t>(automatic_count), 3});
    double* automatic_data = reinterpret_cast<double*>(automatic_array.bytes.data());
    size_t row_index = 0;
    for (int side = 0; side < 2; ++side)
        for (const std::array<int, 2>& run : report.automatic[static_cast<size_t>(side)]) {
            double* row = automatic_data + row_index * 3;
            row[0] = side;
            row[1] = run[0];
            row[2] = run[1];
            ++row_index;
        }
    archive.add(std::move(automatic_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

int run_scene_floor(const std::string& input_text, const std::string& out_text) {
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::string root, operation;
    if (const artifacts::Array* value = input.find("root")) root = value->text();
    if (const artifacts::Array* value = input.find("op")) operation = value->text();
    std::vector<double> auto_values, floor_values, continue_values;
    read_values(input, "auto_floor", auto_values);
    read_values(input, "floor", floor_values);
    read_values(input, "keep_going", continue_values);
    std::string mode = "flat";
    if (const artifacts::Array* value = input.find("mode")) mode = value->text();
    if (root.empty() || operation.empty()) {
        std::fprintf(stderr, "error: expected root and op\n");
        return 1;
    }
    const bool auto_floor = auto_values.empty() || auto_values[0] != 0.0;
    const double floor = floor_values.empty() ? 0.0 : floor_values[0];
    scene_floor::Options options;
    bool ok = false;
    bool found = false;
    if (operation == "read") {
        ok = scene_floor::read_config(root, found, options, error);
        std::printf("scene-floor read found=%d auto=%d floor=%.6f mode=%s\n", found ? 1 : 0,
                    options.auto_floor ? 1 : 0, options.floor, options.mode.c_str());
    } else if (operation == "save") {
        scene_floor::Options request;
        // A non-finite height is only rejected when the floor is manual.
        ok = scene_floor::floor_options(auto_floor, floor, mode, request, error) &&
             scene_floor::save_config(root, request, error);
        options = request;
        std::printf("scene-floor save auto=%d floor=%.6f mode=%s\n", options.auto_floor ? 1 : 0,
                    options.floor, options.mode.c_str());
    } else {
        ok = scene_floor::ensure_config(root, options, error);
        std::printf("scene-floor ensure auto=%d floor=%.6f mode=%s\n",
                    options.auto_floor ? 1 : 0, options.floor, options.mode.c_str());
    }
    if (!ok) {
        std::printf("scene-floor error=%s\n", error.c_str());
        if (!continue_values.empty() && continue_values[0] != 0.0) return 0;
        return 1;
    }
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array flags = artifacts::Array::make_f64("options", {4});
    double* data = reinterpret_cast<double*>(flags.bytes.data());
    data[0] = options.auto_floor ? 1.0 : 0.0;
    data[1] = options.floor;
    data[2] = options.mode == "flat" ? 0.0 : 1.0;
    data[3] = found ? 1.0 : 0.0;
    archive.add(std::move(flags));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}

int run_export_bvh(const std::string& input_text, const std::string& out_text,
                   bool per_joint) {
    if (out_text.empty()) {
        std::fprintf(stderr, "error: --export-bvh needs --out <file.bvh>\n");
        return 2;
    }
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    mixamo::Rig rig;
    const artifacts::Array* ends = input.find("ends");
    const artifacts::Array* local = input.find("local");
    if (!load_rig(input, rig) || ends == nullptr || local == nullptr) {
        std::fprintf(stderr, "error: expected parents, rest, ends and local\n");
        return 1;
    }
    const int joints = rig.joints();
    rig.names = export_names();
    rig.ends.resize(static_cast<size_t>(joints));
    for (int joint = 0; joint < joints; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            rig.ends[static_cast<size_t>(joint)][axis] =
                value_at(ends, static_cast<size_t>(joint) * 3 + axis);
    std::vector<double> roots, local_values, alignment;
    read_values(input, "root", roots);
    read_values(input, "local", local_values);
    read_values(input, "alignment", alignment);
    const int frames = static_cast<int>(roots.size() / 3);
    if (frames <= 0 || static_cast<int>(local_values.size()) != frames * joints * 9) {
        std::fprintf(stderr, "error: expected root (frames, 3) and local (frames, %d, 9)\n",
                     joints);
        return 1;
    }
    std::vector<double> fps_values;
    read_values(input, "fps", fps_values);
    const double fps = fps_values.empty() ? 30.0 : fps_values[0];
    const bool written = per_joint
                             ? export_bvh::write_per_joint(out_text, rig, alignment, roots,
                                                           local_values, frames, fps, error)
                             : export_bvh::write(out_text, rig, alignment, roots, local_values,
                                                 frames, fps, error);
    if (!written) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("export frames=%d joints=%d fps=%.9f\n", frames, joints, fps);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string input_text = option(argc, argv, "--input");
    const std::string out_text = option(argc, argv, "--out");
    if (input_text.empty()) {
        std::fprintf(stderr,
                     "usage: mixamo_probe --input rig.npz --out fk.npz\n"
                     "       mixamo_probe --skeleton --input rest.npz --out skeleton.npz\n"
                     "       mixamo_probe --source-rig --input rest.npz --out rig.npz\n"
                     "       mixamo_probe --from-source --input pose.npz --out solution.npz\n"
                     "       mixamo_probe --constrain --input pose.npz --out solution.npz\n"
                     "       mixamo_probe --transport --input poles.npz --out poles.npz\n"
                     "       mixamo_probe --export-bvh --input pose.npz --out motion.bvh\n");
        return 2;
    }
    if (flag(argc, argv, "--skeleton")) return run_skeleton(input_text, out_text);
    if (flag(argc, argv, "--source-rig")) return run_source_rig(input_text, out_text);
    if (flag(argc, argv, "--from-source")) return run_from_source(input_text, out_text);
    if (flag(argc, argv, "--constrain")) return run_constrain(input_text, out_text);
    if (flag(argc, argv, "--animate")) return run_animate(input_text, out_text);
    if (flag(argc, argv, "--transport")) return run_transport(input_text, out_text);
    if (flag(argc, argv, "--surface"))
        return run_surface(input_text, option(argc, argv, "--frames"), out_text);
    if (flag(argc, argv, "--contacts"))
        return run_contacts(input_text, out_text);
    if (flag(argc, argv, "--contact-plan"))
        return run_contact_plan(input_text, out_text);
    if (flag(argc, argv, "--anatomical"))
        return run_anatomical(input_text, out_text);
    if (flag(argc, argv, "--temporal-root"))
        return run_temporal_root(input_text, out_text);
    if (flag(argc, argv, "--pose-plan"))
        return run_pose_plan(input_text, out_text);
    if (flag(argc, argv, "--hand-plan"))
        return run_hand_plan(input_text, out_text);
    if (flag(argc, argv, "--hand-solve"))
        return run_hand_solve(input_text, out_text);
    if (flag(argc, argv, "--contact-tools"))
        return run_contact_tools(input_text, out_text);
    if (flag(argc, argv, "--arm-plan"))
        return run_arm_plan(input_text, out_text);
    if (flag(argc, argv, "--palm-tracks"))
        return run_palm_tracks(input_text, out_text);
    if (flag(argc, argv, "--foot-records"))
        return run_foot_records(input_text, out_text);
    if (flag(argc, argv, "--arm-solve"))
        return run_arm_solve(input_text, out_text);
    if (flag(argc, argv, "--palm-apply"))
        return run_palm_apply(input_text, out_text);
    if (flag(argc, argv, "--scene-floor"))
        return run_scene_floor(input_text, out_text);
    if (flag(argc, argv, "--target-rig"))
        return run_target_rig(input_text, out_text);
    if (flag(argc, argv, "--surface-native"))
        return run_surface_native(input_text, out_text);
    if (flag(argc, argv, "--export-bvh"))
        return run_export_bvh(input_text, out_text, false);
    if (flag(argc, argv, "--export-bvh-source"))
        return run_export_bvh(input_text, out_text, true);
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* parents = input.find("parents");
    const artifacts::Array* rest = input.find("rest");
    const artifacts::Array* root = input.find("root");
    const artifacts::Array* local = input.find("local");
    if (parents == nullptr || rest == nullptr || root == nullptr || local == nullptr) {
        std::fprintf(stderr, "error: expected parents, rest, root and local\n");
        return 1;
    }
    const int joints = static_cast<int>(parents->count());
    mixamo::Rig rig;
    rig.parents.assign(parents->i64(), parents->i64() + joints);
    rig.rest.resize(static_cast<size_t>(joints));
    for (int joint = 0; joint < joints; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            rig.rest[static_cast<size_t>(joint)][axis] =
                value_at(rest, static_cast<size_t>(joint) * 3 + axis);
    rig.names.resize(static_cast<size_t>(joints));
    rig.ends.resize(static_cast<size_t>(joints));
    std::vector<double> root_translation(3);
    for (int axis = 0; axis < 3; ++axis)
        root_translation[static_cast<size_t>(axis)] = value_at(root, static_cast<size_t>(axis));
    std::vector<double> local_values(static_cast<size_t>(joints) * 9);
    for (size_t index = 0; index < local_values.size(); ++index)
        local_values[index] = value_at(local, index);

    const artifacts::Array* pairs = input.find("pairs");
    std::vector<double> aligned;
    if (pairs != nullptr) {
        const int count = static_cast<int>(pairs->count() / 6);
        aligned.assign(static_cast<size_t>(count) * 9, 0.0);
        for (int index = 0; index < count; ++index) {
            std::array<double, 3> from, to;
            for (int axis = 0; axis < 3; ++axis) {
                from[axis] = value_at(pairs, static_cast<size_t>(index) * 6 + axis);
                to[axis] = value_at(pairs, static_cast<size_t>(index) * 6 + 3 + axis);
            }
            mixamo::align(from, to, aligned.data() + static_cast<size_t>(index) * 9);
        }
    }

    std::vector<double> positions, world;
    mixamo::forward(rig, root_translation.data(), local_values.data(), positions, world);
    const artifacts::Array* basis = input.find("basis");
    std::vector<double> converted;
    if (basis != nullptr) {
        std::vector<double> basis_values(basis->count());
        for (size_t index = 0; index < basis_values.size(); ++index)
            basis_values[index] = value_at(basis, index);
        mixamo::local_frames(local_values, basis_values, rig.parents, 1, converted);
    }
    std::printf("joints=%d\n", joints);

    if (!out_text.empty()) {
        artifacts::Archive archive;
        artifacts::Array position_array = artifacts::Array::make_f64("positions", {joints, 3});
        std::memcpy(position_array.bytes.data(), positions.data(),
                    positions.size() * sizeof(double));
        archive.add(std::move(position_array));
        artifacts::Array world_array = artifacts::Array::make_f64("world", {joints, 9});
        std::memcpy(world_array.bytes.data(), world.data(), world.size() * sizeof(double));
        archive.add(std::move(world_array));
        if (!aligned.empty()) {
            artifacts::Array aligned_array = artifacts::Array::make_f64(
                "matrices", {static_cast<int64_t>(aligned.size() / 9), 9});
            std::memcpy(aligned_array.bytes.data(), aligned.data(),
                        aligned.size() * sizeof(double));
            archive.add(std::move(aligned_array));
        }
        if (!converted.empty()) {
            artifacts::Array converted_array = artifacts::Array::make_f64("converted", {joints, 9});
            std::memcpy(converted_array.bytes.data(), converted.data(),
                        converted.size() * sizeof(double));
            archive.add(std::move(converted_array));
        }
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
