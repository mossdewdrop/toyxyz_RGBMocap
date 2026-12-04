// The whole FlowHMR export chain for one take, without Python.
//
// usage: export_flow --model <smplh.npz> --prediction <flow_prediction.npz>
//                    --out <motion.bvh> [--project <dir>] [--chunk 64]
//
// Reads the decoded FlowHMR parameters, builds the export rig from the neutral
// surface, samples the eight surface patches, runs the source-animation fit in
// overlapping chunks and writes the BVH with per-joint Euler orders. Mirrors
// `mocap/flow_export.py`.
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

#include "../src/artifacts.h"
#include "../src/biped_bvh.h"
#include "../src/bvh_edit.h"
#include "../src/bvh_symmetric.h"
#include "../src/export_bvh.h"
#include "../src/fbx_frames.h"
#include "../src/fbx_writer.h"
#include "../src/json.h"
#include "../src/mixamo.h"
#include "../src/smpl.h"
#include "../src/source_animation.h"
#include "../src/source_surface.h"

namespace fs = std::filesystem;
using jsonlite::Value;

namespace {

constexpr int kJoints = 52;
constexpr int kBodyJoints = 22;

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

// A switch is either bare (`--tpose`) or followed by 1/0.
bool flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], name) != 0) continue;
        if (index + 1 < argc) {
            const std::string value = argv[index + 1];
            if (value == "1" || value == "true") return true;
            if (value == "0" || value == "false") return false;
        }
        return true;
    }
    return false;
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

double value_at(const artifacts::Array* array, size_t index) {
    if (array->dtype == artifacts::Dtype::F64) return array->f64()[index];
    if (array->dtype == artifacts::Dtype::I64) return static_cast<double>(array->i64()[index]);
    return array->f32()[index];
}

// max |R^T R - I| and the smallest determinant of a rotation sequence.
void measure_frames(const std::vector<double>& matrices, double& residual, double& smallest) {
    residual = 0.0;
    smallest = 1.0;
    for (size_t index = 0; index < matrices.size() / 9; ++index) {
        const double* matrix = matrices.data() + index * 9;
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                double sum = 0.0;
                for (int step = 0; step < 3; ++step)
                    sum += matrix[step * 3 + row] * matrix[step * 3 + column];
                residual = std::max(residual, std::fabs(sum - (row == column ? 1.0 : 0.0)));
            }
        const double determinant =
            matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
            matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
            matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
        smallest = std::min(smallest, determinant);
    }
}

using Vec3 = std::array<double, 3>;

// How tall the framed body is taken to be: what the box's height is compared against when the
// camera fit decides how far it stands. One number serves every frame of a take.
constexpr double kBodyHeight = 1.75;

// The body's own rig, as an FBX: the model's rest joints and its per-frame joint
// transforms, in the model's joint order. A surface skinned to this skeleton
// deforms exactly like the model's own linear blend skinning, which the retargeted
// deliverable cannot promise: that one is an inverse-kinematics fit of *positions*,
// so its bone orientations differ from the model's.
bool write_body_rig(const std::string& path, const smpl::Model& model,
                    const std::vector<float>& shape, const std::vector<double>& matrices,
                    const std::vector<float>& translations, int frames,
                    const mixamo::Skeleton& rig, const std::vector<int>& mapping, double fps,
                    bool tpose, bool origin, std::string& error) {
    const std::vector<int>& parents = model.parents();
    if (static_cast<int>(parents.size()) != kJoints) {
        error = "the model does not carry a 52-joint hierarchy";
        return false;
    }
    // Bone names in the model's own joint order: the retarget rig names them, and
    // its `mapping` says which source joint each of its bones drives.
    std::vector<std::string> names(static_cast<size_t>(kJoints));
    for (int bone = 0; bone < kJoints; ++bone) {
        const int source = mapping[static_cast<size_t>(bone)];
        if (source < 0 || source >= kJoints) {
            error = "the export rig maps a bone to an unknown joint";
            return false;
        }
        names[static_cast<size_t>(source)] = rig.rig.names[static_cast<size_t>(bone)];
    }
    std::vector<float> rest_points;
    model.j_shaped(shape.data(), 1, rest_points);
    std::vector<Vec3> rest(static_cast<size_t>(kJoints));
    for (int joint = 0; joint < kJoints; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            rest[static_cast<size_t>(joint)][static_cast<size_t>(axis)] =
                static_cast<double>(rest_points[static_cast<size_t>(joint) * 3 +
                                                static_cast<size_t>(axis)]);
    // Leaf ends continue the last segment, so the marker still points along the bone.
    std::vector<Vec3> ends(static_cast<size_t>(kJoints), Vec3{0.0, 0.0, 0.0});
    std::vector<int> has_child(static_cast<size_t>(kJoints), 0);
    std::vector<Vec3> child_sum(static_cast<size_t>(kJoints), Vec3{0.0, 0.0, 0.0});
    for (int joint = 1; joint < kJoints; ++joint) {
        const int parent = parents[static_cast<size_t>(joint)];
        if (parent < 0) continue;
        ++has_child[static_cast<size_t>(parent)];
        for (int axis = 0; axis < 3; ++axis)
            child_sum[static_cast<size_t>(parent)][static_cast<size_t>(axis)] +=
                rest[static_cast<size_t>(joint)][static_cast<size_t>(axis)];
    }
    for (int joint = 0; joint < kJoints; ++joint) {
        const int parent = parents[static_cast<size_t>(joint)];
        if (has_child[static_cast<size_t>(joint)] > 0) continue;
        if (parent < 0) {
            ends[static_cast<size_t>(joint)] = {0.0, 0.08, 0.0};
            continue;
        }
        Vec3 direction{rest[static_cast<size_t>(joint)][0] - rest[static_cast<size_t>(parent)][0],
                       rest[static_cast<size_t>(joint)][1] - rest[static_cast<size_t>(parent)][1],
                       rest[static_cast<size_t>(joint)][2] -
                           rest[static_cast<size_t>(parent)][2]};
        const double length = std::sqrt(direction[0] * direction[0] +
                                        direction[1] * direction[1] +
                                        direction[2] * direction[2]);
        if (!(length > 1e-9)) {
            ends[static_cast<size_t>(joint)] = {0.0, 0.08, 0.0};
            continue;
        }
        for (int axis = 0; axis < 3; ++axis)
            ends[static_cast<size_t>(joint)][static_cast<size_t>(axis)] =
                direction[static_cast<size_t>(axis)] / length * 0.08;
    }

    fbx_writer::Take take;
    take.names = names;
    take.parents = parents;
    take.rest = rest;
    take.count = frames;
    take.fps = fps;
    take.prepend_tpose = tpose;
    fbx_frames::bone_frames(parents, rest, ends, take.display, take.tip);
    take.rest_frames = take.display;

    // The model's own forward kinematics: every bone's world rotation and its joint
    // position, frame by frame. The delivered skeleton is placed at the origin when the export
    // asks for it, and the body has to follow: a Blender project's body and camera must stand
    // in one world, or the shot films the actor from twice the distance the take was filmed at.
    std::vector<float> placed = translations;
    if (origin && frames > 0) {
        const float shift_x = translations[0];
        const float shift_z = translations[2];
        for (int frame = 0; frame < frames; ++frame) {
            placed[static_cast<size_t>(frame) * 3] -= shift_x;
            placed[static_cast<size_t>(frame) * 3 + 2] -= shift_z;
        }
    }
    std::vector<float> points;
    model.keypoints(matrices.data(), shape.data(), placed.data(), frames, points);
    std::vector<double> world(static_cast<size_t>(frames) * kJoints * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        for (int joint = 0; joint < kJoints; ++joint) {
            const size_t base = (static_cast<size_t>(frame) * kJoints +
                                 static_cast<size_t>(joint)) * 9;
            const int parent = parents[static_cast<size_t>(joint)];
            std::vector<double> local(matrices.begin() + static_cast<long>(base),
                                      matrices.begin() + static_cast<long>(base) + 9);
            mixamo::orthonormalize(local.data(), local.data());
            if (parent < 0) {
                std::memcpy(world.data() + base, local.data(), 9 * sizeof(double));
            } else {
                mixamo::multiply(
                    world.data() + (static_cast<size_t>(frame) * kJoints +
                                    static_cast<size_t>(parent)) * 9,
                    local.data(), world.data() + base);
            }
        }
    }
    take.frames.assign(static_cast<size_t>(frames) * kJoints * 16, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < kJoints; ++joint) {
            const size_t base = (static_cast<size_t>(frame) * kJoints +
                                 static_cast<size_t>(joint)) * 9;
            double* cell = &take.frames[(static_cast<size_t>(frame) * kJoints +
                                         static_cast<size_t>(joint)) * 16];
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column)
                    cell[row * 4 + column] = world[base + static_cast<size_t>(row) * 3 +
                                                   static_cast<size_t>(column)];
                cell[row * 4 + 3] =
                    static_cast<double>(points[(static_cast<size_t>(frame) * kJoints +
                                                static_cast<size_t>(joint)) * 3 +
                                               static_cast<size_t>(row)]);
            }
            cell[15] = 1.0;
        }
    return fbx_writer::write(path, take, error);
}

// The FBX deliverable: the same retargeted motion in the binary FBX 7.4 skeleton
// the reference writes, with the export change of basis applied first so the
// bone frames match the rest pose an importer rebuilds.
bool write_fbx(const std::string& path, const mixamo::Skeleton& rig,
               const std::vector<double>& roots, const std::vector<double>& locals, int frames,
               double fps, bool tpose, bool origin, bool symmetric, double sole_gap,
               const fbx_writer::Camera& camera, std::string& error) {
    export_bvh::Binding binding;
    if (!export_bvh::bind_pose(rig.rig, rig.alignment, binding, error)) return false;
    const std::vector<int>& parents = binding.rig.parents;
    // The rest pose stands on the body's soles, the way the motion does. The foot
    // joints sit inside the foot, so anchoring the bind pose on them floated every
    // take by that gap times the leg ratio (upstream `fbx_bind.prepare`, 2026-11-27).
    // The BVH keeps the joint anchor: upstream left its bind rule untouched. The
    // shift has to land in the rest positions before anything is derived from them,
    // or the display frames and the bind table keep the old anchor.
    std::vector<Vec3> rest = binding.rig.rest;
    for (Vec3& position : rest) position[1] += sole_gap;
    std::vector<Vec3> ends = binding.rig.ends;
    if (symmetric) {
        // The reference mirrors the bind and then lifts it by where the toe joints sit in
        // the prepared rest, so the mirrored feet keep the standing height they had.
        const std::vector<std::string>& names = binding.rig.names;
        const auto find_bone = [&](const std::string& name) {
            const auto found = std::find(names.begin(), names.end(), name);
            return found == names.end() ? -1 : static_cast<int>(found - names.begin());
        };
        const int left_toe = find_bone("LeftToeBase");
        const int right_toe = find_bone("RightToeBase");
        if (left_toe < 0 || right_toe < 0) {
            error = "symmetric: the export skeleton has no toe joints";
            return false;
        }
        const double sole_offset = std::min(rest[static_cast<size_t>(left_toe)][1],
                                           rest[static_cast<size_t>(right_toe)][1]);
        std::vector<bvh_symmetric::Position> local(rest.size());
        for (size_t joint = 0; joint < rest.size(); ++joint) {
            const int parent = parents[joint];
            if (parent < 0) {
                local[joint] = rest[joint];
            } else {
                const Vec3& offset = rest[static_cast<size_t>(parent)];
                local[joint] = {rest[joint][0] - offset[0], rest[joint][1] - offset[1],
                                rest[joint][2] - offset[2]};
            }
        }
        std::vector<bvh_symmetric::Position> mirrored;
        std::vector<bvh_symmetric::Position> tips;
        std::string reason;
        if (!bvh_symmetric::rest_pose(names, parents, local, ends, mirrored, tips, reason)) {
            error = "symmetric: " + reason;
            return false;
        }
        for (bvh_symmetric::Position& position : mirrored) position[1] += sole_offset;
        rest = mirrored;
        ends = tips;
    }

    fbx_writer::Take take;
    take.names = binding.rig.names;
    take.parents = parents;
    take.rest = rest;
    take.count = frames;
    take.fps = fps;
    take.prepend_tpose = tpose;

    fbx_frames::bone_frames(parents, rest, ends, take.display, take.tip);
    take.rest_frames = take.display;

    // The export change of basis, then the chain an importer rebuilds from it.
    std::vector<double> export_local;
    mixamo::local_frames(locals, binding.basis, parents, frames, export_local);
    take.frames.assign(static_cast<size_t>(frames) * kJoints * 16, 0.0);
    Vec3 shift{0.0, 0.0, 0.0};
    if (origin) {  // first frame root at x = z = 0, height unchanged
        shift[0] = -roots[0];
        shift[2] = -roots[2];
    }
    std::vector<double> world(static_cast<size_t>(kJoints) * 9, 0.0);
    std::vector<Vec3> points(static_cast<size_t>(kJoints));
    for (int frame = 0; frame < frames; ++frame) {
        const double* local = &export_local[static_cast<size_t>(frame) * kJoints * 9];
        std::memcpy(world.data(), local, 9 * sizeof(double));
        for (int joint = 1; joint < kJoints; ++joint) {
            mixamo::multiply(
                world.data() + static_cast<size_t>(parents[static_cast<size_t>(joint)]) * 9,
                local + static_cast<size_t>(joint) * 9,
                world.data() + static_cast<size_t>(joint) * 9);
        }
        points[0] = {roots[static_cast<size_t>(frame) * 3] + shift[0],
                     roots[static_cast<size_t>(frame) * 3 + 1],
                     roots[static_cast<size_t>(frame) * 3 + 2] + shift[2]};
        for (int joint = 1; joint < kJoints; ++joint) {
            const size_t parent = static_cast<size_t>(parents[static_cast<size_t>(joint)]);
            // Each bone sits at its parent's rest offset, carried by the parent's
            // export frame: the same space the BVH offset lives in.
            const double* frame_matrix = world.data() + parent * 9;
            const Vec3 offset{rest[static_cast<size_t>(joint)][0] - rest[parent][0],
                              rest[static_cast<size_t>(joint)][1] - rest[parent][1],
                              rest[static_cast<size_t>(joint)][2] - rest[parent][2]};
            const Vec3 moved{
                frame_matrix[0] * offset[0] + frame_matrix[1] * offset[1] + frame_matrix[2] * offset[2],
                frame_matrix[3] * offset[0] + frame_matrix[4] * offset[1] + frame_matrix[5] * offset[2],
                frame_matrix[6] * offset[0] + frame_matrix[7] * offset[1] + frame_matrix[8] * offset[2]};
            points[static_cast<size_t>(joint)] = {points[parent][0] + moved[0],
                                                  points[parent][1] + moved[1],
                                                  points[parent][2] + moved[2]};
        }
        double* output = &take.frames[static_cast<size_t>(frame) * kJoints * 16];
        for (int joint = 0; joint < kJoints; ++joint) {
            // The stored rotation is the export world frame itself; the writer
            // folds the display frame in, which is what keeps the offsets and the
            // animated positions in the same space as the BVH.
            double* cell = output + static_cast<size_t>(joint) * 16;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column)
                    cell[row * 4 + column] =
                        world[static_cast<size_t>(joint) * 9 + row * 3 + column];
                cell[row * 4 + 3] = points[static_cast<size_t>(joint)][static_cast<size_t>(row)];
            }
            cell[15] = 1.0;
        }
    }
    take.camera = camera;
    return fbx_writer::write(path, take, error);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_path = option(argc, argv, "--model");
    const std::string prediction_path = option(argc, argv, "--prediction");
    const std::string project_path = option(argc, argv, "--project");
    const std::string out_path = option(argc, argv, "--out");
    const std::string chunk_text = option(argc, argv, "--chunk");
    if (model_path.empty() || prediction_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: export_flow --model <smplh.npz> --prediction <prediction.npz>\n"
                     "                   --out <motion.bvh> [--project <dir>] [--chunk 64]\n");
        return 2;
    }
    const int chunk = chunk_text.empty() ? 64 : std::max(1, std::atoi(chunk_text.c_str()));

    double fps = 30.0;
    if (!project_path.empty()) {
        Value state;
        std::string error;
        if (Value::parse(read_text(fs::path(project_path) / "project.json"), state, error)) {
            if (const Value* value = state.find("fps")) fps = value->number(fps);
        }
    }

    smpl::Model model;
    std::string error;
    if (!model.load(model_path, error)) {
        std::fprintf(stderr, "error: model: %s\n", error.c_str());
        return 1;
    }
    if (model.joints() != kJoints) {
        std::fprintf(stderr, "error: the export chain expects the 52-joint SMPL-H model\n");
        return 1;
    }
    artifacts::Archive prediction;
    if (!artifacts::load_any(prediction_path, prediction, error)) {
        std::fprintf(stderr, "error: prediction: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* rot6d = prediction.find("rot6d");
    const artifacts::Array* shapes = prediction.find("shapes");
    const artifacts::Array* trans = prediction.find("trans");
    if (rot6d == nullptr || shapes == nullptr || trans == nullptr) {
        std::fprintf(stderr, "error: prediction needs rot6d, shapes and trans\n");
        return 1;
    }
    const int frames = static_cast<int>(rot6d->shape[1]);
    if (frames <= 0 || rot6d->shape[3] != 6 || shapes->count() < model.shape_count()) {
        std::fprintf(stderr, "error: prediction shapes do not match the model\n");
        return 1;
    }
    const int vertex_count = model.vertex_count();

    // The actor's neutral anatomy: rest joints and surface for the shape vector.
    std::vector<float> shape(static_cast<size_t>(model.shape_count()), 0.0f);
    for (int index = 0; index < model.shape_count(); ++index)
        shape[static_cast<size_t>(index)] = static_cast<float>(value_at(shapes, static_cast<size_t>(index)));
    std::vector<double> neutral(static_cast<size_t>(kJoints) * 9, 0.0);
    for (int joint = 0; joint < kJoints; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            neutral[static_cast<size_t>(joint) * 9 + axis * 3 + axis] = 1.0;
    const float origin[3] = {0.0f, 0.0f, 0.0f};
    std::vector<float> rest_joints, template_surface;
    model.keypoints(neutral.data(), shape.data(), origin, 1, rest_joints);
    model.vertices(neutral.data(), shape.data(), origin, 1, false, template_surface);

    std::vector<double> rest(static_cast<size_t>(kJoints) * 3);
    for (size_t index = 0; index < rest.size(); ++index) rest[index] = rest_joints[index];
    const std::vector<double> source_rest(rest.begin(), rest.begin() + kBodyJoints * 3);

    mixamo::Skeleton rig;
    std::vector<int> mapping;
    std::vector<double> template_points(template_surface.begin(), template_surface.end());
    if (!mixamo::target_rig(source_rest.data(), rest.data(), template_points.data(),
                            model.weights().data(), vertex_count, rig, mapping)) {
        std::fprintf(stderr, "error: the export rig could not be built\n");
        return 1;
    }
    const std::vector<double> alignment = rig.alignment;
    std::printf("rig scale=%.6f joints=%d\n", rig.scale, rig.rig.joints());

    // Decode every frame's local rotations once.
    std::vector<double> matrices(static_cast<size_t>(frames) * kJoints * 9, 0.0);
    smpl::rot6d_to_matrix(rot6d->f32(), frames * kJoints, matrices);
    std::vector<float> translations(static_cast<size_t>(frames) * 3, 0.0f);
    for (size_t index = 0; index < translations.size(); ++index)
        translations[index] = value_at(trans, index);

    // The body rig a skinned surface binds to, and the bone names that go with it.
    // Both come from the model rather than from the retargeted skeleton, so the body
    // in a Blender project deforms with the same linear blend skinning the preview
    // shows: the retargeted deliverable matches joint *positions*, not orientations.
    const std::string body_path = option(argc, argv, "--body");
    if (!body_path.empty()) {
        if (!write_body_rig(body_path, model, shape, matrices, translations, frames, rig,
                            mapping, fps, flag(argc, argv, "--tpose"),
                            flag(argc, argv, "--origin"), error)) {
            std::fprintf(stderr, "error: body rig: %s\n", error.c_str());
            return 1;
        }
        std::printf("body=%s joints=%d\n", body_path.c_str(), kJoints);
    }
    if (const std::string bind_path = option(argc, argv, "--bind"); !bind_path.empty()) {
        std::vector<std::string> names(static_cast<size_t>(kJoints));
        for (int bone = 0; bone < kJoints; ++bone)
            names[static_cast<size_t>(mapping[static_cast<size_t>(bone)])] =
                rig.rig.names[static_cast<size_t>(bone)];
        std::vector<float> rest_points;
        model.j_shaped(shape.data(), 1, rest_points);
        artifacts::Archive bind;
        artifacts::Array rest_joints = artifacts::Array::make_f32("rest", {kJoints, 3});
        for (int joint = 0; joint < kJoints; ++joint)
            for (int axis = 0; axis < 3; ++axis)
                rest_joints.f32()[static_cast<size_t>(joint) * 3 +
                                  static_cast<size_t>(axis)] =
                    rest_points[static_cast<size_t>(joint) * 3 + static_cast<size_t>(axis)];
        bind.add(std::move(rest_joints));
        std::string joined;
        for (int joint = 0; joint < kJoints; ++joint) {
            if (!joined.empty()) joined += '\n';
            joined += names[static_cast<size_t>(joint)];
        }
        bind.add(artifacts::Array::make_text("names", joined));
        if (!artifacts::save_npz(bind_path, bind, error)) {
            std::fprintf(stderr, "error: bind: %s\n", error.c_str());
            return 1;
        }
        std::printf("bind=%s\n", bind_path.c_str());
    }

    // The selected surface, evaluated in bounded batches and sampled once.
    std::vector<float> surface(static_cast<size_t>(frames) * vertex_count * 3, 0.0f);
    for (int start = 0; start < frames; start += 8) {
        const int count = std::min(8, frames - start);
        std::vector<float> batch;
        model.vertices(matrices.data() + static_cast<size_t>(start) * kJoints * 9, shape.data(),
                       translations.data() + static_cast<size_t>(start) * 3, count, false, batch);
        std::memcpy(surface.data() + static_cast<size_t>(start) * vertex_count * 3, batch.data(),
                    batch.size() * sizeof(float));
    }
    std::vector<std::array<double, 3>> endpoints;
    if (!source_surface::native_endpoints(surface.data(), frames, endpoints, error)) {
        std::fprintf(stderr, "error: surface: %s\n", error.c_str());
        return 1;
    }
    std::printf("surface frames=%d samples=%zu\n", frames, endpoints.size());

    const int halo = source_animation::temporal_halo(fps);
    std::vector<double> roots(static_cast<size_t>(frames) * 3, 0.0);
    std::vector<double> locals(static_cast<size_t>(frames) * kJoints * 9, 0.0);
    const std::vector<int>& parents = model.parents();
    std::vector<float> joints;
    std::vector<double> local_native, world_native, source_world, root_points, goals;
    std::vector<double> posed, world;
    for (int first = 0; first < frames; first += chunk) {
        const int end = std::min(frames, first + chunk);
        const int begin = std::max(0, first - halo);
        const int stop = std::min(frames, end + halo);
        const int count = stop - begin;
        model.keypoints(matrices.data() + static_cast<size_t>(begin) * kJoints * 9, shape.data(),
                        translations.data() + static_cast<size_t>(begin) * 3, count, joints);
        local_native.assign(matrices.begin() + static_cast<size_t>(begin) * kJoints * 9,
                            matrices.begin() + static_cast<size_t>(stop) * kJoints * 9);
        double residual = 0.0;
        double smallest = 1.0;
        measure_frames(local_native, residual, smallest);
        if (residual > 2e-4 || smallest < 0.9998) {
            std::fprintf(stderr, "error: FlowHMR produced invalid source rotation frames\n");
            return 1;
        }
        for (size_t index = 0; index < local_native.size() / 9; ++index)
            mixamo::orthonormalize(local_native.data() + index * 9,
                                   local_native.data() + index * 9);
        world_native = local_native;
        for (int frame = 0; frame < count; ++frame)
            for (int joint = 1; joint < kJoints; ++joint) {
                const size_t base = static_cast<size_t>(frame) * kJoints * 9;
                double product[9];
                mixamo::multiply(
                    world_native.data() + base +
                        static_cast<size_t>(parents[static_cast<size_t>(joint)]) * 9,
                    local_native.data() + base + static_cast<size_t>(joint) * 9, product);
                std::memcpy(world_native.data() + base + static_cast<size_t>(joint) * 9, product,
                            9 * sizeof(double));
            }
        source_world.assign(static_cast<size_t>(count) * kBodyJoints * 9, 0.0);
        root_points.assign(static_cast<size_t>(count) * 3, 0.0);
        goals.assign(static_cast<size_t>(count) * kBodyJoints * 3, 0.0);
        for (int frame = 0; frame < count; ++frame) {
            for (int joint = 0; joint < kBodyJoints; ++joint) {
                std::memcpy(source_world.data() +
                                (static_cast<size_t>(frame) * kBodyJoints +
                                 static_cast<size_t>(joint)) * 9,
                            world_native.data() +
                                (static_cast<size_t>(frame) * kJoints +
                                 static_cast<size_t>(joint)) * 9,
                            9 * sizeof(double));
                for (int axis = 0; axis < 3; ++axis)
                    goals[(static_cast<size_t>(frame) * kBodyJoints +
                           static_cast<size_t>(joint)) * 3 + static_cast<size_t>(axis)] =
                        joints[(static_cast<size_t>(frame) * kJoints +
                                static_cast<size_t>(joint)) * 3 + static_cast<size_t>(axis)];
            }
            for (int axis = 0; axis < 3; ++axis)
                root_points[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                    joints[static_cast<size_t>(frame) * kJoints * 3 + static_cast<size_t>(axis)];
        }
        const std::vector<std::array<double, 3>> window_endpoints(
            endpoints.begin() + static_cast<size_t>(begin) * 32,
            endpoints.begin() + static_cast<size_t>(stop) * 32);
        source_animation::Result solved;
        if (!source_animation::fit(rig.rig, alignment, root_points, source_world, goals, count,
                                   fps, solved, error, window_endpoints)) {
            std::fprintf(stderr, "error: fit: %s\n", error.c_str());
            return 1;
        }
        // Fingers copy their source world frame directly; every phalanx keeps its
        // own registered orientation.
        for (int frame = 0; frame < count; ++frame)
            for (int joint = kBodyJoints; joint < kJoints; ++joint) {
                const size_t index =
                    static_cast<size_t>(frame) * kJoints + static_cast<size_t>(joint);
                std::memcpy(solved.world.data() + index * 9,
                            world_native.data() +
                                (static_cast<size_t>(frame) * kJoints +
                                 static_cast<size_t>(mapping[static_cast<size_t>(joint)])) * 9,
                            9 * sizeof(double));
                double parent_inverse[9];
                mixamo::transpose(
                    solved.world.data() +
                        (static_cast<size_t>(frame) * kJoints +
                         static_cast<size_t>(rig.rig.parents[static_cast<size_t>(joint)])) * 9,
                    parent_inverse);
                mixamo::multiply(parent_inverse, solved.world.data() + index * 9,
                                 solved.local.data() + index * 9);
            }
        for (int frame = 0; frame < count; ++frame) {
            mixamo::forward(rig.rig, root_points.data() + static_cast<size_t>(frame) * 3,
                            solved.local.data() + static_cast<size_t>(frame) * kJoints * 9, posed,
                            world);
            if (frame < first - begin || frame >= end - begin) continue;
            const int target = first + (frame - (first - begin));
            // The wrists and ankles must keep their source orientation exactly.
            for (int joint : {7, 8, 20, 21}) {
                const size_t local_offset = static_cast<size_t>(joint) * 9;
                const size_t window_offset =
                    (static_cast<size_t>(frame) * kJoints + static_cast<size_t>(joint)) * 9;
                for (int cell = 0; cell < 9; ++cell) {
                    const double difference =
                        std::fabs(world[local_offset + static_cast<size_t>(cell)] -
                                  world_native[window_offset + static_cast<size_t>(cell)]);
                    if (difference > 1e-5) {
                        std::fprintf(stderr, "error: distal joint %d frame %d cell %d: %.3e\n",
                                     joint, frame, cell, difference);
                        return 1;
                    }
                }
            }
            std::memcpy(locals.data() + static_cast<size_t>(target) * kJoints * 9,
                        solved.local.data() + static_cast<size_t>(frame) * kJoints * 9,
                        static_cast<size_t>(kJoints) * 9 * sizeof(double));
            for (int axis = 0; axis < 3; ++axis)
                roots[static_cast<size_t>(target) * 3 + static_cast<size_t>(axis)] =
                    root_points[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)];
        }
        std::printf("chunk %d..%d of %d\n", first, end, frames);
    }

    // The take is exported standing on the floor the correction was applied against:
    // upstream aligns the automatic flat floor at export time (857af22), so a take
    // does not ship hovering above or sunk into the ground its preview showed. Only an
    // applied *automatic* flat floor qualifies - a manual height is the operator's own
    // number, and a tilted shared plane cannot be flattened in a standalone take.
    {
        bool align = true;
        for (int index = 1; index < argc; ++index)
            if (std::strcmp(argv[index], "--floor-align") == 0 && index + 1 < argc)
                align = std::string(argv[index + 1]) != "0";
        double height = 0.0;
        bool applied = false;
        if (align && !project_path.empty()) {
            const std::string report_path =
                (fs::path(project_path) / "corrected_initial_correction.json").generic_string();
            Value report;
            std::string parse_error;
            if (Value::parse(read_text(report_path), report, parse_error)) {
                const Value* options = report.find("options");
                const bool auto_floor = options != nullptr && options->find("auto_floor") != nullptr
                                            ? options->find("auto_floor")->boolean()
                                            : false;
                const bool foot_lock = options != nullptr && options->find("foot_lock") != nullptr
                                           ? options->find("foot_lock")->boolean()
                                           : true;
                const Value* mode = report.find("mode");
                const Value* floor = report.find("floor");
                const Value* segments = report.find("segment_count");
                applied = auto_floor && foot_lock &&
                          (mode == nullptr || mode->text() == "flat") && floor != nullptr &&
                          floor->is_number() && std::isfinite(floor->number()) &&
                          (segments == nullptr || segments->integer64() > 0);
                if (applied) height = floor->number();
            }
        }
        if (applied && height != 0.0) {
            for (int frame = 0; frame < frames; ++frame)
                roots[static_cast<size_t>(frame) * 3 + 1] -= height;
            char note[128];
            std::snprintf(note, sizeof(note), "floor-align: shifted the take by %.4f m\n", -height);
            std::fputs(note, stdout);
        }
    }

    // Biped wants Character Studio bone names and one Euler convention, so the
    // generic file is written first and converted from it.
    const std::string profile = option(argc, argv, "--profile");
    if (!profile.empty() && profile != "generic" && profile != "biped") {
        std::fprintf(stderr, "error: unknown BVH profile %s\n", profile.c_str());
        return 1;
    }
    const bool biped = profile == "biped";
    const std::string generic_path = biped ? out_path + ".generic" : out_path;
    if (!export_bvh::write_per_joint(generic_path, rig.rig, alignment, roots, locals, frames, fps,
                                     error)) {
        std::fprintf(stderr, "error: bvh: %s\n", error.c_str());
        return 1;
    }
    // Placing the take at the origin happens first: the rest frame copied below
    // then inherits the shifted root.
    if (flag(argc, argv, "--origin")) {
        if (!bvh_edit::place_at_origin(generic_path, error)) {
            std::fprintf(stderr, "error: origin: %s\n", error.c_str());
            return 1;
        }
    }
    // A symmetric rest pose rewrites only the hierarchy offsets.
    if (flag(argc, argv, "--symmetric")) {
        if (!bvh_symmetric::apply(generic_path, error)) {
            std::fprintf(stderr, "error: symmetric: %s\n", error.c_str());
            return 1;
        }
    }
    // A leading rest pose is a deliverable option; it is added before the Biped
    // conversion so the extra frame goes through the same re-encoding.
    if (flag(argc, argv, "--tpose")) {
        if (!bvh_edit::prepend_rest_frame(generic_path, error)) {
            std::fprintf(stderr, "error: tpose: %s\n", error.c_str());
            return 1;
        }
    }
    if (biped) {
        const bool linked = biped_bvh::convert(generic_path, out_path, error);
        std::error_code ignored;
        fs::remove(generic_path, ignored);
        if (!linked) {
            std::fprintf(stderr, "error: biped: %s\n", error.c_str());
            return 1;
        }
    }
    // An FBX deliverable is written from the same retargeted motion, so the two
    // files always describe one take.
    const std::string fbx_path = option(argc, argv, "--fbx");
    // The camera the motion was reconstructed against, written beside the skeleton: one
    // camera-to-world matrix per frame, the OpenCV camera axes turned into FBX's.
    const std::string camera_path = option(argc, argv, "--camera");
    // The world the placement solved: the take lives in it, so the camera has to as well.
    const std::string world_path = option(argc, argv, "--world");
    fbx_writer::Camera camera;
    if (!camera_path.empty()) {
        artifacts::Archive camera_file;
        if (!artifacts::load_any(camera_path, camera_file, error)) {
            std::fprintf(stderr, "error: camera: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* poses = camera_file.find("camera_RT_yup");
        const artifacts::Array* intrinsics = camera_file.find("K");
        double height_px = 0.0;
        double width_px = 0.0;
        if (const artifacts::Array* size = camera_file.find("image_size_hw"))
            if (size->count() == 2) {
                height_px = static_cast<double>(size->i64()[0]);
                width_px = static_cast<double>(size->i64()[1]);
            }
        if (poses == nullptr || poses->dtype != artifacts::Dtype::F32 ||
            poses->shape.size() != 3 || poses->shape[0] < 1 || poses->shape[1] != 4 ||
            poses->shape[2] != 4 || intrinsics == nullptr ||
            intrinsics->dtype != artifacts::Dtype::F32 || intrinsics->shape.size() != 3 ||
            intrinsics->shape[1] != 3 || intrinsics->shape[2] != 3 || !(height_px > 0.0) ||
            !(width_px > 0.0)) {
            std::fprintf(stderr,
                         "error: the camera file needs (frames,4,4) poses, (frames,3,3) "
                         "intrinsics and an image size\n");
            return 1;
        }
        // The reconstruction world is camera-centric: the tracked translation is not a scene
        // position. The placement fits the body against the mask as seen from a camera standing
        // at the scene origin at `camera_height`, carrying only its rotation (times the scene
        // basis) over from the track. That is the camera the deliverable has to carry — the
        // reference app's own recipe — and it is why the raw translation must not be used.
        double scene_basis[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        double camera_height = 0.0;
        if (!world_path.empty()) {
            std::ifstream world_stream(world_path, std::ios::binary);
            std::string world_text;
            if (world_stream)
                world_text.assign(std::istreambuf_iterator<char>(world_stream),
                                  std::istreambuf_iterator<char>());
            Value world;
            std::string parse_error;
            if (world_text.empty() || !Value::parse(world_text, world, parse_error) ||
                !world.is_object()) {
                std::fprintf(stderr, "error: cannot read the scene world: %s\n",
                             parse_error.c_str());
                return 1;
            }
            const Value* basis = world.find("scene_basis");
            if (basis == nullptr || !basis->is_array() || basis->items().size() != 3) {
                std::fprintf(stderr, "error: the scene world has no scene_basis\n");
                return 1;
            }
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    scene_basis[row * 3 + column] =
                        basis->items()[static_cast<size_t>(row)]
                            .items()[static_cast<size_t>(column)].number();
            if (const Value* height_value = world.find("camera_height"))
                if (height_value->is_number()) camera_height = height_value->number();
        }
        double shift[3] = {0.0, 0.0, 0.0};
        if (flag(argc, argv, "--origin")) {
            // The same move the skeleton gets: first frame at x = z = 0, height unchanged.
            shift[0] = -roots[0];
            shift[2] = -roots[2];
        }
        const int available = static_cast<int>(poses->shape[0]);
        // The person's own tracked box, when the shot is to be rebuilt around them. The
        // reconstruction's body path drifts from the clip — depth is the weakest estimate in
        // the chain — and a camera that stands still while the actor walks away films the floor.
        // With the box the camera turns so the actor lands where the clip has them and pulls in
        // or back until they stand as tall as the box. It frames the take the way the clip does;
        // its path is the actor's, not the physical camera's.
        std::vector<float> fit_boxes;
        double fit_focal_x = 0.0, fit_focal_y = 0.0;
        int fit_frames = 0;
        if (const std::string fit_path = option(argc, argv, "--camera-fit"); !fit_path.empty()) {
            artifacts::Archive fit_file;
            if (artifacts::load_any(fit_path, fit_file, error)) {
                const artifacts::Array* boxes = fit_file.find("boxes");
                // The boxes are image pixels of this clip, so the framing is solved with the
                // reconstruction's own intrinsics: the tracker's file carries the crop's
                // calibration, which is a different lens.
                if (boxes != nullptr && boxes->dtype == artifacts::Dtype::F32 &&
                    boxes->count() >= 4 && boxes->count() % 4 == 0) {
                    fit_frames = static_cast<int>(boxes->count() / 4);
                    fit_boxes.assign(boxes->f32(), boxes->f32() + boxes->count());
                    fit_focal_x = intrinsics->f32()[0];
                    fit_focal_y = intrinsics->f32()[4];
                } else {
                    std::fprintf(stderr,
                                 "warning: the camera fit needs boxes and intrinsics; ignoring %s\n",
                                 fit_path.c_str());
                }
            } else {
                std::fprintf(stderr, "warning: cannot read the camera fit: %s\n", error.c_str());
                error.clear();
            }
        }
        camera.present = true;
        camera.animated = flag(argc, argv, "--animate-camera");
        // The track can be a frame or two shorter than the take, and the last view covers the
        // tail. `count` must still be the take's own frame count: `fbx_writer` writes the camera
        // curves only when the two match, so a short track used to drop the whole camera
        // animation with no word on stderr.
        camera.count = frames;
        if (available < frames)
            std::fprintf(stderr,
                         "note: the camera track has %d frames and the take %d; the last view "
                         "covers the tail\n", available, frames);
        camera.frames.assign(static_cast<size_t>(frames) * 16, 0.0);
        std::vector<float> placed_poses(static_cast<size_t>(frames) * 16, 0.0f);
        // How far the camera travels between frames is real — an independent COLMAP solve of the
        // same clip agrees with the track to 2.7 cm on average — but the world it lives in is
        // the take's, so the movement is applied on top of the standing centre, scaled by the
        // operator's choice (0 keeps the camera still, the reference's own option).
        double camera_move = 1.0;
        if (const std::string value = option(argc, argv, "--camera-move"); !value.empty())
            camera_move = std::atof(value.c_str());
        if (!(camera_move >= 0.0) || !std::isfinite(camera_move)) camera_move = 1.0;
        std::vector<std::array<double, 3>> raw_centres(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            const float* pose =
                poses->f32() + static_cast<size_t>((std::min)(frame, available - 1)) * 16;
            for (int row = 0; row < 3; ++row) {
                double centre = 0.0;
                for (int column = 0; column < 3; ++column)
                    centre -= pose[column * 4 + row] * pose[column * 4 + 3];
                raw_centres[static_cast<size_t>(frame)][static_cast<size_t>(row)] = centre;
            }
        }
        const std::array<double, 3>& first_centre = raw_centres.front();
        const double eye[3] = {shift[0], camera_height + shift[1], shift[2]};
        for (int frame = 0; frame < frames; ++frame) {
            const float* pose =
                poses->f32() + static_cast<size_t>((std::min)(frame, available - 1)) * 16;
            // The camera's travel, relative to the first frame and expressed in the scene basis.
            double travel[3] = {0.0, 0.0, 0.0};
            if (camera_move > 0.0) {
                const std::array<double, 3>& centre = raw_centres[static_cast<size_t>(frame)];
                for (int row = 0; row < 3; ++row) {
                    double sum = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        sum += scene_basis[row * 3 + inner] *
                               (centre[static_cast<size_t>(inner)] -
                                first_centre[static_cast<size_t>(inner)]);
                    travel[row] = sum * camera_move;
                }
            }
            double at[3] = {eye[0] + travel[0], eye[1] + travel[1], eye[2] + travel[2]};
            // World-to-camera, expressed in the scene basis.
            double rotation[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double sum = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        sum += pose[row * 4 + inner] *
                               scene_basis[column * 3 + inner];
                    rotation[row * 3 + column] = sum;
                }
            if (fit_frames > 0) {
                const int box_at = (std::min)(frame, fit_frames - 1);
                const float* box = &fit_boxes[static_cast<size_t>(box_at) * 4];
                const double box_height = static_cast<double>(box[3]) - box[1];
                if (box[2] - box[0] > 1.0 && box_height > 1.0 && fit_focal_x > 1e-6 &&
                    fit_focal_y > 1e-6) {
                    // Where the box puts the actor, as a tangent in the camera's own frame.
                    const double centre_x = 0.5 * (box[0] + box[2]) / width_px;
                    const double centre_y = 0.5 * (box[1] + box[3]) / height_px;
                    const double tangent_x = (centre_x - 0.5) * width_px / fit_focal_x;
                    const double tangent_y = (centre_y - 0.5) * height_px / fit_focal_y;
                    // The take's own root, in the world the deliverable is written in.
                    const size_t base = static_cast<size_t>(frame) * 3;
                    const double body[3] = {roots[base] + shift[0], roots[base + 1],
                                            roots[base + 2] + shift[2]};
                    double sight[3] = {body[0] - at[0], body[1] - at[1], body[2] - at[2]};
                    const double reach = std::sqrt(sight[0] * sight[0] + sight[1] * sight[1] +
                                                   sight[2] * sight[2]);
                    if (reach > 1e-6) {
                        for (double& value : sight) value /= reach;
                        // The tracked view's own axes are the starting image frame.
                        const double right[3] = {rotation[0], rotation[3], rotation[6]};
                        const double down[3] = {rotation[1], rotation[4], rotation[7]};
                        const double along_right =
                            right[0] * sight[0] + right[1] * sight[1] + right[2] * sight[2];
                        const double along_down =
                            down[0] * sight[0] + down[1] * sight[1] + down[2] * sight[2];
                        double aim[3];
                        for (int axis = 0; axis < 3; ++axis)
                            aim[axis] =
                                sight[axis] -
                                tangent_x * (right[axis] - along_right * sight[axis]) -
                                tangent_y * (down[axis] - along_down * sight[axis]);
                        const double aim_length = std::sqrt(aim[0] * aim[0] + aim[1] * aim[1] +
                                                            aim[2] * aim[2]);
                        if (aim_length > 1e-6) {
                            for (double& value : aim) value /= aim_length;
                            // The image's down stays the track's own, taken off the new view.
                            double side[3];
                            const double down_along =
                                down[0] * aim[0] + down[1] * aim[1] + down[2] * aim[2];
                            for (int axis = 0; axis < 3; ++axis)
                                side[axis] = down[axis] - down_along * aim[axis];
                            double side_length = std::sqrt(side[0] * side[0] +
                                                           side[1] * side[1] +
                                                           side[2] * side[2]);
                            if (side_length < 1e-6) {
                                // Looking straight up or down: no roll is defined, so level it.
                                side[0] = 0.0;
                                side[1] = 1.0;
                                side[2] = 0.0;
                                side_length = 1.0;
                            }
                            for (double& value : side) value /= side_length;
                            // Right = down × forward, and the down is re-squared against it.
                            double across[3] = {side[1] * aim[2] - side[2] * aim[1],
                                                side[2] * aim[0] - side[0] * aim[2],
                                                side[0] * aim[1] - side[1] * aim[0]};
                            const double across_length =
                                std::sqrt(across[0] * across[0] + across[1] * across[1] +
                                          across[2] * across[2]);
                            if (across_length > 1e-6) {
                                for (double& value : across) value /= across_length;
                                for (int axis = 0; axis < 3; ++axis)
                                    side[axis] = aim[(axis + 1) % 3] * across[(axis + 2) % 3] -
                                                 aim[(axis + 2) % 3] * across[(axis + 1) % 3];
                                for (int axis = 0; axis < 3; ++axis) {
                                    rotation[axis] = across[axis];
                                    rotation[3 + axis] = side[axis];
                                    rotation[6 + axis] = aim[axis];
                                }
                                // The box's height is the actor's apparent height: a body of
                                // kBodyHeight metres projects to fy · H / distance. The eye moves
                                // along the line of sight, not along the optical axis, or the
                                // actor would sit dead centre however far off the box is.
                                const double distance =
                                    fit_focal_y * kBodyHeight / box_height;
                                for (int axis = 0; axis < 3; ++axis)
                                    at[axis] = body[axis] - sight[axis] * distance;
                            }
                        }
                    }
                }
            }
            // The same view as a plain world-to-camera matrix, for whoever plays the take. The
            // translation is -R·eye, row by row: the transposed form leaves the centre at
            // RᵀRᵀ·eye, which only lands on the camera when the shot does not turn.
            float* stored = &placed_poses[static_cast<size_t>(frame) * 16];
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column)
                    stored[row * 4 + column] = static_cast<float>(rotation[row * 3 + column]);
                stored[row * 4 + 3] = static_cast<float>(
                    -(rotation[row * 3 + 0] * at[0] + rotation[row * 3 + 1] * at[1] +
                      rotation[row * 3 + 2] * at[2]));
            }
            stored[15] = 1.0f;

            // Camera-to-world for the FBX, from that world-to-camera.
            double placed_rotation[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    placed_rotation[row * 3 + column] = rotation[column * 3 + row];
            // The camera's own axes are OpenCV's (+Z forward, +Y down); FBX wants a camera
            // looking down -Z with +Y up, which is that rotation with its y and z columns
            // negated.
            double* cell = &camera.frames[static_cast<size_t>(frame) * 16];
            double basis[9] = {0.0};
            for (int row = 0; row < 3; ++row) {
                basis[row * 3 + 0] = placed_rotation[row * 3 + 0];
                basis[row * 3 + 1] = -placed_rotation[row * 3 + 1];
                basis[row * 3 + 2] = -placed_rotation[row * 3 + 2];
                cell[row * 4 + 3] = at[row];
            }
            // An FBX camera node carries a quarter turn of its own: Blender's own exporter
            // writes (-90, 0, -90) for a camera at zero rotation, and an importer takes it back
            // out. The basis above is the plain view, so it is turned into that convention here.
            for (int column = 0; column < 3; ++column) {
                cell[0 * 4 + column] = basis[2 * 3 + column];
                cell[1 * 4 + column] = basis[1 * 3 + column];
                cell[2 * 4 + column] = -basis[0 * 3 + column];
            }
            cell[15] = 1.0;
        }
        const float* k = intrinsics->f32();
        const double focal_px = k[0];
        camera.focal_mm = focal_px > 1e-6 ? 36.0 * focal_px / width_px : 35.0;
        // The camera in the take's own world, beside the take: the VMD writer plays it as-is,
        // so one transform decides where the shot is instead of every consumer guessing.
        if (!out_path.empty()) {
            const fs::path placed_path = fs::path(out_path).parent_path() / "motion_camera.npz";
            artifacts::Archive placed;
            artifacts::Array poses_array = artifacts::Array::make_f32(
                "camera_RT_yup", {static_cast<size_t>(frames), size_t{4}, size_t{4}});
            std::memcpy(poses_array.bytes.data(), placed_poses.data(),
                        placed_poses.size() * sizeof(float));
            placed.add(std::move(poses_array));
            artifacts::Array kept_k = artifacts::Array::make_f32(
                "K", {intrinsics->shape[0], size_t{3}, size_t{3}});
            std::memcpy(kept_k.bytes.data(), intrinsics->f32(), kept_k.bytes.size());
            placed.add(std::move(kept_k));
            artifacts::Array size_array = artifacts::Array::make_i64("image_size_hw", {2});
            const int64_t size_values[2] = {static_cast<int64_t>(height_px),
                                            static_cast<int64_t>(width_px)};
            std::memcpy(size_array.bytes.data(), size_values, sizeof(size_values));
            placed.add(std::move(size_array));
            if (!artifacts::save_npz(placed_path.generic_string(), placed, error))
                std::fprintf(stderr, "warning: cannot write %s: %s\n", placed_path.c_str(),
                             error.c_str());
        }
        std::printf("camera=%d frames animated=%d focal=%.2fmm move=%.2f\n", camera.count,
                    camera.animated ? 1 : 0, camera.focal_mm, camera_move);
    }
    if (!fbx_path.empty()) {
        // How far the foot joints sit above the rest body's lowest vertex, measured
        // on the template surface the export rig was fitted to.
        double surface_low = 1e18;
        for (size_t index = 1; index < template_surface.size(); index += 3)
            surface_low = std::min(surface_low, static_cast<double>(template_surface[index]));
        // Both numbers come from the model's own space, where the reference measures
        // them: the source rest joints and the template surface are what the export
        // rig was fitted to, and comparing a fitted-rig value with a surface value
        // would mix two spaces.
        const double toe_low = std::min(source_rest[10 * 3 + 1], source_rest[11 * 3 + 1]);
        const double sole_gap = surface_low < 1e17 ? std::max(0.0, toe_low - surface_low) : 0.0;
        if (!write_fbx(fbx_path, rig, roots, locals, frames, fps, flag(argc, argv, "--tpose"),
                       flag(argc, argv, "--origin"), flag(argc, argv, "--symmetric"), sole_gap,
                       camera, error)) {
            std::fprintf(stderr, "error: fbx: %s\n", error.c_str());
            return 1;
        }
        std::printf("fbx=%s joints=%d rest_sole_gap=%.4f (toes %.4f, surface %.4f)\n",
                    fbx_path.c_str(), kJoints, sole_gap, toe_low, surface_low);
    }
    std::printf("frames=%d fps=%.6f out=%s\n", frames, fps, out_path.c_str());
    return 0;
}
