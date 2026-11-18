// Evaluate the C++ SMPL-H model for a params file so Python can diff it.
//
// usage: check_smpl --model <model.npz> --params <params.npz> --out <out.npz>
//   params: shapes (S,) float32, rot6d (frames, joints, 6) float32, trans (frames, 3) float32
//   out   : j_shaped (1, joints, 3), keypoints (frames, joints, 3),
//           vertices / vertices_posed (frames, vertices, 3), all float32
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/smpl.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_path = option(argc, argv, "--model");
    const std::string params_path = option(argc, argv, "--params");
    const std::string out_path = option(argc, argv, "--out");
    if (model_path.empty() || params_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: check_smpl --model <model.npz> --params <p.npz> --out <o.npz>\n");
        return 2;
    }
    smpl::Model model;
    std::string error;
    if (!model.load(model_path, error)) {
        std::fprintf(stderr, "error: model: %s\n", error.c_str());
        return 1;
    }
    artifacts::Archive params;
    if (!artifacts::load_npz(params_path, params, error)) {
        std::fprintf(stderr, "error: params: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* shapes = params.find("shapes");
    const artifacts::Array* rot6d = params.find("rot6d");
    const artifacts::Array* trans = params.find("trans");
    if (!shapes || !rot6d || !trans) {
        std::fprintf(stderr, "error: params need shapes, rot6d and trans\n");
        return 1;
    }
    const int frames = static_cast<int>(rot6d->shape[0]);
    const int joint_count = static_cast<int>(rot6d->shape[1]);

    std::vector<double> rotmats;
    smpl::rot6d_to_matrix(rot6d->f32(), frames * joint_count, rotmats);

    std::vector<float> rest;
    model.j_shaped(shapes->f32(), 1, rest);
    std::vector<float> keypoints;
    model.keypoints(rotmats.data(), shapes->f32(), trans->f32(), frames, keypoints);
    std::vector<float> vertices;
    model.vertices(rotmats.data(), shapes->f32(), trans->f32(), frames, false, vertices);
    std::vector<float> vertices_posed;
    model.vertices(rotmats.data(), shapes->f32(), trans->f32(), frames, true, vertices_posed);

    artifacts::Archive out;
    artifacts::Array rest_array = artifacts::Array::make_f32(
        "j_shaped", {1, joint_count, 3});
    std::memcpy(rest_array.bytes.data(), rest.data(), rest.size() * sizeof(float));
    out.add(std::move(rest_array));
    artifacts::Array keypoint_array = artifacts::Array::make_f32(
        "keypoints", {frames, joint_count, 3});
    std::memcpy(keypoint_array.bytes.data(), keypoints.data(), keypoints.size() * sizeof(float));
    out.add(std::move(keypoint_array));
    artifacts::Array vertex_array = artifacts::Array::make_f32(
        "vertices", {frames, model.vertex_count(), 3});
    std::memcpy(vertex_array.bytes.data(), vertices.data(), vertices.size() * sizeof(float));
    out.add(std::move(vertex_array));
    artifacts::Array posed_array = artifacts::Array::make_f32(
        "vertices_posed", {frames, model.vertex_count(), 3});
    std::memcpy(posed_array.bytes.data(), vertices_posed.data(),
                vertices_posed.size() * sizeof(float));
    out.add(std::move(posed_array));

    if (!artifacts::save_npz(out_path, out, error)) {
        std::fprintf(stderr, "error: write: %s\n", error.c_str());
        return 1;
    }
    std::printf("joints=%d vertices=%d frames=%d shapes=%d\n", model.joints(),
                model.vertex_count(), frames, model.shape_count());
    return 0;
}
