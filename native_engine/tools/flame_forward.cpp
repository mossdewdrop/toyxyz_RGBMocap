// Run the native FLAME model for externally supplied coefficients.
//
// usage: flame_forward --model <flame.npz> --out <out.npz>
//          [--coeff <coeff.npz>] [--frames N] [--random [SEED]] [--obj <mesh.obj>]
//
// The model is the `.npz` written by tools/flame_to_npz.py. Coefficients come from
// a separate `.npz` so the FLAME version is a swappable asset and the driver is
// whatever produced the motion; every array is optional and defaults to zeros:
//   betas   (frames, S)   or  shape (frames, 300) + expr (frames, S-300)
//   pose    (frames, J, 3) or (frames, 3)   axis-angle, [global, neck, jaw, eye, eye]
//   trans   (frames, 3)
//   eyelid  (frames, 2)   [left, right] in 0..1
// With no --coeff the coefficients are zeros, or small random values on --random
// (a seed) for a smoke test. Output: vertices (frames, V, 3), landmarks
// (frames, L, 3), faces (F, 3); --obj also writes the first frame as Wavefront.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/flame.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

// The value is present but may be empty when the flag is last (--random with no seed).
std::string flag_value(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], name) != 0) continue;
        if (index + 1 < argc && argv[index + 1][0] != '-') return argv[index + 1];
        return "";
    }
    return {};
}

bool has_flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

void copy_floats(const artifacts::Array* array, std::vector<float>& target, size_t offset,
                 size_t count) {
    if (!array) return;
    const size_t available = static_cast<size_t>(array->count());
    const size_t take = available < count ? available : count;
    for (size_t index = 0; index < take; ++index) target[offset + index] = array->f32()[index];
}

bool write_obj(const std::string& path, const std::vector<float>& vertices, int vertex_count,
               const std::vector<int64_t>& faces) {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    for (int vertex = 0; vertex < vertex_count; ++vertex)
        std::fprintf(file, "v %.6f %.6f %.6f\n", vertices[vertex * 3 + 0],
                     vertices[vertex * 3 + 1], vertices[vertex * 3 + 2]);
    for (size_t face = 0; face * 3 + 2 < faces.size(); ++face)
        std::fprintf(file, "f %ld %ld %ld\n", static_cast<long>(faces[face * 3 + 0]) + 1,
                     static_cast<long>(faces[face * 3 + 1]) + 1,
                     static_cast<long>(faces[face * 3 + 2]) + 1);
    std::fclose(file);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_path = option(argc, argv, "--model");
    const std::string coeff_path = option(argc, argv, "--coeff");
    const std::string out_path = option(argc, argv, "--out");
    const std::string obj_path = option(argc, argv, "--obj");
    if (model_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: flame_forward --model <flame.npz> --out <out.npz>\n"
                     "         [--coeff <coeff.npz>] [--frames N] [--random [SEED]] [--obj m.obj]\n");
        return 2;
    }

    flame::Model model;
    std::string error;
    if (!model.load(model_path, error)) {
        std::fprintf(stderr, "error: model: %s\n", error.c_str());
        return 1;
    }
    const int shapes = model.shape_count();
    const int joints = model.joint_count();
    const int vertices = model.vertex_count();

    artifacts::Archive coeff;
    const artifacts::Array* betas_a = nullptr;
    const artifacts::Array* shape_a = nullptr;
    const artifacts::Array* expr_a = nullptr;
    const artifacts::Array* pose_a = nullptr;
    const artifacts::Array* trans_a = nullptr;
    const artifacts::Array* eyelid_a = nullptr;
    if (!coeff_path.empty()) {
        if (!artifacts::load_npz(coeff_path, coeff, error)) {
            std::fprintf(stderr, "error: coeff: %s\n", error.c_str());
            return 1;
        }
        betas_a = coeff.find("betas");
        shape_a = coeff.find("shape");
        expr_a = coeff.find("expr");
        pose_a = coeff.find("pose");
        trans_a = coeff.find("trans");
        eyelid_a = coeff.find("eyelid");
    }

    // Frame count: every array is frame-major, so the largest first dimension wins.
    int frames = 0;
    const auto first_dim = [](const artifacts::Array* a) -> int {
        if (!a || a->shape.empty()) return 0;
        return a->shape.size() >= 2 ? static_cast<int>(a->shape[0]) : 1;
    };
    for (const artifacts::Array* a : {betas_a, shape_a, expr_a, pose_a, trans_a, eyelid_a})
        frames = std::max(frames, first_dim(a));
    if (frames == 0) {
        const std::string value = option(argc, argv, "--frames");
        frames = value.empty() ? 1 : std::max(1, std::atoi(value.c_str()));
    }

    std::vector<float> betas(static_cast<size_t>(frames) * shapes, 0.0f);
    std::vector<float> pose(static_cast<size_t>(frames) * joints * 3, 0.0f);
    std::vector<float> trans(static_cast<size_t>(frames) * 3, 0.0f);
    std::vector<float> eyelid(static_cast<size_t>(frames) * 2, 0.0f);
    bool has_trans = false;

    if (betas_a) {
        // Copy per frame with the array's own stride. The array may be narrower than the
        // model (SMIRK writes 350 = 300 shape + 50 expression; the native model takes 400 =
        // 300 + 100), and a flat linear copy would then read each frame at the wrong offset,
        // shifting the coefficient block for every frame after the first. Only the leading
        // min(width, shapes) values of each frame are taken; the rest stay zero.
        const int src_width = betas_a->shape.empty()
                                  ? shapes
                                  : static_cast<int>(betas_a->shape.back());
        const int src_frames =
            betas_a->shape.size() >= 2 ? static_cast<int>(betas_a->shape[0]) : 1;
        const int take = std::min(src_width, shapes);
        for (int frame = 0; frame < frames; ++frame) {
            const int source_frame = src_frames > 0 ? std::min(frame, src_frames - 1) : 0;
            const float* source = betas_a->f32() + static_cast<size_t>(source_frame) * src_width;
            float* target = betas.data() + static_cast<size_t>(frame) * shapes;
            for (int index = 0; index < take; ++index) target[index] = source[index];
        }
    } else if (shape_a || expr_a) {
        // Shapedirs are laid out [300 shape | expression]; place each block per frame.
        const size_t shape_width = shape_a ? static_cast<size_t>(shape_a->shape.back()) : 0;
        const size_t expr_width = expr_a ? static_cast<size_t>(expr_a->shape.back()) : 0;
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame) * shapes;
            for (size_t i = 0; i < shape_width && i < static_cast<size_t>(shapes); ++i)
                betas[base + i] = shape_a->f32()[static_cast<size_t>(frame) * shape_width + i];
            for (size_t i = 0; i < expr_width && shape_width + i < static_cast<size_t>(shapes); ++i)
                betas[base + shape_width + i] =
                    expr_a->f32()[static_cast<size_t>(frame) * expr_width + i];
        }
    }
    if (pose_a) {
        // (frames, joints, 3) fills every joint; (frames, 3) is the global joint only.
        const int per_frame = static_cast<int>(pose_a->count()) / (frames > 0 ? frames : 1);
        if (per_frame >= joints * 3) {
            copy_floats(pose_a, pose, 0, pose.size());
        } else {
            for (int frame = 0; frame < frames; ++frame)
                for (int axis = 0; axis < 3; ++axis)
                    pose[static_cast<size_t>(frame) * joints * 3 + axis] =
                        pose_a->f32()[static_cast<size_t>(frame) * 3 + axis];
        }
    }
    if (trans_a) {
        copy_floats(trans_a, trans, 0, trans.size());
        has_trans = true;
    }
    if (eyelid_a) copy_floats(eyelid_a, eyelid, 0, eyelid.size());

    if (!coeff_path.empty() && has_flag(argc, argv, "--random")) {
        // A coeff file and --random together are ambiguous; the file wins.
        std::fprintf(stderr, "note: --random ignored because --coeff was given\n");
    }
    if (coeff_path.empty() && has_flag(argc, argv, "--random")) {
        const std::string seed_text = flag_value(argc, argv, "--random");
        const unsigned seed = seed_text.empty() ? 0u : static_cast<unsigned>(std::atoi(seed_text.c_str()));
        std::mt19937 generator(seed);
        std::normal_distribution<float> beta_noise(0.0f, 0.4f);
        std::uniform_real_distribution<float> angle(-0.3f, 0.3f);
        std::uniform_real_distribution<float> lid(0.0f, 1.0f);
        for (float& value : betas) value = beta_noise(generator);
        for (float& value : pose) value = angle(generator);
        for (int frame = 0; frame < frames; ++frame) {
            eyelid[frame * 2 + 0] = lid(generator);
            eyelid[frame * 2 + 1] = lid(generator);
        }
    }

    std::vector<float> vertex_out;
    std::vector<float> landmark_out;
    if (!model.forward(betas.data(), pose.data(), has_trans ? trans.data() : nullptr,
                       eyelid.data(), frames, vertex_out, landmark_out, error)) {
        std::fprintf(stderr, "error: forward: %s\n", error.c_str());
        return 1;
    }

    artifacts::Archive out;
    artifacts::Array vertex_array =
        artifacts::Array::make_f32("vertices", {frames, vertices, 3});
    std::memcpy(vertex_array.bytes.data(), vertex_out.data(),
                vertex_out.size() * sizeof(float));
    out.add(std::move(vertex_array));

    artifacts::Array landmark_array =
        artifacts::Array::make_f32("landmarks", {frames, model.landmark_count(), 3});
    std::memcpy(landmark_array.bytes.data(), landmark_out.data(),
                landmark_out.size() * sizeof(float));
    out.add(std::move(landmark_array));

    artifacts::Array face_array =
        artifacts::Array::make_i64("faces", {model.face_count(), 3});
    std::memcpy(face_array.bytes.data(), model.face_indices().data(),
                model.face_indices().size() * sizeof(int64_t));
    out.add(std::move(face_array));

    if (!artifacts::save_npz(out_path, out, error)) {
        std::fprintf(stderr, "error: write: %s\n", error.c_str());
        return 1;
    }
    if (!obj_path.empty()) {
        std::vector<float> first(vertex_out.begin(), vertex_out.begin() + vertices * 3);
        if (!write_obj(obj_path, first, vertices, model.face_indices())) {
            std::fprintf(stderr, "error: could not write %s\n", obj_path.c_str());
            return 1;
        }
    }
    std::printf("frames=%d vertices=%d joints=%d shapes=%d landmarks=%d faces=%d\n", frames,
                vertices, joints, shapes, model.landmark_count(), model.face_count());
    return 0;
}
