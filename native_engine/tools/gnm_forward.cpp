// Run the native GNM Head model for externally supplied coefficients.
//
// usage: gnm_forward --model <gnm_head.npz> --out <out.npz>
//          [--coeff <coeff.npz>] [--frames N] [--random [SEED]] [--obj <mesh.obj>]
//
// The model is the published `.npz` (`gnm_head.npz` or `gnm_openxr_head.npz`).
// Coefficients come from a separate `.npz`, every array optional and defaulting
// to zeros, frame-major:
//   identity     (frames, I)        or (I,)
//   expression   (frames, E)        or (E,)
//   rotations    (frames, J, 3)     or (frames, 3) or (J, 3): axis-angle radians
//   translation  (frames, 3)        or (3,)
// Output: vertices (frames, V, 3), faces (F, 3), plus `identity`/`expression`
// echo arrays are not written. `--obj` writes the first frame as Wavefront.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/gnm.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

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

// (frames, width) or (width,): every frame gets the same row when only one is given.
void per_frame(const artifacts::Array* array, int frames, int width, std::vector<float>& out,
               bool& present) {
    out.assign(static_cast<size_t>(frames) * width, 0.0f);
    present = false;
    if (!array) return;
    present = true;
    const int count = static_cast<int>(array->count());
    if (count == width) {
        for (int frame = 0; frame < frames; ++frame)
            std::memcpy(out.data() + static_cast<size_t>(frame) * width, array->f32(),
                        static_cast<size_t>(width) * sizeof(float));
        return;
    }
    const int rows = width > 0 ? count / width : 0;
    for (int frame = 0; frame < frames; ++frame) {
        const int source = rows > 0 ? std::min(frame, rows - 1) : 0;
        const size_t take = static_cast<size_t>(std::min(width, count - source * width));
        std::memcpy(out.data() + static_cast<size_t>(frame) * width,
                    array->f32() + static_cast<size_t>(source) * width,
                    take * sizeof(float));
    }
}

bool write_obj(const std::string& path, const std::vector<float>& vertices, int vertex_count,
               const std::vector<int32_t>& faces) {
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
                     "usage: gnm_forward --model <gnm_head.npz> --out <out.npz>\n"
                     "         [--coeff <coeff.npz>] [--frames N] [--random [SEED]] [--obj m.obj]\n");
        return 2;
    }

    gnm::Model model;
    std::string error;
    if (!model.load(model_path, error)) {
        std::fprintf(stderr, "error: model: %s\n", error.c_str());
        return 1;
    }
    const int vertices = model.vertices();
    const int joints = model.joints();
    const int identities = model.identity_dim();
    const int expressions = model.expression_dim();

    artifacts::Archive coeff;
    const artifacts::Array* identity_a = nullptr;
    const artifacts::Array* expression_a = nullptr;
    const artifacts::Array* rotation_a = nullptr;
    const artifacts::Array* translation_a = nullptr;
    if (!coeff_path.empty()) {
        if (!artifacts::load_npz(coeff_path, coeff, error)) {
            std::fprintf(stderr, "error: coeff: %s\n", error.c_str());
            return 1;
        }
        identity_a = coeff.find("identity");
        expression_a = coeff.find("expression");
        rotation_a = coeff.find("rotations");
        translation_a = coeff.find("translation");
    }

    int frames = 0;
    const auto first_dim = [](const artifacts::Array* array, int width) -> int {
        if (!array) return 0;
        if (array->count() == width) return 1;
        return width > 0 ? static_cast<int>(array->count() / width) : 0;
    };
    for (const auto& pair : {std::pair<const artifacts::Array*, int>{identity_a, identities},
                             {expression_a, expressions}, {rotation_a, joints * 3},
                             {translation_a, 3}})
        frames = std::max(frames, first_dim(pair.first, pair.second));
    if (frames == 0) {
        const std::string value = option(argc, argv, "--frames");
        frames = value.empty() ? 1 : std::max(1, std::atoi(value.c_str()));
    }

    std::vector<float> identity, expression, rotations, translation;
    bool has_identity = false, has_expression = false, has_rotations = false,
         has_translation = false;
    per_frame(identity_a, frames, identities, identity, has_identity);
    per_frame(expression_a, frames, expressions, expression, has_expression);
    per_frame(rotation_a, frames, joints * 3, rotations, has_rotations);
    per_frame(translation_a, frames, 3, translation, has_translation);

    if (coeff_path.empty() && has_flag(argc, argv, "--random")) {
        const std::string seed_text = flag_value(argc, argv, "--random");
        const unsigned seed =
            seed_text.empty() ? 0u : static_cast<unsigned>(std::atoi(seed_text.c_str()));
        std::mt19937 generator(seed);
        std::normal_distribution<float> identity_noise(0.0f, 0.5f);
        std::normal_distribution<float> expression_noise(0.0f, 0.5f);
        std::normal_distribution<float> angle(0.0f, 0.1f);
        for (float& value : identity) value = identity_noise(generator);
        for (float& value : expression) value = expression_noise(generator);
        for (float& value : rotations) value = angle(generator);
        for (float& value : translation) value = 0.01f * angle(generator) * 10.0f;
        has_identity = has_expression = has_rotations = has_translation = true;
    }

    std::vector<float> vertex_out(static_cast<size_t>(frames) * vertices * 3, 0.0f);
    for (int frame = 0; frame < frames; ++frame) {
        std::vector<float> single;
        if (!model.forward(has_identity ? identity.data() + static_cast<size_t>(frame) * identities
                                        : nullptr,
                           has_expression
                               ? expression.data() + static_cast<size_t>(frame) * expressions
                               : nullptr,
                           has_rotations
                               ? rotations.data() + static_cast<size_t>(frame) * joints * 3
                               : nullptr,
                           has_translation
                               ? translation.data() + static_cast<size_t>(frame) * 3
                               : nullptr,
                           single, error)) {
            std::fprintf(stderr, "error: forward: %s\n", error.c_str());
            return 1;
        }
        std::memcpy(vertex_out.data() + static_cast<size_t>(frame) * vertices * 3,
                    single.data(), single.size() * sizeof(float));
    }

    artifacts::Archive out;
    artifacts::Array vertex_array =
        artifacts::Array::make_f32("vertices", {frames, vertices, 3});
    std::memcpy(vertex_array.bytes.data(), vertex_out.data(),
                vertex_out.size() * sizeof(float));
    out.add(std::move(vertex_array));
    artifacts::Array face_array = artifacts::Array::make_i64("faces", {model.face_count(), 3});
    {
        int64_t* target = reinterpret_cast<int64_t*>(face_array.bytes.data());
        for (size_t index = 0; index < model.triangles().size(); ++index)
            target[index] = model.triangles()[index];
    }
    out.add(std::move(face_array));
    if (!artifacts::save_npz(out_path, out, error)) {
        std::fprintf(stderr, "error: out: %s\n", error.c_str());
        return 1;
    }
    if (!obj_path.empty() &&
        !write_obj(obj_path, vertex_out, vertices, model.triangles())) {
        std::fprintf(stderr, "error: could not write %s\n", obj_path.c_str());
        return 1;
    }
    return 0;
}
