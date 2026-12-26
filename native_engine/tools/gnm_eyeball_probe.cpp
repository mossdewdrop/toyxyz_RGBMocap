// Probe for the eyeball contact/intersection terms: evaluates both weighted
// terms on a deterministic pose, so the Python reference can be compared.
//
// usage: gnm_eyeball_probe --model <gnm_head.npz> --groups <vertex_groups dir>
//                           [--seed 3] [--zero] [--out params.npz]
// Prints JSON {"contact":..., "intersection":..., "total":...}.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/gnm.h"
#include "../src/gnm_eyeball.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool has_flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

// Deterministic standard normal sample, identical across standard libraries:
// raw mt19937 outputs mapped to 24-bit uniforms and Box-Muller.
double deterministic_normal(std::mt19937& generator) {
    double u1 = static_cast<double>(generator() >> 8) / 16777216.0;
    if (u1 < 1e-7) u1 = 1e-7;
    const double u2 = static_cast<double>(generator() >> 8) / 16777216.0;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_path = option(argc, argv, "--model");
    const std::string groups_dir = option(argc, argv, "--groups");
    const std::string out_path = option(argc, argv, "--out");
    if (model_path.empty() || groups_dir.empty()) {
        std::fprintf(stderr, "usage: gnm_eyeball_probe --model <gnm_head.npz> "
                             "--groups <vertex_groups dir> [--seed 3] [--zero] "
                             "[--out params.npz]\n");
        return 2;
    }
    const std::string seed_text = option(argc, argv, "--seed");
    const unsigned seed = seed_text.empty() ? 3u : static_cast<unsigned>(std::atoi(seed_text.c_str()));
    gnm::Model model;
    std::string error;
    if (!model.load(model_path, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const int I = model.identity_dim(), E = model.expression_dim(), J = model.joints();
    std::vector<float> identity(I, 0.0f), expression(E, 0.0f), rotations(J * 3, 0.0f),
        translation(3, 0.0f);
    if (!has_flag(argc, argv, "--zero")) {
        std::mt19937 generator(seed);
        for (int e = 0; e < E; ++e) expression[e] = 0.3f * deterministic_normal(generator);
        for (int k = 0; k < J * 3; ++k) rotations[k] = 0.05f * deterministic_normal(generator);
        translation[2] = 0.4f;
    }
    std::vector<float> vertices;
    if (!model.forward(identity.data(), expression.data(), rotations.data(),
                       translation.data(), vertices, error)) {
        std::fprintf(stderr, "error: forward: %s\n", error.c_str());
        return 1;
    }
    gnm::EyeballCollision eyeball;
    if (!eyeball.load(model, groups_dir)) {
        std::fprintf(stderr, "error: eyeball collision could not be built from %s\n",
                     groups_dir.c_str());
        return 1;
    }
    std::vector<double> positions(eyeball.subset().size() * 3, 0.0);
    for (size_t index = 0; index < eyeball.subset().size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            positions[index * 3 + axis] =
                vertices[static_cast<size_t>(eyeball.subset()[index]) * 3 + axis];
    const double total = eyeball.evaluate(positions, nullptr);
    // The class sums both weighted terms; report the total (the check compares
    // the same sum computed by both official terms).
    std::printf("{\"total\":%.9f,\"subset\":%zu}\n", total, eyeball.subset().size());
    if (!out_path.empty()) {
        artifacts::Archive archive;
        const auto add = [&](const char* name, const std::vector<float>& values) {
            artifacts::Array array = artifacts::Array::make_f32(
                name, {static_cast<int64_t>(values.size())});
            std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
            archive.add(std::move(array));
        };
        add("identity", identity);
        add("expression", expression);
        add("rotations", rotations);
        add("translation", translation);
        artifacts::Array all = artifacts::Array::make_f32(
            "vertices", {static_cast<int64_t>(vertices.size())});
        std::memcpy(all.bytes.data(), vertices.data(), vertices.size() * sizeof(float));
        archive.add(std::move(all));
        if (!artifacts::save_npz(out_path, archive, error)) {
            std::fprintf(stderr, "error: out: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
