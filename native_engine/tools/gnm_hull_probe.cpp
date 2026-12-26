// Probe for the teeth / tongue convex-hull intersection terms: evaluates the
// weighted terms on a deterministic pose so the Python reference can be
// compared. `--check-grad` compares the analytic vertex gradient against
// central differences along a random direction.
//
// usage: gnm_hull_probe --model <gnm_head.npz> --groups <vertex_groups dir>
//                       [--seed 3] [--expr-scale 0.3] [--zero] [--pose file.npz]
//                       [--out params.npz] [--check-grad]
// Prints JSON {"total":..., "subset":...}.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/gnm.h"
#include "../src/gnm_convex_hull.h"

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
    const std::string pose_path = option(argc, argv, "--pose");
    if (model_path.empty() || groups_dir.empty()) {
        std::fprintf(stderr, "usage: gnm_hull_probe --model <gnm_head.npz> "
                             "--groups <vertex_groups dir> [--seed 3] [--zero] "
                             "[--out params.npz] [--check-grad]\n");
        return 2;
    }
    const std::string seed_text = option(argc, argv, "--seed");
    const unsigned seed = seed_text.empty()
                              ? 3u
                              : static_cast<unsigned>(std::atoi(seed_text.c_str()));
    const std::string expr_scale_text = option(argc, argv, "--expr-scale");
    const float expr_scale =
        expr_scale_text.empty() ? 0.3f : static_cast<float>(std::atof(expr_scale_text.c_str()));
    gnm::Model model;
    std::string error;
    if (!model.load(model_path, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const int I = model.identity_dim(), E = model.expression_dim(), J = model.joints();
    std::vector<float> identity(I, 0.0f), expression(E, 0.0f), rotations(J * 3, 0.0f),
        translation(3, 0.0f);
    if (!pose_path.empty()) {
        artifacts::Archive pose_archive;
        if (!artifacts::load_npz(pose_path, pose_archive, error)) {
            std::fprintf(stderr, "error: pose: %s\n", error.c_str());
            return 1;
        }
        const auto copy = [&](const char* name, std::vector<float>& target) {
            const artifacts::Array* array = pose_archive.find(name);
            if (array == nullptr || array->dtype != artifacts::Dtype::F32 ||
                array->count() != static_cast<int64_t>(target.size()))
                return false;
            std::memcpy(target.data(), array->f32(), target.size() * sizeof(float));
            return true;
        };
        if (!copy("identity", identity) || !copy("expression", expression) ||
            !copy("rotations", rotations) || !copy("translation", translation)) {
            std::fprintf(stderr, "error: pose arrays malformed\n");
            return 1;
        }
    } else if (!has_flag(argc, argv, "--zero")) {
        std::mt19937 generator(seed);
        for (int e = 0; e < E; ++e) expression[e] = expr_scale * deterministic_normal(generator);
        for (int k = 0; k < J * 3; ++k) rotations[k] = 0.05f * deterministic_normal(generator);
        translation[2] = 0.4f;
    }
    std::vector<float> vertices;
    if (!model.forward(identity.data(), expression.data(), rotations.data(),
                       translation.data(), vertices, error)) {
        std::fprintf(stderr, "error: forward: %s\n", error.c_str());
        return 1;
    }
    gnm::ConvexHullIntersection hull;
    if (!hull.load(model, groups_dir)) {
        std::fprintf(stderr, "error: convex hull could not be built from %s\n",
                     groups_dir.c_str());
        return 1;
    }
    std::vector<double> positions(hull.subset().size() * 3, 0.0);
    for (size_t index = 0; index < hull.subset().size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            positions[index * 3 + axis] =
                vertices[static_cast<size_t>(hull.subset()[index]) * 3 + axis];
    const double total = hull.evaluate(positions, nullptr);
    double gradient_check = 0.0;
    if (has_flag(argc, argv, "--check-grad")) {
        std::vector<double> grad(positions.size(), 0.0);
        hull.evaluate(positions, &grad);
        std::mt19937 generator(seed + 101u);
        std::vector<double> direction(positions.size());
        for (double& value : direction) value = deterministic_normal(generator);
        double dot_grad = 0.0;
        for (size_t index = 0; index < grad.size(); ++index)
            dot_grad += grad[index] * direction[index];
        const double step = 1e-6;
        std::vector<double> plus = positions, minus = positions;
        for (size_t index = 0; index < positions.size(); ++index) {
            plus[index] += step * direction[index];
            minus[index] -= step * direction[index];
        }
        const double finite = (hull.evaluate(plus, nullptr) - hull.evaluate(minus, nullptr)) /
                              (2.0 * step);
        gradient_check = std::fabs(dot_grad - finite) /
                         std::max(1.0, std::fabs(finite));
        std::fprintf(stderr, "gradient check: analytic %.6e finite %.6e rel %.3e\n",
                     dot_grad, finite, gradient_check);
    }
    std::printf("{\"total\":%.9f,\"subset\":%zu,\"gradient_check\":%.6e}\n", total,
                hull.subset().size(), gradient_check);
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
