// Synthetic regression probe for gnm::refine_landmarks.
//
// usage: gnm_refine_probe --model <gnm_head.npz> --meta <glr_meta.json>
//                          [--steps 200] [--image 384x480] [--identity] [--focal]
//                          [--groups <vertex_groups dir>]
//
// Builds ground-truth GNM parameters, projects the 729 GLR landmark vertices
// through the fitter camera (identity at the origin, focal = max(W,H),
// principal point at the image centre), perturbs them, refines, and prints the
// reprojection error before and after as JSON.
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
#include "../src/gnm_refine.h"
#include "../src/json.h"

using jsonlite::Value;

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

std::string read_text(const std::string& path) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) return {};
    std::string text;
    char buffer[4096];
    size_t got;
    while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) text.append(buffer, got);
    std::fclose(file);
    return text;
}

bool load_indices(const std::string& path, std::vector<int32_t>& out) {
    Value doc;
    std::string error;
    if (!Value::parse(read_text(path), doc, error)) return false;
    const Value* signatures = doc.find("signatures");
    const Value* tasks = signatures && !signatures->items().empty()
                             ? signatures->items()[0].find("tasks")
                             : nullptr;
    const Value* landmarks =
        tasks && !tasks->items().empty() ? tasks->items()[0].find("landmarks") : nullptr;
    const Value* indices = landmarks ? landmarks->find("landmark_indices") : nullptr;
    if (indices == nullptr) return false;
    for (const Value& item : indices->items())
        if (item.is_number()) out.push_back(static_cast<int32_t>(item.integer64()));
    return out.size() == 729;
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
    const std::string meta_path = option(argc, argv, "--meta");
    if (model_path.empty() || meta_path.empty()) {
        std::fprintf(stderr, "usage: gnm_refine_probe --model <gnm_head.npz> "
                             "--meta <glr_meta.json> [--steps 200] [--identity] [--focal]\n");
        return 2;
    }
    const std::string steps_text = option(argc, argv, "--steps");
    const int steps = steps_text.empty() ? 200 : std::atoi(steps_text.c_str());
    int width = 384, height = 480;
    const std::string image_text = option(argc, argv, "--image");
    if (!image_text.empty()) std::sscanf(image_text.c_str(), "%dx%d", &width, &height);

    gnm::Model model;
    std::string error;
    if (!model.load(model_path, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<int32_t> indices;
    if (!load_indices(meta_path, indices)) {
        std::fprintf(stderr, "error: cannot read landmark_indices from %s\n", meta_path.c_str());
        return 1;
    }
    const int I = model.identity_dim(), E = model.expression_dim(), J = model.joints();
    std::mt19937 generator(7);
    std::vector<float> identity(I, 0.0f), expression(E, 0.0f), rotations(J * 3, 0.0f),
        translation(3, 0.0f);
    // A gentle non-trivial ground truth: small expression, small rotations, face
    // at 0.4 m in front of the camera.
    const std::string gt_expr_text = option(argc, argv, "--gt-expr");
    const double gt_expr = gt_expr_text.empty() ? 0.25 : std::atof(gt_expr_text.c_str());
    for (int e = 0; e < E; ++e) expression[e] = static_cast<float>(gt_expr * deterministic_normal(generator));
    for (int k = 0; k < J * 3; ++k) rotations[k] = static_cast<float>(0.05 * deterministic_normal(generator));
    translation[0] = 0.01f;
    translation[1] = -0.01f;
    translation[2] = 0.4f;
    const double focal = std::max(width, height);
    const double cx = width * 0.5, cy = height * 0.5;
    std::vector<float> vertices;
    if (!model.forward(identity.data(), expression.data(), rotations.data(),
                       translation.data(), vertices, error)) {
        std::fprintf(stderr, "error: forward: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> targets(729 * 2);
    for (int l = 0; l < 729; ++l) {
        const int vertex = indices[l];
        const double x = vertices[vertex * 3 + 0];
        const double y = vertices[vertex * 3 + 1];
        const double z = vertices[vertex * 3 + 2];
        targets[l * 2 + 0] = static_cast<float>(focal * x / z + cx);
        targets[l * 2 + 1] = static_cast<float>(focal * y / z + cy);
    }
    // Perturbed start: the GMR estimate's noise level.
    std::vector<double> identity_d(identity.begin(), identity.end());
    std::vector<double> expression_d(expression.begin(), expression.end());
    std::vector<double> rotations_d(rotations.begin(), rotations.end());
    std::vector<double> translation_d(translation.begin(), translation.end());
    if (has_flag(argc, argv, "--identity")) identity_d.assign(I, 0.3);
    for (int e = 0; e < E; ++e) expression_d[e] += 0.15 * deterministic_normal(generator);
    for (int k = 0; k < J * 3; ++k) rotations_d[k] += 0.02 * deterministic_normal(generator);
    translation_d[0] += 0.004;
    translation_d[1] -= 0.004;
    translation_d[2] += 0.02;
    double focal_value = focal;
    if (has_flag(argc, argv, "--focal")) focal_value = focal * 0.85;

    const auto reprojection_error = [&](const std::vector<double>& ident,
                                        const std::vector<double>& expr,
                                        const std::vector<double>& rot,
                                        const std::vector<double>& trans, double f_used) {
        std::vector<float> id_f(ident.begin(), ident.end());
        std::vector<float> ex_f(expr.begin(), expr.end());
        std::vector<float> ro_f(rot.begin(), rot.end());
        std::vector<float> tr_f(trans.begin(), trans.end());
        std::vector<float> v;
        std::string why;
        model.forward(id_f.data(), ex_f.data(), ro_f.data(), tr_f.data(), v, why);
        double sum = 0.0;
        for (int l = 0; l < 729; ++l) {
            const int vertex = indices[l];
            const double px = f_used * v[vertex * 3 + 0] / v[vertex * 3 + 2] + cx;
            const double py = f_used * v[vertex * 3 + 1] / v[vertex * 3 + 2] + cy;
            const double dx = px - targets[l * 2 + 0];
            const double dy = py - targets[l * 2 + 1];
            sum += std::sqrt(dx * dx + dy * dy);
        }
        return sum / 729.0;
    };

    const double before = reprojection_error(identity_d, expression_d, rotations_d,
                                             translation_d, focal_value);
    gnm::RefineOptions refine;
    refine.model = &model;
    refine.landmark_indices = indices;
    refine.targets = targets.data();
    refine.weights = nullptr;
    refine.count = 729;
    refine.image_width = width;
    refine.image_height = height;
    refine.steps = steps;
    refine.optimize_identity = has_flag(argc, argv, "--identity");
    refine.optimize_focal = has_flag(argc, argv, "--focal");
    const std::string groups_dir = option(argc, argv, "--groups");
    if (!groups_dir.empty()) refine.vertex_groups_dir = groups_dir;
    if (!gnm::refine_landmarks(refine, identity_d.data(), expression_d.data(),
                               rotations_d.data(), translation_d.data(), &focal_value,
                               error)) {
        std::fprintf(stderr, "error: refine: %s\n", error.c_str());
        return 1;
    }
    const double after = reprojection_error(identity_d, expression_d, rotations_d,
                                            translation_d, focal_value);
    std::printf("{\"steps\":%d,\"before\":%.6f,\"after\":%.6f,\"focal\":%.4f}\n", steps,
                before, after, focal_value);
    return 0;
}
