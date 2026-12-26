// Synthetic regression probe for gnm::refine_temporal.
//
// usage: gnm_temporal_probe --model <gnm_head.npz> --meta <glr_meta.json>
//                            [--frames 8] [--steps 200] [--chunk 65] [--overlap 1]
//                            [--groups <vertex_groups dir>] [--no-anatomical]
//                            [--calibration]
//
// Without --calibration: builds a smooth ground-truth sequence (expressions on
// a sinusoid, small head motion), projects the 729 GLR landmark vertices per
// frame, adds independent per-frame parameter noise, runs the chunked temporal
// fit, and prints the landmark reprojection error and the expression velocity /
// acceleration magnitudes before and after as JSON.
// With --calibration: adds a nonzero ground-truth identity, perturbs the start
// identity and runs the joint keyframe calibration; prints the reprojection
// error and the identity error before and after.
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

double mean_abs_difference(const std::vector<double>& values, int frames, int dim, int order) {
    if (frames <= order) return 0.0;
    double sum = 0.0;
    size_t count = 0;
    for (int t = 0; t + order < frames; ++t) {
        for (int d = 0; d < dim; ++d) {
            double value = 0.0;
            for (int k = 0; k <= order; ++k) {
                const double sign = (order == 1) ? (k == 1 ? 1.0 : -1.0)
                                                 : (k == 1 ? -2.0 : 1.0);
                value += sign * values[static_cast<size_t>(t + k) * dim + d];
            }
            sum += std::fabs(value);
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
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
        std::fprintf(stderr, "usage: gnm_temporal_probe --model <gnm_head.npz> "
                             "--meta <glr_meta.json> [--frames 8] [--steps 200] "
                             "[--chunk 65] [--overlap 1] [--groups dir]\n");
        return 2;
    }
    const std::string frames_text = option(argc, argv, "--frames");
    const int frames = frames_text.empty() ? 8 : std::atoi(frames_text.c_str());
    const std::string steps_text = option(argc, argv, "--steps");
    const int steps = steps_text.empty() ? 200 : std::atoi(steps_text.c_str());
    const std::string chunk_text = option(argc, argv, "--chunk");
    const int chunk = chunk_text.empty() ? 65 : std::atoi(chunk_text.c_str());
    const std::string overlap_text = option(argc, argv, "--overlap");
    const int overlap = overlap_text.empty() ? 1 : std::atoi(overlap_text.c_str());
    const int width = 384, height = 480;
    const double focal = std::max(width, height);
    const double cx = width * 0.5, cy = height * 0.5;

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
    const int R = J * 3;
    const double kPi = 3.14159265358979323846;
    std::mt19937 generator(11);
    std::vector<double> amplitude(E);
    for (int e = 0; e < E; ++e) amplitude[e] = deterministic_normal(generator);
    std::vector<double> identity(I, 0.0);
    const bool calibration = has_flag(argc, argv, "--calibration");
    std::vector<double> start_identity = identity;
    if (calibration) {
        for (int i = 0; i < I; ++i) identity[static_cast<size_t>(i)] = 0.3 * deterministic_normal(generator);
        start_identity = identity;
        for (int i = 0; i < I; ++i)
            start_identity[static_cast<size_t>(i)] += 0.2 * deterministic_normal(generator);
    }

    std::vector<double> expression(static_cast<size_t>(frames) * E);
    std::vector<double> rotations(static_cast<size_t>(frames) * R);
    std::vector<double> translation(static_cast<size_t>(frames) * 3);
    std::vector<float> targets(static_cast<size_t>(frames) * 729 * 2);
    for (int t = 0; t < frames; ++t) {
        for (int e = 0; e < E; ++e)
            expression[static_cast<size_t>(t) * E + e] =
                0.35 * std::cos(0.5 * t + 0.02 * e) * amplitude[e] / 3.0;
        for (int k = 0; k < R; ++k)
            rotations[static_cast<size_t>(t) * R + k] = 0.04 * std::sin(0.4 * t + 0.3 * k);
        translation[static_cast<size_t>(t) * 3 + 0] = 0.01 + 0.005 * std::sin(0.3 * t);
        translation[static_cast<size_t>(t) * 3 + 1] = -0.01;
        translation[static_cast<size_t>(t) * 3 + 2] = 0.4 + 0.01 * std::cos(0.25 * t);
        std::vector<float> id_f(identity.begin(), identity.end());
        std::vector<float> ex_f(expression.begin() + static_cast<size_t>(t) * E,
                                expression.begin() + static_cast<size_t>(t + 1) * E);
        std::vector<float> ro_f(rotations.begin() + static_cast<size_t>(t) * R,
                                rotations.begin() + static_cast<size_t>(t + 1) * R);
        std::vector<float> tr_f(translation.begin() + static_cast<size_t>(t) * 3,
                                translation.begin() + static_cast<size_t>(t + 1) * 3);
        std::vector<float> vertices;
        if (!model.forward(id_f.data(), ex_f.data(), ro_f.data(), tr_f.data(), vertices,
                           error)) {
            std::fprintf(stderr, "error: forward: %s\n", error.c_str());
            return 1;
        }
        for (int l = 0; l < 729; ++l) {
            const int vertex = indices[static_cast<size_t>(l)];
            const double x = vertices[static_cast<size_t>(vertex) * 3 + 0];
            const double y = vertices[static_cast<size_t>(vertex) * 3 + 1];
            const double z = vertices[static_cast<size_t>(vertex) * 3 + 2];
            targets[(static_cast<size_t>(t) * 729 + l) * 2 + 0] =
                static_cast<float>(focal * x / z + cx);
            targets[(static_cast<size_t>(t) * 729 + l) * 2 + 1] =
                static_cast<float>(focal * y / z + cy);
        }
    }
    // Independent per-frame parameter noise on the start.
    for (int t = 0; t < frames; ++t) {
        for (int e = 0; e < E; ++e)
            expression[static_cast<size_t>(t) * E + e] += 0.15 * deterministic_normal(generator);
        for (int k = 0; k < R; ++k)
            rotations[static_cast<size_t>(t) * R + k] += 0.02 * deterministic_normal(generator);
        for (int k = 0; k < 3; ++k)
            translation[static_cast<size_t>(t) * 3 + k] += 0.004 * deterministic_normal(generator);
    }
    const auto reprojection = [&](const std::vector<double>& id_used,
                                  const std::vector<double>& expr,
                                  const std::vector<double>& rot,
                                  const std::vector<double>& trans) {
        double sum = 0.0;
        for (int t = 0; t < frames; ++t) {
            std::vector<float> id_f(id_used.begin(), id_used.end());
            std::vector<float> ex_f(expr.begin() + static_cast<size_t>(t) * E,
                                    expr.begin() + static_cast<size_t>(t + 1) * E);
            std::vector<float> ro_f(rot.begin() + static_cast<size_t>(t) * R,
                                    rot.begin() + static_cast<size_t>(t + 1) * R);
            std::vector<float> tr_f(trans.begin() + static_cast<size_t>(t) * 3,
                                    trans.begin() + static_cast<size_t>(t + 1) * 3);
            std::vector<float> vertices;
            std::string why;
            model.forward(id_f.data(), ex_f.data(), ro_f.data(), tr_f.data(), vertices, why);
            for (int l = 0; l < 729; ++l) {
                const int vertex = indices[static_cast<size_t>(l)];
                const double x = vertices[static_cast<size_t>(vertex) * 3 + 0];
                const double y = vertices[static_cast<size_t>(vertex) * 3 + 1];
                const double z = vertices[static_cast<size_t>(vertex) * 3 + 2];
                const double px = focal * x / z + cx;
                const double py = focal * y / z + cy;
                const double dx =
                    px - targets[(static_cast<size_t>(t) * 729 + l) * 2 + 0];
                const double dy =
                    py - targets[(static_cast<size_t>(t) * 729 + l) * 2 + 1];
                sum += std::sqrt(dx * dx + dy * dy);
            }
        }
        return sum / (729.0 * frames);
    };
    if (calibration) {
        const double before = reprojection(start_identity, expression, rotations, translation);
        double id_before = 0.0;
        for (int i = 0; i < I; ++i)
            id_before += std::fabs(start_identity[static_cast<size_t>(i)] -
                                   identity[static_cast<size_t>(i)]);
        id_before /= I;
        gnm::CalibrationOptions co;
        co.model = &model;
        co.landmark_indices = indices;
        co.targets = targets.data();
        co.weights = nullptr;
        co.valid = nullptr;
        co.count = 729;
        co.frames = frames;
        co.image_width = width;
        co.image_height = height;
        co.focal = focal;
        co.identity = start_identity.data();
        co.expression = expression.data();
        co.rotations = rotations.data();
        co.translation = translation.data();
        co.steps = steps;
        const std::string expr_prior_text = option(argc, argv, "--expr-prior");
        if (!expr_prior_text.empty())
            co.expression_prior = std::atof(expr_prior_text.c_str());
        const std::string cal_groups = option(argc, argv, "--groups");
        if (!cal_groups.empty()) co.vertex_groups_dir = cal_groups;
        if (has_flag(argc, argv, "--no-anatomical")) co.anatomical = false;
        if (!gnm::refine_calibration(co, error)) {
            std::fprintf(stderr, "error: calibration: %s\n", error.c_str());
            return 1;
        }
        const double after = reprojection(start_identity, expression, rotations, translation);
        double id_after = 0.0;
        for (int i = 0; i < I; ++i)
            id_after += std::fabs(start_identity[static_cast<size_t>(i)] -
                                  identity[static_cast<size_t>(i)]);
        id_after /= I;
        std::printf(
            "{\"frames\":%d,\"steps\":%d,\"before\":%.4f,\"after\":%.4f,"
            "\"identity_before\":%.6f,\"identity_after\":%.6f}\n",
            frames, steps, before, after, id_before, id_after);
        return 0;
    }

    // Expression Gram matrix (B^T B) from the model accessors.
    const int vertices_count = model.vertices();
    const int components = vertices_count * 3;
    std::vector<double> gram(static_cast<size_t>(E) * E, 0.0);
    for (int a = 0; a < E; ++a) {
        std::vector<double> va(static_cast<size_t>(components));
        for (int v = 0; v < vertices_count; ++v) {
            const double* d = model.expression_delta(a, v);
            va[static_cast<size_t>(v) * 3 + 0] = d[0];
            va[static_cast<size_t>(v) * 3 + 1] = d[1];
            va[static_cast<size_t>(v) * 3 + 2] = d[2];
        }
        for (int b = a; b < E; ++b) {
            double sum = 0.0;
            for (int v = 0; v < vertices_count; ++v) {
                const double* d = model.expression_delta(b, v);
                sum += va[static_cast<size_t>(v) * 3 + 0] * d[0] +
                       va[static_cast<size_t>(v) * 3 + 1] * d[1] +
                       va[static_cast<size_t>(v) * 3 + 2] * d[2];
            }
            gram[static_cast<size_t>(a) * E + b] = sum;
            gram[static_cast<size_t>(b) * E + a] = sum;
        }
    }
    const double before = reprojection(identity, expression, rotations, translation);
    const std::vector<double> expr_before = expression;
    const std::vector<double> trans_before = translation;
    gnm::TemporalOptions options;
    options.model = &model;
    options.landmark_indices = indices;
    options.targets = targets.data();
    options.weights = nullptr;
    options.valid = nullptr;
    options.count = 729;
    options.frames = frames;
    options.image_width = width;
    options.image_height = height;
    options.focal = focal;
    options.identity = identity.data();
    options.expression = expression.data();
    options.rotations = rotations.data();
    options.translation = translation.data();
    options.expression_gram = gram.data();
    options.expression_components = components;
    options.chunk_size = chunk;
    options.overlap = overlap;
    options.steps_per_chunk = steps;
    const std::string groups = option(argc, argv, "--groups");
    if (!groups.empty()) options.vertex_groups_dir = groups;
    if (has_flag(argc, argv, "--no-anatomical")) options.anatomical = false;
    double reported_terms[4] = {0.0, 0.0, 0.0, 0.0};
    const std::string terms_path = option(argc, argv, "--terms-out");
    const std::vector<double> expression_initial = expression;
    const std::vector<double> rotations_initial = rotations;
    const std::vector<double> translation_initial = translation;
    options.reported_temporal_terms = reported_terms;
    if (!gnm::refine_temporal(options, error)) {
        std::fprintf(stderr, "error: temporal: %s\n", error.c_str());
        return 1;
    }
    if (!terms_path.empty()) {
        artifacts::Archive archive;
        const auto add = [&](const char* name, const std::vector<double>& values) {
            artifacts::Array array = artifacts::Array::make_f32(
                name, {static_cast<int64_t>(values.size())});
            for (size_t index = 0; index < values.size(); ++index)
                array.f32()[index] = static_cast<float>(values[index]);
            archive.add(std::move(array));
        };
        add("expression", expression_initial);
        add("rotations", rotations_initial);
        add("translation", translation_initial);
        std::string save_error;
        if (!artifacts::save_npz(terms_path, archive, save_error)) {
            std::fprintf(stderr, "error: terms-out: %s\n", save_error.c_str());
            return 1;
        }
    }
    const double after = reprojection(identity, expression, rotations, translation);
    std::printf(
        "{\"frames\":%d,\"chunk\":%d,\"before\":%.4f,\"after\":%.4f,"
        "\"velocity_before\":%.6f,\"velocity_after\":%.6f,"
        "\"accel_before\":%.6f,\"accel_after\":%.6f,"
        "\"trans_velocity_before\":%.6f,\"trans_velocity_after\":%.6f,"
        "\"temporal_terms\":[%.9e,%.9e,%.9e,%.9e]}\n",
        frames, chunk, before, after, mean_abs_difference(expr_before, frames, E, 1),
        mean_abs_difference(expression, frames, E, 1),
        mean_abs_difference(expr_before, frames, E, 2),
        mean_abs_difference(expression, frames, E, 2),
        mean_abs_difference(trans_before, frames, 3, 1),
        mean_abs_difference(translation, frames, 3, 1), reported_terms[0],
        reported_terms[1], reported_terms[2], reported_terms[3]);
    return 0;
}
