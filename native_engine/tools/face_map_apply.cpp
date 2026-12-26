// Apply the fitted ARKit-52 <-> FLAME map.
//
// usage: face_map_apply --map arkit_flame_map.npz --direction arkit_to_flame \
//            --arkit face_arkit.json|face_track.json --out flame_coeff.npz [--shape coeff.npz]
//        face_map_apply --map arkit_flame_map.npz --direction flame_to_arkit \
//            --coeff flame_coeff.npz --out face_arkit.json [--fps 30]
//
// The map is an affine ridge fit (tools/face_map_fit.py). `arkit_to_flame` turns the 52
// ARKit weights into the 55 FLAME head controls the native forward consumes — the 50
// expression betas (betas cols 300:350), the jaw rotation (pose rows 6:9) and the two lids —
// so ARKit data can drive the FLAME head. `flame_to_arkit` is the reverse, so a FLAME
// capture can drive an ARKit rig. The mapped controls are clamped to a physically sane range
// (expression betas to +-4, the jaw rotation vector to |jaw|<=0.6, the lids to 0..1) and
// smoothed over time (a centred Gaussian, --sigma, default 1.5) before they drive the head.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_arkit.h"
#include "../src/json.h"

using jsonlite::Value;

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::string read_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

double number_at(const artifacts::Array* array, size_t index) {
    switch (array->dtype) {
        case artifacts::Dtype::F64: return array->f64()[index];
        case artifacts::Dtype::I64: return static_cast<double>(array->i64()[index]);
        case artifacts::Dtype::I32: return static_cast<double>(array->i32()[index]);
        default: return array->f32()[index];
    }
}

// Affine apply: out[row,k] = sum_i in[row,i] * w[i,k] + b[k]. `in_width` and `out_width`
// come from the map's arrays, so a differently-sized fit still applies.
std::vector<double> affine(const std::vector<double>& in, size_t rows, size_t in_width,
                           const std::vector<double>& w, const std::vector<double>& b,
                           size_t out_width) {
    std::vector<double> out(rows * out_width, 0.0);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t k = 0; k < out_width; ++k) {
            double sum = k < b.size() ? b[k] : 0.0;
            for (size_t i = 0; i < in_width; ++i) sum += in[row * in_width + i] * w[i * out_width + k];
            out[row * out_width + k] = sum;
        }
    }
    return out;
}

// Read the ARKit weight block from either face_arkit.json (names/weights at the top) or
// face_track.json (under "arkit"). Returns names and a frames x names.size() matrix.
bool read_arkit(const std::string& path, std::vector<std::string>& names,
                std::vector<double>& weights, size_t& frames, std::string& error) {
    const std::string text = read_text(path);
    Value document;
    if (text.empty() || !Value::parse(text, document, error)) return false;
    const Value* block = document.find("arkit");
    const Value* holder = block != nullptr ? block : &document;
    const Value* name_list = holder->find("names");
    const Value* rows = holder->find("weights");
    if (name_list == nullptr || rows == nullptr) {
        error = "no arkit names/weights in " + path;
        return false;
    }
    for (const Value& name : name_list->items())
        if (name.is_string()) names.push_back(name.text());
    frames = rows->items().size();
    weights.assign(frames * names.size(), 0.0);
    for (size_t frame = 0; frame < frames; ++frame) {
        const Value& row = rows->items()[frame];
        if (!row.is_array()) continue;
        const size_t count = std::min(row.items().size(), names.size());
        for (size_t slot = 0; slot < count; ++slot)
            weights[frame * names.size() + slot] = row.items()[slot].number();
    }
    return true;
}

// Centred Gaussian over a (frames x width) block, edges replicated. Takes the per-frame noise
// out of the mapped controls before they drive the head — the same smoothing the SMIRK
// coefficients already get in face_track, so the ARKit-driven head matches it.
void smooth_gaussian(std::vector<float>& data, size_t frames, size_t width, double sigma) {
    if (sigma <= 0.0 || frames < 2 || width == 0) return;
    const int radius = static_cast<int>(std::ceil(3.0 * sigma));
    std::vector<double> kernel(static_cast<size_t>(2 * radius + 1));
    double total = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double v = std::exp(-0.5 * (i / sigma) * (i / sigma));
        kernel[static_cast<size_t>(i + radius)] = v;
        total += v;
    }
    for (double& k : kernel) k /= total;
    std::vector<float> out(data.size());
    for (size_t w = 0; w < width; ++w) {
        for (size_t f = 0; f < frames; ++f) {
            double acc = 0.0;
            for (int i = -radius; i <= radius; ++i) {
                long fi = static_cast<long>(f) + i;
                if (fi < 0) fi = 0;
                if (fi >= static_cast<long>(frames)) fi = static_cast<long>(frames) - 1;
                acc += kernel[static_cast<size_t>(i + radius)] *
                       data[static_cast<size_t>(fi) * width + w];
            }
            out[f * width + w] = static_cast<float>(acc);
        }
    }
    data.swap(out);
}

// The jaw is a rotation vector: cap its magnitude so a mapped outlier cannot fling the mouth
// open past what a jaw physically can.
void clamp_jaw(float* v) {
    const double norm = std::sqrt(static_cast<double>(v[0]) * v[0] +
                                  static_cast<double>(v[1]) * v[1] +
                                  static_cast<double>(v[2]) * v[2]);
    if (norm > 0.6) {
        const double s = 0.6 / norm;
        v[0] = static_cast<float>(v[0] * s);
        v[1] = static_cast<float>(v[1] * s);
        v[2] = static_cast<float>(v[2] * s);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string map_path = option(argc, argv, "--map");
    const std::string direction = option(argc, argv, "--direction");
    const std::string out_path = option(argc, argv, "--out");
    const std::string arkit_path = option(argc, argv, "--arkit");
    const std::string track_path = option(argc, argv, "--track");
    const std::string coeff_path = option(argc, argv, "--coeff");
    const std::string shape_path = option(argc, argv, "--shape");
    const std::string fps_text = option(argc, argv, "--fps");
    const std::string sigma_text = option(argc, argv, "--sigma");
    // Temporal smoothing for the mapped coefficients (frames of a take). 1.5 matches the
    // SMIRK path's Gaussian; 0 disables it.
    const double sigma = sigma_text.empty() ? 1.5 : std::stod(sigma_text);
    if (map_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: face_map_apply --map <npz> --direction arkit_to_flame|flame_to_arkit\n"
                     "         --out <path> [--arkit <json>|--track <json>|--coeff <npz>]\n"
                     "         [--shape <coeff.npz>] [--fps 30] [--sigma 1.5]\n");
        return 2;
    }
    const bool to_flame = direction != "flame_to_arkit";

    std::string error;
    artifacts::Archive map;
    if (!artifacts::load_npz(map_path, map, error)) {
        std::fprintf(stderr, "face_map_apply: map: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* w_array = map.find(to_flame ? "a2f_W" : "f2a_W");
    const artifacts::Array* b_array = map.find(to_flame ? "a2f_b" : "f2a_b");
    if (w_array == nullptr || b_array == nullptr || w_array->shape.size() != 2) {
        std::fprintf(stderr, "face_map_apply: map lacks %s\n", to_flame ? "a2f_W/a2f_b"
                                                                        : "f2a_W/f2a_b");
        return 1;
    }
    const size_t in_width = static_cast<size_t>(w_array->shape[0]);
    const size_t out_width = static_cast<size_t>(w_array->shape[1]);
    std::vector<double> w(w_array->count()), b(b_array->count());
    for (size_t i = 0; i < w.size(); ++i) w[i] = number_at(w_array, i);
    for (size_t i = 0; i < b.size(); ++i) b[i] = number_at(b_array, i);

    if (to_flame) {
        // ARKit-52 in canonical order -> 55 FLAME controls.
        const std::string source = !arkit_path.empty() ? arkit_path : track_path;
        if (source.empty()) {
            std::fprintf(stderr, "face_map_apply: --arkit or --track is required for arkit_to_flame\n");
            return 1;
        }
        std::vector<std::string> names;
        std::vector<double> weights;
        size_t frames = 0;
        if (!read_arkit(source, names, weights, frames, error)) {
            std::fprintf(stderr, "face_map_apply: arkit: %s\n", error.c_str());
            return 1;
        }
        // Reorder the file's weights into the map's input order (the canonical ARKit 52),
        // matching by the side-aware key so a custom vocabulary still aligns.
        const std::vector<std::string>& canonical = face_arkit::canonical();
        std::vector<double> x(frames * in_width, 0.0);
        for (size_t slot = 0; slot < in_width; ++slot) {
            const std::string wanted = slot < canonical.size()
                                           ? face_arkit::key(canonical[slot])
                                           : std::string();
            int column = -1;
            for (size_t index = 0; index < names.size(); ++index)
                if (!wanted.empty() && face_arkit::key(names[index]) == wanted) {
                    column = static_cast<int>(index);
                    break;
                }
            if (column < 0) continue;
            for (size_t frame = 0; frame < frames; ++frame)
                x[frame * in_width + slot] = weights[frame * names.size() +
                                                     static_cast<size_t>(column)];
        }
        const std::vector<double> control = affine(x, frames, in_width, w, b, out_width);

        // Optional identity: borrow shape betas 0:300 from an existing coeff file (one face).
        std::vector<float> shape_block(static_cast<size_t>(frames) * 300, 0.0f);
        if (!shape_path.empty()) {
            artifacts::Archive shape;
            std::string shape_error;
            if (artifacts::load_npz(shape_path, shape, shape_error)) {
                if (const artifacts::Array* betas = shape.find("betas")) {
                    if (betas->shape.size() == 2 && betas->shape[1] >= 300) {
                        const size_t width = static_cast<size_t>(betas->shape[1]);
                        const size_t have = static_cast<size_t>(betas->shape[0]);
                        for (size_t frame = 0; frame < frames; ++frame) {
                            const size_t srow = have > 0 ? std::min(frame, have - 1) : 0;
                            for (size_t dim = 0; dim < 300; ++dim)
                                shape_block[frame * 300 + dim] = betas->f32()[srow * width + dim];
                        }
                    }
                }
            }
        }

        // The mapped controls, clamped to a physically sane range and smoothed over time
        // before they drive the head. A linear map extrapolates on outlier frames; the clamp
        // keeps the head sane, and the Gaussian removes the same per-frame noise the SMIRK
        // coefficients already have smoothed away.
        std::vector<float> expr(frames * 50, 0.0f);
        std::vector<float> jaw(frames * 3, 0.0f);
        std::vector<float> eyelid_values(frames * 2, 0.0f);
        for (size_t frame = 0; frame < frames; ++frame) {
            for (size_t k = 0; k < 50 && k < out_width; ++k) {
                const double v = control[frame * out_width + k];
                expr[frame * 50 + k] = static_cast<float>(std::min(4.0, std::max(-4.0, v)));
            }
            float* jaw_row = jaw.data() + frame * 3;
            for (size_t k = 0; k < 3 && 50 + k < out_width; ++k)
                jaw_row[k] = static_cast<float>(control[frame * out_width + 50 + k]);
            clamp_jaw(jaw_row);
            for (size_t k = 0; k < 2 && 53 + k < out_width; ++k) {
                const double v = control[frame * out_width + 53 + k];
                eyelid_values[frame * 2 + k] = static_cast<float>(std::min(1.0, std::max(0.0, v)));
            }
        }
        smooth_gaussian(expr, frames, 50, sigma);
        smooth_gaussian(jaw, frames, 3, sigma);
        smooth_gaussian(eyelid_values, frames, 2, sigma);

        // betas (frames x 350): shape 0:300 from --shape, expression 300:350 from the map.
        artifacts::Archive coeff;
        artifacts::Array betas = artifacts::Array::make_f32(
            "betas", {static_cast<int64_t>(frames), 350});
        for (size_t frame = 0; frame < frames; ++frame) {
            float* row = betas.f32() + frame * 350;
            for (size_t dim = 0; dim < 300; ++dim) row[dim] = shape_block[frame * 300 + dim];
            for (size_t k = 0; k < 50 && k + 300 < 350; ++k) row[300 + k] = expr[frame * 50 + k];
        }
        coeff.add(std::move(betas));

        artifacts::Array pose = artifacts::Array::make_f32(
            "pose", {static_cast<int64_t>(frames), 15});
        for (size_t frame = 0; frame < frames; ++frame) {
            float* row = pose.f32() + frame * 15;
            for (size_t k = 0; k < 3; ++k) row[6 + k] = jaw[frame * 3 + k];
        }
        coeff.add(std::move(pose));

        artifacts::Array eyelid = artifacts::Array::make_f32(
            "eyelid", {static_cast<int64_t>(frames), 2});
        for (size_t frame = 0; frame < frames; ++frame) {
            float* row = eyelid.f32() + frame * 2;
            for (size_t k = 0; k < 2; ++k) row[k] = eyelid_values[frame * 2 + k];
        }
        coeff.add(std::move(eyelid));

        if (!artifacts::save_npz(out_path, coeff, error)) {
            std::fprintf(stderr, "face_map_apply: write: %s\n", error.c_str());
            return 1;
        }
        std::printf("arkit_to_flame frames=%zu controls=%zu -> %s\n", frames, out_width,
                    out_path.c_str());
        return 0;
    }

    // flame_to_arkit: coeff (betas/pose/eyelid) -> 52 ARKit weights.
    if (coeff_path.empty()) {
        std::fprintf(stderr, "face_map_apply: --coeff is required for flame_to_arkit\n");
        return 1;
    }
    artifacts::Archive coeff;
    if (!artifacts::load_npz(coeff_path, coeff, error)) {
        std::fprintf(stderr, "face_map_apply: coeff: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* betas = coeff.find("betas");
    const artifacts::Array* pose = coeff.find("pose");
    const artifacts::Array* eyelid = coeff.find("eyelid");
    if (betas == nullptr || betas->shape.size() != 2 || betas->shape[1] < 350) {
        std::fprintf(stderr, "face_map_apply: coeff betas must be frames x >=350\n");
        return 1;
    }
    const size_t frames = static_cast<size_t>(betas->shape[0]);
    const size_t betas_width = static_cast<size_t>(betas->shape[1]);
    std::vector<double> x(frames * in_width, 0.0);
    for (size_t frame = 0; frame < frames; ++frame) {
        double* row = x.data() + frame * in_width;
        for (size_t k = 0; k < 50 && k < in_width; ++k)
            row[k] = betas->f32()[frame * betas_width + 300 + k];
        if (pose != nullptr && pose->shape.size() == 2 && pose->shape[1] >= 9)
            for (size_t k = 0; k < 3 && 50 + k < in_width; ++k)
                row[50 + k] = pose->f32()[frame * static_cast<size_t>(pose->shape[1]) + 6 + k];
        if (eyelid != nullptr && eyelid->shape.size() == 2 && eyelid->shape[1] >= 2)
            for (size_t k = 0; k < 2 && 53 + k < in_width; ++k)
                row[53 + k] = eyelid->f32()[frame * static_cast<size_t>(eyelid->shape[1]) + k];
    }
    const std::vector<double> arkit = affine(x, frames, in_width, w, b, out_width);
    double fps = 30.0;
    if (!fps_text.empty()) fps = std::atof(fps_text.c_str());

    const std::vector<std::string>& canonical = face_arkit::canonical();
    Value document = Value::object();
    document.set("version", Value(int64_t{1}));
    document.set("fps", Value(fps));
    document.set("frames", Value(static_cast<int64_t>(frames)));
    Value names = Value::array();
    for (const std::string& name : canonical) names.push(Value(name));
    document.set("names", std::move(names));
    Value pose_names = Value::array();
    for (const std::string& name : face_arkit::pose_channels()) pose_names.push(Value(name));
    document.set("pose", std::move(pose_names));
    Value rows = Value::array();
    for (size_t frame = 0; frame < frames; ++frame) {
        Value row = Value::array();
        for (size_t slot = 0; slot < canonical.size(); ++slot) {
            const double value = slot < out_width
                                     ? arkit[frame * out_width + slot]
                                     : 0.0;
            row.push(Value(std::min(1.0, std::max(0.0, value))));
        }
        rows.push(std::move(row));
    }
    document.set("weights", std::move(rows));
    std::ofstream file(out_path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "face_map_apply: cannot write %s\n", out_path.c_str());
        return 1;
    }
    file << document.dump();
    std::printf("flame_to_arkit frames=%zu names=%zu -> %s\n", frames, canonical.size(),
                out_path.c_str());
    return 0;
}
