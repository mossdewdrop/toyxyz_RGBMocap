// Motion-correction probe: the solver glue with no Python in the loop.
//
// usage: correct_motion --input solve.npz --out solved.npz
//
// `solve.npz` holds `parents` (J,), `reference` (J, 3), `rotations` (T, J, 4)
// wxyz, `roots` (T, 3), `targets` (T, 2, 3), `contacts` (T, 4) and `axes` (6,).
// The corrected `rotations` and `roots` are written back with the knee metrics.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/motion_correction.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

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

void read(const artifacts::Archive& input, const char* name, std::vector<float>& out) {
    const artifacts::Array* array = input.find(name);
    if (array == nullptr) return;
    out.resize(static_cast<size_t>(array->count()));
    for (size_t index = 0; index < out.size(); ++index)
        out[index] = static_cast<float>(value_at(array, index));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string input_text = option(argc, argv, "--input");
    const std::string out_text = option(argc, argv, "--out");
    if (input_text.empty()) {
        std::fprintf(stderr, "usage: correct_motion --input solve.npz --out solved.npz\n");
        return 2;
    }
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> parent_values, reference_values, rotation_values, root_values;
    std::vector<float> target_values, contact_values, axis_values;
    read(input, "parents", parent_values);
    read(input, "reference", reference_values);
    read(input, "rotations", rotation_values);
    read(input, "roots", root_values);
    read(input, "targets", target_values);
    read(input, "contacts", contact_values);
    read(input, "axes", axis_values);
    const int joints = static_cast<int>(parent_values.size());
    if (joints <= 0 || static_cast<int>(rotation_values.size()) % (joints * 4) != 0) {
        std::fprintf(stderr, "error: expected parents (J,) and rotations (T, J, 4)\n");
        return 1;
    }
    const int frames = static_cast<int>(rotation_values.size() / (joints * 4));
    motion_correction::Request request;
    request.frames = frames;
    for (float value : parent_values) request.parents.push_back(static_cast<int>(value));
    request.reference.resize(static_cast<size_t>(joints));
    for (int joint = 0; joint < joints; ++joint)
        request.reference[static_cast<size_t>(joint)] = {
            reference_values[static_cast<size_t>(joint) * 3],
            reference_values[static_cast<size_t>(joint) * 3 + 1],
            reference_values[static_cast<size_t>(joint) * 3 + 2]};
    request.rotations = rotation_values;
    request.roots = root_values;
    request.targets = target_values;
    request.contacts = contact_values;
    for (size_t index = 0; index < 6 && index < axis_values.size(); ++index)
        request.axes[index] = axis_values[index];
    motion_correction::Result result;
    if (!motion_correction::solve(request, result, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("correct frames=%d joints=%d knee_delta=%.6f knee_flex=%.6f degrees\n", frames,
                joints, result.max_delta * 180.0 / 3.14159265358979323846,
                result.max_flex * 180.0 / 3.14159265358979323846);
    if (out_text.empty()) return 0;
    artifacts::Archive archive;
    artifacts::Array rotations = artifacts::Array::make_f32("rotations", {frames, joints, 4});
    artifacts::Array roots = artifacts::Array::make_f32("roots", {frames, 3});
    artifacts::Array metrics = artifacts::Array::make_f64("metrics", {2});
    std::memcpy(rotations.bytes.data(), request.rotations.data(),
                request.rotations.size() * sizeof(float));
    std::memcpy(roots.bytes.data(), request.roots.data(), request.roots.size() * sizeof(float));
    metrics.f64()[0] = result.max_delta;
    metrics.f64()[1] = result.max_flex;
    archive.add(std::move(rotations));
    archive.add(std::move(roots));
    archive.add(std::move(metrics));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}
