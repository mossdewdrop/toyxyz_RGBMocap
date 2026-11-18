// Sole probe sampling without Python.
//
// usage: sole_probe --model SMPLX_NEUTRAL.npz --input take.npz --out probes.npz
//
// `take.npz` holds `betas` (S,), `roots` (T, 3) and `quats` (T, 22, 4) wxyz.
// The output holds `probes` (T, 4, 3), `palm` (2, 3) and `rest` (22, 3).
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/sole_geometry.h"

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

void read(const artifacts::Archive& input, const char* name, std::vector<double>& out) {
    const artifacts::Array* array = input.find(name);
    if (array == nullptr) return;
    out.resize(static_cast<size_t>(array->count()));
    for (size_t index = 0; index < out.size(); ++index) out[index] = value_at(array, index);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_text = option(argc, argv, "--model");
    const std::string input_text = option(argc, argv, "--input");
    const std::string out_text = option(argc, argv, "--out");
    if (model_text.empty() || input_text.empty() || out_text.empty()) {
        std::fprintf(stderr, "usage: sole_probe --model SMPLX_NEUTRAL.npz --input take.npz "
                             "--out probes.npz\n");
        return 2;
    }
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> beta_values, root_values, quat_values;
    read(input, "betas", beta_values);
    read(input, "roots", root_values);
    read(input, "quats", quat_values);
    const int frames = static_cast<int>(root_values.size() / 3);
    if (frames <= 0 || static_cast<int>(quat_values.size()) != frames * 88) {
        std::fprintf(stderr, "error: expected roots (T,3) and quats (T,22,4)\n");
        return 1;
    }
    std::vector<float> betas(beta_values.begin(), beta_values.end());
    sole::Geometry geometry;
    if (!geometry.load(model_text, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (!geometry.prepare(betas.empty() ? nullptr : betas.data(),
                          static_cast<int>(betas.size()), error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<float> roots(root_values.begin(), root_values.end());
    std::vector<float> quats(quat_values.begin(), quat_values.end());
    std::vector<std::array<double, 3>> probes, palms;
    geometry.sample(roots.data(), quats.data(), frames, probes);
    geometry.palm_offsets(palms);
    double low = 0.0, high = 0.0;
    for (const std::array<double, 3>& probe : probes) {
        low = (low == 0.0) ? probe[1] : std::min(low, probe[1]);
        high = std::max(high, probe[1]);
    }
    std::printf("sole frames=%d groups=%d vertices=%d height=%.4f..%.4f\n", frames,
                geometry.groups(), static_cast<int>(probes.size() / 4), low, high);

    std::vector<std::vector<int>> all_ids;
    geometry.group_ids(all_ids);
    for (size_t group = 0; group < all_ids.size(); ++group) {
        long long total = 0;
        for (int id : all_ids[group]) total += id;
        std::printf("group %zu count=%zu checksum=%lld\n", group, all_ids[group].size(), total);
    }
    artifacts::Archive archive;
    artifacts::Array probe_array = artifacts::Array::make_f64("probes",
                                                             {frames, 4, 3});
    double* probe_data = reinterpret_cast<double*>(probe_array.bytes.data());
    for (size_t index = 0; index < probes.size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            probe_data[index * 3 + static_cast<size_t>(axis)] = probes[index][axis];
    archive.add(std::move(probe_array));
    artifacts::Array palm_array = artifacts::Array::make_f64("palm", {2, 3});
    double* palm_data = reinterpret_cast<double*>(palm_array.bytes.data());
    for (size_t index = 0; index < palms.size(); ++index)
        for (int axis = 0; axis < 3; ++axis)
            palm_data[index * 3 + static_cast<size_t>(axis)] = palms[index][axis];
    archive.add(std::move(palm_array));
    artifacts::Array rest_array = artifacts::Array::make_f64("rest", {22, 3});
    double* rest_data = reinterpret_cast<double*>(rest_array.bytes.data());
    for (int joint = 0; joint < 22; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            rest_data[static_cast<size_t>(joint) * 3 + static_cast<size_t>(axis)] =
                geometry.rest()[static_cast<size_t>(joint)][static_cast<size_t>(axis)];
    archive.add(std::move(rest_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}
