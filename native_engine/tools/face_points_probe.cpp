// Driver points from a face take, for the checks.
//
// usage: face_points_probe --in face_params.npz [--out face_points.json]
//
// Reads the artifact `face_track` writes — `values` (frames x parameters), `valid`, `fps`
// and, when present, the per-frame `head` bases — and prints the document the sink would
// ship: named points in the head's frame, one keyed position per frame.
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_points.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

void read_values(const artifacts::Archive& archive, const char* name,
                 std::vector<double>& out) {
    out.clear();
    const artifacts::Array* array = archive.find(name);
    if (array == nullptr) return;
    if (array->dtype == artifacts::Dtype::F32) {
        for (size_t index = 0; index < array->count(); ++index) out.push_back(array->f32()[index]);
    } else if (array->dtype == artifacts::Dtype::F64) {
        for (size_t index = 0; index < array->count(); ++index) out.push_back(array->f64()[index]);
    } else if (array->dtype == artifacts::Dtype::I64) {
        for (size_t index = 0; index < array->count(); ++index)
            out.push_back(static_cast<double>(array->i64()[index]));
    } else if (array->dtype == artifacts::Dtype::I32) {
        for (size_t index = 0; index < array->count(); ++index)
            out.push_back(static_cast<double>(array->i32()[index]));
    } else if (array->dtype == artifacts::Dtype::U8) {
        for (size_t index = 0; index < array->count(); ++index)
            out.push_back(static_cast<double>(array->u8()[index]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string input_text = option(argc, argv, "--in");
    const std::string out_text = option(argc, argv, "--out");
    if (input_text.empty()) {
        std::fprintf(stderr, "usage: face_points_probe --in face_params.npz "
                             "[--out face_points.json]\n");
        return 2;
    }
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> values, valid, fps, head;
    read_values(input, "values", values);
    read_values(input, "valid", valid);
    read_values(input, "fps", fps);
    read_values(input, "head", head);
    if (values.empty() || valid.empty()) {
        std::fprintf(stderr, "error: the artifact has no values or valid mask\n");
        return 1;
    }
    const int64_t count = static_cast<int64_t>(face::names().size());
    std::vector<uint8_t> states(valid.size());
    for (size_t index = 0; index < valid.size(); ++index)
        states[index] = static_cast<uint8_t>(valid[index]);
    std::vector<float> bases(head.size());
    for (size_t index = 0; index < head.size(); ++index) bases[index] = static_cast<float>(head[index]);
    const std::string document = face_points::document(
        fps.empty() ? 30.0 : fps[0], values, count, states, bases);
    std::printf("face_points frames=%lld points=%d bytes=%zu\n",
                static_cast<long long>(valid.size()), face_bones::kCount, document.size());
    if (!out_text.empty()) {
        std::FILE* file = std::fopen(out_text.c_str(), "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "error: cannot write %s\n", out_text.c_str());
            return 1;
        }
        std::fwrite(document.data(), 1, document.size(), file);
        std::fclose(file);
    }
    return 0;
}
