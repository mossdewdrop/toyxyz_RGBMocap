// Probe for the OpenXR-68 converters: GNM weights -> ARKit-52 and face::Params.
//
// usage: gnm_openxr_probe [--weights "w0,w1,...w67"] [--file <openxr.npz>]
//                          [--eye-left x,y,z --eye-right x,y,z]
// Prints JSON: the ARKit-52 weights in face_arkit::canonical() order, the 24
// face::Params, and whether the eye-look fill ran.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_arkit.h"
#include "../src/gnm_openxr.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool parse_csv(const std::string& text, std::vector<float>& out) {
    out.clear();
    const char* cursor = text.c_str();
    while (*cursor) {
        char* end = nullptr;
        const double value = std::strtod(cursor, &end);
        if (end == cursor) return false;
        out.push_back(static_cast<float>(value));
        cursor = end;
        if (*cursor == ',') ++cursor;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<float> weights(gnm_openxr::kCount, 0.0f);
    const std::string csv = option(argc, argv, "--weights");
    const std::string file = option(argc, argv, "--file");
    if (!csv.empty()) {
        if (!parse_csv(csv, weights) || static_cast<int>(weights.size()) != gnm_openxr::kCount) {
            std::fprintf(stderr, "error: --weights needs %d comma-separated values\n",
                         gnm_openxr::kCount);
            return 2;
        }
    } else if (!file.empty()) {
        artifacts::Archive archive;
        std::string error;
        if (!artifacts::load_npz(file, archive, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* array = archive.find("openxr");
        if (!array || static_cast<int>(array->count()) < gnm_openxr::kCount) {
            std::fprintf(stderr, "error: %s has no openxr array of %d values\n", file.c_str(),
                         gnm_openxr::kCount);
            return 1;
        }
        for (int index = 0; index < gnm_openxr::kCount; ++index)
            weights[index] = array->f32()[index];
    }

    bool filled = false;
    const std::string left = option(argc, argv, "--eye-left");
    const std::string right = option(argc, argv, "--eye-right");
    if (!left.empty() || !right.empty()) {
        std::vector<float> left_rotation, right_rotation;
        parse_csv(left, left_rotation);
        parse_csv(right, right_rotation);
        while (left_rotation.size() < 3) left_rotation.push_back(0.0f);
        while (right_rotation.size() < 3) right_rotation.push_back(0.0f);
        gnm_openxr::fill_eye_look(weights.data(), left_rotation.data(), right_rotation.data());
        filled = true;
    }

    const std::vector<float> arkit = gnm_openxr::to_arkit(weights.data());
    const face::Params params = gnm_openxr::to_params(weights.data());
    std::printf("{\"filled\":%s,\"arkit\":{", filled ? "true" : "false");
    const std::vector<std::string>& canonical = face_arkit::canonical();
    for (size_t index = 0; index < canonical.size(); ++index)
        std::printf("%s\"%s\":%.6f", index ? "," : "", canonical[index].c_str(), arkit[index]);
    std::printf("},\"params\":%s}\n", face::to_json(params).c_str());
    return 0;
}
