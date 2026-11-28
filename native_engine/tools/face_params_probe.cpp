// Face parameters from a landmark file, for the checks and for eyeballing a capture.
//
// usage: face_params_probe --landmarks <points.npy|.npz:name> [--json]
//
// The array is (478, 3) float, xyz per landmark in any consistent unit: the
// parameters are ratios and angles, so the scale does not matter.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_params.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = option(argc, argv, "--landmarks");
    if (path.empty()) {
        std::fprintf(stderr, "usage: face_params_probe --landmarks <points.npy> [--json]\n");
        return 2;
    }
    std::string error;
    artifacts::Archive archive;
    if (!artifacts::load_any(path, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (archive.arrays.empty()) {
        std::fprintf(stderr, "error: the file holds no array\n");
        return 1;
    }
    const artifacts::Array& array = archive.arrays.front();
    if (array.dtype != artifacts::Dtype::F32 || array.count() % 3 != 0) {
        std::fprintf(stderr, "error: expected float point data\n");
        return 1;
    }
    const int count = static_cast<int>(array.count() / 3);
    std::vector<float> points(array.f32(), array.f32() + array.count());
    while (static_cast<int>(points.size()) < face::kLandmarks * 3) points.push_back(0.0f);

    face::Params values;
    face::Frame frame;
    if (!face::compute(points.data(), count, values, frame, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    bool json = false;
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], "--json") == 0) json = true;
    if (json) {
        std::printf("%s\n", face::to_json(values).c_str());
    } else {
        const std::vector<std::string>& keys = face::names();
        const double table[] = {
            values.jaw_open,        values.jaw_side,         values.jaw_forward,
            values.blink_left,      values.blink_right,      values.squint_left,
            values.squint_right,    values.brow_up_left,     values.brow_up_right,
            values.brow_inner_left, values.brow_inner_right, values.mouth_corner_up_left,
            values.mouth_corner_up_right, values.mouth_wide,  values.lip_pucker,
            values.lip_roll_upper,  values.lip_roll_lower,   values.cheek_up_left,
            values.cheek_up_right,  values.gaze_x,           values.gaze_y,
            values.head_yaw,        values.head_pitch,       values.head_roll};
        for (size_t index = 0; index < keys.size(); ++index)
            std::printf("%-22s %+.4f\n", keys[index].c_str(), table[index]);
        std::printf("scale %.6f frame_ok %d\n", frame.scale, frame.ok ? 1 : 0);
    }
    return 0;
}
