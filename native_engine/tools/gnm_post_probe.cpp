// Probe for the GNM OpenXR post-processors: reads `openxr` (frames, 68) float32
// from --in, applies SelectiveSmoothing -> Tongue -> EyeWink frame by frame and
// writes `openxr` to --out.
//
// usage: gnm_post_probe --in <openxr.npz> --out <out.npz>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/gnm_postprocess.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string in_path = option(argc, argv, "--in");
    const std::string out_path = option(argc, argv, "--out");
    if (in_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: gnm_post_probe --in <openxr.npz> --out <out.npz>\n");
        return 2;
    }
    artifacts::Archive input;
    std::string error;
    if (!artifacts::load_npz(in_path, input, error)) {
        std::fprintf(stderr, "error: in: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* openxr = input.find("openxr");
    if (!openxr || openxr->dtype != artifacts::Dtype::F32 || openxr->shape.size() != 2 ||
        openxr->shape[1] != 68) {
        std::fprintf(stderr, "error: in has no openxr (frames, 68) float32 array\n");
        return 1;
    }
    const int frames = static_cast<int>(openxr->shape[0]);
    gnm_post::SelectiveSmoothing smooth;
    gnm_post::Tongue tongue;
    gnm_post::EyeWink wink;
    artifacts::Archive out;
    artifacts::Array table = artifacts::Array::make_f32("openxr", {frames, 68});
    for (int frame = 0; frame < frames; ++frame) {
        gnm_post::Frame row{};
        std::memcpy(row.data(), openxr->f32() + static_cast<size_t>(frame) * 68,
                    row.size() * sizeof(float));
        smooth.apply(row);
        tongue.apply(row);
        wink.apply(row);
        std::memcpy(table.f32() + static_cast<size_t>(frame) * 68, row.data(),
                    row.size() * sizeof(float));
    }
    out.add(std::move(table));
    if (!artifacts::save_npz(out_path, out, error)) {
        std::fprintf(stderr, "error: out: %s\n", error.c_str());
        return 1;
    }
    return 0;
}
