// Resize probe: compares the two resize paths against the reference libraries.
//
// usage: image_probe --input image.npz --width 512 --height 288
//                    [--mode bicubic|bilinear] [--out resized.npz]
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/image.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string input_text = option(argc, argv, "--input");
    const std::string out_text = option(argc, argv, "--out");
    const std::string mode = option(argc, argv, "--mode").empty() ? "bicubic"
                                                                 : option(argc, argv, "--mode");
    if (input_text.empty()) {
        std::fprintf(stderr, "usage: image_probe --input image.npz --width 512 --height 288 "
                             "[--mode bicubic|bilinear] [--out resized.npz]\n");
        return 2;
    }
    const int width = std::stoi(option(argc, argv, "--width"));
    const int height = std::stoi(option(argc, argv, "--height"));
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: input: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* image = input.find("image");
    if (image == nullptr || image->shape.size() != 3) {
        std::fprintf(stderr, "error: image must be (H, W, C) uint8\n");
        return 1;
    }
    const int source_height = static_cast<int>(image->shape[0]);
    const int source_width = static_cast<int>(image->shape[1]);
    const int channels = static_cast<int>(image->shape[2]);
    std::vector<uint8_t> resized(static_cast<size_t>(width) * height * channels);
    if (mode == "bilinear") {
        image::resize_bilinear(image->u8(), source_width, source_height, resized.data(), width,
                               height, channels);
    } else {
        image::resize_bicubic(image->u8(), source_width, source_height, resized.data(), width,
                              height, channels);
    }
    std::printf("%dx%d -> %dx%d\n", source_width, source_height, width, height);
    if (!out_text.empty()) {
        artifacts::Archive archive;
        artifacts::Array result =
            artifacts::Array::make_u8("image", {height, width, channels});
        std::memcpy(result.bytes.data(), resized.data(), resized.size());
        archive.add(std::move(result));
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
