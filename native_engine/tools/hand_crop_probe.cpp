// HaMeR crop helpers, so the C++ pass can be diffed against native_hamer.py.
//
// usage: hand_crop_probe patch <in.npz> <out.npz>
//        hand_crop_probe smooth <in.npz> <out.npz> [--sigma 1.0]
//        hand_crop_probe expand <in.npz> <out.npz>
//
// `patch` takes frame (H, W, 3) uint8, box (4,) float64 and side (int) and writes
// the normalised patch (3, 256, 192). `smooth` takes rotations (n, 3, 3) and
// writes the smoothed, projected sequence. `expand` takes sizes (n, 2) and writes
// the aspect-corrected sizes.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/hand_crop.h"

namespace {

bool write_floats(const std::string& path, const char* name, const std::vector<float>& values,
                  std::vector<int64_t> shape, std::string& error) {
    artifacts::Archive archive;
    artifacts::Array array = artifacts::Array::make_f32(name, std::move(shape));
    std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
    archive.add(std::move(array));
    return artifacts::save_npz(path, archive, error);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: hand_crop_probe <patch|smooth|expand> <in.npz> <out.npz>\n");
        return 2;
    }
    const std::string mode = argv[1];
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_npz(argv[2], input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    if (mode == "patch") {
        const artifacts::Array* frame = input.find("frame");
        const artifacts::Array* box = input.find("box");
        const artifacts::Array* side = input.find("side");
        if (frame == nullptr || frame->dtype != artifacts::Dtype::U8 || frame->shape.size() != 3 ||
            frame->shape[2] != 3 || box == nullptr || box->count() != 4 || side == nullptr) {
            std::fprintf(stderr, "error: need frame (H, W, 3) uint8, box (4,) and side\n");
            return 1;
        }
        const int height = static_cast<int>(frame->shape[0]);
        const int width = static_cast<int>(frame->shape[1]);
        double corners[4];
        for (int index = 0; index < 4; ++index)
            corners[index] = box->dtype == artifacts::Dtype::F64 ? box->f64()[index]
                                                                : box->f32()[index];
        const int which = side->dtype == artifacts::Dtype::I64
                              ? static_cast<int>(side->i64()[0])
                              : static_cast<int>(side->i32()[0]);
        std::vector<float> patch;
        hand_crop::prepare(frame->u8(), width, height, corners, which, patch);
        const int kept = hand_crop::kPatchSize - 2 * hand_crop::kSideBars;
        if (!write_floats(argv[3], "patch", patch,
                          {3, hand_crop::kPatchSize, kept}, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        std::printf("patch %dx%dx%d\n", 3, hand_crop::kPatchSize, kept);
        return 0;
    }

    if (mode == "smooth") {
        const artifacts::Array* rotations = input.find("rotations");
        if (rotations == nullptr || rotations->shape.size() != 3 || rotations->shape[1] != 3 ||
            rotations->shape[2] != 3) {
            std::fprintf(stderr, "error: rotations must be (n, 3, 3)\n");
            return 1;
        }
        double sigma = 1.0;
        for (int index = 4; index + 1 < argc; ++index)
            if (std::strcmp(argv[index], "--sigma") == 0) sigma = std::atof(argv[index + 1]);
        const int frames = static_cast<int>(rotations->shape[0]);
        std::vector<float> values(static_cast<size_t>(frames) * 9);
        for (int index = 0; index < frames * 9; ++index)
            values[static_cast<size_t>(index)] =
                rotations->dtype == artifacts::Dtype::F64
                    ? static_cast<float>(rotations->f64()[index])
                    : rotations->f32()[index];
        hand_crop::smooth_rotations(values, frames, sigma);
        if (!write_floats(argv[3], "rotations", values, {frames, 3, 3}, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        std::printf("smoothed %d frames\n", frames);
        return 0;
    }

    if (mode == "expand") {
        const artifacts::Array* sizes = input.find("sizes");
        if (sizes == nullptr || sizes->shape.size() != 2 || sizes->shape[1] != 2) {
            std::fprintf(stderr, "error: sizes must be (n, 2)\n");
            return 1;
        }
        const int count = static_cast<int>(sizes->shape[0]);
        std::vector<double> expanded(static_cast<size_t>(count) * 2);
        for (int index = 0; index < count; ++index) {
            const double width = sizes->dtype == artifacts::Dtype::F64 ? sizes->f64()[index * 2]
                                                                      : sizes->f32()[index * 2];
            const double height = sizes->dtype == artifacts::Dtype::F64
                                      ? sizes->f64()[index * 2 + 1]
                                      : sizes->f32()[index * 2 + 1];
            hand_crop::expand_to_aspect(width, height, hand_crop::kCropAspectWidth,
                                        hand_crop::kCropAspectHeight, expanded[index * 2],
                                        expanded[index * 2 + 1]);
        }
        artifacts::Archive archive;
        artifacts::Array array = artifacts::Array::make_f64("sizes", {count, 2});
        std::memcpy(array.bytes.data(), expanded.data(), expanded.size() * sizeof(double));
        archive.add(std::move(array));
        if (!artifacts::save_npz(argv[3], archive, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        std::printf("expanded %d sizes\n", count);
        return 0;
    }

    std::fprintf(stderr, "error: unknown mode %s\n", mode.c_str());
    return 2;
}
