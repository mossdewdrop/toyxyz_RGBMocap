// Probe for the GNM prediction geometry: ROI framing/extraction and the
// rotation-matrix -> axis-angle decode.
//
// usage: gnm_predict_probe --image <img.npy> --box l,t,w,h --dest 448x448
//                          --expansion 0.2 --border replicate|constant
//                          [--out <out.npz>]
//        gnm_predict_probe --rotvec <36 comma-separated floats>
// Prints JSON (roi source rect, crop checksum, rotvec), and with --out writes
// `crop` (uint8, H x W x 3 RGB) and `roi` (4 floats: left, top, width, height).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/gnm_predict.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::vector<double> numbers(const std::string& text) {
    std::vector<double> values;
    const char* cursor = text.c_str();
    while (*cursor) {
        char* end = nullptr;
        const double value = std::strtod(cursor, &end);
        if (end == cursor) break;
        values.push_back(value);
        cursor = end;
        if (*cursor == ',') ++cursor;
    }
    return values;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string rotvec_text = option(argc, argv, "--rotvec");
    if (!rotvec_text.empty()) {
        const std::vector<double> values = numbers(rotvec_text);
        if (values.size() != 36) {
            std::fprintf(stderr, "--rotvec needs 36 values (4 joints x 9)\n");
            return 2;
        }
        std::vector<float> matrices(values.begin(), values.end());
        float out[12];
        gnm::rotation_matrices_to_rotvec(matrices.data(), 4, out);
        std::printf("{\"rotvec\":[");
        for (int index = 0; index < 12; ++index)
            std::printf("%s%.8f", index ? "," : "", out[index]);
        std::printf("]}\n");
        return 0;
    }
    const std::string image_path = option(argc, argv, "--image");
    const std::string box_text = option(argc, argv, "--box");
    const std::string dest_text = option(argc, argv, "--dest");
    const std::string expansion_text = option(argc, argv, "--expansion");
    const std::string border_text = option(argc, argv, "--border");
    const std::string out_path = option(argc, argv, "--out");
    if (image_path.empty() || box_text.empty() || dest_text.empty()) {
        std::fprintf(stderr, "usage: gnm_predict_probe --image img.npy --box l,t,w,h "
                             "--dest WxH [--expansion 0.2] [--border replicate|constant] "
                             "[--out out.npz]\n");
        return 2;
    }
    const std::vector<double> box_values = numbers(box_text);
    if (box_values.size() != 4) {
        std::fprintf(stderr, "--box needs left,top,width,height\n");
        return 2;
    }
    int dest_width = 0, dest_height = 0;
    if (std::sscanf(dest_text.c_str(), "%dx%d", &dest_width, &dest_height) != 2 ||
        dest_width <= 0 || dest_height <= 0) {
        std::fprintf(stderr, "--dest must be WxH\n");
        return 2;
    }
    const double expansion = expansion_text.empty() ? 0.0 : std::atof(expansion_text.c_str());
    const gnm::Border border =
        border_text == "constant" ? gnm::Border::Constant
                                  : (border_text == "reflect" ? gnm::Border::Reflect
                                                              : gnm::Border::Replicate);

    std::vector<artifacts::Array> arrays;
    std::string error;
    if (!artifacts::load_npy(image_path, arrays, error) || arrays.empty()) {
        std::fprintf(stderr, "error: image: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array& image = arrays.front();
    if (image.dtype != artifacts::Dtype::U8 || image.shape.size() != 3 ||
        image.shape[2] != 3) {
        std::fprintf(stderr, "error: image must be uint8 H x W x 3\n");
        return 1;
    }
    const int width = static_cast<int>(image.shape[1]);
    const int height = static_cast<int>(image.shape[0]);
    const gnm::Rect box{box_values[0], box_values[1], box_values[2], box_values[3]};
    const gnm::Roi roi = gnm::roi_from_box(box, dest_width, dest_height, expansion);
    std::vector<uint8_t> crop(static_cast<size_t>(dest_width) * dest_height * 3, 0);
    gnm::extract_roi(image.u8(), width, height, roi, border, crop.data());
    double checksum = 0.0;
    for (const uint8_t value : crop) checksum += value;
    std::printf("{\"roi\":[%.8f,%.8f,%.8f,%.8f],\"crop_sum\":%.4f,\"crop_size\":[%d,%d]}\n",
                roi.source.left, roi.source.top, roi.source.width, roi.source.height,
                checksum, dest_width, dest_height);
    if (!out_path.empty()) {
        artifacts::Archive archive;
        artifacts::Array crop_array =
            artifacts::Array::make_u8("crop", {dest_height, dest_width, 3});
        std::memcpy(crop_array.bytes.data(), crop.data(), crop.size());
        archive.add(std::move(crop_array));
        artifacts::Array roi_array = artifacts::Array::make_f32("roi", {4});
        roi_array.f32()[0] = static_cast<float>(roi.source.left);
        roi_array.f32()[1] = static_cast<float>(roi.source.top);
        roi_array.f32()[2] = static_cast<float>(roi.source.width);
        roi_array.f32()[3] = static_cast<float>(roi.source.height);
        archive.add(std::move(roi_array));
        if (!artifacts::save_npz(out_path, archive, error)) {
            std::fprintf(stderr, "error: out: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
