// Decode frames through Media Foundation and dump them for comparison.
//
// usage: video_probe <clip> [--first 0] [--count 3] [--out frames.npz]
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/video.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: video_probe <clip> [--first 0] [--count 3] [--out x.npz]\n");
        return 2;
    }
    const std::string clip = argv[1];
    const int first = option(argc, argv, "--first").empty()
                          ? 0
                          : std::stoi(option(argc, argv, "--first"));
    const int count = option(argc, argv, "--count").empty()
                          ? 3
                          : std::stoi(option(argc, argv, "--count"));
    const std::string out_text = option(argc, argv, "--out");

    video::Reader reader;
    std::string error;
    if (!reader.open(clip, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("clip=%s width=%d height=%d fps=%.6f frames=%lld\n", clip.c_str(), reader.width(),
                reader.height(), reader.fps(), static_cast<long long>(reader.frames()));

    std::vector<uint8_t> frames;
    const bool raw = flag(argc, argv, "--nv12");
    int stride = reader.width();
    if (raw ? !reader.read_nv12(first, count, frames, stride, error)
            : !reader.read(first, count, frames, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("decoded %d frames from %d, %zu bytes\n", count, first, frames.size());

    if (!out_text.empty()) {
        artifacts::Archive archive;
        if (raw) {
            // NV12: one luma plane per frame, then interleaved chroma.
            const size_t luma = static_cast<size_t>(stride) * reader.height();
            artifacts::Array y = artifacts::Array::make_u8(
                "y", {count, reader.height(), stride});
            artifacts::Array uv = artifacts::Array::make_u8(
                "uv", {count, reader.height() / 2, stride});
            for (int index = 0; index < count; ++index) {
                const uint8_t* source = frames.data() + (luma * 3 / 2) * static_cast<size_t>(index);
                std::memcpy(y.bytes.data() + luma * static_cast<size_t>(index), source, luma);
                std::memcpy(uv.bytes.data() + luma / 2 * static_cast<size_t>(index), source + luma,
                            luma / 2);
            }
            archive.add(std::move(y));
            archive.add(std::move(uv));
        } else {
            artifacts::Array array =
                artifacts::Array::make_u8("frames", {count, reader.height(), reader.width(), 3});
            std::memcpy(array.bytes.data(), frames.data(), frames.size());
            archive.add(std::move(array));
        }
        if (!artifacts::save_npz(out_text, archive, error)) {
            std::fprintf(stderr, "error: write: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
