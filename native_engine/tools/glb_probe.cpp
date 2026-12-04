// Writes a small, known glTF binary — three nodes and two animated channels — so the container
// and the accessors can be read back by something other than the writer.
//
// usage: glb_probe --out <file.glb> [--bad]
//
// `--bad` asks for a document the writer must refuse (a channel that names no node), which is
// how the check proves the refusals are refusals and not silent success.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/glb.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool has_flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string out = option(argc, argv, "--out");
    if (out.empty()) {
        std::fprintf(stderr, "usage: glb_probe --out <file.glb> [--bad]\n");
        return 2;
    }
    const bool bad = has_flag(argc, argv, "--bad");

    glb::Document document;
    document.nodes.resize(3);
    document.nodes[0].name = "root";
    document.nodes[1].name = "child";
    document.nodes[1].parent = 0;
    document.nodes[1].translation = {0.0, 0.5, 0.0};
    document.nodes[2].name = "leaf";
    document.nodes[2].parent = 1;
    document.nodes[2].translation = {0.25, 0.0, 0.0};

    // Five samples at 30 Hz: the root rises 1 cm a frame, the child turns 10 degrees a frame
    // about X. Both are numbers the check can recompute instead of trusting.
    const int frames = 5;
    glb::Channel rotation;
    rotation.path = "rotation";
    rotation.node = 1;
    glb::Channel translation;
    translation.path = "translation";
    translation.node = 0;
    for (int frame = 0; frame < frames; ++frame) {
        rotation.times.push_back(static_cast<float>(frame) / 30.0f);
        translation.times.push_back(static_cast<float>(frame) / 30.0f);
        const double half = 0.5 * 10.0 * frame * kPi / 180.0;
        rotation.values.push_back(static_cast<float>(std::sin(half)));   // x
        rotation.values.push_back(0.0f);                                 // y
        rotation.values.push_back(0.0f);                                 // z
        rotation.values.push_back(static_cast<float>(std::cos(half)));   // w
        translation.values.push_back(0.0f);
        translation.values.push_back(static_cast<float>(0.5 + 0.01 * frame));
        translation.values.push_back(0.0f);
    }
    document.channels.push_back(std::move(rotation));
    document.channels.push_back(std::move(translation));
    if (bad) document.channels.front().node = 99;

    std::string error;
    if (!glb::write(out, document, error)) {
        std::fprintf(stderr, "glb_probe: %s\n", error.c_str());
        return 1;
    }
    std::printf("glb: %d nodes, %d channels -> %s\n", static_cast<int>(document.nodes.size()),
                static_cast<int>(document.channels.size()), out.c_str());
    return 0;
}
