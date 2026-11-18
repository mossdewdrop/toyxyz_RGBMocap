// Run the FlowHMR denoising stage natively: tokens + camera -> placed parameters.
//
// This is the first pipeline stage in C++: it reads the cached SAM tokens and
// camera, drives the resident DiT service for 20 Euler steps, decodes the latent
// and writes `flow_prediction`-compatible arrays. `--latent` accepts a fixed
// starting latent so the stage can be diffed against the Python implementation.
//
// usage: run_flowhmr --project <dir> [--root <app root>] [--latent <npz>]
//                    [--camera-r <npz>] [--steps 20] [--gpu] [--decode-only]
//                    [--dump-latent <npz>] [--out <npz>]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/services.h"
#include "../src/flow_decode.h"
#include "../src/json.h"
#include "../src/services.h"

namespace fs = std::filesystem;
using jsonlite::Value;

namespace {

constexpr int kLatentDim = 491;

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

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// Deterministic starting latent. The Python path uses numpy's PCG64 and the torch
// reference its own stream, so the sample itself differs by design; `--latent`
// pins it for comparisons.
void generate_latent(std::vector<float>& latent, int frames, uint32_t seed = 0x9E3779B9u) {
    uint32_t state = seed | 1u;
    const auto next = [&state]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (state >> 8) * (1.0f / 16777216.0f);
    };
    latent.assign(static_cast<size_t>(frames) * kLatentDim, 0.0f);
    for (size_t index = 0; index < latent.size(); index += 2) {
        const float first = std::max(next(), 1e-7f);
        const float second = next();
        const float radius = std::sqrt(-2.0f * std::log(first));
        const float angle = 6.28318530718f * second;
        latent[index] = radius * std::cos(angle);
        if (index + 1 < latent.size()) latent[index + 1] = radius * std::sin(angle);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string project_text = option(argc, argv, "--project");
    const std::string root_text = option(argc, argv, "--root");
    const std::string latent_text = option(argc, argv, "--latent");
    const std::string camera_r_text = option(argc, argv, "--camera-r");
    const std::string dump_text = option(argc, argv, "--dump-latent");
    const std::string out_text = option(argc, argv, "--out");
    // Decode a latent straight to parameters, skipping the denoiser; used to
    // diff the decode alone against the Python implementation.
    const bool decode_only = flag(argc, argv, "--decode-only");
    const int steps = option(argc, argv, "--steps").empty() ? 20
                                                           : std::stoi(option(argc, argv, "--steps"));
    if (project_text.empty() || (decode_only && latent_text.empty())) {
        std::fprintf(stderr,
                     "usage: run_flowhmr --project <dir> [--root <dir>] [--latent <npz>] "
                     "[--camera-r <npz>] [--steps 20] [--gpu] [--decode-only] "
                     "[--dump-latent <npz>] [--out <npz>]\n");
        return 2;
    }
    const fs::path project(project_text);
    const std::string root = root_text.empty() ? services::app_root()
                                               : fs::path(root_text).generic_string();

    Value state;
    std::string error;
    if (!Value::parse(read_text(project / "project.json"), state, error)) {
        std::fprintf(stderr, "error: project.json: %s\n", error.c_str());
        return 1;
    }
    const int frames = state.find("frames") ? state.find("frames")->integer() : 0;
    const float fps = state.find("fps") ? static_cast<float>(state.find("fps")->number()) : 30.0f;
    if (frames <= 0) {
        std::fprintf(stderr, "error: project has no frames\n");
        return 1;
    }

    artifacts::Archive tokens;
    artifacts::Archive camera;
    std::vector<float> relative;
    if (!decode_only) {
        if (!artifacts::load_any((project / "flow_tokens.npz").generic_string(), tokens, error)) {
            std::fprintf(stderr, "error: tokens: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* feature = tokens.find("tokens");
        if (feature == nullptr || feature->count() != static_cast<int64_t>(frames) * 3072) {
            std::fprintf(stderr, "error: cached SAM features do not match the clip\n");
            return 1;
        }
        if (!artifacts::load_any((project / "flow_camera.npz").generic_string(), camera, error)) {
            std::fprintf(stderr, "error: camera: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* extrinsics = camera.find("camera_RT_yup");
        if (extrinsics == nullptr || extrinsics->count() != static_cast<int64_t>(frames) * 16) {
            std::fprintf(stderr, "error: camera does not match the clip\n");
            return 1;
        }

        // The denoiser conditions on rotation relative to the first frame: R_i R_0^T.
        // It is chaotic in that conditioning — a one-ulp change moves the sampled
        // latent by ~1e-3 — so cross-language diffs pin it from a file instead.
        if (!camera_r_text.empty()) {
            artifacts::Archive source;
            if (!artifacts::load_any(camera_r_text, source, error)) {
                std::fprintf(stderr, "error: camera rotation: %s\n", error.c_str());
                return 1;
            }
            const artifacts::Array* array = source.find("camera_R");
            if (array == nullptr || array->count() != static_cast<int64_t>(frames) * 9) {
                std::fprintf(stderr, "error: camera rotation does not match the clip\n");
                return 1;
            }
            relative.assign(array->f32(), array->f32() + array->count());
        } else {
            const float* rotation = extrinsics->f32();
            relative.assign(static_cast<size_t>(frames) * 9, 0.0f);
            for (int frame = 0; frame < frames; ++frame) {
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double value = 0.0;
                        for (int step = 0; step < 3; ++step)
                            value += rotation[frame * 16 + row * 4 + step] *
                                     rotation[0 * 16 + column * 4 + step];
                        relative[static_cast<size_t>(frame) * 9 + row * 3 + column] =
                            static_cast<float>(value);
                    }
            }
        }
    }

    std::vector<float> latent;
    if (!latent_text.empty()) {
        artifacts::Archive source;
        if (!artifacts::load_any(latent_text, source, error)) {
            std::fprintf(stderr, "error: latent: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* array = source.find("latent");
        if (array == nullptr || array->count() != static_cast<int64_t>(frames) * kLatentDim) {
            std::fprintf(stderr, "error: latent does not match the clip\n");
            return 1;
        }
        latent.assign(array->f32(), array->f32() + array->count());
    } else {
        generate_latent(latent, frames);
    }

    double seconds = 0.0;
    std::vector<float> sampled;
    if (decode_only) {
        sampled = latent;
    } else {
        services::Denoiser denoiser;
        if (!denoiser.start(root, flag(argc, argv, "--gpu"), steps, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        const auto began = std::chrono::steady_clock::now();
        const artifacts::Array* feature = tokens.find("tokens");
        const bool ok = denoiser.sample(latent.data(), feature->f32(), relative.data(), frames,
                                        sampled, error);
        denoiser.stop();
        if (!ok) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    }

    if (!dump_text.empty()) {
        artifacts::Archive dumped;
        artifacts::Array array = artifacts::Array::make_f32("latent", {1, frames, kLatentDim});
        std::memcpy(array.bytes.data(), sampled.data(), sampled.size() * sizeof(float));
        dumped.add(std::move(array));
        if (!artifacts::save_npz(dump_text, dumped, error)) {
            std::fprintf(stderr, "error: write latent: %s\n", error.c_str());
            return 1;
        }
    }

    artifacts::Archive stats;
    if (!artifacts::load_any((fs::path(services::data_dir(root)) / "flow" /
                              "decode_stats.npz").generic_string(), stats, error)) {
        std::fprintf(stderr, "error: decode statistics: %s\n", error.c_str());
        return 1;
    }
    flow::Motion motion;
    if (!flow::decode(sampled.data(), frames, stats, fps, motion, error)) {
        std::fprintf(stderr, "error: decode: %s\n", error.c_str());
        return 1;
    }

    const fs::path out_path = out_text.empty() ? project / "flow_prediction_cpp.npz"
                                               : fs::path(out_text);
    artifacts::Archive output;
    const auto add = [&output](const char* name, const std::vector<float>& values,
                               std::vector<int64_t> shape) {
        artifacts::Array array = artifacts::Array::make_f32(name, std::move(shape));
        std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
        output.add(std::move(array));
    };
    add("rot6d", motion.rot6d, {1, frames, 52, 6});
    add("shapes", motion.shapes, {1, 1, 16});
    add("trans", motion.trans, {1, frames, 3});
    add("root_rot6d", motion.root_rot6d, {1, frames, 6});
    add("body_rot6d", motion.body_rot6d, {1, frames, 51, 6});
    add("local_joints_positions", motion.local_joints_positions, {1, frames, 52, 3});
    add("foot_contacts", motion.foot_contacts, {1, frames, 4});
    add("smooth_root_pos", motion.smooth_root_pos, {1, frames, 3});
    add("pelvis_world", motion.pelvis_world, {1, frames, 3});
    if (!artifacts::save_npz(out_path.generic_string(), output, error)) {
        std::fprintf(stderr, "error: write: %s\n", error.c_str());
        return 1;
    }
    std::printf("frames=%d steps=%d elapsed=%.2fs out=%s\n", frames, steps, seconds,
                out_path.filename().string().c_str());
    return 0;
}
