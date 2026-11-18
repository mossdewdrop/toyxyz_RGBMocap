// Resident VGGT-Omega camera service.
//
// The camera stage is the last part of the FlowHMR chain that ran in torch: a
// 1.11B-parameter network that maps a clip's frames to a 9-d pose encoding per
// frame. Decoding that encoding, interpolating to every frame and converting to
// the V2M Y-up convention are plain maths and stay on the Python side.
//
// usage: vggt_service --model <vggt_pose_enc.onnx> [--gpu] [--threads 8]
//
// Protocol (binary, little-endian, stdin/stdout). Pixels are float RGB in 0..1,
// laid out (frames, 3, height, width) exactly as the graph expects.
//   request : u32 'VGT1' u32 frames u32 height u32 width
//             (+ frames*3*height*width f32; frames = 0 quits)
//   response: u32 'VGT2' u32 frames u32 dim u32 elapsed_us (+ frames*dim f32)
#include "gpu_limit.h"
#include <onnxruntime_cxx_api.h>
#include "platform.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kRequestMagic = 0x31544756u;   // 'VGT1'
constexpr uint32_t kResponseMagic = 0x32544756u;  // 'VGT2'
constexpr int kPoseDim = 9;
constexpr int kMaxFrames = 512;

struct Options {
    std::string model;
    bool gpu = false;
    int threads = 8;
    int gpu_mem_limit = 0;  // MiB; 0 lets ORT use its own cap
};


class Camera {
public:
    Camera(const Options& options) : env_(ORT_LOGGING_LEVEL_WARNING, "vggt_camera") {
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(options.threads);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (options.gpu) {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            cuda.gpu_mem_limit = gpu_limit::from_environment();
            // 1.1B fp32 weights on an 8 GiB card: the default power-of-two arena can
            // reserve nearly twice the weights and fail. Grow exactly as requested.
            cuda.arena_extend_strategy = 1;  // kSameAsRequested
            if (options.gpu_mem_limit > 0)
                cuda.gpu_mem_limit = static_cast<size_t>(options.gpu_mem_limit) << 20;
            session_options.AppendExecutionProvider_CUDA(cuda);
        }
        session_ = std::make_unique<Ort::Session>(env_, platform::ort_path(options.model).c_str(),
                                                 session_options);
        Ort::AllocatorWithDefaultOptions allocator;
        auto input = session_->GetInputNameAllocated(0, allocator);
        input_name_ = input.get();
        auto output = session_->GetOutputNameAllocated(0, allocator);
        output_name_ = output.get();
    }

    std::vector<float> run(const std::vector<float>& pixels, uint32_t frames, uint32_t height,
                           uint32_t width, uint32_t& out_frames, uint32_t& out_dim,
                           double& elapsed_us) {
        const int64_t shape[5] = {1, static_cast<int64_t>(frames), 3,
                                  static_cast<int64_t>(height), static_cast<int64_t>(width)};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(
            memory, const_cast<float*>(pixels.data()), pixels.size(), shape, 5);
        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_name_.c_str()};
        const auto began = std::chrono::steady_clock::now();
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, &input, 1,
                                    output_names, 1);
        const auto ended = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(ended - began).count();
        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        const size_t total = info.GetElementCount();
        out_dim = static_cast<uint32_t>(total / frames);
        out_frames = frames;
        const float* data = outputs[0].GetTensorData<float>();
        return std::vector<float>(data, data + total);
    }

private:
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::string output_name_;
};

bool read_exact(void* destination, size_t bytes) {
    return std::fread(destination, 1, bytes, stdin) == bytes;
}

bool write_exact(const void* source, size_t bytes) {
    return std::fwrite(source, 1, bytes, stdout) == bytes && std::fflush(stdout) == 0;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--model") options.model = next();
        else if (arg == "--gpu") options.gpu = true;
        else if (arg == "--threads") options.threads = std::stoi(next());
        else if (arg == "--gpu-mem-limit") options.gpu_mem_limit = std::stoi(next());
        else throw std::runtime_error("unknown option " + arg);
    }
    if (options.model.empty()) throw std::runtime_error("--model is required");
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    platform::binary_stdio();
    try {
        const Options options = parse_options(argc, argv);
        Camera camera(options);
        std::fprintf(stderr, "ready model=%s ep=%s\n", options.model.c_str(),
                     options.gpu ? "cuda" : "cpu");
        std::fflush(stderr);

        std::vector<float> pixels;
        while (true) {
            uint32_t header[4] = {0, 0, 0, 0};
            if (!read_exact(header, sizeof(header))) return 0;
            if (header[0] != kRequestMagic) throw std::runtime_error("bad request magic");
            const uint32_t frames = header[1];
            if (frames == 0) return 0;
            const uint32_t height = header[2];
            const uint32_t width = header[3];
            if (frames > kMaxFrames || height == 0 || width == 0)
                throw std::runtime_error("invalid frame geometry");

            const size_t count = static_cast<size_t>(frames) * 3 * height * width;
            pixels.resize(count);
            if (!read_exact(pixels.data(), count * sizeof(float)))
                throw std::runtime_error("short pixel read");

            uint32_t got_frames = 0;
            uint32_t dim = 0;
            double elapsed_us = 0.0;
            std::vector<float> pose = camera.run(pixels, frames, height, width, got_frames, dim,
                                                 elapsed_us);
            if (dim != kPoseDim) throw std::runtime_error("unexpected pose encoding width");
            uint32_t response[4] = {kResponseMagic, got_frames, dim,
                                    static_cast<uint32_t>(elapsed_us)};
            if (!write_exact(response, sizeof(response))) return 0;
            if (!write_exact(pose.data(), pose.size() * sizeof(float))) return 0;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
