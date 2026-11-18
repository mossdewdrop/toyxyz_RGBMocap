// Resident FlowHMR denoiser service.
//
// The reference sampler is a fixed-step Euler loop over the motion transformer,
// so this process owns the exported single-step graph and integrates the 20
// steps itself. The caller supplies the seeded latent, the SAM features and the
// camera rotations, and receives the final latent for decoding.
//
// usage: flow_dit_service --model <denoise_step.onnx> [--gpu] [--threads 8] [--steps 20]
//
// Protocol (binary, little-endian, stdin/stdout):
//   request : u32 'DIT1' u32 frames          (frames = 0 quits)
//             frames*491 f32 latent, frames*3072 f32 feature, frames*9 f32 camera_R
//   response: u32 'DIT2' u32 frames u32 dim u32 elapsed_us (+ frames*491 f32)
#include "gpu_limit.h"
#include <onnxruntime_cxx_api.h>
#include "platform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kRequestMagic = 0x31544944u;   // 'DIT1'
constexpr uint32_t kResponseMagic = 0x32544944u;  // 'DIT2'

constexpr int kLatent = 491;      // motion latent width
constexpr int kFeature = 3072;    // SAM token width
constexpr int kCamera = 9;        // flattened rotation matrix
constexpr int kVtxt = 768;        // text conditioning width (kept zero)
constexpr int kMaxFrames = 5000;

struct Options {
    std::string model;
    bool gpu = false;
    bool trace = false;
    int threads = 8;
    int steps = 20;
};

bool g_trace = false;

void trace(const char* format, double value) {
    if (!g_trace) return;
    std::fprintf(stderr, "  [dit] ");
    std::fprintf(stderr, format, value);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}


struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

class Denoiser {
public:
    Denoiser(const Options& options) : env_(ORT_LOGGING_LEVEL_WARNING, "flow_dit") {
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(options.threads);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (options.gpu) {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            cuda.gpu_mem_limit = gpu_limit::from_environment();
            if (gpu_limit::low_memory()) cuda.arena_extend_strategy = 1;
            session_options.AppendExecutionProvider_CUDA(cuda);
        }
        session_ = std::make_unique<Ort::Session>(env_, platform::ort_path(options.model).c_str(),
                                                 session_options);
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < session_->GetInputCount(); ++i) {
            auto name = session_->GetInputNameAllocated(i, allocator);
            input_names_.emplace_back(name.get());
        }
        for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.emplace_back(name.get());
        }
    }

    size_t input_count() const { return input_names_.size(); }

    // One denoise step: (x, feature, camera_R, timestep) -> predicted x1.
    // The temporal masks are bool in the graph and are always fully visible here,
    // because the clip is sampled at its own length.
    Tensor step(const Tensor& x, const Tensor& feature, const Tensor& camera_R, float time) {
        Tensor vtxt;
        vtxt.shape = {1, 1, kVtxt};
        vtxt.data.assign(kVtxt, 0.0f);
        Tensor timestep;
        timestep.shape = {1};
        timestep.data = {time};
        const size_t frames = static_cast<size_t>(x.shape[1]);
        if (mask_bytes_.size() != frames) mask_bytes_.assign(frames, 1);
        Tensor mask;
        mask.shape = {1, x.shape[1]};

        const Tensor* values[] = {&x, &feature, &camera_R, &vtxt, &timestep, &mask, &mask};
        if (input_names_.size() != 7)
            throw std::runtime_error("denoiser must expose 7 inputs, got " +
                                     std::to_string(input_names_.size()));
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> inputs;
        std::vector<const char*> names;
        std::vector<std::vector<int64_t>> shapes;
        inputs.reserve(7);
        names.reserve(7);
        shapes.reserve(7);
        for (int index = 0; index < 7; ++index) {
            const bool is_mask = index >= 5;
            const Tensor& tensor = *values[index];
            shapes.push_back(tensor.shape);
            if (is_mask) {
                inputs.push_back(Ort::Value::CreateTensor(
                    memory, mask_bytes_.data(), mask_bytes_.size(), shapes.back().data(),
                    shapes.back().size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL));
            } else {
                inputs.push_back(Ort::Value::CreateTensor<float>(
                    memory, const_cast<float*>(tensor.data.data()), tensor.data.size(),
                    shapes.back().data(), shapes.back().size()));
            }
            names.push_back(input_names_[static_cast<size_t>(index)].c_str());
        }
        const char* output_names[] = {output_names_[0].c_str()};
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(),
                                    inputs.size(), output_names, 1);
        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        Tensor result;
        result.shape = info.GetShape();
        const size_t total = info.GetElementCount();
        const float* data = outputs[0].GetTensorData<float>();
        result.data.assign(data, data + total);
        return result;
    }

private:
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<uint8_t> mask_bytes_;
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
        else if (arg == "--trace") options.trace = true;
        else if (arg == "--threads") options.threads = std::stoi(next());
        else if (arg == "--steps") options.steps = std::stoi(next());
        else throw std::runtime_error("unknown option " + arg);
    }
    if (options.model.empty()) throw std::runtime_error("--model is required");
    if (options.steps <= 0) throw std::runtime_error("--steps must be positive");
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    platform::binary_stdio();
    try {
        const Options options = parse_options(argc, argv);
        g_trace = options.trace;
        Denoiser denoiser(options);
        std::fprintf(stderr, "ready model=%s ep=%s steps=%d dim=%d\n", options.model.c_str(),
                     options.gpu ? "cuda" : "cpu", options.steps, kLatent);
        std::fflush(stderr);

        while (true) {
            uint32_t header[2] = {0, 0};
            if (!read_exact(header, sizeof(header))) return 0;
            if (header[0] != kRequestMagic) throw std::runtime_error("bad request magic");
            const uint32_t frames = header[1];
            if (frames == 0) return 0;
            if (frames > kMaxFrames) throw std::runtime_error("frame count out of range");

            Tensor x;
            x.shape = {1, static_cast<int64_t>(frames), kLatent};
            x.data.resize(static_cast<size_t>(frames) * kLatent);
            if (!read_exact(x.data.data(), x.data.size() * sizeof(float)))
                throw std::runtime_error("short latent read");

            Tensor feature;
            feature.shape = {1, static_cast<int64_t>(frames), kFeature};
            feature.data.resize(static_cast<size_t>(frames) * kFeature);
            if (!read_exact(feature.data.data(), feature.data.size() * sizeof(float)))
                throw std::runtime_error("short feature read");

            Tensor camera_R;
            camera_R.shape = {1, static_cast<int64_t>(frames), kCamera};
            camera_R.data.resize(static_cast<size_t>(frames) * kCamera);
            if (!read_exact(camera_R.data.data(), camera_R.data.size() * sizeof(float)))
                throw std::runtime_error("short camera read");

            const auto began = std::chrono::steady_clock::now();
            const float dt = 1.0f / options.steps;
            const float t_eps = dt;
            for (int step = 0; step < options.steps; ++step) {
                const float time = dt * step;
                Tensor predicted = denoiser.step(x, feature, camera_R, time);
                // pred_type == "x1": velocity = (x1 - x) / max(1 - t, 1/steps)
                const float denominator = std::max(1.0f - time, t_eps);
                for (size_t index = 0; index < x.data.size(); ++index)
                    x.data[index] += dt * (predicted.data[index] - x.data[index]) / denominator;
                if (g_trace) {
                    const auto now = std::chrono::steady_clock::now();
                    std::fprintf(stderr, "  [dit] step %d t=%.3f %.1f ms\n", step, time,
                                 std::chrono::duration<double, std::milli>(now - began).count());
                    std::fflush(stderr);
                }
            }
            const auto ended = std::chrono::steady_clock::now();
            const double elapsed_us =
                std::chrono::duration<double, std::micro>(ended - began).count();

            uint32_t response[4] = {kResponseMagic, frames, kLatent,
                                    static_cast<uint32_t>(elapsed_us)};
            if (!write_exact(response, sizeof(response))) return 0;
            if (!write_exact(x.data.data(), x.data.size() * sizeof(float))) return 0;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
