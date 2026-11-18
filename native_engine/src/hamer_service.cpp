// Resident HaMeR hand-pose service.
//
// The optional FlowHMR finger pass used to run HaMeR through the ExMR runtime,
// which drags torch and a second Python in. The network only has to turn a 256x192
// hand crop into 15 per-joint rotation matrices, and that graph is exported to
// ONNX, so the pass becomes a crop in numpy plus this call.
//
// usage: hamer_service --model <hand_pose.onnx> [--gpu] [--threads 4]
//
// Protocol (binary, little-endian, stdin/stdout). Pixels are float RGB in 0..1,
// laid out (count, 3, height, width) exactly as the crop pipeline produces them.
//   request : u32 'HMR1' u32 count u32 height u32 width  (+ count*3*h*w f32)
//             (count = 0 quits)
//   response: u32 'HMR2' u32 count u32 elapsed_us u32 dim (+ count*135 f32)
#include "gpu_limit.h"
#include <onnxruntime_cxx_api.h>
#include "platform.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kRequestMagic = 0x31524D48u;   // 'HMR1'
constexpr uint32_t kResponseMagic = 0x32524D48u;  // 'HMR2'
constexpr int kPoseDim = 15 * 9;                  // 15 joints, 3x3 rotation matrices
constexpr int kHeight = 256;
constexpr int kWidth = 192;
constexpr uint32_t kMaxBatch = 64;

struct Options {
    std::string model;
    bool gpu = false;
    int threads = 4;
};


class HandPose {
public:
    HandPose(const Options& options) : env_(ORT_LOGGING_LEVEL_WARNING, "hamer_hand") {
        // One fixed batch of hand crops per run means the graph can be captured as
        // a single CUDA graph (8.4 ms becomes ~7.5 ms). `hand_refine` pads its last
        // batch so the shape never changes; `HAMER_CUDA_GRAPH=0` turns it off.
        // TensorRT fuses this one hard: a batch of eight crops drops from 35 ms to
        // 10 ms. The device-bound path below is what keeps the per-call cost down,
        // so a TensorRT session uses it too. `HAMER_TENSORRT=1` selects it.
        if (options.gpu && platform::env("HAMER_TENSORRT") == "1") {
            try {
                open(options, true, true);
                captured_ = true;
                return;
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "[hamer] tensorrt unavailable (%s)\n", failure.what());
            }
        }
        const bool want_capture = options.gpu && platform::env("HAMER_CUDA_GRAPH") != "0";
        if (want_capture) {
            try {
                open(options, true, false);
                captured_ = true;
                return;
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "[hamer] cuda graph unavailable (%s)\n", failure.what());
            }
        }
        open(options, false, false);
    }

    ~HandPose() {
        binding_.reset();
        device_input_.clear();
        for (void* pointer : device_buffers_) device_allocator_->Free(device_allocator_, pointer);
        device_buffers_.clear();
        if (device_allocator_ != nullptr) Ort::GetApi().ReleaseAllocator(device_allocator_);
    }

private:
    void open(const Options& options, bool device_bound, bool tensorrt) {
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(options.threads);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (options.gpu && tensorrt) {
            OrtTensorRTProviderOptionsV2* fused = nullptr;
            Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&fused));
            std::filesystem::path cache = std::filesystem::path(options.model).parent_path() /
                                          "trt_cache";
            std::error_code ignored;
            std::filesystem::create_directories(cache, ignored);
            const std::string cache_text = cache.generic_string();
            const char* keys[] = {"device_id", "trt_fp16_enable", "trt_max_workspace_size",
                                  "trt_engine_cache_enable", "trt_engine_cache_path"};
            const char* texts[] = {"0", "1", "4294967296", "1", cache_text.c_str()};
            Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptions(fused, keys, texts, 5));
            session_options.AppendExecutionProvider_TensorRT_V2(*fused);
            Ort::GetApi().ReleaseTensorRTProviderOptions(fused);
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            cuda.gpu_mem_limit = gpu_limit::from_environment();
            cuda.arena_extend_strategy = 1;
            session_options.AppendExecutionProvider_CUDA(cuda);
        } else if (options.gpu) {
            if (device_bound) {
                OrtCUDAProviderOptionsV2* cuda = nullptr;
                Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&cuda));
                const char* keys[] = {"device_id", "enable_cuda_graph", "arena_extend_strategy",
                                      "gpu_mem_limit"};
                const std::string limit = std::to_string(gpu_limit::from_environment());
                const char* texts[] = {"0", "1", "1", limit.c_str()};
                Ort::ThrowOnError(Ort::GetApi().UpdateCUDAProviderOptions(cuda, keys, texts, 4));
                session_options.AppendExecutionProvider_CUDA_V2(*cuda);
                Ort::GetApi().ReleaseCUDAProviderOptions(cuda);
            } else {
                OrtCUDAProviderOptions cuda{};
                cuda.device_id = 0;
                cuda.gpu_mem_limit = gpu_limit::from_environment();
                // 2.7 GB of fp32 weights on an 8 GiB card: grow the arena exactly as
                // requested instead of the default power-of-two reservation.
                cuda.arena_extend_strategy = 1;  // kSameAsRequested
                session_options.AppendExecutionProvider_CUDA(cuda);
            }
        }
        session_ = std::make_unique<Ort::Session>(env_, platform::ort_path(options.model).c_str(),
                                                 session_options);
        Ort::AllocatorWithDefaultOptions allocator;
        auto input = session_->GetInputNameAllocated(0, allocator);
        input_name_ = input.get();
        auto output = session_->GetOutputNameAllocated(0, allocator);
        output_name_ = output.get();
    }

public:
    std::vector<float> run(const std::vector<float>& pixels, uint32_t count, double& elapsed_us) {
        if (captured_) return run_captured(pixels, count, elapsed_us);
        const int64_t shape[4] = {static_cast<int64_t>(count), 3, kHeight, kWidth};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(
            memory, const_cast<float*>(pixels.data()), pixels.size(), shape, 4);
        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_name_.c_str()};
        const auto began = std::chrono::steady_clock::now();
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, &input, 1,
                                     output_names, 1);
        const auto ended = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(ended - began).count();
        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        const size_t total = info.GetElementCount();
        if (total != static_cast<size_t>(count) * kPoseDim)
            throw std::runtime_error("unexpected hand-pose output shape");
        const float* data = outputs[0].GetTensorData<float>();
        return std::vector<float>(data, data + total);
    }

private:
    // Capture needs every input and output on the device, so the buffers are made
    // once for the first batch and reused; the client pads its last batch so the
    // shape never changes.
    void bind_capture(const std::vector<float>& pixels, uint32_t count) {
        Ort::ThrowOnError(Ort::GetApi().CreateAllocator(*session_, device_memory_, &device_allocator_));
        binding_ = std::make_unique<Ort::IoBinding>(*session_);
        void* pointer = device_allocator_->Alloc(device_allocator_, pixels.size() * sizeof(float));
        device_buffers_.push_back(pointer);
        captured_count_ = count;
        captured_floats_ = pixels.size();
        captured_shape_ = {static_cast<int64_t>(count), 3, kHeight, kWidth};
        device_input_.push_back(Ort::Value::CreateTensor<float>(
            device_memory_, static_cast<float*>(pointer), pixels.size(), captured_shape_.data(),
            captured_shape_.size()));
        binding_->BindInput(input_name_.c_str(), device_input_.back());
        binding_->BindOutput(output_name_.c_str(), device_memory_);
    }

    std::vector<float> run_captured(const std::vector<float>& pixels, uint32_t count,
                                    double& elapsed_us) {
        if (device_input_.empty()) bind_capture(pixels, count);
        if (pixels.size() != captured_floats_)
            throw std::runtime_error("the captured hand-pose graph is fixed at " +
                                     std::to_string(captured_count_) + " crops");
        const auto began = std::chrono::steady_clock::now();
        if (!platform::device_copy_to(device_input_[0].GetTensorMutableData<void>(), pixels.data(),
                                      pixels.size() * sizeof(float)))
            throw std::runtime_error("cannot copy the hand crops to the device");
        session_->Run(Ort::RunOptions{nullptr}, *binding_);
        binding_->SynchronizeOutputs();
        const auto ended = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(ended - began).count();
        auto values = binding_->GetOutputValues();
        auto info = values[0].GetTensorTypeAndShapeInfo();
        const size_t total = info.GetElementCount();
        if (total != static_cast<size_t>(count) * kPoseDim)
            throw std::runtime_error("unexpected hand-pose output shape");
        captured_host_.resize(total);
        if (!platform::device_copy_from(captured_host_.data(), values[0].GetTensorData<float>(),
                                        total * sizeof(float)))
            throw std::runtime_error("cannot copy the hand pose to the host");
        return captured_host_;
    }

    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::string output_name_;
    bool captured_ = false;
    Ort::MemoryInfo device_memory_{"Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault};
    OrtAllocator* device_allocator_ = nullptr;
    std::vector<void*> device_buffers_;
    std::vector<Ort::Value> device_input_;
    std::unique_ptr<Ort::IoBinding> binding_;
    uint32_t captured_count_ = 0;
    size_t captured_floats_ = 0;
    std::vector<int64_t> captured_shape_;
    std::vector<float> captured_host_;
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
        HandPose model(options);
        std::fprintf(stderr, "ready model=%s ep=%s\n", options.model.c_str(),
                     options.gpu ? "cuda" : "cpu");
        std::fflush(stderr);

        std::vector<float> pixels;
        while (true) {
            uint32_t header[4] = {0, 0, 0, 0};
            if (!read_exact(header, sizeof(header))) return 0;
            if (header[0] != kRequestMagic) throw std::runtime_error("bad request magic");
            const uint32_t count = header[1];
            if (count == 0) return 0;
            if (count > kMaxBatch) throw std::runtime_error("batch too large");
            if (header[2] != kHeight || header[3] != kWidth)
                throw std::runtime_error("unexpected crop geometry");
            pixels.resize(static_cast<size_t>(count) * 3 * kHeight * kWidth);
            if (!read_exact(pixels.data(), pixels.size() * sizeof(float)))
                throw std::runtime_error("short pixel read");

            double elapsed_us = 0.0;
            const std::vector<float> pose = model.run(pixels, count, elapsed_us);
            uint32_t response[4] = {kResponseMagic, count, static_cast<uint32_t>(elapsed_us),
                                    kPoseDim};
            if (!write_exact(response, sizeof(response))) return 0;
            if (!write_exact(pose.data(), pose.size() * sizeof(float))) return 0;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
