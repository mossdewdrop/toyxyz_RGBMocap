// Resident OSNet x0.25 appearance encoder.
//
// Replaces ultralytics' ReID forward pass with ONNX Runtime C++ so person
// discovery can embed crops without torch.
//
// usage: reid_service --model osnet_x0_25.onnx [--gpu] [--threads 8]
//
// Protocol (binary, little-endian, stdin/stdout). Crops are RGB uint8
// 256x128 already resized by the caller; normalization happens here.
//   request : u32 'RID1' u32 count  (+ count * 256 * 128 * 3 bytes; count=0 quits)
//   response: u32 'RID2' u32 count u32 dim u32 elapsed_us  (+ count*dim float32)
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

constexpr uint32_t kRequestMagic = 0x31444952u;   // 'RID1'
constexpr uint32_t kResponseMagic = 0x32444952u;  // 'RID2'
constexpr int kHeight = 256;
constexpr int kWidth = 128;
constexpr size_t kCropBytes = static_cast<size_t>(kHeight) * kWidth * 3;
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

struct Options {
    std::string model;
    bool gpu = false;
    int threads = 8;
};


class Encoder {
public:
    Encoder(const Options& options) : env_(ORT_LOGGING_LEVEL_WARNING, "mocap_reid") {
        // Capture needs one fixed batch, and the caller sends however many people it
        // found, so this stays opt-in: padding to one batch cost more than the
        // captured graph saved.
        if (options.gpu && platform::env("REID_CUDA_GRAPH") == "1") {
            try {
                open(options, true);
                captured_ = true;
                return;
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "[reid] cuda graph unavailable (%s)\n", failure.what());
            }
        }
        open(options, false);
    }

    ~Encoder() {
        binding_.reset();
        device_input_.clear();
        for (void* pointer : device_buffers_) device_allocator_->Free(device_allocator_, pointer);
        device_buffers_.clear();
        if (device_allocator_ != nullptr) Ort::GetApi().ReleaseAllocator(device_allocator_);
    }

    void open(const Options& options, bool capture) {
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(options.threads);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (options.gpu) {
            if (capture) {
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
                if (gpu_limit::low_memory()) cuda.arena_extend_strategy = 1;
                session_options.AppendExecutionProvider_CUDA(cuda);
            }
        }
        session_ = std::make_unique<Ort::Session>(env_, platform::ort_path(options.model).c_str(), session_options);

        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session_->GetInputNameAllocated(0, allocator);
        input_name_ = input_name.get();
        input_shape_ = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (input_shape_.size() != 4) throw std::runtime_error("encoder expects a 4-D NCHW input");
        if (input_shape_[2] > 0 && input_shape_[2] != kHeight) throw std::runtime_error("unexpected crop height");
        if (input_shape_[3] > 0 && input_shape_[3] != kWidth) throw std::runtime_error("unexpected crop width");
        dynamic_batch_ = input_shape_[0] <= 0;
        if (!dynamic_batch_ && input_shape_[0] != 1) throw std::runtime_error("unsupported static batch size");
        for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(name.get());
        }
    }

    bool dynamic_batch() const { return dynamic_batch_; }
    int64_t static_batch() const { return input_shape_[0]; }

    // Crops are RGB uint8; converts to normalized float CHW in place-per-row.
    std::vector<float> embed(const uint8_t* crops, int64_t count, int64_t& dim, double& elapsed_us) {
        const size_t plane = static_cast<size_t>(kHeight) * kWidth;
        tensor_.resize(static_cast<size_t>(count) * 3 * plane);
        for (int64_t n = 0; n < count; ++n) {
            const uint8_t* crop = crops + static_cast<size_t>(n) * kCropBytes;
            float* base = tensor_.data() + static_cast<size_t>(n) * 3 * plane;
            for (int c = 0; c < 3; ++c) {
                float* channel = base + static_cast<size_t>(c) * plane;
                for (size_t i = 0; i < plane; ++i) {
                    const float value = static_cast<float>(crop[i * 3 + c]) / 255.0f;
                    channel[i] = (value - kMean[c]) / kStd[c];
                }
            }
        }

        std::vector<int64_t> shape{count, 3, kHeight, kWidth};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(memory, tensor_.data(), tensor_.size(),
                                                    shape.data(), shape.size());
        const char* input_names[] = {input_name_.c_str()};
        std::vector<const char*> output_names;
        for (const auto& name : output_names_) output_names.push_back(name.c_str());

        std::vector<float> result;
        const auto began = std::chrono::steady_clock::now();
        if (captured_) {
            run_captured(count, result, dim);
        } else {
            auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, &input, 1,
                                         output_names.data(), output_names.size());
            auto info = outputs[0].GetTensorTypeAndShapeInfo();
            const std::vector<int64_t> out_shape = info.GetShape();
            if (out_shape.size() != 2 || out_shape[0] != count)
                throw std::runtime_error("unexpected encoder output");
            dim = out_shape[1];
            const float* data = outputs[0].GetTensorData<float>();
            result.assign(data, data + static_cast<size_t>(dim) * count);
        }
        const auto ended = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(ended - began).count();
        for (int64_t n = 0; n < count; ++n) {
            float* row = result.data() + static_cast<size_t>(n) * dim;
            double norm = 0.0;
            for (int64_t i = 0; i < dim; ++i) norm += static_cast<double>(row[i]) * row[i];
            norm = std::sqrt(norm);
            const float scale = norm > 0.0 ? static_cast<float>(1.0 / norm) : 0.0f;
            for (int64_t i = 0; i < dim; ++i) row[i] *= scale;
        }
        return result;
    }

private:
    void bind_capture(int64_t count) {
        Ort::ThrowOnError(Ort::GetApi().CreateAllocator(*session_, device_memory_, &device_allocator_));
        binding_ = std::make_unique<Ort::IoBinding>(*session_);
        void* pointer = device_allocator_->Alloc(device_allocator_, tensor_.size() * sizeof(float));
        device_buffers_.push_back(pointer);
        captured_shape_ = {count, 3, kHeight, kWidth};
        device_input_.push_back(Ort::Value::CreateTensor<float>(
            device_memory_, static_cast<float*>(pointer), tensor_.size(), captured_shape_.data(),
            captured_shape_.size()));
        binding_->BindInput(input_name_.c_str(), device_input_.back());
        for (const auto& name : output_names_) binding_->BindOutput(name.c_str(), device_memory_);
    }

    void run_captured(int64_t count, std::vector<float>& out, int64_t& dim) {
        if (device_input_.empty()) bind_capture(count);
        if (tensor_.size() != device_input_[0].GetTensorTypeAndShapeInfo().GetElementCount())
            throw std::runtime_error("the captured encoder is fixed at one batch size");
        if (!platform::device_copy_to(device_input_[0].GetTensorMutableData<void>(), tensor_.data(),
                                      tensor_.size() * sizeof(float)))
            throw std::runtime_error("cannot copy the crops to the device");
        session_->Run(Ort::RunOptions{nullptr}, *binding_);
        binding_->SynchronizeOutputs();
        auto values = binding_->GetOutputValues();
        auto info = values[0].GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> shape = info.GetShape();
        if (shape.size() != 2 || shape[0] != count)
            throw std::runtime_error("unexpected encoder output");
        dim = shape[1];
        const size_t total = info.GetElementCount();
        out.resize(total);
        if (!platform::device_copy_from(out.data(), values[0].GetTensorData<float>(),
                                        total * sizeof(float)))
            throw std::runtime_error("cannot copy the embedding to the host");
    }

    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::vector<int64_t> input_shape_;
    std::vector<std::string> output_names_;
    bool captured_ = false;
    Ort::MemoryInfo device_memory_{"Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault};
    OrtAllocator* device_allocator_ = nullptr;
    std::vector<void*> device_buffers_;
    std::vector<Ort::Value> device_input_;
    std::unique_ptr<Ort::IoBinding> binding_;
    std::vector<int64_t> captured_shape_;
    std::vector<float> tensor_;
    bool dynamic_batch_ = false;
};

bool read_exact(void* dst, size_t bytes) {
    return std::fread(dst, 1, bytes, stdin) == bytes;
}

bool write_exact(const void* src, size_t bytes) {
    return std::fwrite(src, 1, bytes, stdout) == bytes && std::fflush(stdout) == 0;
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
        Encoder encoder(options);
        std::fprintf(stderr, "ready model=%s crop=%dx%d dynamic_batch=%d ep=%s\n", options.model.c_str(),
                     kWidth, kHeight, encoder.dynamic_batch() ? 1 : 0, options.gpu ? "cuda" : "cpu");
        std::fflush(stderr);

        std::vector<uint8_t> crops;
        while (true) {
            uint32_t header[2] = {0, 0};
            if (!read_exact(header, sizeof(header))) return 0;
            if (header[0] != kRequestMagic) throw std::runtime_error("bad request magic");
            const uint32_t count = header[1];
            if (count == 0) return 0;

            uint32_t remaining = count;
            while (remaining) {
                const uint32_t chunk = encoder.dynamic_batch() ? remaining : 1;
                crops.resize(static_cast<size_t>(chunk) * kCropBytes);
                if (!read_exact(crops.data(), crops.size())) throw std::runtime_error("short crop read");
                int64_t dim = 0;
                double elapsed_us = 0.0;
                const std::vector<float> embeddings = encoder.embed(crops.data(), chunk, dim, elapsed_us);
                uint32_t response[4] = {kResponseMagic, chunk, static_cast<uint32_t>(dim),
                                        static_cast<uint32_t>(elapsed_us)};
                if (!write_exact(response, sizeof(response))) return 0;
                if (!write_exact(embeddings.data(), embeddings.size() * sizeof(float))) return 0;
                remaining -= chunk;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
