// Resident generic pose/backbone service (ViTPose, HMR2 and similar).
//
// The caller does cropping and normalization and sends ready NCHW float
// batches; this process owns the model session and runs the forward pass.
//
// usage: pose_service --model <model.onnx> [--gpu] [--threads 8]
//
// Protocol (binary, little-endian, stdin/stdout):
//   request : u32 'POS1' u32 count   (+ count * 3 * H * W float32; count=0 quits)
//   response: u32 'POS2' u32 count u32 ndim u32 elems u32 elapsed_us
//             (+ ndim * i64 per-sample shape, + count * elems float32)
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

constexpr uint32_t kRequestMagic = 0x31534F50u;   // 'POS1'
constexpr uint32_t kResponseMagic = 0x32534F50u;  // 'POS2'

struct Options {
    std::string model;
    bool gpu = false;
    bool probe = false;
    int threads = 8;
};


class PoseModel {
public:
    PoseModel(const Options& options) : env_(ORT_LOGGING_LEVEL_WARNING, "mocap_pose") {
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
        session_ = std::make_unique<Ort::Session>(env_, platform::ort_path(options.model).c_str(), session_options);

        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session_->GetInputNameAllocated(0, allocator);
        input_name_ = input_name.get();
        input_shape_ = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        input_type_ = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
        if (options.probe) {
            for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
                auto name = session_->GetOutputNameAllocated(i, allocator);
                output_names_.push_back(name.get());
            }
            return;
        }
        if (input_shape_.size() != 4) throw std::runtime_error("pose model expects a 4-D NCHW input");
        if (input_shape_[1] > 0 && input_shape_[1] != 3) throw std::runtime_error("pose model expects 3 channels");
        if (input_shape_[2] <= 0 || input_shape_[3] <= 0) throw std::runtime_error("pose model needs static H/W");
        height_ = input_shape_[2];
        width_ = input_shape_[3];
        dynamic_batch_ = input_shape_[0] <= 0;
        if (!dynamic_batch_ && input_shape_[0] != 1) throw std::runtime_error("unsupported static batch size");
        for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(name.get());
        }
        if (output_names_.size() != 1) throw std::runtime_error("pose model must expose one output");
    }

    int64_t height() const { return height_; }
    int64_t width() const { return width_; }
    const std::vector<int64_t>& input_shape() const { return input_shape_; }
    ONNXTensorElementDataType input_type() const { return input_type_; }
    bool dynamic_batch() const { return dynamic_batch_; }
    size_t output_count() const { return output_names_.size(); }

    std::vector<float> run(const float* input_data, int64_t count, std::vector<int64_t>& shape,
                           double& elapsed_us) {
        std::vector<int64_t> input_shape{count, 3, height_, width_};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input_data),
                                                    static_cast<size_t>(count) * 3 * height_ * width_,
                                                    input_shape.data(), input_shape.size());
        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_names_[0].c_str()};

        const auto began = std::chrono::steady_clock::now();
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
        const auto ended = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(ended - began).count();

        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        shape = info.GetShape();
        if (shape.empty() || shape[0] != count) throw std::runtime_error("unexpected pose output shape");
        const size_t total = info.GetElementCount();
        const float* data = outputs[0].GetTensorData<float>();
        return std::vector<float>(data, data + total);
    }

private:
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::vector<int64_t> input_shape_;
    std::vector<std::string> output_names_;
    int64_t height_ = 0;
    int64_t width_ = 0;
    ONNXTensorElementDataType input_type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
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
        else if (arg == "--probe") options.probe = true;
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
        PoseModel model(options);
        if (options.probe) {
            std::fprintf(stderr, "probe ok model=%s shape=[", options.model.c_str());
            for (size_t i = 0; i < model.input_shape().size(); ++i)
                std::fprintf(stderr, "%s%lld", i ? "," : "", static_cast<long long>(model.input_shape()[i]));
            std::fprintf(stderr, "] element_type=%d outputs=%zu ep=%s\n",
                         static_cast<int>(model.input_type()), model.output_count(),
                         options.gpu ? "cuda" : "cpu");
            return 0;
        }
        std::fprintf(stderr, "ready model=%s input=3x%lldx%lld dynamic_batch=%d ep=%s\n", options.model.c_str(),
                     static_cast<long long>(model.height()), static_cast<long long>(model.width()),
                     model.dynamic_batch() ? 1 : 0, options.gpu ? "cuda" : "cpu");
        std::fflush(stderr);

        const size_t sample_elems = static_cast<size_t>(3) * static_cast<size_t>(model.height()) *
                                    static_cast<size_t>(model.width());
        std::vector<float> batch;
        while (true) {
            uint32_t header[2] = {0, 0};
            if (!read_exact(header, sizeof(header))) return 0;
            if (header[0] != kRequestMagic) throw std::runtime_error("bad request magic");
            uint32_t remaining = header[1];
            if (remaining == 0) return 0;

            while (remaining) {
                const uint32_t count = model.dynamic_batch() ? remaining : 1;
                batch.resize(static_cast<size_t>(count) * sample_elems);
                if (!read_exact(batch.data(), batch.size() * sizeof(float)))
                    throw std::runtime_error("short tensor read");

                std::vector<int64_t> shape;
                double elapsed_us = 0.0;
                const std::vector<float> output = model.run(batch.data(), count, shape, elapsed_us);
                const size_t elems = output.size() / static_cast<size_t>(count);

                std::vector<int64_t> sample_shape(shape.begin() + 1, shape.end());
                if (elems == 0) sample_shape.clear();
                uint32_t response[5] = {kResponseMagic, count, static_cast<uint32_t>(sample_shape.size()),
                                        static_cast<uint32_t>(elems), static_cast<uint32_t>(elapsed_us)};
                if (!write_exact(response, sizeof(response))) return 0;
                if (!sample_shape.empty() &&
                    !write_exact(sample_shape.data(), sample_shape.size() * sizeof(int64_t)))
                    return 0;
                if (!write_exact(output.data(), output.size() * sizeof(float))) return 0;
                remaining -= count;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
