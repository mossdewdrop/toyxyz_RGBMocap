// Resident YOLOv8 detector service.
//
// Replaces the Python detector path (ultralytics predict + letterbox + NMS)
// with ONNX Runtime C++ so the AI inference can run without torch.
//
// usage: detector_service --model yolov8x.onnx [--gpu] [--imgsz 640]
//                         [--conf 0.35] [--iou 0.7] [--max-det 300] [--classes 0]
//
// Protocol (binary, little-endian, stdin/stdout):
//   request : u32 magic('TRK1') u32 count u32 width u32 height u32 index u32 pad
//             followed by count * width * height * 3 raw BGR bytes
//   response: u32 magic('PSR2') u32 index u32 elapsed_us u32 total
//             u32 magick('PSD1')
//             then total * (f32 x1 f32 y1 f32 x2 f32 y2 f32 conf i32 class)
#include "gpu_limit.h"
#include <onnxruntime_cxx_api.h>
#include "platform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kRequestMagic = 0x314B5254u;   // 'TRK1'
constexpr uint32_t kResponseMagic = 0x32525350u;  // 'PSR2'
constexpr uint32_t kDetectionsMagic = 0x31445350u;  // 'PSD1'
constexpr int kStride = 32;
constexpr uint8_t kPadValue = 114;

struct Options {
    std::string model;
    bool gpu = false;
    int imgsz = 640;
    float conf = 0.35f;
    float iou = 0.7f;
    int max_det = 300;
    std::vector<int> classes{0};
    int threads = 8;
    std::string dump_input;
};

struct Detection {
    float x1, y1, x2, y2, conf;
    int cls;
};

struct LetterBox {
    int resize_w = 0, resize_h = 0;
    int pad_left = 0, pad_top = 0;
    float gain = 1.0f;
};


// OpenCV INTER_LINEAR uses half-pixel centres; replicate that mapping so the
// detector sees the same image ultralytics would have produced.
void resize_bilinear(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    const float scale_x = static_cast<float>(sw) / static_cast<float>(dw);
    const float scale_y = static_cast<float>(sh) / static_cast<float>(dh);
    for (int y = 0; y < dh; ++y) {
        const float fy = (y + 0.5f) * scale_y - 0.5f;
        int y0 = static_cast<int>(std::floor(fy));
        const float wy = fy - static_cast<float>(y0);
        int y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y1 < 0) y1 = 0;
        if (y0 > sh - 1) y0 = sh - 1;
        if (y1 > sh - 1) y1 = sh - 1;
        const uint8_t* row0 = src + static_cast<size_t>(y0) * sw * 3;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * sw * 3;
        uint8_t* out = dst + static_cast<size_t>(y) * dw * 3;
        for (int x = 0; x < dw; ++x) {
            const float fx = (x + 0.5f) * scale_x - 0.5f;
            int x0 = static_cast<int>(std::floor(fx));
            const float wx = fx - static_cast<float>(x0);
            int x1 = x0 + 1;
            if (x0 < 0) x0 = 0;
            if (x1 < 0) x1 = 0;
            if (x0 > sw - 1) x0 = sw - 1;
            if (x1 > sw - 1) x1 = sw - 1;
            for (int c = 0; c < 3; ++c) {
                const float v00 = row0[static_cast<size_t>(x0) * 3 + c];
                const float v01 = row0[static_cast<size_t>(x1) * 3 + c];
                const float v10 = row1[static_cast<size_t>(x0) * 3 + c];
                const float v11 = row1[static_cast<size_t>(x1) * 3 + c];
                const float top = v00 + (v01 - v00) * wx;
                const float bottom = v10 + (v11 - v10) * wx;
                const float value = top + (bottom - top) * wy;
                out[static_cast<size_t>(x) * 3 + c] =
                    static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::floor(value + 0.5f))));
            }
        }
    }
}

LetterBox plan_letterbox(int width, int height, int imgsz) {
    LetterBox plan;
    const float r = std::min(static_cast<float>(imgsz) / static_cast<float>(height),
                             static_cast<float>(imgsz) / static_cast<float>(width));
    plan.resize_w = static_cast<int>(std::floor(width * r + 0.5f));
    plan.resize_h = static_cast<int>(std::floor(height * r + 0.5f));
    const float dw = (imgsz - plan.resize_w) * 0.5f;
    const float dh = (imgsz - plan.resize_h) * 0.5f;
    plan.pad_left = static_cast<int>(std::floor(dw - 0.1f + 0.5f));
    plan.pad_top = static_cast<int>(std::floor(dh - 0.1f + 0.5f));
    // scale_boxes derives gain from the unrounded target size.
    plan.gain = std::min(static_cast<float>(imgsz) / static_cast<float>(height),
                         static_cast<float>(imgsz) / static_cast<float>(width));
    return plan;
}

// BGR source -> RGB CHW float32 / 255, letterboxed to imgsz x imgsz.
void preprocess(const uint8_t* bgr, int width, int height, const LetterBox& plan, int imgsz,
                std::vector<uint8_t>& resized, std::vector<uint8_t>& canvas,
                std::vector<float>& tensor) {
    resized.resize(static_cast<size_t>(plan.resize_w) * plan.resize_h * 3);
    resize_bilinear(bgr, width, height, resized.data(), plan.resize_w, plan.resize_h);

    canvas.assign(static_cast<size_t>(imgsz) * imgsz * 3, kPadValue);
    for (int y = 0; y < plan.resize_h; ++y) {
        const int ty = y + plan.pad_top;
        if (ty < 0 || ty >= imgsz) continue;
        std::memcpy(canvas.data() + (static_cast<size_t>(ty) * imgsz + plan.pad_left) * 3,
                    resized.data() + static_cast<size_t>(y) * plan.resize_w * 3,
                    static_cast<size_t>(plan.resize_w) * 3);
    }

    const size_t plane = static_cast<size_t>(imgsz) * imgsz;
    tensor.resize(plane * 3);
    for (int y = 0; y < imgsz; ++y) {
        for (int x = 0; x < imgsz; ++x) {
            const size_t src = (static_cast<size_t>(y) * imgsz + x) * 3;
            const size_t dst = static_cast<size_t>(y) * imgsz + x;
            tensor[dst] = static_cast<float>(canvas[src + 2]) / 255.0f;
            tensor[plane + dst] = static_cast<float>(canvas[src + 1]) / 255.0f;
            tensor[plane * 2 + dst] = static_cast<float>(canvas[src]) / 255.0f;
        }
    }
}

// ONNX Runtime picks the cuDNN convolution plan per process — `Exhaustive` benchmarks the
// convolutions when the session is created and `Heuristic` re-queries cuDNN — so two runs can
// use different kernels and return scores that differ in their last bits. On the fixture that
// moved detections: every frame of every pair of runs differed, by up to 2.8e-2 in score.
//
// It costs about half this stage's throughput to forbid, and the reference application is not
// reproducible either, so the product keeps ORT's choice. `RGB_MOCAP_CUDNN_ALGO=DEFAULT` pins
// it, which is what the parity check sets: with a fixed plan two runs are bit-identical and the
// two entry points of this service agree exactly.
struct ConvPlan {
    bool set = false;
    OrtCudnnConvAlgoSearch search = OrtCudnnConvAlgoSearchExhaustive;
    const char* text = "EXHAUSTIVE";
};

ConvPlan conv_plan() {
    ConvPlan plan;
    const std::string value = platform::env("RGB_MOCAP_CUDNN_ALGO");
    if (value == "DEFAULT") plan = {true, OrtCudnnConvAlgoSearchDefault, "DEFAULT"};
    else if (value == "HEURISTIC") plan = {true, OrtCudnnConvAlgoSearchHeuristic, "HEURISTIC"};
    else if (value == "EXHAUSTIVE") plan = {true, OrtCudnnConvAlgoSearchExhaustive, "EXHAUSTIVE"};
    return plan;
}

float box_iou(const Detection& a, const Detection& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float w = std::max(0.0f, x2 - x1);
    const float h = std::max(0.0f, y2 - y1);
    const float inter = w * h;
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

class Detector {
public:
    Detector(const Options& options) : options_(options), env_(ORT_LOGGING_LEVEL_WARNING, "mocap_detector") {
        // One fixed frame per run means the whole graph can be captured: 11.7 ms
        // becomes 9.0 ms. Capture needs a session the CUDA provider takes whole
        // and static shapes, so a failure falls back to the ordinary session.
        // TensorRT fuses YOLOv8 harder than a captured CUDA graph does: 9.0 ms
        // becomes about 5 ms a frame. `DETECTOR_TENSORRT=1` selects it; the
        // device-bound path below is reused so the per-call copies stay cheap.
        if (options_.gpu && platform::env("DETECTOR_TENSORRT") == "1") {
            try {
                open(true, true);
                captured_ = true;
                return;
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "[detector] tensorrt unavailable (%s)\n", failure.what());
            }
        }
        const bool want_capture = options_.gpu && platform::env("DETECTOR_CUDA_GRAPH") != "0";
        if (want_capture) {
            try {
                open(true, false);
                captured_ = true;
                return;
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "[detector] cuda graph unavailable (%s)\n", failure.what());
            }
        }
        open(false, false);
    }

    ~Detector() {
        binding_.reset();
        device_inputs_.clear();
        for (void* pointer : device_buffers_) device_allocator_->Free(device_allocator_, pointer);
        device_buffers_.clear();
        if (device_allocator_ != nullptr) Ort::GetApi().ReleaseAllocator(device_allocator_);
    }

private:
    void open(bool capture, bool tensorrt) {
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(options_.threads);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (options_.gpu && tensorrt) {
            OrtTensorRTProviderOptionsV2* fused = nullptr;
            Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&fused));
            std::filesystem::path cache =
                std::filesystem::path(options_.model).parent_path() / "trt_cache";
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
            const ConvPlan plan = conv_plan();
            if (plan.set) cuda.cudnn_conv_algo_search = plan.search;
            if (gpu_limit::low_memory()) cuda.arena_extend_strategy = 1;
            session_options.AppendExecutionProvider_CUDA(cuda);
        } else if (options_.gpu) {
            if (capture) {
                OrtCUDAProviderOptionsV2* cuda = nullptr;
                Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&cuda));
                // The plan travels in the same option list; see `conv_plan`.
                const ConvPlan plan = conv_plan();
                const int count = plan.set ? 5 : 4;
                const char* keys[] = {"device_id", "enable_cuda_graph", "arena_extend_strategy",
                                      "gpu_mem_limit", "cudnn_conv_algo_search"};
                const std::string limit = std::to_string(gpu_limit::from_environment());
                const char* texts[] = {"0", "1", "kSameAsRequested", limit.c_str(), plan.text};
                Ort::ThrowOnError(
                    Ort::GetApi().UpdateCUDAProviderOptions(cuda, keys, texts, count));
                session_options.AppendExecutionProvider_CUDA_V2(*cuda);
                Ort::GetApi().ReleaseCUDAProviderOptions(cuda);
            } else {
                OrtCUDAProviderOptions cuda{};
                cuda.device_id = 0;
                cuda.gpu_mem_limit = gpu_limit::from_environment();
                const ConvPlan plan = conv_plan();
                if (plan.set) cuda.cudnn_conv_algo_search = plan.search;
                if (gpu_limit::low_memory()) cuda.arena_extend_strategy = 1;
                session_options.AppendExecutionProvider_CUDA(cuda);
            }
        }
        session_ = std::make_unique<Ort::Session>(env_, platform::ort_path(options_.model).c_str(), session_options);

        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session_->GetInputNameAllocated(0, allocator);
        input_name_ = input_name.get();
        input_shape_ = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
            auto name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(name.get());
        }
        batch_mode_ = input_shape_.size() == 4 && input_shape_[0] <= 0;
        if (input_shape_.size() != 4) throw std::runtime_error("detector expects a 4-D NCHW input");
        if (!batch_mode_ && input_shape_[0] != 1) throw std::runtime_error("unsupported static batch size");
        for (size_t i = 2; i < 4; ++i) {
            if (input_shape_[i] > 0 && input_shape_[i] != options_.imgsz) {
                throw std::runtime_error("model input size does not match --imgsz");
            }
        }
    }

public:
    bool dynamic_batch() const { return batch_mode_; }
    const std::vector<int64_t>& input_shape() const { return input_shape_; }

    std::vector<Detection> detect(const uint8_t* bgr, int width, int height, double& elapsed_us) {
        const int imgsz = options_.imgsz;
        const LetterBox plan = plan_letterbox(width, height, imgsz);
        preprocess(bgr, width, height, plan, imgsz, resized_, canvas_, tensor_);

        if (!options_.dump_input.empty() && !dumped_) {
            std::FILE* dump = std::fopen(options_.dump_input.c_str(), "wb");
            if (!dump) throw std::runtime_error("cannot open dump path");
            std::fwrite(tensor_.data(), sizeof(float), tensor_.size(), dump);
            std::fclose(dump);
            std::fprintf(stderr, "dumped input tensor %zu floats\n", tensor_.size());
            dumped_ = true;
        }

        std::vector<int64_t> shape{1, 3, imgsz, imgsz};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor<float>(memory, tensor_.data(), tensor_.size(),
                                                   shape.data(), shape.size());
        const char* input_names[] = {input_name_.c_str()};
        std::vector<const char*> output_names;
        for (const auto& name : output_names_) output_names.push_back(name.c_str());

        const auto began = std::chrono::steady_clock::now();
        auto outputs = captured_ ? run_captured()
                                 : session_->Run(Ort::RunOptions{nullptr}, input_names, &input, 1,
                                                 output_names.data(), output_names.size());
        const auto ended = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(ended - began).count();

        auto info = outputs[0].GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> out_shape = info.GetShape();
        if (out_shape.size() != 3 || out_shape[0] != 1) throw std::runtime_error("unexpected detector output rank");
        const int64_t channels = out_shape[1];
        const int64_t anchors = out_shape[2];
        const float* data = outputs[0].GetTensorData<float>();

        std::vector<Detection> candidates;
        candidates.reserve(256);
        for (int64_t a = 0; a < anchors; ++a) {
            float best = -1.0f;
            int best_cls = -1;
            for (int cls : options_.classes) {
                if (cls + 4 >= channels) continue;
                const float score = data[static_cast<int64_t>(cls + 4) * anchors + a];
                if (score > best) {
                    best = score;
                    best_cls = cls;
                }
            }
            if (best_cls < 0 || best <= options_.conf) continue;
            const float cx = data[a];
            const float cy = data[anchors + a];
            const float w = data[anchors * 2 + a];
            const float h = data[anchors * 3 + a];
            candidates.push_back({cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f, best, best_cls});
        }

        // `std::sort` is not stable and this comparator saw only the score, so equal or
        // near-equal candidates came out in an arbitrary order — and the greedy pass below
        // suppresses whichever it meets first, so the *kept* set itself changed between two
        // runs of the same build (measured: worst-case difference 3.84 px on one run and
        // 19.47 px on the next). A total order makes the result a function of the scores.
        std::sort(candidates.begin(), candidates.end(),
                  [](const Detection& a, const Detection& b) {
                      if (a.conf != b.conf) return a.conf > b.conf;
                      if (a.cls != b.cls) return a.cls < b.cls;
                      if (a.x1 != b.x1) return a.x1 < b.x1;
                      if (a.y1 != b.y1) return a.y1 < b.y1;
                      if (a.x2 != b.x2) return a.x2 < b.x2;
                      return a.y2 < b.y2;
                  });
        if (static_cast<int>(candidates.size()) > options_.max_det * 100) candidates.resize(options_.max_det * 100);

        std::vector<Detection> kept;
        for (const auto& candidate : candidates) {
            bool suppressed = false;
            for (const auto& accepted : kept) {
                if (accepted.cls != candidate.cls) continue;
                if (box_iou(candidate, accepted) > options_.iou) {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed) continue;
            kept.push_back(candidate);
            if (static_cast<int>(kept.size()) >= options_.max_det) break;
        }

        const float gain = plan.gain > 0.0f ? plan.gain : 1.0f;
        for (auto& det : kept) {
            det.x1 = (det.x1 - static_cast<float>(plan.pad_left)) / gain;
            det.x2 = (det.x2 - static_cast<float>(plan.pad_left)) / gain;
            det.y1 = (det.y1 - static_cast<float>(plan.pad_top)) / gain;
            det.y2 = (det.y2 - static_cast<float>(plan.pad_top)) / gain;
            det.x1 = std::min(std::max(det.x1, 0.0f), static_cast<float>(width));
            det.x2 = std::min(std::max(det.x2, 0.0f), static_cast<float>(width));
            det.y1 = std::min(std::max(det.y1, 0.0f), static_cast<float>(height));
            det.y2 = std::min(std::max(det.y2, 0.0f), static_cast<float>(height));
        }
        return kept;
    }

private:
    // Capture needs every input and output on the device, so the buffers are
    // allocated once and reused; each run is then one copy in, one graph launch
    // and one copy out.
    void bind_capture() {
        Ort::ThrowOnError(Ort::GetApi().CreateAllocator(*session_, device_memory_, &device_allocator_));
        binding_ = std::make_unique<Ort::IoBinding>(*session_);
        void* pointer = device_allocator_->Alloc(device_allocator_, tensor_.size() * sizeof(float));
        device_buffers_.push_back(pointer);
        captured_input_shape_ = {1, 3, options_.imgsz, options_.imgsz};
        device_inputs_.push_back(Ort::Value::CreateTensor<float>(
            device_memory_, static_cast<float*>(pointer), tensor_.size(),
            captured_input_shape_.data(), captured_input_shape_.size()));
        binding_->BindInput(input_name_.c_str(), device_inputs_.back());
        for (const auto& name : output_names_) binding_->BindOutput(name.c_str(), device_memory_);
    }

    std::vector<Ort::Value> run_captured() {
        if (device_inputs_.empty()) bind_capture();
        if (!platform::device_copy_to(device_inputs_[0].GetTensorMutableData<void>(), tensor_.data(),
                                      tensor_.size() * sizeof(float)))
            throw std::runtime_error("cannot copy the detector input to the device");
        session_->Run(Ort::RunOptions{nullptr}, *binding_);
        binding_->SynchronizeOutputs();
        auto values = binding_->GetOutputValues();
        auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        captured_shapes_.clear();
        captured_host_.assign(values.size(), {});
        std::vector<Ort::Value> host;
        for (size_t index = 0; index < values.size(); ++index) {
            auto info = values[index].GetTensorTypeAndShapeInfo();
            captured_shapes_.push_back(info.GetShape());
            const size_t total = info.GetElementCount();
            captured_host_[index].resize(total);
            if (!platform::device_copy_from(captured_host_[index].data(),
                                            values[index].GetTensorData<float>(),
                                            total * sizeof(float)))
                throw std::runtime_error("cannot copy the detector output to the host");
            host.push_back(Ort::Value::CreateTensor<float>(
                cpu, captured_host_[index].data(), total, captured_shapes_.back().data(),
                captured_shapes_.back().size()));
        }
        return host;
    }

    Options options_;
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::vector<int64_t> input_shape_;
    std::vector<std::string> output_names_;
    bool batch_mode_ = false;
    bool dumped_ = false;
    std::vector<uint8_t> resized_;
    std::vector<uint8_t> canvas_;
    std::vector<float> tensor_;
    bool captured_ = false;
    Ort::MemoryInfo device_memory_{"Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault};
    OrtAllocator* device_allocator_ = nullptr;
    std::vector<void*> device_buffers_;
    std::vector<Ort::Value> device_inputs_;
    std::unique_ptr<Ort::IoBinding> binding_;
    std::vector<int64_t> captured_input_shape_;
    std::vector<std::vector<int64_t>> captured_shapes_;
    std::vector<std::vector<float>> captured_host_;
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
        else if (arg == "--imgsz") options.imgsz = std::stoi(next());
        else if (arg == "--conf") options.conf = std::stof(next());
        else if (arg == "--iou") options.iou = std::stof(next());
        else if (arg == "--max-det") options.max_det = std::stoi(next());
        else if (arg == "--threads") options.threads = std::stoi(next());
        else if (arg == "--dump-input") options.dump_input = next();
        else if (arg == "--classes") {
            options.classes.clear();
            std::string text = next();
            size_t start = 0;
            while (start <= text.size()) {
                const size_t comma = text.find(',', start);
                const std::string item = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (!item.empty()) options.classes.push_back(std::stoi(item));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else {
            throw std::runtime_error("unknown option " + arg);
        }
    }
    if (options.model.empty()) throw std::runtime_error("--model is required");
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    platform::binary_stdio();
    try {
        const Options options = parse_options(argc, argv);
        Detector detector(options);
        std::fprintf(stderr, "ready model=%s input=%lldx%lldx%lldx%lld dynamic_batch=%d ep=%s\n",
                     options.model.c_str(),
                     static_cast<long long>(detector.input_shape()[0]),
                     static_cast<long long>(detector.input_shape()[1]),
                     static_cast<long long>(detector.input_shape()[2]),
                     static_cast<long long>(detector.input_shape()[3]),
                     detector.dynamic_batch() ? 1 : 0, options.gpu ? "cuda" : "cpu");
        std::fflush(stderr);

        // Reading a 6 MB frame is the slow half of a detect round trip, so it runs
        // on its own thread a frame ahead of the GPU.
        struct Item {
            std::vector<uint8_t> pixels;
            int width = 0;
            int height = 0;
            uint32_t index = 0;
        };
        struct Pump {
            std::mutex mutex;
            std::condition_variable ready;
            std::condition_variable free;
            Item slot;
            bool slot_ready = false;
            bool ended = false;
            std::string failure;
            std::thread worker;

            Pump() { worker = std::thread([this] { run(); }); }
            ~Pump() {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    ended = true;
                }
                ready.notify_all();
                free.notify_all();
                if (worker.joinable()) worker.join();
            }
            bool take(Item& out, std::string& error) {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] { return slot_ready || ended; });
                if (!slot_ready) {
                    error = failure;
                    return false;
                }
                out = std::move(slot);
                slot = Item{};
                slot_ready = false;
                free.notify_all();
                return true;
            }
            void run() {
                uint32_t remaining = 0;
                uint32_t index = 0;
                int width = 0;
                int height = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        free.wait(lock, [&] { return ended || !slot_ready; });
                        if (ended) return;
                    }
                    if (remaining == 0) {
                        uint32_t header[6] = {0, 0, 0, 0, 0, 0};
                        if (!read_exact(header, sizeof(header))) return finish("");
                        if (header[0] != kRequestMagic) return finish("bad request magic");
                        if (header[1] == 0) return finish("");
                        width = static_cast<int>(header[2]);
                        height = static_cast<int>(header[3]);
                        if (width <= 0 || height <= 0) return finish("bad frame size");
                        remaining = header[1];
                        index = header[4];
                    }
                    Item item;
                    item.width = width;
                    item.height = height;
                    item.index = index;
                    item.pixels.resize(static_cast<size_t>(width) * height * 3);
                    if (!read_exact(item.pixels.data(), item.pixels.size()))
                        return finish("short frame read");
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (ended) return;
                        slot = std::move(item);
                        slot_ready = true;
                        ready.notify_all();
                    }
                    index += 1;
                    remaining -= 1;
                }
            }
            void finish(const std::string& why) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    failure = why;
                    ended = true;
                }
                ready.notify_all();
            }
        };

        Pump pump;
        Item item;
        std::vector<Detection> detections;
        while (true) {
            std::string error;
            if (!pump.take(item, error)) {
                if (!error.empty()) throw std::runtime_error(error);
                return 0;
            }
            double elapsed_us = 0.0;
            detections = detector.detect(item.pixels.data(), item.width, item.height, elapsed_us);

            uint32_t response[5] = {kResponseMagic, item.index, static_cast<uint32_t>(elapsed_us),
                                    static_cast<uint32_t>(detections.size()), kDetectionsMagic};
            if (!write_exact(response, sizeof(response))) return 0;
            std::vector<float> payload;
            payload.reserve(detections.size() * 6);
            for (const auto& det : detections) {
                payload.push_back(det.x1);
                payload.push_back(det.y1);
                payload.push_back(det.x2);
                payload.push_back(det.y2);
                payload.push_back(det.conf);
                payload.push_back(static_cast<float>(det.cls));
            }
            if (!payload.empty() && !write_exact(payload.data(), payload.size() * sizeof(float))) return 0;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
