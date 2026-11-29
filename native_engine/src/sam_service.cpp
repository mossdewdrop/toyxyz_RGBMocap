// Resident SAM 3D Body token service.
//
// Replaces the torch SAM pipeline with ONNX Runtime C++: crops, rays, the two
// decoder loops and the constant token concatenations all happen here, so the
// caller only supplies a frame, a body box and intrinsics. The result is the
// 3072-d flow_features token (body 1024 + left hand 1024 + right hand 1024).
//
// usage: sam_service --models <dir> --constants <constants.bin>
//                    [--gpu] [--threads 8] [--probe] [--trace]
//                    [--layout auto|fused|split]
//                    [--dump-graphs <dir>] [--repeat-graph <name>]
//
// `--dump-graphs` writes every graph's input and output tensors per request as
// `<graph>__<in|out>_<name>_<shape>_run<N>.f32`; `--repeat-graph` runs that one graph a second
// time on the same feed and appends the difference to `<dir>/repeat.log`. Both are diagnostics
// for the one-ULP drift in `token_init` (handover, open item 1), and both also read an
// environment variable (`RGB_MOCAP_DUMP_GRAPHS`, `RGB_MOCAP_REPEAT_GRAPH`) because a caller that
// only spawns this service, like `sam_tokens`, passes no arguments. `SAM_SEQUENTIAL` in the
// environment switches ONNX Runtime to sequential node execution, for the same investigation.
//
// Protocol (binary, little-endian, stdin/stdout). Frames are BGR uint8.
//   request : u32 'SAM1' u32 count u32 width u32 height
//             then count * (width*height*3 bytes BGR, 4 f32 box xyxy, 9 f32 K row-major)
//             count=0 quits.
//   response: u32 'SAM2' u32 count u32 dim u32 elapsed_us (+ count*dim f32)
#include "gpu_limit.h"
#include <onnxruntime_cxx_api.h>
#include "platform.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kRequestMagic = 0x314D4153u;   // 'SAM1'
constexpr uint32_t kResponseMagic = 0x324D4153u;  // 'SAM2'

constexpr int kInput = 512;        // network input side
constexpr int kTokens = 145;
constexpr int kDim = 1024;         // token width
constexpr int kFeat = 1280;        // backbone feature width
constexpr int kGrid = 32;          // backbone feature grid
constexpr int kKeypoints = 70;
constexpr int kHidden = 519;       // init pose embedding width
constexpr int kCondition = 3;      // CLIFF condition width
constexpr int kCamera = 3;
constexpr int kHandDetStart = 3;   // first hand-detection token index
constexpr int kHandDetCount = 2;
constexpr int kHipJoints[2] = {9, 10};  // placement anchors average these
// token(3072) + camera translation(3) + hips(6) + two hand boxes(8)
constexpr int kOutputDim = 3 * kDim + kCamera + 6 + 8;
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
constexpr float kBodyPadding = 1.25f;
constexpr float kHandPadding = 0.9f;

struct Options {
    std::string models;
    std::string constants;
    bool gpu = false;
    bool probe = false;
    bool trace = false;
    int threads = 8;
    // "auto" takes whatever fused loops are on disk; "fused" and "split" force a
    // set, which is how the stage trades footprint for run time on a small card.
    std::string layout = "auto";
    // Where each graph's input tensors are written, empty for none. Diagnostic only.
    std::string dump_graphs;
    // One graph to run twice per feed, to ask from inside the process whether a repeat matches.
    std::string repeat_graph;
};

bool g_trace = false;

void trace(const char* stage) {
    if (!g_trace) return;
    // Each marker reports the time since the previous one, so a frame breaks
    // down into phases without a profiler.
    static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    std::fprintf(stderr, "  [trace] %-28s %7.1f ms\n", stage,
                 std::chrono::duration<double, std::milli>(now - last).count());
    std::fflush(stderr);
    last = now;
}


struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;

    size_t size() const { return data.size(); }
};

// `--dump-graphs` writes every graph's input tensors for each request. It exists for the one
// question this service could not answer: two identical requests produce different tokens, and
// the graphs themselves reproduce bit-identically (`tools/graph_determinism`), so what differs
// must be the data fed to them. Two runs of the same frame then differ first at the graph whose
// input files differ, which names the buffer that is not being fully written.
std::string g_dump;
int g_dump_index = 0;
// `--repeat-graph <name>` runs that one graph twice on the same feed, inside the service, and
// records how far the two disagree. That is the question no outside probe could answer: whether a
// second identical launch inside this process matches the first. The answer goes to
// `<dump>/repeat.log`, because the child's stderr is not visible to the caller that spawns it.
std::string g_repeat;

void write_tensor_file(const std::string& graph, const char* phase, const std::string& name,
                       const Tensor& tensor) {
    std::string file = graph + "__" + phase + "_" + name;
    for (char& letter : file)
        if (letter == '/' || letter == '\\' || letter == ':') letter = '_';
    for (size_t axis = 0; axis < tensor.shape.size(); ++axis)
        file += (axis == 0 ? "_" : "x") + std::to_string(tensor.shape[axis]);
    file = g_dump + "/" + file + "_run" + std::to_string(g_dump_index) + ".f32";
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(tensor.data.data()),
              static_cast<std::streamsize>(tensor.data.size() * sizeof(float)));
}

void dump_inputs(const std::string& graph, const std::map<std::string, Tensor>& feed) {
    if (g_dump.empty()) return;
    for (const auto& entry : feed) write_tensor_file(graph, "in", entry.first, entry.second);
}

// The outputs matter as much as the inputs: comparing the same request twice says whether the
// drift is per launch, and comparing the *first* request with the rest says whether it is a
// warm-up instead — two different bugs that a single run-0-versus-run-4 comparison cannot tell
// apart.
void dump_outputs(const std::string& graph, const std::vector<std::string>& names,
                  const std::vector<Tensor>& tensors) {
    if (g_dump.empty()) return;
    for (size_t index = 0; index < tensors.size() && index < names.size(); ++index)
        write_tensor_file(graph, "out", names[index], tensors[index]);
}

size_t elements(const std::vector<int64_t>& shape) {
    size_t total = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) throw std::runtime_error("negative or zero dimension");
        total *= static_cast<size_t>(dim);
    }
    return total;
}

Tensor make_tensor(std::vector<int64_t> shape) {
    Tensor tensor;
    tensor.shape = std::move(shape);
    tensor.data.assign(elements(tensor.shape), 0.0f);
    return tensor;
}

// `list` is a comma separated set of graph names, "all", or "0"/"off".
bool listed(const std::string& list, const std::string& name) {
    if (list.empty() || list == "0" || list == "off") return false;
    if (list == "all") return true;
    size_t start = 0;
    while (start <= list.size()) {
        const size_t comma = list.find(',', start);
        const size_t end = comma == std::string::npos ? list.size() : comma;
        if (list.compare(start, end - start, name) == 0) return true;
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return false;
}

// Capturing a run as one CUDA graph removes the per-kernel launch cost the
// operator-soup exports are dominated by: `body_loop.onnx` carries twenty-four
// thousand nodes, so a plain run spends most of its time dispatching. Capture
// only works when the CUDA provider takes every node, so the set is listed
// explicitly and `SAM_CUDA_GRAPH` overrides it ("0" disables, "all" tries every
// graph).
bool capture_requested(const std::string& name) {
    static const char* kDefault =
        "body_loop.onnx,hand_loop.onnx,backbone.onnx,hand_backbone.onnx,"
        "hand_image_cond.onnx,hand_token_pieces.onnx,hand_box_head.onnx";
    const char* configured = std::getenv("SAM_CUDA_GRAPH");
    const std::string list = configured == nullptr ? kDefault : configured;
    return listed(list, name);
}

// TensorRT fuses the backbone far past what the CUDA provider manages on its
// own (13.9 ms against 30.7 ms for one crop at half precision), but deserialising
// the 1.7 GB engines on every service start costs about as much as the run
// saves, so it stays opt-in through `SAM_TENSORRT`.
bool tensorrt_requested(const std::string& name) {
    const char* configured = std::getenv("SAM_TENSORRT");
    const std::string list = configured == nullptr ? "0" : configured;
    return listed(list, name);
}

// Applies provider options through the C API: the Windows SDK (ORT 1.20) has
// these entry points but not the C++ option wrappers of newer releases.
void update(OrtCUDAProviderOptionsV2* options,
            const std::vector<std::pair<const char*, std::string>>& values) {
    std::vector<const char*> keys;
    std::vector<const char*> texts;
    for (const auto& item : values) {
        keys.push_back(item.first);
        texts.push_back(item.second.c_str());
    }
    Ort::ThrowOnError(Ort::GetApi().UpdateCUDAProviderOptions(options, keys.data(), texts.data(),
                                                             keys.size()));
}

void update(OrtTensorRTProviderOptionsV2* options,
            const std::vector<std::pair<const char*, std::string>>& values) {
    std::vector<const char*> keys;
    std::vector<const char*> texts;
    for (const auto& item : values) {
        keys.push_back(item.first);
        texts.push_back(item.second.c_str());
    }
    Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptions(options, keys.data(), texts.data(),
                                                                 keys.size()));
}

class Graph {
public:
    // How the session hands work to the GPU. `TensorRT` also keeps the CUDA
    // provider behind it for the nodes TensorRT declines.
    enum class Backend { Cuda, CudaGraph, TensorRT };

    Graph(Ort::Env& env, const Options& options, const std::string& name) : name_(name) {
        const std::string path = options.models + "/" + name;
        if (options.gpu && tensorrt_requested(name)) {
            try {
                open(env, options, path, Backend::TensorRT);
                return;
            } catch (const std::exception& failure) {
                std::fprintf(stderr, "[sam] %s: tensorrt unavailable (%s)\n", name.c_str(),
                             failure.what());
            }
        }
        if (options.gpu && capture_requested(name)) {
            try {
                open(env, options, path, Backend::CudaGraph);
                capture_ = true;
                return;
            } catch (const std::exception& failure) {
                // A graph with any host fallback cannot be captured; the plain
                // session below still runs it.
                std::fprintf(stderr, "[sam] %s: cuda graph unavailable (%s)\n", name.c_str(),
                             failure.what());
            }
        }
        open(env, options, path, Backend::Cuda);
    }

    ~Graph() {
        binding_.reset();
        device_inputs_.clear();
        for (void* pointer : device_buffers_)
            device_allocator_->Free(device_allocator_, pointer);
        device_buffers_.clear();
        if (device_allocator_ != nullptr) Ort::GetApi().ReleaseAllocator(device_allocator_);
    }

    const std::string& name() const { return name_; }
    size_t input_count() const { return input_names_.size(); }
    size_t output_count() const { return output_names_.size(); }

    std::vector<Tensor> run(const std::map<std::string, Tensor>& feed) {
        if (capture_) return run_captured(feed);
        return run_plain(feed);
    }

private:
    void open(Ort::Env& env, const Options& options, const std::string& path, Backend backend) {
        // The Windows SDK is ONNX Runtime 1.20, which has the C entry points for
        // the "V2" provider options but not the C++ wrappers, so both are built
        // through the C API and kept alive until the session exists.
        OrtCUDAProviderOptionsV2* cuda_v2 = nullptr;
        OrtTensorRTProviderOptionsV2* tensorrt_v2 = nullptr;
        struct Release {
            OrtCUDAProviderOptionsV2** cuda;
            OrtTensorRTProviderOptionsV2** tensorrt;
            ~Release() {
                if (*cuda != nullptr) Ort::GetApi().ReleaseCUDAProviderOptions(*cuda);
                if (*tensorrt != nullptr) Ort::GetApi().ReleaseTensorRTProviderOptions(*tensorrt);
            }
        } release{&cuda_v2, &tensorrt_v2};

        Ort::SessionOptions session_options;
        if (std::getenv("SAM_LOG") != nullptr) session_options.SetLogSeverityLevel(0);
        session_options.SetIntraOpNumThreads(options.threads);
        // A diagnostic, not a shipping default: ORT runs independent nodes in parallel, and the
        // completion order of the branches feeding a reduction is not fixed. If this env var
        // removes the one-ULP drift that `--repeat-graph` reports, that order is the mechanism.
        if (std::getenv("SAM_SEQUENTIAL") != nullptr)
            session_options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        // The fused loops are twenty-thousand-node graphs, so full graph
        // optimisation dominates their load time. `SAM_OPT=basic` trades a
        // little run time for a much shorter start-up.
        const std::string level = platform::env("SAM_OPT");
        session_options.SetGraphOptimizationLevel(
            level == "basic" ? GraphOptimizationLevel::ORT_ENABLE_BASIC
                              : GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (options.gpu) {
            if (backend == Backend::TensorRT) {
                const std::string cache = options.models + "/trt_cache";
                std::error_code ignored;
                std::filesystem::create_directories(cache, ignored);
                const std::string fp16 = platform::env("SAM_TRT_FP16");
                Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&tensorrt_v2));
                update(tensorrt_v2,
                       {{"device_id", "0"},
                        {"trt_fp16_enable", fp16.empty() ? "1" : fp16},
                        {"trt_max_workspace_size", "8589934592"},
                        {"trt_engine_cache_enable", "1"},
                        {"trt_engine_cache_path", cache}});
                session_options.AppendExecutionProvider_TensorRT_V2(*tensorrt_v2);
            }
            if (backend == Backend::CudaGraph) {
                Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&cuda_v2));
                update(cuda_v2,
                       {{"device_id", "0"},
                        {"enable_cuda_graph", "1"},
                        {"arena_extend_strategy", "kSameAsRequested"},
                        {"gpu_mem_limit", std::to_string(gpu_limit::from_environment())}});
                session_options.AppendExecutionProvider_CUDA_V2(*cuda_v2);
            } else {
                OrtCUDAProviderOptions cuda{};
                cuda.device_id = 0;
                cuda.gpu_mem_limit = gpu_limit::from_environment();
                if (gpu_limit::low_memory()) cuda.arena_extend_strategy = 1;
                session_options.AppendExecutionProvider_CUDA(cuda);
            }
        }
        session_ = std::make_unique<Ort::Session>(env, platform::ort_path(path).c_str(), session_options);
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < session_->GetInputCount(); ++i) {
            auto value = session_->GetInputNameAllocated(i, allocator);
            input_names_.emplace_back(value.get());
        }
        for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
            auto value = session_->GetOutputNameAllocated(i, allocator);
            output_names_.emplace_back(value.get());
        }
    }

    std::vector<Tensor> run_plain(const std::map<std::string, Tensor>& feed) {
        const auto began = std::chrono::steady_clock::now();
        if (feed.size() != input_names_.size())
            throw std::runtime_error(name_ + ": expected " + std::to_string(input_names_.size()) +
                                     " inputs, got " + std::to_string(feed.size()));
        dump_inputs(name_, feed);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> inputs;
        std::vector<const char*> input_ptrs;
        // Ort::Value only keeps the shape pointer, so the shape vectors must
        // outlive Run() and must not reallocate: reserve up front.
        std::vector<std::vector<int64_t>> shapes;
        inputs.reserve(input_names_.size());
        input_ptrs.reserve(input_names_.size());
        shapes.reserve(input_names_.size());
        for (const std::string& name : input_names_) {
            auto found = feed.find(name);
            if (found == feed.end()) throw std::runtime_error(name_ + ": missing input " + name);
            const Tensor& tensor = found->second;
            shapes.push_back(tensor.shape);
            inputs.push_back(Ort::Value::CreateTensor<float>(
                memory, const_cast<float*>(tensor.data.data()), tensor.size(),
                shapes.back().data(), shapes.back().size()));
            input_ptrs.push_back(name.c_str());
            if (g_trace) {
                std::fprintf(stderr, "  [feed] %s.%s [", name_.c_str(), name.c_str());
                for (size_t d = 0; d < tensor.shape.size(); ++d)
                    std::fprintf(stderr, "%s%lld", d ? "," : "",
                                 static_cast<long long>(tensor.shape[d]));
                std::fprintf(stderr, "] %zu floats\n", tensor.data.size());
            }
        }
        std::vector<const char*> output_names;
        for (const std::string& name : output_names_) output_names.push_back(name.c_str());
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_ptrs.data(), inputs.data(),
                                    inputs.size(), output_names.data(), output_names.size());
        if (g_trace) trace_run(began);
        std::vector<Tensor> result;
        result.reserve(outputs.size());
        for (auto& output : outputs) {
            auto info = output.GetTensorTypeAndShapeInfo();
            Tensor tensor;
            tensor.shape = info.GetShape();
            const size_t total = info.GetElementCount();
            const float* data = output.GetTensorData<float>();
            tensor.data.assign(data, data + total);
            result.push_back(std::move(tensor));
        }
        dump_outputs(name_, output_names_, result);
        if (!g_repeat.empty() && name_ == g_repeat) {
            // The same feed, the same session, one launch later. If this disagrees with the run
            // just finished, the service is nondeterministic per launch and an outside probe's
            // stability is about the probe; if it agrees, the drift needs more than one request
            // to appear, so it lies between requests rather than between launches.
            auto again = session_->Run(Ort::RunOptions{nullptr}, input_ptrs.data(), inputs.data(),
                                       inputs.size(), output_names.data(), output_names.size());
            double worst = 0.0;
            size_t differing = 0;
            size_t total = 0;
            for (size_t index = 0; index < again.size() && index < result.size(); ++index) {
                const size_t count = again[index].GetTensorTypeAndShapeInfo().GetElementCount();
                const float* data = again[index].GetTensorData<float>();
                for (size_t at = 0; at < count && at < result[index].data.size(); ++at) {
                    const double difference =
                        std::fabs(static_cast<double>(data[at]) - result[index].data[at]);
                    worst = std::max(worst, difference);
                    if (difference != 0.0) ++differing;
                    ++total;
                }
            }
            std::ofstream log(g_dump.empty() ? "repeat.log" : (g_dump + "/repeat.log"),
                              std::ios::app);
            log << "repeat " << name_ << " run" << g_dump_index << ": max|diff|=" << worst
                << " (" << differing << " of " << total << " values differ)\n";
        }
        return result;
    }

    // The captured graph reads and writes fixed device buffers, so each call is
    // one host-to-device copy, one graph launch and one device-to-host copy.
    std::vector<Tensor> run_captured(const std::map<std::string, Tensor>& feed) {
        const auto began = std::chrono::steady_clock::now();
        if (device_inputs_.empty()) bind(feed);
        dump_inputs(name_, feed);
        for (size_t i = 0; i < input_names_.size(); ++i) {
            const Tensor& tensor = feed.at(input_names_[i]);
            if (tensor.shape != captured_shapes_[i])
                throw std::runtime_error(name_ + ": captured shape is fixed, got a different " +
                                         input_names_[i]);
            void* device = device_inputs_[i].GetTensorMutableData<void>();
            if (!platform::device_copy_to(device, tensor.data.data(), tensor.size() * sizeof(float)))
                throw std::runtime_error(name_ + ": cannot copy the input to the device");
        }
        session_->Run(Ort::RunOptions{nullptr}, *binding_);
        binding_->SynchronizeOutputs();
        auto values = binding_->GetOutputValues();
        if (g_trace) trace_run(began);
        std::vector<Tensor> result;
        result.reserve(values.size());
        for (auto& value : values) {
            auto info = value.GetTensorTypeAndShapeInfo();
            Tensor tensor;
            tensor.shape = info.GetShape();
            const size_t total = info.GetElementCount();
            tensor.data.resize(total);
            if (!platform::device_copy_from(tensor.data.data(), value.GetTensorData<float>(),
                                            total * sizeof(float)))
                throw std::runtime_error(name_ + ": cannot copy the output to the host");
            result.push_back(std::move(tensor));
        }
        dump_outputs(name_, output_names_, result);
        return result;
    }

    void bind(const std::map<std::string, Tensor>& feed) {
        // Allocating through the session keeps the device buffers on the same
        // allocator the provider uses, without pulling in the CUDA runtime.
        // The allocator is used through the C API: the Windows SDK's wrapper has
        // no constructor from a raw OrtAllocator.
        Ort::ThrowOnError(Ort::GetApi().CreateAllocator(*session_, device_memory_, &device_allocator_));
        binding_ = std::make_unique<Ort::IoBinding>(*session_);
        captured_shapes_.reserve(input_names_.size());
        device_inputs_.reserve(input_names_.size());
        for (const std::string& name : input_names_) {
            auto found = feed.find(name);
            if (found == feed.end()) throw std::runtime_error(name_ + ": missing input " + name);
            const Tensor& tensor = found->second;
            captured_shapes_.push_back(tensor.shape);
            void* pointer = device_allocator_->Alloc(device_allocator_, tensor.size() * sizeof(float));
            device_buffers_.push_back(pointer);
            device_inputs_.push_back(Ort::Value::CreateTensor<float>(
                device_memory_, static_cast<float*>(pointer), tensor.size(),
                captured_shapes_.back().data(), captured_shapes_.back().size()));
            binding_->BindInput(name.c_str(), device_inputs_.back());
        }
        for (const std::string& name : output_names_) binding_->BindOutput(name.c_str(), device_memory_);
    }

    void trace_run(std::chrono::steady_clock::time_point began) {
        const auto done = std::chrono::steady_clock::now();
        std::fprintf(stderr, "  [time] %-26s %7.1f ms%s\n", name_.c_str(),
                     std::chrono::duration<double, std::milli>(done - began).count(),
                     capture_ ? " (graph)" : "");
        std::fflush(stderr);
    }

    std::string name_;
    bool capture_ = false;
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    Ort::MemoryInfo device_memory_{"Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault};
    OrtAllocator* device_allocator_ = nullptr;
    std::vector<void*> device_buffers_;
    std::unique_ptr<Ort::IoBinding> binding_;
    std::vector<std::vector<int64_t>> captured_shapes_;
    std::vector<Ort::Value> device_inputs_;
};

// Copies a slice with explicit bounds so a bad constant or export fails loudly
// instead of walking off the buffer.
void copy_checked(float* destination, size_t destination_room, const Tensor& source,
                  size_t source_offset, size_t count, const char* label) {
    if (source_offset + count > source.data.size())
        throw std::runtime_error(std::string("source too small for ") + label + " (" +
                                 std::to_string(source.data.size()) + " floats)");
    if (count > destination_room)
        throw std::runtime_error(std::string("destination too small for ") + label);
    std::copy_n(source.data.begin() + static_cast<long>(source_offset), count, destination);
}

// Fixes w/h to the given width/height ratio, exactly like mmpose's fix_aspect_ratio.
void fix_aspect(double& width, double& height, double aspect) {
    if (width > height * aspect) {
        height = width / aspect;
    } else {
        width = height * aspect;
    }
}

// Mirrors cv2.warpAffine with the src->dst matrix produced by mmpose's get_warp_matrix
// for a zero rotation: dst = A * src + t. Input and output are 0..255 RGB; cv2's
// 8-bit path rounds to the nearest integer, so the bilinear result is rounded the
// same way before it is scaled to 0..1.
// `mirror` reflects the sampled column: the reference warps a horizontally
// flipped copy of the frame for the left hand, which samples the original at
// (width - 1 - x).
void warp_bilinear(const uint8_t* bgr, int width, int height, const double matrix[6],
                   bool mirror, std::vector<float>& out) {
    const double a00 = matrix[0];
    const double a02 = matrix[2];
    const double a11 = matrix[4];
    const double a12 = matrix[5];
    out.assign(static_cast<size_t>(kInput) * kInput * 3, 0.0f);
    const auto rows = [&](int first, int last) {
    for (int dy = first; dy < last; ++dy) {
        const double sy = (static_cast<double>(dy) - a12) / a11;
        int y0 = static_cast<int>(std::floor(sy));
        const double wy = sy - y0;
        for (int dx = 0; dx < kInput; ++dx) {
            double sx = (static_cast<double>(dx) - a02) / a00;
            if (mirror) sx = (width - 1) - sx;
            int x0 = static_cast<int>(std::floor(sx));
            const double wx = sx - x0;
            float* dst = &out[(static_cast<size_t>(dy) * kInput + dx) * 3];
            for (int channel = 0; channel < 3; ++channel) {
                double acc = 0.0;
                for (int j = 0; j < 2; ++j) {
                    const int y = y0 + j;
                    if (y < 0 || y >= height) continue;
                    const double wyj = j ? wy : 1.0 - wy;
                    for (int i = 0; i < 2; ++i) {
                        const int x = x0 + i;
                        if (x < 0 || x >= width) continue;
                        const double wxi = i ? wx : 1.0 - wx;
                        // The frame is BGR; channel 0 of the crop is red.
                        acc += wyj * wxi *
                               bgr[(static_cast<size_t>(y) * width + x) * 3 + (2 - channel)];
                    }
                }
                acc = std::round(acc);
                if (acc < 0.0) acc = 0.0;
                if (acc > 255.0) acc = 255.0;
                dst[channel] = static_cast<float>(acc) * (1.0f / 255.0f);
            }
        }
    }
    };

    // One crop is a few hundred thousand independent pixels: split the rows.
    const unsigned cores = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    if (cores <= 1) {
        rows(0, kInput);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(cores);
    const int band = (kInput + static_cast<int>(cores) - 1) / static_cast<int>(cores);
    for (unsigned index = 0; index < cores; ++index) {
        const int first = static_cast<int>(index) * band;
        const int last = std::min(kInput, first + band);
        if (first >= last) break;
        workers.emplace_back(rows, first, last);
    }
    for (std::thread& worker : workers) worker.join();
}

void normalise_nchw(const std::vector<float>& rgb, std::vector<float>& out) {
    const size_t plane = static_cast<size_t>(kInput) * kInput;
    out.resize(plane * 3);
    for (int channel = 0; channel < 3; ++channel) {
        float* dst = &out[plane * channel];
        for (size_t i = 0; i < plane; ++i)
            dst[i] = (rgb[i * 3 + channel] - kMean[channel]) / kStd[channel];
    }
}

// dst pixel -> source pixel, the inverse of the warp matrix.
void build_warp(double centre_x, double centre_y, double side, double matrix[6]) {
    const double scale = static_cast<double>(kInput) / side;
    matrix[0] = scale;
    matrix[1] = 0.0;
    matrix[2] = kInput * 0.5 - centre_x * scale;
    matrix[3] = 0.0;
    matrix[4] = scale;
    matrix[5] = kInput * 0.5 - centre_y * scale;
}

void fill_rays(const double matrix[6], const float* k, std::vector<float>& out) {
    out.resize(static_cast<size_t>(kInput) * kInput * 2);
    const double a00 = matrix[0];
    const double a02 = matrix[2];
    const double a11 = matrix[4];
    const double a12 = matrix[5];
    float* u_plane = out.data();
    float* v_plane = out.data() + static_cast<size_t>(kInput) * kInput;
    for (int y = 0; y < kInput; ++y) {
        const double v = (static_cast<double>(y) / a11 - a12 / a11 - k[5]) / k[4];
        for (int x = 0; x < kInput; ++x) {
            const double u = (static_cast<double>(x) / a00 - a02 / a00 - k[2]) / k[0];
            u_plane[static_cast<size_t>(y) * kInput + x] = static_cast<float>(u);
            v_plane[static_cast<size_t>(y) * kInput + x] = static_cast<float>(v);
        }
    }
}

Tensor repeat_rows(const Tensor& source, int rows) {
    const size_t stride = source.data.size();
    Tensor out;
    out.shape = source.shape;
    out.shape.insert(out.shape.begin(), rows);
    out.data.resize(stride * static_cast<size_t>(rows));
    for (int row = 0; row < rows; ++row)
        std::copy_n(source.data.begin(), stride, out.data.begin() + static_cast<long>(row) * stride);
    return out;
}

// Two copies of a (1, width) constant, as the batch-two hand head expects.
Tensor pair_rows(const Tensor& source, int width) {
    Tensor out;
    out.shape = {2, width};
    out.data.resize(static_cast<size_t>(2) * width);
    std::copy_n(source.data.begin(), width, out.data.begin());
    std::copy_n(source.data.begin(), width, out.data.begin() + width);
    return out;
}

std::map<std::string, Tensor> load_constants(const std::string& path) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open constants " + path);
    std::map<std::string, Tensor> tensors;
    while (true) {
        uint32_t name_length = 0;
        if (std::fread(&name_length, sizeof(name_length), 1, file) != 1) break;
        std::string name(name_length, '\0');
        if (std::fread(name.data(), 1, name_length, file) != name_length)
            throw std::runtime_error("truncated constants name");
        uint32_t ndim = 0;
        if (std::fread(&ndim, sizeof(ndim), 1, file) != 1) throw std::runtime_error("truncated dims");
        Tensor tensor;
        tensor.shape.resize(ndim);
        if (ndim && std::fread(tensor.shape.data(), sizeof(int64_t), ndim, file) != ndim)
            throw std::runtime_error("truncated shape");
        tensor.data.resize(elements(tensor.shape));
        if (std::fread(tensor.data.data(), sizeof(float), tensor.data.size(), file) != tensor.data.size())
            throw std::runtime_error("truncated tensor " + name);
        tensors.emplace(std::move(name), std::move(tensor));
    }
    std::fclose(file);
    return tensors;
}

struct Frame {
    const uint8_t* bgr = nullptr;
    int width = 0;
    int height = 0;
    float box[4] = {0, 0, 0, 0};
    float k[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    // The body is reconstructed on every frame, the hands only on the frames the
    // caller samples; the rest are interpolated on its side, as the reference does.
    bool hands = true;
};

class Engine {
public:
    Engine(const Options& options)
        : env_(ORT_LOGGING_LEVEL_WARNING, "mocap_sam"), constants_(load_constants(options.constants)) {
        // `body_loop.onnx` is the six body-refinement iterations unrolled into one
        // graph (tools/merge_sam_graphs.py). It replaces eleven split graphs and
        // the 41 `Run` calls a frame costs; without it the split path runs.
        const std::filesystem::path models_dir(options.models);
        const bool body_present =
            std::filesystem::is_regular_file(models_dir / "body_loop.onnx");
        const bool hand_present =
            std::filesystem::is_regular_file(models_dir / "hand_loop.onnx");
        // The stage asks for a set when the card cannot hold the faster one; a
        // set that is not on disk is an error here, not a silent fallback, because
        // a run that quietly loads more than planned is the failure this avoids.
        if (options.layout == "fused" && !(body_present && hand_present))
            throw std::runtime_error(
                "--layout fused needs body_loop.onnx and hand_loop.onnx in " + options.models);
        if (options.layout == "split" &&
            !std::filesystem::is_regular_file(models_dir / "decoder_layer0.onnx"))
            throw std::runtime_error("--layout split needs the decoder_layer*.onnx graphs in " +
                                     options.models);
        const bool fused_body = body_present && options.layout != "split";
        const bool fused_hand = hand_present && options.layout != "split";
        std::vector<const char*> body = {"backbone.onnx", "token_init.onnx",
                                         "hand_box_head.onnx", "hand_token_pieces.onnx",
                                         "hand_image_cond.onnx"};
        // The split hand path is dead weight once `hand_loop.onnx` exists.
        if (!fused_hand)
            for (const char* name : {"hand_decoder_norm.onnx", "hand_head_front.onnx",
                                     "hand_head_tail.onnx", "hand_camera_project.onnx",
                                     "hand_keypoint_update.onnx"})
                body.push_back(name);
        if (fused_body) {
            body.push_back("body_loop.onnx");
            // The body model is inside the fused loop; only the split hand path
            // still needs it on its own.
            if (!fused_hand) body.push_back("mhr_plain.onnx");
        } else {
            for (const char* name : {"decoder_norm.onnx", "head_front.onnx", "mhr_plain.onnx",
                                     "head_tail.onnx", "camera_project.onnx",
                                     "keypoint_update.onnx"})
                body.push_back(name);
        }
        if (fused_hand) body.push_back("hand_loop.onnx");
        if (std::filesystem::is_regular_file(std::filesystem::path(options.models) /
                                             "hand_backbone.onnx"))
            body.push_back("hand_backbone.onnx");
        for (const char* name : body) {
            const auto began = std::chrono::steady_clock::now();
            single_.emplace_back(std::make_unique<Graph>(env_, options, name));
            if (g_trace)
                std::fprintf(stderr, "  [load] %-26s %7.1f ms\n", name,
                             std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - began).count());
        }
        for (int i = 0; i < 6; ++i) {
            if (!fused_body)
                layers_.emplace_back(std::make_unique<Graph>(
                    env_, options, "decoder_layer" + std::to_string(i) + ".onnx"));
            if (!fused_hand)
                hand_layers_.emplace_back(std::make_unique<Graph>(
                    env_, options, "hand_decoder_layer" + std::to_string(i) + ".onnx"));
        }
        for (const auto& item : constants_) {
            if (item.first == "init_pose") init_pose_ = item.second;
            else if (item.first == "init_camera") init_camera_ = item.second;
            else if (item.first == "init_pose_hand") init_pose_hand_ = item.second;
            else if (item.first == "init_camera_hand") init_camera_hand_ = item.second;
            else if (item.first == "body_image_augment") body_augment_ = item.second;
            else if (item.first == "hand_image_augment") hand_augment_ = item.second;
            else if (item.first == "hand_box") hand_box_ = repeat_rows(item.second, 2);
            else if (item.first == "hand_keypoint") hand_keypoint_ = repeat_rows(item.second, 2);
            else if (item.first == "hand_keypoint3d")
                hand_keypoint3d_ = repeat_rows(item.second, 2);
            else if (item.first == "hand_prompt") hand_prompt_ = repeat_rows(item.second, 2);
        }
        init_pose_hand_pair_ = pair_rows(init_pose_hand_, kHidden);
        init_camera_hand_pair_ = pair_rows(init_camera_hand_, kCamera);
        const std::pair<const char*, const Tensor*> required[] = {
            {"init_pose", &init_pose_}, {"init_camera", &init_camera_},
            {"init_pose_hand", &init_pose_hand_}, {"init_camera_hand", &init_camera_hand_},
            {"body_image_augment", &body_augment_}, {"hand_image_augment", &hand_augment_},
            {"hand_box", &hand_box_}, {"hand_keypoint", &hand_keypoint_},
            {"hand_keypoint3d", &hand_keypoint3d_}, {"hand_prompt", &hand_prompt_}};
        for (const auto& item : required)
            if (item.second->data.empty())
                throw std::runtime_error(std::string("constants missing ") + item.first);
    }

    std::vector<float> run(const Frame& frame, Tensor body_input);

    // Warps the frame onto the network input. Pure CPU work, so the request pump
    // runs it a frame ahead of the GPU instead of between two passes.
    Tensor prepare(const Frame& frame) {
        double box_w = static_cast<double>(frame.box[2] - frame.box[0]) * kBodyPadding;
        double box_h = static_cast<double>(frame.box[3] - frame.box[1]) * kBodyPadding;
        fix_aspect(box_w, box_h, 0.75);
        fix_aspect(box_w, box_h, 1.0);
        const double side = std::max(box_w, box_h);
        double matrix[6];
        build_warp(0.5 * (frame.box[0] + frame.box[2]), 0.5 * (frame.box[1] + frame.box[3]),
                   side, matrix);
        std::vector<float> crop;
        warp_bilinear(frame.bgr, frame.width, frame.height, matrix, false, crop);
        Tensor input;
        input.shape = {1, 3, kInput, kInput};
        normalise_nchw(crop, input.data);
        return input;
    }

private:
    Graph& graph(const std::string& name) {
        for (auto& item : single_)
            if (item->name() == name) return *item;
        throw std::runtime_error("unknown graph " + name);
    }

    bool has_graph(const std::string& name) const {
        for (const auto& item : single_)
            if (item->name() == name) return true;
        return false;
    }

    std::vector<Tensor> features(Tensor input) {
        std::map<std::string, Tensor> feed;
        feed.emplace("images", std::move(input));
        return graph("backbone.onnx").run(feed);
    }

    // Both hand crops ride in one backbone batch, as the reference does.
    std::vector<Tensor> features_pair(const uint8_t* bgr, int width, int height,
                                      const double matrices[2][6]) {
        const size_t plane = static_cast<size_t>(kInput) * kInput;
        Tensor input;
        input.shape = {2, 3, kInput, kInput};
        input.data.resize(plane * 3 * 2);
        // The warp itself only reaches eight threads, so the two hands are warped
        // concurrently instead of one after the other.
        const auto prepare = [&](int row) {
            std::vector<float> crop;
            warp_bilinear(bgr, width, height, matrices[row], row == 0, crop);
            std::vector<float> nchw;
            normalise_nchw(crop, nchw);
            std::copy(nchw.begin(), nchw.end(),
                      input.data.begin() + static_cast<long>(row) * plane * 3);
        };
        std::thread other(prepare, 1);
        prepare(0);
        other.join();
        std::map<std::string, Tensor> feed;
        feed.emplace("images", std::move(input));
        // The pair graph is the same weights with the batch baked in, which is
        // what lets the shape arithmetic fold away and the run be captured.
        return graph(has_graph("hand_backbone.onnx") ? "hand_backbone.onnx" : "backbone.onnx")
            .run(feed);
    }

    Ort::Env env_;
    std::map<std::string, Tensor> constants_;
    std::vector<std::unique_ptr<Graph>> single_;
    std::vector<std::unique_ptr<Graph>> layers_;
    std::vector<std::unique_ptr<Graph>> hand_layers_;
    Tensor init_pose_, init_camera_, init_pose_hand_, init_camera_hand_;
    Tensor init_pose_hand_pair_, init_camera_hand_pair_;
    Tensor body_augment_, hand_augment_;
    Tensor hand_box_, hand_keypoint_, hand_keypoint3d_, hand_prompt_;
};

std::vector<float> Engine::run(const Frame& frame, Tensor body_input) {
    trace("frame prepared");

    // --- body crop and rays ---
    double box_w = static_cast<double>(frame.box[2] - frame.box[0]) * kBodyPadding;
    double box_h = static_cast<double>(frame.box[3] - frame.box[1]) * kBodyPadding;
    fix_aspect(box_w, box_h, 0.75);
    fix_aspect(box_w, box_h, 1.0);
    const double body_side = std::max(box_w, box_h);
    const double body_cx = 0.5 * (frame.box[0] + frame.box[2]);
    const double body_cy = 0.5 * (frame.box[1] + frame.box[3]);
    double body_matrix[6];
    build_warp(body_cx, body_cy, body_side, body_matrix);

    trace("body crop");
    const std::vector<Tensor> body_features = features(std::move(body_input));
    trace("body backbone");

    std::vector<float> ray;
    fill_rays(body_matrix, frame.k, ray);
    Tensor ray_tensor;
    ray_tensor.shape = {1, 2, kInput, kInput};
    ray_tensor.data = ray;

    Tensor keypoints;
    keypoints.shape = {1, 1, 3};
    keypoints.data = {0.0f, 0.0f, -2.0f};

    // CLIFF condition: ((cx - W/2)/fx, (cy - H/2)/fy, side/fx)
    const float focal_x = frame.k[0] > 0 ? frame.k[0] : 1.0f;
    const float focal_y = frame.k[4] > 0 ? frame.k[4] : 1.0f;
    Tensor condition;
    condition.shape = {1, kCondition};
    condition.data = {static_cast<float>((body_cx - frame.width * 0.5) / focal_x),
                      static_cast<float>((body_cy - frame.height * 0.5) / focal_y),
                      static_cast<float>(body_side / focal_x)};

    std::map<std::string, Tensor> feed;
    feed.emplace("image_embeddings", body_features[0]);
    feed.emplace("ray_cond", std::move(ray_tensor));
    feed.emplace("keypoints", keypoints);
    feed.emplace("condition_info", condition);
    std::vector<Tensor> init = graph("token_init.onnx").run(feed);
    trace("token init");
    Tensor tokens = std::move(init[0]);
    Tensor augment = std::move(init[1]);
    Tensor body_image_feature = std::move(init[2]);

    Tensor body_centre;
    body_centre.shape = {1, 2};
    body_centre.data = {static_cast<float>(body_cx), static_cast<float>(body_cy)};
    Tensor body_size;
    body_size.shape = {1};
    body_size.data = {static_cast<float>(body_side)};
    Tensor cam_int;
    cam_int.shape = {1, 3, 3};
    cam_int.data.assign(frame.k, frame.k + 9);
    Tensor affine;
    affine.shape = {1, 2, 3};
    affine.data = {static_cast<float>(body_matrix[0]), static_cast<float>(body_matrix[1]),
                   static_cast<float>(body_matrix[2]), static_cast<float>(body_matrix[3]),
                   static_cast<float>(body_matrix[4]), static_cast<float>(body_matrix[5])};
    Tensor crop_size;
    crop_size.shape = {1, 2};
    crop_size.data = {static_cast<float>(kInput), static_cast<float>(kInput)};

    // --- body decoder loop ---
    trace("body loop");
    Tensor body_pose_token;
    Tensor body_normed;
    Tensor body_cam_t;
    Tensor body_joints;
    if (has_graph("body_loop.onnx")) {
        // One graph for the whole refinement: no per-iteration launch, no re-upload
        // of the image embedding, and the two plane transposes happen on the GPU.
        feed.clear();
        feed.emplace("tokens", tokens);
        feed.emplace("augment", augment);
        feed.emplace("image_feature", body_image_feature);
        feed.emplace("image_augment_feature", body_augment_);
        feed.emplace("init", init_pose_);
        feed.emplace("prev_camera", init_camera_);
        feed.emplace("bbox_center", body_centre);
        feed.emplace("bbox_size", body_size);
        feed.emplace("cam_int", cam_int);
        feed.emplace("affine_trans", affine);
        feed.emplace("crop_size", crop_size);
        std::vector<Tensor> fused = graph("body_loop.onnx").run(feed);
        body_normed = std::move(fused[0]);
        body_joints = std::move(fused[1]);
        body_cam_t = std::move(fused[2]);
        // The response carries the first token of the last normed sequence, exactly
        // what the split loop leaves behind.
        body_pose_token.shape = {1, kDim};
        body_pose_token.data.assign(body_normed.data.begin(),
                                    body_normed.data.begin() + kDim);
    } else {
    Tensor image_input;
    image_input.shape = {1, kGrid * kGrid, kFeat};
    image_input.data.resize(static_cast<size_t>(kFeat) * kGrid * kGrid);
    for (int channel = 0; channel < kFeat; ++channel)
        for (int cell = 0; cell < kGrid * kGrid; ++cell)
            image_input.data[static_cast<size_t>(cell) * kFeat + channel] =
                body_image_feature.data[static_cast<size_t>(channel) * kGrid * kGrid + cell];

    Tensor image_augment;
    image_augment.shape = {1, kGrid * kGrid, kFeat};
    image_augment.data.resize(image_input.data.size());
    for (int channel = 0; channel < kFeat; ++channel)
        for (int cell = 0; cell < kGrid * kGrid; ++cell)
            image_augment.data[static_cast<size_t>(cell) * kFeat + channel] =
                body_augment_.data[static_cast<size_t>(channel) * kGrid * kGrid + cell];

    for (int index = 0; index < 6; ++index) {
        feed.clear();
        feed.emplace("token", tokens);
        feed.emplace("image", image_input);
        feed.emplace("token_augment", augment);
        feed.emplace("image_augment", image_augment);
        tokens = std::move(layers_[index]->run(feed)[0]);

        feed.clear();
        feed.emplace("token", tokens);
        body_normed = std::move(graph("decoder_norm.onnx").run(feed)[0]);
        body_pose_token.shape = {1, kDim};
        body_pose_token.data.assign(body_normed.data.begin(), body_normed.data.begin() + kDim);

        feed.clear();
        feed.emplace("token", body_pose_token);
        feed.emplace("init", init_pose_);
        std::vector<Tensor> front = graph("head_front.onnx").run(feed);
        feed.clear();
        feed.emplace("identity", front[0]);
        feed.emplace("params", front[1]);
        feed.emplace("expr", front[2]);
        std::vector<Tensor> mhr = graph("mhr_plain.onnx").run(feed);
        feed.clear();
        feed.emplace("verts", mhr[0]);
        feed.emplace("skel", mhr[1]);
        Tensor joints = std::move(graph("head_tail.onnx").run(feed)[0]);

        feed.clear();
        feed.emplace("pose_token", body_pose_token);
        feed.emplace("prev_camera", init_camera_);
        feed.emplace("points_3d", joints);
        feed.emplace("bbox_center", body_centre);
        feed.emplace("bbox_size", body_size);
        feed.emplace("cam_int", cam_int);
        feed.emplace("affine_trans", affine);
        feed.emplace("crop_size", crop_size);
        std::vector<Tensor> camera = graph("camera_project.onnx").run(feed);

        if (index == 5) {
            // The final pose output is what placement reads: hips plus camera translation.
            body_cam_t = camera[0];
            body_joints = std::move(joints);
            break;
        }

        feed.clear();
        feed.emplace("tokens", tokens);
        feed.emplace("augment", augment);
        feed.emplace("image_feature", body_image_feature);
        feed.emplace("kps2d_cropped", camera[3]);
        feed.emplace("kps2d_depth", camera[2]);
        feed.emplace("kps3d", joints);
        std::vector<Tensor> updated = graph("keypoint_update.onnx").run(feed);
        tokens = std::move(updated[0]);
        augment = std::move(updated[1]);
    }

    }

    // --- hand boxes come from the two hand-detection tokens of the normed sequence ---
    feed.clear();
    trace("body loop done");
    feed.emplace("tokens", body_normed);
    Tensor detected = std::move(graph("hand_box_head.onnx").run(feed)[0]);
    double hand_boxes[kHandDetCount][4];
    for (int row = 0; row < kHandDetCount; ++row) {
        const float* source = &detected.data[(static_cast<size_t>(kHandDetStart + row) * 4)];
        for (int value = 0; value < 4; ++value)
            hand_boxes[row][value] = static_cast<double>(source[value]) * kInput;
    }

    // The detection is one cheap graph and the caller crops HaMeR's input with these
    // boxes, so they are produced on every frame; only the refinement is sampled.
    double hand_centre[2][2];
    double hand_full[2][2];      // unflipped centre, as _get_hand_box reports it
    double hand_raw_scale[2];    // box side before the 0.9 / aspect expansion
    for (int row = 0; row < 2; ++row) {
        const double scale = std::max(hand_boxes[row][2], hand_boxes[row][3]) / body_matrix[0];
        hand_raw_scale[row] = scale;
        hand_full[row][0] = (hand_boxes[row][0] - body_matrix[2]) / body_matrix[0];
        hand_full[row][1] = (hand_boxes[row][1] - body_matrix[5]) / body_matrix[4];
        hand_centre[row][0] = hand_full[row][0];
        hand_centre[row][1] = hand_full[row][1];
    }
    Tensor hand_pose_token;
    if (frame.hands) {
    // --- two mirrored hand crops ---
    double hand_side[2];
    double hand_matrices[2][6];
    std::vector<float> hand_rays[2];
    for (int row = 0; row < 2; ++row) {
        const bool flip = row == 0;  // token 3 is the left hand
        const double scale = hand_raw_scale[row];
        double width = scale * kHandPadding;
        double height = scale * kHandPadding;
        fix_aspect(width, height, 0.75);
        fix_aspect(width, height, 1.0);
        hand_side[row] = std::max(width, height);
        if (flip) hand_centre[row][0] = frame.width - hand_centre[row][0] - 1;

        build_warp(hand_centre[row][0], hand_centre[row][1], hand_side[row], hand_matrices[row]);
        fill_rays(hand_matrices[row], frame.k, hand_rays[row]);
    }

    trace("hand crops");
    const std::vector<Tensor> hand_features =
        features_pair(frame.bgr, frame.width, frame.height, hand_matrices);
    Tensor hand_image = std::move(hand_features[0]);
    hand_image.shape = {2, kFeat, kGrid, kGrid};

    Tensor hand_ray;
    hand_ray.shape = {2, 2, kInput, kInput};
    hand_ray.data.resize(static_cast<size_t>(2) * 2 * kInput * kInput);
    for (int row = 0; row < 2; ++row)
        std::copy(hand_rays[row].begin(), hand_rays[row].end(),
                  hand_ray.data.begin() + static_cast<size_t>(row) * 2 * kInput * kInput);

    feed.clear();
    feed.emplace("image_embeddings", hand_image);
    feed.emplace("ray_cond", hand_ray);
    Tensor hand_image_feature = std::move(graph("hand_image_cond.onnx").run(feed)[0]);
    trace("hand image cond");

    // --- hand token assembly ---
    Tensor init_input;
    init_input.shape = {2, 1, kCondition + kHidden + kCamera};
    init_input.data.resize(elements(init_input.shape));
    Tensor prev_estimate;
    prev_estimate.shape = {2, 1, kHidden + kCamera};
    prev_estimate.data.resize(elements(prev_estimate.shape));
    for (int row = 0; row < 2; ++row) {
        float* target = &init_input.data[static_cast<size_t>(row) * init_input.shape[2]];
        std::copy(condition.data.begin(), condition.data.end(), target);
        std::copy(init_pose_hand_.data.begin(), init_pose_hand_.data.end(), target + kCondition);
        std::copy(init_camera_hand_.data.begin(), init_camera_hand_.data.end(),
                  target + kCondition + kHidden);
        float* previous = &prev_estimate.data[static_cast<size_t>(row) * prev_estimate.shape[2]];
        std::copy(init_pose_hand_.data.begin(), init_pose_hand_.data.end(), previous);
        std::copy(init_camera_hand_.data.begin(), init_camera_hand_.data.end(), previous + kHidden);
    }

    Tensor hand_keypoints;
    hand_keypoints.shape = {2, 1, 3};
    hand_keypoints.data.assign(6, 0.0f);
    hand_keypoints.data[2] = -2.0f;
    hand_keypoints.data[5] = -2.0f;

    feed.clear();
    feed.emplace("init_input", init_input);
    feed.emplace("prev_estimate", prev_estimate);
    feed.emplace("keypoints", hand_keypoints);
    std::vector<Tensor> pieces = graph("hand_token_pieces.onnx").run(feed);
    const Tensor& init_token = pieces[0];
    const Tensor& prev_token = pieces[1];

    trace("hand blocks");
    Tensor hand_tokens = make_tensor({2, kTokens, kDim});
    Tensor hand_augment = make_tensor({2, kTokens, kDim});
    for (int row = 0; row < 2; ++row) {
        float* token_row = &hand_tokens.data.at(static_cast<size_t>(row) * kTokens * kDim);
        float* augment_row = &hand_augment.data.at(static_cast<size_t>(row) * kTokens * kDim);
        auto copy_block = [&](const Tensor& source, size_t token_index, size_t rows,
                              const char* label) {
            copy_checked(token_row + token_index * kDim, kTokens * kDim - token_index * kDim,
                         source, static_cast<size_t>(row) * rows * kDim, rows * kDim, label);
        };
        copy_block(init_token, 0, 1, "init token");
        copy_block(prev_token, 1, 1, "prev token");
        copy_block(hand_prompt_, 2, 1, "prompt");
        copy_block(hand_box_, 3, kHandDetCount, "hand box");
        copy_block(hand_keypoint_, 5, kKeypoints, "keypoint");
        copy_block(hand_keypoint3d_, 5 + kKeypoints, kKeypoints, "keypoint3d");
        std::copy_n(token_row + kDim, kDim, augment_row + kDim);
        std::copy_n(token_row + 2 * kDim, kDim, augment_row + 2 * kDim);
    }
    trace("hand tokens assembled");

    trace("hand image flat");
    Tensor hand_centre_tensor;
    hand_centre_tensor.shape = {2, 2};
    Tensor hand_size_tensor;
    hand_size_tensor.shape = {2};
    Tensor hand_affine;
    hand_affine.shape = {2, 2, 3};
    Tensor hand_cam_int;
    hand_cam_int.shape = {2, 3, 3};
    hand_cam_int.data.resize(18);
    for (int row = 0; row < 2; ++row) {
        hand_centre_tensor.data.push_back(static_cast<float>(hand_centre[row][0]));
        hand_centre_tensor.data.push_back(static_cast<float>(hand_centre[row][1]));
        hand_size_tensor.data.push_back(static_cast<float>(hand_side[row]));
        std::copy_n(frame.k, 9, hand_cam_int.data.begin() + row * 9);
        for (int value = 0; value < 6; ++value)
            hand_affine.data.push_back(static_cast<float>(hand_matrices[row][value]));
    }
    Tensor hand_crop_size;
    hand_crop_size.shape = {2, 2};
    for (int row = 0; row < 2; ++row) {
        hand_crop_size.data.push_back(static_cast<float>(kInput));
        hand_crop_size.data.push_back(static_cast<float>(kInput));
    }

    trace("hand cameras");
    // --- hand decoder loop ---
    trace("hand loop");
    if (has_graph("hand_loop.onnx")) {
        // Same shape of win as the body loop: six refinement iterations and the
        // head/model/camera chain in one graph, for both hands at once.
        feed.clear();
        feed.emplace("tokens", hand_tokens);
        feed.emplace("augment", hand_augment);
        feed.emplace("image_feature", hand_image_feature);
        feed.emplace("image_augment_feature", hand_augment_);
        feed.emplace("init", init_pose_hand_pair_);
        feed.emplace("prev_camera", init_camera_hand_pair_);
        feed.emplace("bbox_center", hand_centre_tensor);
        feed.emplace("bbox_size", hand_size_tensor);
        feed.emplace("cam_int", hand_cam_int);
        feed.emplace("affine_trans", hand_affine);
        feed.emplace("crop_size", hand_crop_size);
        hand_pose_token = std::move(graph("hand_loop.onnx").run(feed)[0]);
    } else {
    Tensor hand_image_flat = make_tensor({2, kGrid * kGrid, kFeat});
    for (int row = 0; row < 2; ++row)
        for (int channel = 0; channel < kFeat; ++channel)
            for (int cell = 0; cell < kGrid * kGrid; ++cell)
                hand_image_flat.data[(static_cast<size_t>(row) * kGrid * kGrid + cell) * kFeat +
                                     channel] =
                    hand_image_feature.data[(static_cast<size_t>(row) * kFeat + channel) *
                                                kGrid * kGrid + cell];

    Tensor hand_augment_flat;
    hand_augment_flat.shape = {2, kGrid * kGrid, kFeat};
    hand_augment_flat.data.resize(hand_image_flat.data.size());
    for (int row = 0; row < 2; ++row)
        for (int channel = 0; channel < kFeat; ++channel)
            for (int cell = 0; cell < kGrid * kGrid; ++cell)
                hand_augment_flat.data[(static_cast<size_t>(row) * kGrid * kGrid + cell) * kFeat +
                                       channel] =
                    hand_augment_.data[static_cast<size_t>(channel) * kGrid * kGrid + cell];

    for (int index = 0; index < 6; ++index) {
        feed.clear();
        feed.emplace("token", hand_tokens);
        feed.emplace("image", hand_image_flat);
        feed.emplace("token_augment", hand_augment);
        feed.emplace("image_augment", hand_augment_flat);
        if (g_trace) std::fprintf(stderr, "  [trace] hand layer %d start\n", index);
        hand_tokens = std::move(hand_layers_[index]->run(feed)[0]);
        if (g_trace) std::fprintf(stderr, "  [trace] hand layer %d\n", index);

        feed.clear();
        feed.emplace("token", hand_tokens);
        Tensor normed = std::move(graph("hand_decoder_norm.onnx").run(feed)[0]);
        hand_pose_token = make_tensor({2, kDim});
        for (int row = 0; row < 2; ++row)
            std::copy_n(normed.data.begin() + static_cast<size_t>(row) * kTokens * kDim, kDim,
                        hand_pose_token.data.begin() + static_cast<size_t>(row) * kDim);
        if (index == 5) break;

        Tensor joints = make_tensor({2, kKeypoints, 3});
        Tensor cropped = make_tensor({2, kKeypoints, 2});
        Tensor depth = make_tensor({2, kKeypoints});
        // The hand head graphs are exported at batch two, so both hands go through together.
        feed.clear();
        feed.emplace("token", hand_pose_token);
        feed.emplace("init", init_pose_hand_pair_);
        std::vector<Tensor> front = graph("hand_head_front.onnx").run(feed);
        feed.clear();
        feed.emplace("identity", front[0]);
        feed.emplace("params", front[1]);
        feed.emplace("expr", front[2]);
        std::vector<Tensor> mhr = graph("mhr_plain.onnx").run(feed);
        feed.clear();
        feed.emplace("verts", mhr[0]);
        feed.emplace("skel", mhr[1]);
        joints = std::move(graph("hand_head_tail.onnx").run(feed)[0]);

        feed.clear();
        feed.emplace("pose_token", hand_pose_token);
        feed.emplace("prev_camera", init_camera_hand_pair_);
        feed.emplace("points_3d", joints);
        feed.emplace("bbox_center", hand_centre_tensor);
        feed.emplace("bbox_size", hand_size_tensor);
        feed.emplace("cam_int", hand_cam_int);
        feed.emplace("affine_trans", hand_affine);
        feed.emplace("crop_size", hand_crop_size);
        std::vector<Tensor> camera = graph("hand_camera_project.onnx").run(feed);
        cropped = std::move(camera[3]);
        depth = std::move(camera[2]);

        feed.clear();
        feed.emplace("tokens", hand_tokens);
        feed.emplace("augment", hand_augment);
        feed.emplace("image_feature", hand_image_feature);
        feed.emplace("kps2d_cropped", cropped);
        feed.emplace("kps2d_depth", depth);
        feed.emplace("kps3d", joints);
        std::vector<Tensor> updated = graph("hand_keypoint_update.onnx").run(feed);
        if (g_trace) std::fprintf(stderr, "  [trace] hand update %d\n", index);
        hand_tokens = std::move(updated[0]);
        hand_augment = std::move(updated[1]);
    }

    }
    } else {
        hand_pose_token = make_tensor({2, kDim});
    }

    trace("hand loop done");
    std::vector<float> result(kOutputDim);
    std::copy_n(body_pose_token.data.begin(), kDim, result.begin());
    std::copy_n(hand_pose_token.data.begin(), 2 * kDim, result.begin() + kDim);
    // Placement tail: camera translation then the two hip joints.
    std::copy_n(body_cam_t.data.begin(), kCamera, result.begin() + 3 * kDim);
    for (int hip = 0; hip < 2; ++hip)
        std::copy_n(body_joints.data.begin() + static_cast<size_t>(kHipJoints[hip]) * 3, 3,
                    result.begin() + 3 * kDim + kCamera + hip * 3);
    // Hand boxes in original image coordinates, left then right.
    for (int row = 0; row < 2; ++row) {
        float* box = &result[3 * kDim + kCamera + 6 + row * 4];
        const double half = hand_raw_scale[row] * 0.5;
        box[0] = static_cast<float>(hand_full[row][0] - half);
        box[1] = static_cast<float>(hand_full[row][1] - half);
        box[2] = static_cast<float>(hand_full[row][0] + half);
        box[3] = static_cast<float>(hand_full[row][1] + half);
    }
    return result;
}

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
        if (arg == "--models") options.models = next();
        else if (arg == "--constants") options.constants = next();
        else if (arg == "--gpu") options.gpu = true;
        else if (arg == "--probe") options.probe = true;
        else if (arg == "--trace") options.trace = true;
        else if (arg == "--threads") options.threads = std::stoi(next());
        else if (arg == "--dump-graphs") options.dump_graphs = next();
        else if (arg == "--repeat-graph") options.repeat_graph = next();
        else if (arg == "--layout") options.layout = next();
        else throw std::runtime_error("unknown option " + arg);
    }
    if (options.models.empty()) throw std::runtime_error("--models is required");
    if (options.constants.empty()) throw std::runtime_error("--constants is required");
    if (options.layout != "auto" && options.layout != "fused" && options.layout != "split")
        throw std::runtime_error("--layout must be auto, fused or split");
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    platform::binary_stdio();
    try {
        const Options options = parse_options(argc, argv);
        g_trace = options.trace;
        // The env fallback is how a caller that only spawns this service (`sam_tokens`)
        // turns the dump on: the child inherits the parent's environment.
        g_dump = options.dump_graphs.empty() ? platform::env("RGB_MOCAP_DUMP_GRAPHS")
                                             : options.dump_graphs;
        g_repeat = options.repeat_graph.empty() ? platform::env("RGB_MOCAP_REPEAT_GRAPH")
                                                : options.repeat_graph;
        if (!g_dump.empty()) {
            std::error_code code;
            std::filesystem::create_directories(g_dump, code);
            if (code) throw std::runtime_error("cannot create --dump-graphs folder: " +
                                               g_dump + ": " + code.message());
        }
        Engine engine(options);
        if (options.probe) {
            std::fprintf(stderr, "probe ok ep=%s dim=%d\n", options.gpu ? "cuda" : "cpu", kOutputDim);
            return 0;
        }
        std::fprintf(stderr, "ready models=%s ep=%s dim=%d layout=%s\n", options.models.c_str(),
                     options.gpu ? "cuda" : "cpu", kOutputDim, options.layout.c_str());
        std::fflush(stderr);

        // Reading a frame and warping it onto the network input is CPU work, and
        // the protocol is one request at a time, so doing it inline would split
        // two GPU passes. A worker does it a frame ahead instead.
        struct Item {
            Frame frame;
            std::vector<uint8_t> pixels;
            Tensor input;
            uint32_t request = 0;  // frames in the request this item belongs to
            uint32_t index = 0;
        };
        struct Pump {
            Engine& engine;
            std::mutex mutex;
            std::condition_variable ready;
            std::condition_variable free;
            Item slot;
            bool slot_ready = false;
            bool ended = false;
            std::string failure;
            std::thread worker;

            explicit Pump(Engine& target) : engine(target) {
                worker = std::thread([this] { run(); });
            }
            ~Pump() {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    ended = true;
                }
                ready.notify_all();
                free.notify_all();
                if (worker.joinable()) worker.join();
            }
            // Waits for the next prepared frame. False on end of stream, with the
            // reason in `error` when something actually failed.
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
                uint32_t count = 0;
                uint32_t index = 0;
                int width = 0;
                int height = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        free.wait(lock, [&] { return ended || !slot_ready; });
                        if (ended) return;
                    }
                    if (count == 0) {
                        uint32_t header[4] = {0, 0, 0, 0};
                        if (!read_exact(header, sizeof(header))) return finish("");
                        if (header[0] != kRequestMagic) return finish("bad request magic");
                        if (header[1] == 0) return finish("");
                        width = static_cast<int>(header[2]);
                        height = static_cast<int>(header[3]);
                        if (width <= 0 || height <= 0) return finish("invalid frame size");
                        count = header[1];
                        index = 0;
                    }
                    Item item;
                    item.frame.width = width;
                    item.frame.height = height;
                    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
                    item.pixels.resize(frame_bytes);
                    if (!read_exact(item.pixels.data(), frame_bytes) ||
                        !read_exact(item.frame.box, sizeof(item.frame.box)) ||
                        !read_exact(item.frame.k, sizeof(item.frame.k)))
                        return finish("short frame read");
                    uint32_t hands_flag = 1;
                    if (!read_exact(&hands_flag, sizeof(hands_flag)))
                        return finish("short hand flag read");
                    item.frame.hands = hands_flag != 0;
                    item.frame.bgr = item.pixels.data();
                    item.input = engine.prepare(item.frame);
                    item.request = count;
                    item.index = index;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (ended) return;
                        slot = std::move(item);
                        slot.frame.bgr = slot.pixels.data();
                        slot_ready = true;
                        ready.notify_all();
                    }
                    index += 1;
                    if (index >= count) count = 0;
                }
            }
            void finish(const std::string& reason) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    failure = reason;
                    ended = true;
                }
                ready.notify_all();
            }
        };

        Pump pump(engine);
        Item item;
        std::vector<float> tokens;
        double elapsed_us = 0.0;
        // `item.index` counts frames *within* a request, and a caller like `sam_tokens` sends
        // one frame per request, so the dump needs its own ordinal.
        int dump_ordinal = 0;
        while (true) {
            std::string error;
            if (!pump.take(item, error)) {
                if (!error.empty()) throw std::runtime_error(error);
                return 0;
            }
            if (item.index == 0) {
                tokens.clear();
                elapsed_us = 0.0;
            }
            tokens.reserve(static_cast<size_t>(item.request) * kOutputDim);
            g_dump_index = dump_ordinal++;
            const auto began = std::chrono::steady_clock::now();
            std::vector<float> one = engine.run(item.frame, std::move(item.input));
            const auto ended_at = std::chrono::steady_clock::now();
            elapsed_us += std::chrono::duration<double, std::micro>(ended_at - began).count();
            tokens.insert(tokens.end(), one.begin(), one.end());

            if (item.index + 1 < item.request) continue;
            uint32_t response[4] = {kResponseMagic, item.request, kOutputDim,
                                    static_cast<uint32_t>(elapsed_us)};
            if (!write_exact(response, sizeof(response))) return 0;
            if (!write_exact(tokens.data(), tokens.size() * sizeof(float))) return 0;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
