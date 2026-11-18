// Time one ONNX graph against another on the GPU: load it, print its interface
// and report the per-run cost with zeros of the right shape.
//
// usage: graph_probe <model.onnx> [runs]
#include <onnxruntime_cxx_api.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: graph_probe <model.onnx> [runs]\n");
        return 2;
    }
    const int runs = argc > 2 ? std::atoi(argv[2]) : 5;
    // A batch override for the first dimension: what a batched caller would see.
    int batch = 1;
    std::vector<int64_t> forced;   // --shape 1,100,3,518,518
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::string(argv[index]) != "--shape") continue;
        std::string text = argv[index + 1], part;
        for (char c : text + ",") {
            if (c == ',') { if (!part.empty()) forced.push_back(std::stoll(part)); part.clear(); }
            else part.push_back(c);
        }
    }
    for (int index = 3; index + 1 < argc; ++index)
        if (std::string(argv[index]) == "--batch") batch = std::atoi(argv[index + 1]);
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "probe");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(8);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (std::getenv("PROBE_VERBOSE")) options.SetLogSeverityLevel(1);
        // ORT 1.22+ dropped the compiled-in TensorRT builder, so the provider has to
        // be registered as a plugin library and selected through its EpDevice.
        std::string ep, trt_lib = "libonnxruntime_providers_tensorrt.so";
        std::string cache_dir;
        for (int index = 1; index + 1 < argc; ++index) {
            const std::string flag = argv[index];
            if (flag == "--ep") ep = argv[index + 1];
            else if (flag == "--trt-lib") trt_lib = argv[index + 1];
            else if (flag == "--cache-dir") cache_dir = argv[index + 1];
        }
        if (ep.empty() && std::getenv("PROBE_EP") != nullptr) ep = std::getenv("PROBE_EP");
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        std::vector<Ort::ConstEpDevice> trt_devices;
        if (ep == "trt-legacy" || ep == "trt-legacy-fp16") {
            auto trt = Ort::TensorRTProviderOptions();
            const std::string fp16 = ep == "trt-legacy-fp16" ? "1" : "0";
            std::unordered_map<std::string, std::string> trt_options{
                {"device_id", "0"},
                {"trt_fp16_enable", fp16},
                {"trt_max_workspace_size", "8589934592"},
                {"trt_engine_cache_enable", cache_dir.empty() ? "0" : "1"},
                {"trt_engine_cache_path", cache_dir}};
            // A twenty-thousand-node graph never finishes at the default builder
            // level; PROBE_TRT_LEVEL lets the caller try a cheaper one.
            if (const char* level = std::getenv("PROBE_TRT_LEVEL"))
                trt_options["trt_builder_optimization_level"] = level;
            if (const char* workspace = std::getenv("PROBE_TRT_WORKSPACE"))
                trt_options["trt_max_workspace_size"] = workspace;
            trt.Update(trt_options);
            options.AppendExecutionProvider_TensorRT_V2(*trt);
        } else if (ep == "trt" || ep == "trt-fp16") {
            env.RegisterExecutionProviderLibrary("trt", trt_lib.c_str());
            for (const auto& device : env.GetEpDevices())
                if (std::string(device.EpName()).find("ensorrt") != std::string::npos)
                    trt_devices.push_back(device);
            if (trt_devices.empty()) throw std::runtime_error("no TensorRT EpDevice after registering " + trt_lib);
            std::unordered_map<std::string, std::string> trt_options;
            trt_options["device_id"] = "0";
            trt_options["trt_fp16_enable"] = ep == "trt-fp16" ? "1" : "0";
            trt_options["trt_max_workspace_size"] = "8589934592";
            trt_options["trt_engine_cache_enable"] = cache_dir.empty() ? "0" : "1";
            if (!cache_dir.empty()) trt_options["trt_engine_cache_path"] = cache_dir;
            options.SetLogSeverityLevel(1);
            options.AppendExecutionProvider_V2(env, trt_devices, trt_options);
        }
        // A single captured CUDA graph replaces tens of thousands of kernel
        // launches, so the operator soup costs one launch per run instead.
        bool cuda_graph = false;
        for (int index = 1; index < argc; ++index)
            if (std::string(argv[index]) == "--cuda-graph") cuda_graph = true;
        if (cuda_graph) {
            // Capture allocates one contiguous pattern buffer for the whole graph
            // unless memory patterns are off; a 10 GB VGGT activation would not fit.
            options.DisableMemPattern();
            Ort::CUDAProviderOptions cuda_options;
            std::unordered_map<std::string, std::string> values{
                {"device_id", "0"},
                {"enable_cuda_graph", "1"},
                {"arena_extend_strategy", "kSameAsRequested"}};
            if (const char* limit = std::getenv("PROBE_GPU_MEM_LIMIT"))
                values["gpu_mem_limit"] = limit;
            cuda_options.Update(values);
            options.AppendExecutionProvider_CUDA_V2(*cuda_options);
        } else {
            options.AppendExecutionProvider_CUDA(cuda);
        }
        std::printf("ep_requested %s\n", ep.empty() ? "cuda" : ep.c_str());
        std::string profile;
        for (int index = 1; index + 1 < argc; ++index)
            if (std::string(argv[index]) == "--profile") profile = argv[index + 1];
        if (!profile.empty()) options.EnableProfiling(profile.c_str());

        const auto load_began = std::chrono::steady_clock::now();
        Ort::Session session(env, argv[1], options);
        const auto load_done = std::chrono::steady_clock::now();
        std::printf("load_ms %.0f\n",
                    std::chrono::duration<double, std::milli>(load_done - load_began).count());
        for (const auto& name : env.GetEpDevices())
            std::printf("ep_device %s %s\n", name.EpName(), name.EpVendor());

        Ort::AllocatorWithDefaultOptions allocator;
        std::vector<std::string> input_names;
        std::vector<std::vector<int64_t>> input_shapes;
        std::vector<std::vector<float>> input_data;
        for (size_t i = 0; i < session.GetInputCount(); ++i) {
            auto name = session.GetInputNameAllocated(i, allocator);
            // The TypeInfo owns the shape: keep it alive while it is read.
            auto type_info = session.GetInputTypeInfo(i);
            auto info = type_info.GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            // Symbolic dimensions take the batch the services actually use.
            size_t count = 1;
            std::string text;
            std::vector<int64_t> concrete;
            for (size_t axis = 0; axis < shape.size(); ++axis) {

                int64_t value = shape[axis] > 0 ? shape[axis] : 1;
                if (axis == 0 && batch > 1) value = batch;
                if (axis < forced.size()) value = forced[axis];
                concrete.push_back(value);
                text += (text.empty() ? "" : ",") + std::to_string(value);
                count *= static_cast<size_t>(value);
            }
            std::printf("input  %-20s [%s] %zu floats\n", name.get(), text.c_str(), count);
            input_names.emplace_back(name.get());
            input_shapes.push_back(concrete);
            input_data.emplace_back(count, 0.0f);
        }
        std::vector<std::string> output_names;
        for (size_t i = 0; i < session.GetOutputCount(); ++i) {
            auto name = session.GetOutputNameAllocated(i, allocator);
            auto type_info = session.GetOutputTypeInfo(i);
            auto info = type_info.GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            std::string text;
            for (const auto dim : shape) text += (text.empty() ? "" : ",") + std::to_string(dim);
            std::printf("output %-20s [%s]\n", name.get(), text.c_str());
            output_names.emplace_back(name.get());
        }

        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<const char*> input_ptrs;
        std::vector<const char*> output_ptrs;
        for (const auto& name : input_names) input_ptrs.push_back(name.c_str());
        for (const auto& name : output_names) output_ptrs.push_back(name.c_str());

        std::vector<double> timings;
        if (cuda_graph) {
            // Capture needs every input and output to live on the device, and the
            // shapes must never change between replays.
            Ort::IoBinding binding(session);
            Ort::MemoryInfo device_memory("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
            std::vector<void*> device_inputs(input_names.size(), nullptr);
            for (size_t i = 0; i < input_names.size(); ++i) {
                const size_t bytes = input_data[i].size() * sizeof(float);
                if (cudaMalloc(&device_inputs[i], bytes) != cudaSuccess)
                    throw std::runtime_error("cudaMalloc failed");
                Ort::Value value = Ort::Value::CreateTensor<float>(
                    device_memory, static_cast<float*>(device_inputs[i]), input_data[i].size(),
                    input_shapes[i].data(), input_shapes[i].size());
                binding.BindInput(input_names[i].c_str(), value);
            }
            for (const auto& name : output_names) binding.BindOutput(name.c_str(), device_memory);
            for (int run = 0; run < runs; ++run) {
                for (size_t i = 0; i < input_names.size(); ++i)
                    cudaMemcpy(device_inputs[i], input_data[i].data(),
                               input_data[i].size() * sizeof(float), cudaMemcpyHostToDevice);
                binding.SynchronizeInputs();
                const auto began = std::chrono::steady_clock::now();
                session.Run(Ort::RunOptions{nullptr}, binding);
                binding.SynchronizeOutputs();
                const auto ended = std::chrono::steady_clock::now();
                timings.push_back(std::chrono::duration<double, std::milli>(ended - began).count());
            }
            for (void* pointer : device_inputs) cudaFree(pointer);
        } else {
            for (int run = 0; run < runs; ++run) {
                std::vector<Ort::Value> inputs;
                for (size_t i = 0; i < input_names.size(); ++i) {
                    inputs.push_back(Ort::Value::CreateTensor<float>(
                        memory, input_data[i].data(), input_data[i].size(),
                        input_shapes[i].data(), input_shapes[i].size()));
                }
                const auto began = std::chrono::steady_clock::now();
                auto outputs = session.Run(Ort::RunOptions{nullptr}, input_ptrs.data(), inputs.data(),
                                           inputs.size(), output_ptrs.data(), output_ptrs.size());
                const auto ended = std::chrono::steady_clock::now();
                timings.push_back(std::chrono::duration<double, std::milli>(ended - began).count());
            }
        }
        for (size_t index = 0; index < timings.size(); ++index)
            std::printf("run %zu: %.1f ms\n", index, timings[index]);
        return 0;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "error: %s\n", failure.what());
        return 1;
    }
}
