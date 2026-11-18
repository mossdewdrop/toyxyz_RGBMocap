// Minimal ONNX Runtime C++ runner for the portability spike.
// usage: runner <model.onnx> <input.bin> <output_prefix>
#include <onnxruntime_cxx_api.h>

#include "platform.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>


static std::vector<float> read_floats(const std::string& path, size_t count) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<float> data(count);
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!file) throw std::runtime_error("short read: " + path);
    return data;
}

static void write_floats(const std::string& path, const float* data, size_t count) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot write " + path);
    file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: runner <model.onnx> <input.bin> <output_prefix>\n");
        return 2;
    }
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mocap_spike");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(8);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        const bool use_cuda = argc > 4 && std::string(argv[4]) == "--gpu";
        if (use_cuda) {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            options.AppendExecutionProvider_CUDA(cuda);
        }

        Ort::Session session(env, platform::ort_path(argv[1]).c_str(), options);
        Ort::AllocatorWithDefaultOptions allocator;

        auto input_name = session.GetInputNameAllocated(0, allocator);
        auto input_shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        size_t input_count = 1;
        for (auto dim : input_shape) {
            if (dim <= 0) throw std::runtime_error("dynamic input shape is not supported by this runner");
            input_count *= static_cast<size_t>(dim);
        }
        std::vector<float> input = read_floats(argv[2], input_count);

        std::vector<const char*> output_names;
        std::vector<Ort::AllocatedStringPtr> output_name_store;
        for (size_t i = 0; i < session.GetOutputCount(); ++i) {
            output_name_store.push_back(session.GetOutputNameAllocated(i, allocator));
        }
        for (auto& name : output_name_store) output_names.push_back(name.get());

        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                                      input_shape.data(), input_shape.size());
        std::vector<const char*> input_names{input_name.get()};

        std::vector<double> timings;
        std::vector<std::vector<float>> results;
        std::vector<std::vector<int64_t>> shapes;
        for (int run = 0; run < 3; ++run) {
            const auto began = std::chrono::steady_clock::now();
            auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), &tensor, 1,
                                       output_names.data(), output_names.size());
            const auto ended = std::chrono::steady_clock::now();
            timings.push_back(std::chrono::duration<double, std::milli>(ended - began).count());
            if (run == 0) {
                for (auto& value : outputs) {
                    auto info = value.GetTensorTypeAndShapeInfo();
                    shapes.push_back(info.GetShape());
                    const float* data = value.GetTensorData<float>();
                    results.emplace_back(data, data + info.GetElementCount());
                }
            }
        }
        std::sort(timings.begin(), timings.end());
        std::printf("runs_ms %.1f %.1f %.1f\n", timings[0], timings[1], timings[2]);
        for (size_t i = 0; i < results.size(); ++i) {
            std::printf("output%zu shape", i);
            for (auto dim : shapes[i]) std::printf(" %lld", static_cast<long long>(dim));
            std::printf(" count %zu\n", results[i].size());
            write_floats(std::string(argv[3]) + "_" + std::to_string(i) + ".bin", results[i].data(), results[i].size());
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
