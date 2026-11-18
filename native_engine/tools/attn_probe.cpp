// Does ORT's fused attention run in memory proportional to the token count?
#include <onnxruntime_cxx_api.h>
#include "../src/platform.h"
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: attn_probe <tokens> <model.onnx>\n");
        return 2;
    }
    const long long tokens = std::stoll(argv[1]);
    const long long heads = 16, dim = 64;
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "attn_probe");
        Ort::SessionOptions options;
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        cuda.arena_extend_strategy = 1;
        options.AppendExecutionProvider_CUDA(cuda);
        Ort::Session session(env, platform::ort_path(argv[2]).c_str(), options);

        std::vector<float> buffer(static_cast<size_t>(tokens * heads * dim), 0.01f);
        std::vector<int64_t> shape{1, tokens, heads * dim};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> inputs;
        for (int i = 0; i < 3; ++i)
            inputs.push_back(Ort::Value::CreateTensor<float>(memory, buffer.data(), buffer.size(),
                                                             shape.data(), shape.size()));
        const char* names[] = {"q", "k", "v"};
        const char* output_names[] = {"out"};
        const auto began = std::chrono::steady_clock::now();
        auto outputs = session.Run(Ort::RunOptions{nullptr}, names, inputs.data(), 3,
                                   output_names, 1);
        const auto ended = std::chrono::steady_clock::now();
        std::printf("tokens=%lld ok %.1f ms\n", tokens,
                    std::chrono::duration<double, std::milli>(ended - began).count());
    } catch (const std::exception& error) {
        std::printf("tokens=%lld FAILED %s\n", tokens, error.what());
        return 1;
    }
    return 0;
}
