// Which graph stops reproducing itself?
//
// SAM's inference drifts between launches (handover, open item 1): the same frames twice inside
// one process differ by 1.7e-1 in the tokens, so the cause is a kernel rather than anything the
// session settles once — the cuDNN plan, the TRT fallback and the session itself are all fixed by
// the time two requests disagree. SAM runs backbone, decoder_layer0..5, decoder_norm, body_decoder
// and camera_project as separate graphs, so running each of them twice on one input says which of
// them varies. Naming the kernel inside that graph still takes a profiler, or eliminating its ops
// one at a time.
//
// usage: graph_determinism <model.onnx | model_dir> [--gpu] [--runs 2] [--seed 1]
//                              [--input <tensor.f32>[:d0,d1,...]]   (repeatable, cycled)
//                              [--gpu-mem-limit <bytes>] [--feed name=tensor.f32]
//                              [--alongside <model.onnx>] [--alongside-runs <n>]
//                              [--threads <n>] [--arena <0|1>]
//
// `--gpu` needs the CUDA runtime and cuDNN folders on PATH: the services get them from
// `services.cpp`'s path builder, a standalone process does not, and the provider then
// fails with "LoadLibrary failed with error 126". On this machine that is
// `C:/Program Files/NVIDIA/CUDNN/v9.5/bin/12.6` and
// `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.1/bin`.
//
// The input is filled from a fixed-seed generator rather than zeros on purpose: a reduction that
// adds zeros in any order lands on the same answer, so zeros would hide exactly the defect this
// looks for. Symbolic dimensions are filled with 1 and the line says so.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// A small reproducible generator, so one process's two runs and two processes all see the same
// values — this probe can be used to compare across runs as well as within one.
float next_value(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>((state >> 8) & 0xFFFFu) / 65536.0f - 0.5f;
}

// One real tensor for the probe: a `.f32` file and, when the graph's batch is symbolic, the
// shape to read it as. `path:1,3,512,512` is the syntax; without a shape the graph's own is
// used with symbolic dimensions filled with 1.
struct Sample {
    std::string path;
    std::vector<int64_t> shape;
};

// Runs a session a few times on synthetic tensors. A service that has been serving requests has
// thousands of live and freed allocations behind it by the time a repeat arrives; loading a
// companion graph leaves an arena as fresh as a probe's, running one does not. If the drift is
// alignment-dependent, this is what makes it appear.
void churn(Ort::Session& session, int times, uint32_t seed) {
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string> names;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<std::vector<float>> data;
    for (size_t index = 0; index < session.GetInputCount(); ++index) {
        names.push_back(session.GetInputNameAllocated(index, allocator).get());
        auto type_info = session.GetInputTypeInfo(index);
        std::vector<int64_t> shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
        size_t count = 1;
        for (int64_t& dim : shape) {
            if (dim <= 0) dim = 1;
            count *= static_cast<size_t>(dim);
        }
        std::vector<float> values(count);
        uint32_t state = seed;
        for (float& value : values) value = next_value(state);
        shapes.push_back(std::move(shape));
        data.push_back(std::move(values));
    }
    std::vector<std::string> outputs;
    for (size_t index = 0; index < session.GetOutputCount(); ++index)
        outputs.push_back(session.GetOutputNameAllocated(index, allocator).get());
    std::vector<const char*> feeds;
    std::vector<const char*> asks;
    for (const std::string& name : names) feeds.push_back(name.c_str());
    for (const std::string& name : outputs) asks.push_back(name.c_str());
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    for (int pass = 0; pass < times; ++pass) {
        std::vector<Ort::Value> values;
        for (size_t index = 0; index < names.size(); ++index)
            values.push_back(Ort::Value::CreateTensor<float>(
                memory, data[index].data(), data[index].size(), shapes[index].data(),
                shapes[index].size()));
        session.Run(Ort::RunOptions{nullptr}, feeds.data(), values.data(), values.size(),
                    asks.data(), asks.size());
    }
}

std::vector<std::string> models(const std::string& argument) {
    const fs::path target = fs::u8path(argument);
    if (fs::is_regular_file(target)) return {argument};
    std::vector<std::string> found;
    for (const auto& entry : fs::directory_iterator(target))
        if (entry.is_regular_file() && entry.path().extension() == ".onnx")
            found.push_back(entry.path().u8string());
    std::sort(found.begin(), found.end());
    return found;
}

// One graph, `runs` times on the same input. Returns true when every run is bit-identical.
bool probe(Ort::Env& env, const fs::path& model, bool gpu, int runs, uint32_t seed,
           const std::vector<Sample>& samples, size_t gpu_mem_limit,
           const std::map<std::string, std::string>& named_feeds,
           const std::string& alongside, int threads, int alongside_runs, int arena) {
    Ort::SessionOptions options;
    // The services pin 8 intra-op threads; a probe that leaves ORT's default runs more of them,
    // and a CPU-side reduction is exactly where a last-place difference can come from.
    if (threads > 0) options.SetIntraOpNumThreads(threads);
    if (gpu) {
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        // The services leave this at ORT's default (`kNextPowerOfTwo`, 0) unless the card is
        // small — a probe that hardcoded `kSameAsRequested` was not running the service's
        // configuration at all: the growth strategy decides every buffer's alignment.
        cuda.arena_extend_strategy = arena;
        if (gpu_mem_limit > 0) cuda.gpu_mem_limit = gpu_mem_limit;
        options.AppendExecutionProvider_CUDA(cuda);
    }
    // A second graph held open for the whole probe. `token_init` is deterministic in a process
    // that holds nothing else and drifts inside `sam_service`, which holds every session at once;
    // this is the one structural difference a one-graph probe does not have by default.
    std::unique_ptr<Ort::Session> companion;
    if (!alongside.empty()) {
        Ort::SessionOptions companion_options;
        if (gpu) {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            cuda.arena_extend_strategy = 1;
            if (gpu_mem_limit > 0) cuda.gpu_mem_limit = gpu_mem_limit;
            companion_options.AppendExecutionProvider_CUDA(cuda);
        }
        companion = std::make_unique<Ort::Session>(env, fs::u8path(alongside).c_str(),
                                                   companion_options);
        if (alongside_runs > 0) churn(*companion, alongside_runs, seed);
    }
    Ort::Session session(env, model.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;

    std::vector<std::string> input_names;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<std::vector<float>> input_data;
    bool symbolic = false;
    for (size_t index = 0; index < session.GetInputCount(); ++index) {
        input_names.push_back(session.GetInputNameAllocated(index, allocator).get());
        auto type_info = session.GetInputTypeInfo(index);
        std::vector<int64_t> shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
        size_t count = 1;
        for (int64_t& dim : shape) {
            if (dim <= 0) {
                dim = 1;
                symbolic = true;
            }
            count *= static_cast<size_t>(dim);
        }
        std::vector<float> data(count);
        const auto named = named_feeds.find(input_names.back());
        if (named != named_feeds.end()) {
            // A real tensor for this named input, the same on every run. `token_init.onnx` is
            // the case that needs it: four identical inputs, one output that still moves.
            std::ifstream stream(named->second, std::ios::binary);
            if (!stream) throw std::runtime_error("cannot read " + named->second);
            stream.read(reinterpret_cast<char*>(data.data()),
                        static_cast<std::streamsize>(data.size() * sizeof(float)));
            if (!stream)
                throw std::runtime_error(named->second + " is not " +
                                         std::to_string(data.size()) + " floats");
        } else if (index == 0 && !samples.empty()) {
            // Filled per run from the caller's tensors; see the run loop below.
        } else {
            // The real tensors are what a service actually feeds this graph: the synthetic
            // input does not trigger every kernel (`backbone.onnx` reproduces on three random
            // inputs and drifts by 7.2e-7 on the crop a real frame produces).
            uint32_t state = seed;
            for (float& value : data) value = next_value(state);
        }
        input_shapes.push_back(std::move(shape));
        input_data.push_back(std::move(data));
    }
    std::vector<std::string> output_names;
    for (size_t index = 0; index < session.GetOutputCount(); ++index)
        output_names.push_back(session.GetOutputNameAllocated(index, allocator).get());

    std::vector<const char*> feeds;
    for (const std::string& name : input_names) feeds.push_back(name.c_str());
    std::vector<const char*> asks;
    for (const std::string& name : output_names) asks.push_back(name.c_str());

    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    // One group per supplied tensor: runs cycle through them, and each run is compared against
    // the first run of its own group. That is what makes `A, B, A` meaningful — the same input
    // twice with a different one in between, which is how a session's arena state is A/B'd
    // without touching the service that owns it.
    const size_t groups = std::max<size_t>(1, samples.size());
    std::vector<std::vector<std::vector<float>>> first(groups);
    bool same = true;
    double worst = 0.0;
    size_t differing = 0;
    size_t total = 0;
    for (int run = 0; run < runs; ++run) {
        const size_t group = static_cast<size_t>(run) % groups;
        if (!samples.empty()) {
            const Sample& sample = samples[group];
            if (!sample.shape.empty()) {
                // A shape per sample is what lets the probe repeat the service's real pattern:
                // the body pass feeds batch 1 and the hand pass batch 2 through one session.
                input_shapes[0] = sample.shape;
                size_t need = 1;
                for (const int64_t dim : sample.shape) need *= static_cast<size_t>(dim);
                if (need != input_data[0].size()) input_data[0].assign(need, 0.0f);
            }
            std::ifstream stream(sample.path, std::ios::binary);
            if (!stream) throw std::runtime_error("cannot read " + sample.path);
            stream.read(reinterpret_cast<char*>(input_data[0].data()),
                        static_cast<std::streamsize>(input_data[0].size() * sizeof(float)));
            if (!stream)
                throw std::runtime_error(sample.path + " is not " +
                                         std::to_string(input_data[0].size()) + " floats");
        }
        std::vector<Ort::Value> values;
        for (size_t index = 0; index < input_names.size(); ++index)
            values.push_back(Ort::Value::CreateTensor<float>(
                memory, input_data[index].data(), input_data[index].size(),
                input_shapes[index].data(), input_shapes[index].size()));
        auto outputs = session.Run(Ort::RunOptions{nullptr}, feeds.data(), values.data(),
                                   values.size(), asks.data(), asks.size());
        std::vector<std::vector<float>> now;
        now.reserve(outputs.size());
        for (auto& output : outputs) {
            const size_t count = output.GetTensorTypeAndShapeInfo().GetElementCount();
            const float* data = output.GetTensorData<float>();
            now.emplace_back(data, data + count);
        }
        if (first[group].empty()) {
            first[group] = std::move(now);
            continue;
        }
        for (size_t index = 0; index < first[group].size() && index < now.size(); ++index) {
            if (first[group][index].size() != now[index].size()) {
                same = false;
                continue;
            }
            for (size_t at = 0; at < first[group][index].size(); ++at) {
                const double difference =
                    std::fabs(static_cast<double>(first[group][index][at]) - now[index][at]);
                worst = std::max(worst, difference);
                if (difference != 0.0) ++differing;
                ++total;
            }
        }
    }

    const std::string name = model.filename().u8string();
    const char* note = symbolic ? " (symbolic dims filled with 1)" : "";
    if (same)
        std::printf("  %-28s %zu in, %zu out%s: identical over %d runs\n", name.c_str(),
                    input_names.size(), output_names.size(), note, runs);
    else
        std::printf("  %-28s %zu in, %zu out%s: DIFFERS max|diff|=%.6e (%zu of %zu values)\n",
                    name.c_str(), input_names.size(), output_names.size(), note, worst, differing,
                    total);
    return same;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: graph_determinism <model.onnx | model_dir> [--gpu] "
                             "[--runs 2] [--seed 1]\n");
        return 2;
    }
    const std::string target = argv[1];
    bool gpu = false;
    int runs = 2;
    uint32_t seed = 1;
    std::vector<Sample> samples;
    std::map<std::string, std::string> named_feeds;
    size_t gpu_mem_limit = 0;
    std::string alongside;
    int threads = 0;
    int alongside_runs = 0;
    int arena = 1;
    for (int index = 2; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--gpu") {
            gpu = true;
        } else if (argument == "--runs" && index + 1 < argc) {
            runs = std::max(2, std::atoi(argv[++index]));
        } else if (argument == "--seed" && index + 1 < argc) {
            seed = static_cast<uint32_t>(std::strtoul(argv[++index], nullptr, 10));
        } else if (argument == "--arena" && index + 1 < argc) {
            arena = std::atoi(argv[++index]);
        } else if (argument == "--alongside-runs" && index + 1 < argc) {
            alongside_runs = std::atoi(argv[++index]);
        } else if (argument == "--threads" && index + 1 < argc) {
            threads = std::atoi(argv[++index]);
        } else if (argument == "--alongside" && index + 1 < argc) {
            alongside = argv[++index];
        } else if (argument == "--feed" && index + 1 < argc) {
            std::string value = argv[++index];
            const size_t split = value.find('=');
            if (split == std::string::npos)
                throw std::runtime_error("--feed wants name=path, got " + value);
            named_feeds[value.substr(0, split)] = value.substr(split + 1);
        } else if (argument == "--gpu-mem-limit" && index + 1 < argc) {
            gpu_mem_limit = static_cast<size_t>(std::strtoull(argv[++index], nullptr, 10));
        } else if (argument == "--input" && index + 1 < argc) {
            Sample sample;
            std::string value = argv[++index];
            const size_t split = value.rfind(':');
            if (split != std::string::npos) {
                sample.path = value.substr(0, split);
                std::string text = value.substr(split + 1), part;
                for (char letter : text + ",") {
                    if (letter != ',') {
                        part.push_back(letter);
                        continue;
                    }
                    if (!part.empty()) sample.shape.push_back(std::stoll(part));
                    part.clear();
                }
            } else {
                sample.path = value;
            }
            samples.push_back(std::move(sample));
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argument.c_str());
            return 2;
        }
    }
    try {
        const std::vector<std::string> found = models(target);
        if (found.empty()) {
            std::fprintf(stderr, "no .onnx under %s\n", target.c_str());
            return 2;
        }
        std::printf("  %zu graph(s), %d runs each, ep=%s\n", found.size(), runs,
                    gpu ? "cuda" : "cpu");
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "graph_determinism");
        bool all = true;
        int unusable = 0;
        for (const std::string& model : found) {
            // A graph that will not load says nothing about determinism — `body_decoder.onnx`
            // in the SAM store is an unused export that ONNX Runtime rejects — so it is
            // reported and skipped rather than aborting the sweep.
            try {
                all &= probe(env, fs::u8path(model), gpu, runs, seed, samples, gpu_mem_limit,
                             named_feeds, alongside, threads, alongside_runs, arena);
            } catch (const std::exception& failure) {
                std::printf("  %-28s could not load: %s\n",
                            fs::u8path(model).filename().u8string().c_str(), failure.what());
                ++unusable;
            }
        }
        if (unusable > 0)
            std::printf("  (%d graph(s) could not be loaded)\n", unusable);
        std::printf("%s\n", all ? "every loadable graph reproduces"
                                : "at least one graph does not");
        return all ? 0 : 1;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "error: %s\n", failure.what());
        return 1;
    }
}
