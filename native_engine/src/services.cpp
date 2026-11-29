#include "services.h"

#include "compute_policy.h"
#include "platform.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace services {
namespace {

// The service inherits the operator's CPU budget: the reference sizes one pool per
// stage rather than letting every session claim the whole machine.
std::vector<std::string> with_threads(std::vector<std::string> arguments,
                                      const char* stage) {
    arguments.push_back("--threads");
    arguments.push_back(std::to_string(compute_policy::worker_threads(stage)));
    return arguments;
}

// Per-graph timings from the services that can report them; off unless asked for,
// because the trace writes a line per Run into the service log.
std::vector<std::string> with_trace(std::vector<std::string> arguments) {
    if (!platform::env("RGB_MOCAP_SERVICE_TRACE").empty()) arguments.push_back("--trace");
    return arguments;
}

constexpr uint32_t kDitRequestMagic = 0x31544944;   // 'DIT1'
constexpr uint32_t kDitResponseMagic = 0x32544944;  // 'DIT2'
constexpr int kLatentDim = 491;
constexpr int kFeatureDim = 3072;
constexpr int kCameraDim = 9;

// NVIDIA's installers keep the runtime DLLs at depths Windows does not put on
// PATH: `CUDA/v12.1/bin/` but `CUDNN/v9.5/bin/12.6/cudnn64_9.dll`. Find them by
// file name under the known roots instead of guessing the layout.
void add_library_folders(std::vector<std::string>& entries, const std::string& root,
                         const std::string& prefix, int depth) {
    std::error_code code;
    if (depth <= 0 || !fs::is_directory(root, code)) return;
    std::vector<std::pair<fs::path, int>> pending{{fs::path(root), 0}};
    std::vector<std::string> found;
    while (!pending.empty()) {
        const fs::path folder = pending.back().first;
        const int level = pending.back().second;
        pending.pop_back();
        for (const auto& entry : fs::directory_iterator(
                 folder, fs::directory_options::skip_permission_denied, code)) {
            if (code) return;
            if (entry.is_directory(code)) {
                if (level + 1 < depth) pending.emplace_back(entry.path(), level + 1);
                continue;
            }
            if (entry.path().filename().generic_string().rfind(prefix, 0) != 0) continue;
            found.push_back(entry.path().parent_path().generic_string());
        }
    }
    // Higher version directories first, so a CUDA 12 install wins over a stale 11.
    std::sort(found.begin(), found.end(), std::greater<>());
    found.erase(std::unique(found.begin(), found.end()), found.end());
    for (const std::string& folder : found) entries.push_back(folder);
}

#ifdef _WIN32
void add_cudnn_folders(std::vector<std::string>& entries) {
    std::vector<fs::path> roots;
    const std::string home = platform::env("CUDNN_HOME");
    if (!home.empty()) roots.emplace_back(home);
    roots.emplace_back("C:/Program Files/NVIDIA/CUDNN");
    std::error_code code;
    for (const fs::path& root : roots) {
        if (!fs::is_directory(root, code)) continue;
        add_library_folders(entries, root.generic_string(), "cudnn64_", 4);
    }
}
#else
// On Linux each toolkit is one prefix and the libraries keep their plain names,
// so the folder is all that has to be found; cuDNN sits in the distribution's
// own library folder.
void add_cuda_folders(std::vector<std::string>& entries) {
    std::vector<fs::path> roots;
    const std::string home = platform::env("CUDA_HOME");
    if (!home.empty()) roots.emplace_back(home);
    roots.emplace_back("/usr/local/cuda");
    std::error_code code;
    std::vector<std::string> versioned;
    if (fs::is_directory("/usr/local", code)) {
        for (const auto& entry : fs::directory_iterator(
                 "/usr/local", fs::directory_options::skip_permission_denied, code)) {
            if (code) break;
            if (entry.path().filename().generic_string().rfind("cuda-", 0) == 0)
                versioned.push_back(entry.path().generic_string());
        }
    }
    // The newest toolkit first, so CUDA 13 wins over a stale 11.
    std::sort(versioned.begin(), versioned.end(), std::greater<>());
    for (const std::string& path : versioned) roots.emplace_back(path);
    for (const fs::path& root : roots) {
        const fs::path lib = root / "lib64";
        if (fs::is_directory(lib, code)) entries.push_back(lib.generic_string());
    }
    for (const char* folder : {"/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"}) {
        if (fs::is_directory(folder, code)) entries.push_back(folder);
    }
}
#endif

std::string join(const std::vector<std::string>& entries, char separator) {
    std::string out;
    for (const std::string& entry : entries) {
        if (entry.empty()) continue;
        if (!out.empty()) out.push_back(separator);
        out += entry;
    }
    return out;
}

}  // namespace

// The application root, found from this binary's location like the server does.
std::string app_root() {
    static std::string cached;
    if (!cached.empty()) return cached;
    fs::path current = fs::path(platform::self_dir());
    for (int depth = 0; depth < 5 && !current.empty(); ++depth) {
        std::error_code code;
        if (fs::is_directory(current / "native_engine", code) ||
            fs::is_regular_file(current / "web" / "index.html", code)) {
            cached = current.generic_string();
            return cached;
        }
        if (!current.has_parent_path() || current.parent_path() == current) break;
        current = current.parent_path();
    }
    cached = fs::current_path().generic_string();
    return cached;
}

std::string engine_dir(const std::string& root) {
    std::error_code code;
    const fs::path clean = fs::path(root) / "engine";
    if (fs::is_directory(clean, code)) return clean.generic_string();
    const fs::path legacy = fs::path(root) / "native_engine" / "gpu_run";
    if (fs::is_directory(legacy, code)) return legacy.generic_string();
    // A development build keeps the services beside the tools that spawn them.
    return platform::self_dir();
}

std::string graph_dir(const std::string& root) {
    std::error_code code;
    const fs::path clean = fs::path(root) / "models" / "graphs";
    if (fs::is_directory(clean, code)) return clean.generic_string();
    return (fs::path(root) / "native_engine" / "onnx").generic_string();
}

std::string data_dir(const std::string& root) {
    std::error_code code;
    const fs::path clean = fs::path(root) / "data";
    if (fs::is_directory(clean, code)) return clean.generic_string();
    return (fs::path(root) / "native_engine" / "data").generic_string();
}

std::string dll_path(const std::string& executable) {
    std::vector<std::string> entries{fs::path(executable).parent_path().generic_string()};
    const std::string root = app_root();
    const fs::path runtime_cuda = fs::path(root) / "runtime_cuda";
    std::error_code code;
    if (fs::is_directory(runtime_cuda, code)) entries.push_back(runtime_cuda.generic_string());
#ifdef _WIN32
    // The CUDA runtime comes from the user's own toolkit, wherever it is installed.
    const std::string cuda = platform::env("CUDA_PATH");
    if (!cuda.empty()) add_library_folders(entries, cuda, "cudart64_", 3);
    add_library_folders(entries, "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA",
                        "cudart64_", 3);
    add_cudnn_folders(entries);
    const std::string inherited = platform::env("PATH");
    if (!inherited.empty()) entries.push_back(inherited);
    return join(entries, ';');
#else
    add_cuda_folders(entries);
    const std::string inherited = platform::env("LD_LIBRARY_PATH");
    if (!inherited.empty()) entries.push_back(inherited);
    return join(entries, ':');
#endif
}

bool Child::start(const std::string& executable, const std::vector<std::string>& arguments,
                  const std::string& log_path, std::string& error) {
    log_path_ = log_path;
    platform::Pipe child;
    if (!platform::spawn_piped(executable, arguments, log_path, dll_path(executable), child,
                               error))
        return false;
    process_ = child.process;
    to_child_ = child.to_child;
    from_child_ = child.from_child;
    return true;
}

void Child::stop() {
    if (process_ == nullptr) return;
    if (to_child_) {
        platform::Pipe pipe;
        pipe.to_child = to_child_;
        platform::close_pipe(pipe);
        to_child_ = nullptr;
    }
    if (!platform::wait(process_, 10000)) platform::terminate(process_, true);
    if (from_child_) {
        platform::Pipe pipe;
        pipe.from_child = from_child_;
        platform::close_pipe(pipe);
        from_child_ = nullptr;
    }
    platform::close_handle(process_);
    process_ = nullptr;
}

bool Child::send(const void* data, size_t size) {
    if (!to_child_) return false;
    platform::Pipe pipe;
    pipe.to_child = to_child_;
    return platform::write(pipe, data, size);
}

bool Child::receive(void* data, size_t size) {
    if (!from_child_) return false;
    platform::Pipe pipe;
    pipe.from_child = from_child_;
    return platform::read(pipe, data, size);
}

std::string Child::status() const {
    if (process_ == nullptr) return {};
    if (!platform::wait(process_, 0)) return {};
    char text[48];
    std::snprintf(text, sizeof(text), " (exit 0x%X)",
                  static_cast<unsigned>(platform::exit_code(process_)));
    return text;
}

std::string Child::tail(size_t limit) const {
    if (log_path_.empty()) return {};
    std::ifstream stream(log_path_, std::ios::binary);
    if (!stream) return {};
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    const std::string text = buffer.str();
    if (text.empty()) return {};
    return ": " + text.substr(text.size() > limit ? text.size() - limit : 0);
}

bool Denoiser::start(const std::string& root, bool gpu, int steps, std::string& error) {
    const fs::path executable = fs::path(engine_dir(root)) / platform::exe("flow_dit_service");
    const fs::path model = fs::path(graph_dir(root)) / "flow" / "denoise_step.onnx";
    std::error_code code;
    if (!fs::is_regular_file(executable, code) || !fs::is_regular_file(model, code)) {
        error = "denoiser build or graph is missing";
        return false;
    }
    const std::string log = (fs::path(platform::temp_dir()) / "rgbmocap_dit_cpp.log").generic_string();
    std::vector<std::string> arguments{"--model", model.generic_string(), "--steps",
                                       std::to_string(steps)};
    if (gpu) arguments.push_back("--gpu");
    return child_.start(executable.generic_string(),
                         with_trace(with_threads(arguments, "flowhmr")), log, error);
}

bool Denoiser::sample(const float* latent, const float* feature, const float* camera_rotation,
                      int frames, std::vector<float>& out, std::string& error) {
    uint32_t header[2] = {kDitRequestMagic, static_cast<uint32_t>(frames)};
    if (!child_.send(header, sizeof(header)) ||
        !child_.send(latent, sizeof(float) * static_cast<size_t>(frames) * kLatentDim) ||
        !child_.send(feature, sizeof(float) * static_cast<size_t>(frames) * kFeatureDim) ||
        !child_.send(camera_rotation, sizeof(float) * static_cast<size_t>(frames) * kCameraDim)) {
        error = "cannot send the latent" + child_.tail();
        return false;
    }
    uint32_t response[4] = {0, 0, 0, 0};
    if (!child_.receive(response, sizeof(response))) {
        error = "denoiser exited" + child_.tail();
        return false;
    }
    if (response[0] != kDitResponseMagic || response[1] != static_cast<uint32_t>(frames) ||
        response[2] != static_cast<uint32_t>(kLatentDim)) {
        error = "corrupt denoiser response";
        return false;
    }
    out.resize(static_cast<size_t>(frames) * kLatentDim);
    if (!child_.receive(out.data(), out.size() * sizeof(float))) {
        error = "short denoiser payload" + child_.tail();
        return false;
    }
    return true;
}

namespace {

constexpr uint32_t kDetectRequestMagic = 0x314B5254;    // 'TRK1'
constexpr uint32_t kDetectResponseMagic = 0x32525350;   // 'PSR2'
constexpr uint32_t kDetectionsMagic = 0x31445350;       // 'PSD1'
constexpr int kDetectionValues = 6;                     // x1, y1, x2, y2, score, class

}  // namespace

bool Detector::start(const std::string& root, bool gpu, const Options& options, std::string& error) {
    const fs::path executable = fs::path(engine_dir(root)) / platform::exe("detector_service");
    std::error_code code;
    fs::path model = fs::path(graph_dir(root)) / "yolov8x.onnx";
    if (!fs::is_regular_file(model, code)) model = fs::path(root) / "models" / "yolo" / "yolov8x.onnx";
    if (!fs::is_regular_file(executable, code) || !fs::is_regular_file(model, code)) {
        error = "detector build or graph is missing";
        return false;
    }
    const std::string log = (fs::path(platform::temp_dir()) / "rgbmocap_detector_cpp.log").generic_string();
    std::vector<std::string> arguments{
        "--model", model.generic_string(),
        "--conf", std::to_string(options.confidence),
        "--iou", std::to_string(options.iou),
        "--imgsz", std::to_string(options.image_size),
        "--max-det", std::to_string(options.max_detections),
        "--classes", options.classes};
    if (gpu) arguments.push_back("--gpu");
    return child_.start(executable.generic_string(),
                         with_threads(arguments, "detect"), log, error);
}

bool Detector::submit(int index, const uint8_t* bgr, int width, int height,
                      std::string& error) {
    if (outstanding_ >= 2) {
        error = "a detector request is already in flight";
        return false;
    }
    uint32_t header[6] = {kDetectRequestMagic, 1, static_cast<uint32_t>(width),
                          static_cast<uint32_t>(height), static_cast<uint32_t>(index), 0};
    if (!child_.send(header, sizeof(header)) ||
        !child_.send(bgr, static_cast<size_t>(width) * height * 3)) {
        error = "cannot send frame " + std::to_string(index) + child_.tail();
        return false;
    }
    outstanding_ += 1;
    return true;
}

bool Detector::collect(int index, std::vector<float>& detections, std::string& error) {
    if (outstanding_ == 0) {
        error = "no detector request in flight";
        return false;
    }
    outstanding_ -= 1;
    uint32_t response[5] = {0, 0, 0, 0, 0};
    if (!child_.receive(response, sizeof(response))) {
        error = "detector exited" + child_.tail();
        return false;
    }
    if (response[0] != kDetectResponseMagic || response[4] != kDetectionsMagic) {
        error = "corrupt detector response" + child_.tail();
        return false;
    }
    if (response[1] != static_cast<uint32_t>(index)) {
        error = "detector answered for frame " + std::to_string(response[1]);
        return false;
    }
    const uint32_t count = response[3];
    detections.resize(static_cast<size_t>(count) * kDetectionValues);
    if (count && !child_.receive(detections.data(), detections.size() * sizeof(float))) {
        error = "short detection payload" + child_.tail();
        return false;
    }
    return true;
}

bool Detector::detect(int index, const uint8_t* bgr, int width, int height,
                      std::vector<float>& detections, std::string& error) {
    if (!submit(index, bgr, width, height, error)) return false;
    return collect(index, detections, error);
}

namespace {

constexpr uint32_t kReidRequestMagic = 0x31444952;   // 'RID1'
constexpr uint32_t kReidResponseMagic = 0x32444952;  // 'RID2'

}  // namespace

bool Reid::start(const std::string& root, bool gpu, std::string& error) {
    const fs::path executable = fs::path(engine_dir(root)) / platform::exe("reid_service");
    std::error_code code;
    fs::path model = fs::path(graph_dir(root)) / "osnet_x0_25.onnx";
    if (!fs::is_regular_file(model, code))
        model = fs::path(root) / "models" / "reid" / "osnet_x0_25.onnx";
    if (!fs::is_regular_file(executable, code) || !fs::is_regular_file(model, code)) {
        error = "reid build or graph is missing";
        return false;
    }
    const std::string log = (fs::path(platform::temp_dir()) / "rgbmocap_reid_cpp.log").generic_string();
    std::vector<std::string> arguments{"--model", model.generic_string()};
    if (gpu) arguments.push_back("--gpu");
    return child_.start(executable.generic_string(),
                         with_threads(arguments, "detect"), log, error);
}

bool Reid::embed(const uint8_t* crops, int count, std::vector<float>& out, int& dimension,
                 std::string& error) {
    out.clear();
    dimension = 0;
    if (count <= 0) return true;
    uint32_t header[2] = {kReidRequestMagic, static_cast<uint32_t>(count)};
    const size_t crop_bytes = static_cast<size_t>(kCropHeight) * kCropWidth * 3;
    if (!child_.send(header, sizeof(header)) ||
        !child_.send(crops, crop_bytes * static_cast<size_t>(count))) {
        error = "cannot send the appearance crops" + child_.tail();
        return false;
    }
    int remaining = count;
    while (remaining > 0) {
        uint32_t response[4] = {0, 0, 0, 0};
        if (!child_.receive(response, sizeof(response))) {
            error = "reid service exited" + child_.status() + child_.tail();
            return false;
        }
        if (response[0] != kReidResponseMagic) {
            error = "corrupt reid response";
            return false;
        }
        const uint32_t chunk = response[1];
        const int rows = static_cast<int>(response[2]);
        if (rows <= 0 || static_cast<int>(chunk) > remaining) {
            error = "corrupt reid response";
            return false;
        }
        if (dimension == 0) dimension = rows;
        if (rows != dimension) {
            error = "reid embedding size changed mid-run";
            return false;
        }
        const size_t offset = out.size();
        out.resize(offset + static_cast<size_t>(chunk) * rows);
        if (!child_.receive(out.data() + offset, static_cast<size_t>(chunk) * rows * sizeof(float))) {
            error = "short reid payload" + child_.tail();
            return false;
        }
        remaining -= static_cast<int>(chunk);
    }
    return true;
}

namespace {

constexpr uint32_t kSamRequestMagic = 0x314D4153;   // 'SAM1'
constexpr uint32_t kSamResponseMagic = 0x324D4153;  // 'SAM2'
constexpr uint32_t kHamerRequestMagic = 0x31524D48;   // 'HMR1'
constexpr uint32_t kHamerResponseMagic = 0x32524D48;  // 'HMR2'

}  // namespace

bool Sam::start(const std::string& root, bool gpu, std::string& error,
                const std::string& layout) {
    const fs::path executable = fs::path(engine_dir(root)) / platform::exe("sam_service");
    const fs::path models = fs::path(graph_dir(root)) / "sam";
    const fs::path constants = fs::path(data_dir(root)) / "sam" / "constants.bin";
    std::error_code code;
    if (!fs::is_regular_file(executable, code) || !fs::is_directory(models, code) ||
        !fs::is_regular_file(constants, code)) {
        error = "SAM build, graphs or constants are missing";
        return false;
    }
    const std::string log = (fs::path(platform::temp_dir()) / "rgbmocap_sam_cpp.log").generic_string();
    std::vector<std::string> arguments{"--models", models.generic_string(), "--constants",
                                       constants.generic_string()};
    if (gpu) arguments.push_back("--gpu");
    if (!layout.empty() && layout != "auto") {
        arguments.push_back("--layout");
        arguments.push_back(layout);
    }
    return child_.start(executable.generic_string(),
                         with_trace(with_threads(arguments, "flowhmr")), log, error);
}

bool Sam::submit(const uint8_t* bgr, int width, int height, const float* box,
                 const float* intrinsic, std::string& error, bool hands) {
    // Two may be on the wire: the response being collected and the frame the
    // service is already preparing. A third would mean the caller lost track.
    if (outstanding_ >= 2) {
        error = "a SAM request is already in flight";
        return false;
    }
    uint32_t header[4] = {kSamRequestMagic, 1, static_cast<uint32_t>(width),
                          static_cast<uint32_t>(height)};
    const uint32_t hands_flag = hands ? 1u : 0u;
    if (!child_.send(header, sizeof(header)) ||
        !child_.send(bgr, static_cast<size_t>(width) * height * 3) ||
        !child_.send(box, 4 * sizeof(float)) ||
        !child_.send(intrinsic, 9 * sizeof(float)) ||
        !child_.send(&hands_flag, sizeof(hands_flag))) {
        error = "cannot send the SAM frame" + child_.tail();
        return false;
    }
    outstanding_ += 1;
    return true;
}

bool Sam::collect(std::vector<float>& out, std::string& error) {
    if (outstanding_ == 0) {
        error = "no SAM request in flight";
        return false;
    }
    outstanding_ -= 1;
    uint32_t response[4] = {0, 0, 0, 0};
    if (!child_.receive(response, sizeof(response))) {
        error = "SAM service exited" + child_.status() + child_.tail();
        return false;
    }
    if (response[0] != kSamResponseMagic || response[1] != 1 ||
        response[2] != static_cast<uint32_t>(kResultDim)) {
        error = "corrupt SAM response";
        return false;
    }
    out.resize(kResultDim);
    if (!child_.receive(out.data(), out.size() * sizeof(float))) {
        error = "short SAM payload" + child_.tail();
        return false;
    }
    return true;
}

bool Sam::token(const uint8_t* bgr, int width, int height, const float* box,
                const float* intrinsic, std::vector<float>& out, std::string& error,
                bool hands) {
    if (!submit(bgr, width, height, box, intrinsic, error, hands)) return false;
    return collect(out, error);
}

bool Hamer::start(const std::string& root, bool gpu, std::string& error) {
    const fs::path executable = fs::path(engine_dir(root)) / platform::exe("hamer_service");
    const fs::path model = fs::path(graph_dir(root)) / "hamer" / "hand_pose.onnx";
    std::error_code code;
    if (!fs::is_regular_file(executable, code) || !fs::is_regular_file(model, code)) {
        error = "HaMeR build or graph is missing";
        return false;
    }
    const std::string log = (fs::path(platform::temp_dir()) / "rgbmocap_hamer_cpp.log").generic_string();
    std::vector<std::string> arguments{"--model", model.generic_string()};
    if (gpu) arguments.push_back("--gpu");
    return child_.start(executable.generic_string(),
                         with_threads(arguments, "refine"), log, error);
}

bool Hamer::pose(const float* crops, int count, std::vector<float>& out, std::string& error) {
    if (count <= 0) {
        out.clear();
        return true;
    }
    const uint32_t header[4] = {kHamerRequestMagic, static_cast<uint32_t>(count),
                                static_cast<uint32_t>(kCropHeight),
                                static_cast<uint32_t>(kCropWidth)};
    const size_t values = static_cast<size_t>(count) * 3 * kCropHeight * kCropWidth;
    if (!child_.send(header, sizeof(header)) || !child_.send(crops, values * sizeof(float))) {
        error = "cannot send the HaMeR crops" + child_.tail();
        return false;
    }
    uint32_t response[4] = {0, 0, 0, 0};
    if (!child_.receive(response, sizeof(response))) {
        error = "HaMeR service exited" + child_.status() + child_.tail();
        return false;
    }
    if (response[0] != kHamerResponseMagic || response[1] != static_cast<uint32_t>(count) ||
        response[3] != static_cast<uint32_t>(kPoseDim)) {
        error = "corrupt HaMeR response";
        return false;
    }
    out.resize(static_cast<size_t>(count) * kPoseDim);
    if (!child_.receive(out.data(), out.size() * sizeof(float))) {
        error = "short HaMeR payload" + child_.tail();
        return false;
    }
    return true;
}

namespace {

constexpr uint32_t kVggtRequestMagic = 0x31544756;   // 'VGT1'
constexpr uint32_t kVggtResponseMagic = 0x32544756;  // 'VGT2'

}  // namespace

bool Vggt::start(const std::string& root, bool gpu, std::string& error) {
    const fs::path executable = fs::path(engine_dir(root)) / platform::exe("vggt_service");
    fs::path model = fs::path(graph_dir(root)) / "flow" / "vggt_pose_enc_mha.onnx";
    std::error_code code;
    if (!fs::is_regular_file(model, code))
        model = fs::path(graph_dir(root)) / "flow" / "vggt_pose_enc.onnx";
    if (!fs::is_regular_file(executable, code) || !fs::is_regular_file(model, code)) {
        error = "camera build or graph is missing";
        return false;
    }
    const std::string log = (fs::path(platform::temp_dir()) / "rgbmocap_vggt_cpp.log").generic_string();
    std::vector<std::string> arguments{"--model", model.generic_string()};
    if (gpu) arguments.push_back("--gpu");
    return child_.start(executable.generic_string(),
                         with_threads(arguments, "flowhmr"), log, error);
}

bool Vggt::pose_encoding(const float* images, int frames, int height, int width,
                         std::vector<float>& out, int& dimension, std::string& error) {
    uint32_t header[4] = {kVggtRequestMagic, static_cast<uint32_t>(frames),
                          static_cast<uint32_t>(height), static_cast<uint32_t>(width)};
    const size_t image_floats = 3ull * static_cast<size_t>(height) * width;
    if (!child_.send(header, sizeof(header)) ||
        !child_.send(images, image_floats * static_cast<size_t>(frames) * sizeof(float))) {
        error = "cannot send the camera frames" + child_.tail();
        return false;
    }
    uint32_t response[4] = {0, 0, 0, 0};
    if (!child_.receive(response, sizeof(response))) {
        error = "camera service exited" + child_.status() + child_.tail();
        return false;
    }
    // Both of these carry the child's own output: without it, a service that refused the request
    // (an error frame has a different magic) is indistinguishable from a truncated pipe, and the
    // diagnosis is a guess. Measured 2026-11-29: this failure was reported as nothing at all.
    if (response[0] != kVggtResponseMagic || response[1] != static_cast<uint32_t>(frames)) {
        error = "corrupt camera response" + child_.tail();
        return false;
    }
    dimension = static_cast<int>(response[2]);
    if (dimension <= 0) {
        error = "corrupt camera response: dimension " + std::to_string(dimension) + child_.tail();
        return false;
    }
    out.resize(static_cast<size_t>(frames) * dimension);
    if (!child_.receive(out.data(), out.size() * sizeof(float))) {
        error = "short camera payload" + child_.tail();
        return false;
    }
    return true;
}

}  // namespace services
