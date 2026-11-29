// Child-process clients for the ONNX services, in C++.
//
// The services stay separate processes: an 8 GiB card cannot hold SAM, VGGT and
// FlowHMR at once, and a crash in one stage must not take the pipeline down. This
// wraps CreateProcess with the binary stdin/stdout framing the services use, plus
// the CUDA DLL search path they need when torch is not installed.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace services {

// The application root, found from this binary's location: the folder holding
// `engine/` or `web/index.html` above it. Tools default their `--root` to this.
std::string app_root();

// PATH for a service: its own folder, runtime_cuda, CUDA toolkit and cuDNN.
std::string dll_path(const std::string& executable);

// Where the inference engine lives: `engine/` in a clean install, or the older
// `native_engine/gpu_run/`. Both are resolved against the application root.
std::string engine_dir(const std::string& root);
// Where the exported ONNX graphs live: `models/graphs/` or `native_engine/onnx/`.
std::string graph_dir(const std::string& root);
// Where the engine's own data files live: `data/` or `native_engine/data/`.
std::string data_dir(const std::string& root);

// Framed pipe to one resident service.
class Child {
public:
    bool start(const std::string& executable, const std::vector<std::string>& arguments,
               const std::string& log_path, std::string& error);
    void stop();
    ~Child() { stop(); }

    bool send(const void* data, size_t size);
    bool receive(void* data, size_t size);
    std::string tail(size_t limit = 600) const;
    // How the child died, when it has: a crash and a refusal read the same without the code, and
    // the retarget side lost a round to exactly that (a 0xC0000005 that looked like a bare
    // "failed:"). Empty while the child is still running.
    std::string status() const;
    bool running() const { return process_ != nullptr; }
    const std::string& log() const { return log_path_; }

private:
    void* process_ = nullptr;   // PROCESS_INFORMATION.hProcess
    void* to_child_ = nullptr;  // write end of the child's stdin
    void* from_child_ = nullptr;  // read end of the child's stdout
    std::string log_path_;
};

// FlowHMR denoiser: (1, frames, 491) latent plus conditioning, 20 Euler steps.
class Denoiser {
public:
    bool start(const std::string& root, bool gpu, int steps, std::string& error);
    void stop() { child_.stop(); }
    bool sample(const float* latent, const float* feature, const float* camera_rotation,
                int frames, std::vector<float>& out, std::string& error);
    const std::string& log() const { return child_.log(); }

private:
    Child child_;
};

// YOLOv8 person detector: one BGR frame in, `(x1, y1, x2, y2, score, class)` rows out.
class Detector {
public:
    struct Options {
        float confidence = 0.35f;
        float iou = 0.7f;
        int image_size = 640;
        int max_detections = 300;
        std::string classes = "0";
    };

    bool start(const std::string& root, bool gpu, const Options& options, std::string& error);
    void stop() { child_.stop(); }
    bool detect(int index, const uint8_t* bgr, int width, int height,
                std::vector<float>& detections, std::string& error);
    // Pipelined form, as `Sam`: the request for one frame goes out before the
    // response for an earlier one is read, so the service overlaps the next
    // frame's copy and letterbox with the current detection. At most two in flight.
    bool submit(int index, const uint8_t* bgr, int width, int height, std::string& error);
    bool collect(int index, std::vector<float>& detections, std::string& error);
    const std::string& log() const { return child_.log(); }

private:
    Child child_;
    int outstanding_ = 0;
};

// OSNet appearance encoder: `count` crops of 256 x 128 RGB in, embeddings out.
class Reid {
public:
    static constexpr int kCropHeight = 256;
    static constexpr int kCropWidth = 128;

    bool start(const std::string& root, bool gpu, std::string& error);
    void stop() { child_.stop(); }
    bool embed(const uint8_t* crops, int count, std::vector<float>& out, int& dimension,
               std::string& error);
    const std::string& log() const { return child_.log(); }

private:
    Child child_;
};

// SAM 3D Body: one BGR frame, the person box and the intrinsics in, the 3072-d
// flow token plus its placement tail out.
class Sam {
public:
    static constexpr int kTokenDim = 3072;
    static constexpr int kResultDim = kTokenDim + 3 + 6 + 8;

    // `layout` is "fused", "split" or empty for the service's own choice: a stage
    // picks the smaller graph set when the card cannot hold both services at once.
    bool start(const std::string& root, bool gpu, std::string& error,
               const std::string& layout = {});
    void stop() { child_.stop(); }
    // `hands` false skips the hand refinement for this frame; the caller interpolates
    // the hand feature block from the frames that ran.
    bool token(const uint8_t* bgr, int width, int height, const float* box,
               const float* intrinsic, std::vector<float>& out, std::string& error,
               bool hands = true);
    // Pipelined form of `token`: submit writes one frame's request, collect reads
    // the response for an earlier one. The service then reads and warps the next
    // frame while it is still computing the previous, instead of idling between
    // two passes. At most one request may be in flight.
    bool submit(const uint8_t* bgr, int width, int height, const float* box,
                const float* intrinsic, std::string& error, bool hands = true);
    bool collect(std::vector<float>& out, std::string& error);
    bool in_flight() const { return outstanding_ > 0; }
    const std::string& log() const { return child_.log(); }

private:
    Child child_;
    int outstanding_ = 0;
};

// The HaMeR hand-pose service: 256x192 crops to fifteen rotation matrices.
class Hamer {
public:
    static constexpr int kJoints = 15;
    static constexpr int kPoseDim = kJoints * 9;
    static constexpr int kCropHeight = 256;
    static constexpr int kCropWidth = 192;

    bool start(const std::string& root, bool gpu, std::string& error);
    void stop() { child_.stop(); }
    // `crops` is count * 3 * kCropHeight * kCropWidth normalised floats; `out`
    // receives count * kPoseDim row-major rotation matrices.
    bool pose(const float* crops, int count, std::vector<float>& out, std::string& error);
    const std::string& log() const { return child_.log(); }

private:
    Child child_;
};

// VGGT camera encoder: (1, frames, 3, H, W) float RGB in, per-view pose
// encodings out.
class Vggt {
public:
    bool start(const std::string& root, bool gpu, std::string& error);
    void stop() { child_.stop(); }
    // `images` is frames x 3 x height x width, planar and normalised.
    bool pose_encoding(const float* images, int frames, int height, int width,
                       std::vector<float>& out, int& dimension, std::string& error);
    const std::string& log() const { return child_.log(); }

private:
    Child child_;
};

}  // namespace services
