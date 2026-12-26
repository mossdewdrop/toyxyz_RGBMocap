// Face parameters for one person, from the clip and their tracked box.
//
// usage: face_track --project <dir> [--person 1] [--root <dir>] --out <face_params.npz>
//
// This is the stage the face sinks read. It takes the reference's own square from the
// person's tracking box (`mocap/face_capture.py: crop`), runs the short-range face
// detector over it to find the face — MediaPipe's task does that for us upstream, so
// skipping it is what made an earlier version need a hand-tuned head crop — then runs
// the landmarker graph through ONNX Runtime on the CPU, maps the 478 landmarks back to
// image space and hands them to `face::compute`. The blendshape head is not run: the
// parameter layer is the primary signal, and the 52 channels were always an optional
// by-product.
//
// The graphs ship with MediaPipe's `face_landmarker.task`; the conversion used here was
// verified against the original `.tflite` to ~1e-6 relative (see
// docs/round2-flowhmr-retarget-face.md).
#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "../src/artifacts.h"
#include "../src/face_arkit.h"
#include "../src/face_params.h"
#include "../src/gnm.h"
#include "../src/gnm_openxr.h"
#include "../src/gnm_postprocess.h"
#include "../src/gnm_predict.h"
#include "../src/gnm_refine.h"
#include "../src/json.h"
#include "../src/one_euro.h"
#include "../src/platform.h"
#include "../src/services.h"
#include "../src/video.h"

namespace fs = std::filesystem;
using jsonlite::Value;

namespace {

constexpr int kCrop = 256;   // the landmarker's input edge
// The graph's face-presence output is a logit, not a probability: 0 is the 50% point
// MediaPipe thresholds on, and a crop without a face sits near -9.
//
// It is reported, not used as the gate: on this conversion it never turns positive on real
// footage — measured -12..-22 on crops whose 478 landmarks sit exactly on the eyes, nose and
// jaw, against -32 on a wall — so it cannot separate a face from a mannequin either (the
// recorded take's mannequin scores -16..-26). The detector's score does separate them, and
// `kDetectorScore` is the measured floor between the two: 0.84-0.99 on the shot below, 0.56-0.69
// on the mannequin's smooth head.
constexpr float kDetectorScore = 0.75f;

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// Bilinear crop of a square region into `kCrop` x `kCrop`, BGR source to RGB at the
// landmarker's own scale, 0..255. The graph does no normalisation of its own, and a
// [0,1) input reads as "no face" on every frame of a clip the model otherwise tracks
// perfectly — so the scale is 255, not 1.
// The landmarker's own input range, measured rather than assumed: 0..255 is what the
// mannequin clip preferred and what this stage shipped with.
void crop_square(const uint8_t* bgr, int width, int height, double left, double top,
                 double side, double centre, double normalise, float* out) {
    const double step = side / kCrop;
    for (int row = 0; row < kCrop; ++row) {
        const double source_y = std::clamp(top + (row + 0.5) * step - 0.5, 0.0, height - 1.0);
        const int y0 = static_cast<int>(source_y);
        const int y1 = std::min(y0 + 1, height - 1);
        const double fy = source_y - y0;
        for (int column = 0; column < kCrop; ++column) {
            const double source_x = std::clamp(left + (column + 0.5) * step - 0.5, 0.0, width - 1.0);
            const int x0 = static_cast<int>(source_x);
            const int x1 = std::min(x0 + 1, width - 1);
            const double fx = source_x - x0;
            for (int channel = 0; channel < 3; ++channel) {
                const int source_channel = 2 - channel;   // BGR in, RGB out
                const auto at = [&](int x, int y) {
                    return static_cast<double>(
                        bgr[(static_cast<size_t>(y) * width + x) * 3 + source_channel]);
                };
                const double top_value = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                const double bottom_value = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                out[(static_cast<size_t>(row) * kCrop + column) * 3 + channel] =
                    static_cast<float>(
                        ((top_value * (1.0 - fy) + bottom_value * fy) - centre) / normalise);
            }
        }
    }
}

// The SMIRK crop: a bilinear square into SMIRK's 224x224 input, BGR source to planar
// RGB in 0..1 (SMIRK's own preprocessing — cv2 BGR->RGB, resize, /255, channel-major).
// `side`/`left`/`top` are the crop SMIRK's demo derives from the MediaPipe landmark
// bbox: the box centre and 1.4x its mean of width and height.
void crop_smirk(const uint8_t* bgr, int width, int height, double left, double top,
                double side, float* out) {
    constexpr int kSmirk = 224;
    const double step = side / kSmirk;
    for (int row = 0; row < kSmirk; ++row) {
        const double source_y = std::clamp(top + (row + 0.5) * step - 0.5, 0.0, height - 1.0);
        const int y0 = static_cast<int>(source_y);
        const int y1 = std::min(y0 + 1, height - 1);
        const double fy = source_y - y0;
        for (int column = 0; column < kSmirk; ++column) {
            const double source_x = std::clamp(left + (column + 0.5) * step - 0.5, 0.0, width - 1.0);
            const int x0 = static_cast<int>(source_x);
            const int x1 = std::min(x0 + 1, width - 1);
            const double fx = source_x - x0;
            for (int channel = 0; channel < 3; ++channel) {
                const int source_channel = 2 - channel;   // BGR in, RGB out
                const auto at = [&](int x, int y) {
                    return static_cast<double>(
                        bgr[(static_cast<size_t>(y) * width + x) * 3 + source_channel]);
                };
                const double top_value = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                const double bottom_value = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                out[(static_cast<size_t>(channel) * kSmirk + row) * kSmirk + column] =
                    static_cast<float>((top_value * (1.0 - fy) + bottom_value * fy) / 255.0);
            }
        }
    }
}

// The square the face is read from, in image pixels: the reference's rule
// (`mocap/face_capture.py: crop`) — a share of the box height, centred on the body
// rather than on the face, and clamped so a crop at the border is still a square. The
// detector, not this square, decides where the face actually is.
struct Square {
    double left = 0.0;
    double top = 0.0;
    double side = 0.0;
};

Square body_square(const float* box, int width, int height, double side_share,
                   double centre_share) {
    const double box_height = std::max(1.0, static_cast<double>(box[3] - box[1]));
    const double box_width = std::max(1.0, static_cast<double>(box[2] - box[0]));
    Square square;
    square.side = std::max({64.0, side_share * box_height,
                            std::min(0.9 * box_width, 0.59 * box_height)});
    square.side = std::min(square.side, static_cast<double>(std::min(width, height)));
    const double centre_x = (static_cast<double>(box[0]) + box[2]) * 0.5;
    const double centre_y = static_cast<double>(box[1]) + centre_share * box_height;
    square.left = std::clamp(centre_x - square.side * 0.5, 0.0,
                             std::max(0.0, width - square.side));
    square.top = std::clamp(centre_y - square.side * 0.5, 0.0,
                            std::max(0.0, height - square.side));
    return square;
}

// --- The face detector ------------------------------------------------------
//
// The reference hands its body-proportioned square to MediaPipe's task, which runs a
// short-range BlazeFace detector over it and crops the face it finds; the landmarker
// is only ever shown a face-sized crop. Driving the conversion directly means running
// that detector here, so the landmarker gets the framing it was trained on.
//
// Anchor layout of the shipped short-range graph (128x128, four layers, one aspect
// ratio plus an interpolated square): 896 anchors, two per cell.
struct Anchor {
    double x = 0.0;   // centre, in input pixels (0..128)
    double y = 0.0;
    double size = 0.0;
};

std::vector<Anchor> face_anchors(bool measured_layout) {
    constexpr double kSize = 128.0;
    constexpr double kMinScale = 0.1484375;
    constexpr double kMaxScale = 0.75;
    constexpr int kLayers = 4;
    constexpr int kStrides[kLayers] = {8, 16, 16, 16};
    std::vector<Anchor> anchors;
    if (measured_layout) {
        // The layout solved against a face whose landmark box is known: the tensors' 896 entries
        // are 16x16 cells with 2 anchors at stride 8, then 8x8 cells with 6 at stride 16, each at
        // (column*stride, row*stride). Index 776 — the argmax on a real face — is then the cell
        // holding the face's own centre (64, 80) in the 128-wide crop, and its regressors decode
        // to that centre. The SSD-style table below, which this stage shipped with, put index 776
        // at the top of the frame instead: every cropped box sat above the actor's head.
        for (int layer = 0; layer < 2; ++layer) {
            const int cells = layer == 0 ? 16 : 8;
            const int stride = layer == 0 ? 8 : 16;
            const int repeats = layer == 0 ? 2 : 6;
            for (int row = 0; row < cells; ++row)
                for (int column = 0; column < cells; ++column)
                    for (int repeat = 0; repeat < repeats; ++repeat) {
                        Anchor anchor;
                        anchor.x = column * stride;
                        anchor.y = row * stride;
                        anchor.size = stride;
                        anchors.push_back(anchor);
                    }
        }
        return anchors;
    }
    for (int layer = 0; layer < kLayers; ++layer) {
        const double scale =
            kMinScale + (kMaxScale - kMinScale) * layer / (kLayers - 1);
        const int cells = static_cast<int>(std::ceil(kSize / kStrides[layer]));
        for (int row = 0; row < cells; ++row) {
            for (int column = 0; column < cells; ++column) {
                for (int repeat = 0; repeat < 2; ++repeat) {
                    Anchor anchor;
                    anchor.x = (column + 0.5) / cells * kSize;
                    anchor.y = (row + 0.5) / cells * kSize;
                    anchor.size = scale * kSize;
                    anchors.push_back(anchor);
                }
            }
        }
    }
    return anchors;
}

struct Crop {
    double left = 0.0;
    double top = 0.0;
    double side = 0.0;
    double score = 0.0;
    // What the winning anchor was, and what it predicted: the only way to tell a wrong
    // anchor layout from a wrong regressor order without guessing (`--detector-raw`).
    int anchor = -1;
    double raw[4] = {0.0, 0.0, 0.0, 0.0};
};

// The face the detector sees inside `square`, as a square of `margin` times the box's
// longer side. Returns score 0 when nothing cleared the threshold, and the caller then
// falls back to the whole body square.
Crop detect_face(Ort::Session& detector, const std::vector<const char*>& outputs,
                 const uint8_t* bgr, int width, int height, const Square& square,
                 double centre, double normalise, double margin, bool fixed_anchors,
                 float* scores_out) {
    constexpr int kInput = 128;
    std::vector<float> input(static_cast<size_t>(kInput) * kInput * 3, 0.0f);
    const double step = square.side / kInput;
    for (int row = 0; row < kInput; ++row) {
        const double source_y = std::clamp(square.top + (row + 0.5) * step - 0.5, 0.0,
                                           height - 1.0);
        const int y0 = static_cast<int>(source_y);
        const int y1 = std::min(y0 + 1, height - 1);
        const double fy = source_y - y0;
        for (int column = 0; column < kInput; ++column) {
            const double source_x = std::clamp(square.left + (column + 0.5) * step - 0.5,
                                               0.0, width - 1.0);
            const int x0 = static_cast<int>(source_x);
            const int x1 = std::min(x0 + 1, width - 1);
            const double fx = source_x - x0;
            for (int channel = 0; channel < 3; ++channel) {
                const int source_channel = 2 - channel;
                const auto at = [&](int x, int y) {
                    return static_cast<double>(
                        bgr[(static_cast<size_t>(y) * width + x) * 3 + source_channel]);
                };
                const double top_value = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                const double bottom_value = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                input[(static_cast<size_t>(row) * kInput + column) * 3 + channel] =
                    static_cast<float>(((top_value * (1.0 - fy) + bottom_value * fy) - centre) /
                                       normalise);
            }
        }
    }
    const std::array<int64_t, 4> shape{1, kInput, kInput, 3};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                                       shape.data(), shape.size());
    Ort::AllocatorWithDefaultOptions allocator;
    const std::string input_name = detector.GetInputNameAllocated(0, allocator).get();
    const char* input_ptrs[1] = {input_name.c_str()};
    std::vector<Ort::Value> results = detector.Run(Ort::RunOptions{nullptr}, input_ptrs,
                                                   &tensor, 1, outputs.data(), outputs.size());
    // Outputs: one regressor tensor of 896 x 16 boxes and one classifier of 896 scores,
    // found by element count rather than by order — read from the tensors the run returned,
    // because the graph declares dynamic dimensions and the type info's counts are negative
    // (the same dead test the landmarker's outputs had, and the reason the detector never
    // produced a box on any clip).
    const float* regressors = nullptr;
    const float* scores = nullptr;
    for (size_t index = 0; index < results.size(); ++index) {
        const size_t count = results[index].GetTensorTypeAndShapeInfo().GetElementCount();
        if (count == 896 * 16) regressors = results[index].GetTensorData<float>();
        if (count == 896) scores = results[index].GetTensorData<float>();
    }
    Crop best;
    if (regressors == nullptr || scores == nullptr) return best;
    const std::vector<Anchor> anchors = face_anchors(fixed_anchors);
    // Every classifier value, so the anchor ordering can be solved instead of guessed
    // (`--detector-scores`): the argmax picks one anchor while the box that explains the face
    // belongs to another, and which index holds the face's own score is what tells them apart.
    if (scores_out != nullptr)
        for (size_t index = 0; index < anchors.size(); ++index) scores_out[index] = scores[index];
    for (size_t index = 0; index < anchors.size(); ++index) {
        const double score = 1.0 / (1.0 + std::exp(-scores[index]));
        if (score <= best.score || score < 0.5) continue;
        const float* raw = regressors + index * 16;
        const double centre_x = raw[0] / kInput * anchors[index].size + anchors[index].x;
        const double centre_y = raw[1] / kInput * anchors[index].size + anchors[index].y;
        // The size regressors are already in pixels of the 128-wide crop, while the centre ones
        // are in anchor-stride units — measured against a face whose landmark box is known: the
        // winning anchor 776 sits at (64, 80) and decodes to (63.2, 80.3) with the centre above
        // (the face is at (64.7, 80.7) in that space), and raw[2] = 51.8 against a 46-71 px face.
        // Scaling the size by the stride as well, as MediaPipe's own decode does for normalised
        // anchors, gave a 6 px box: every crop was the body square again.
        const double box_w = raw[2];
        const double box_h = raw[3];
        // Back to image pixels, then out to the square the landmarker is shown.
        const double scale = square.side / kInput;
        const double at_x = square.left + centre_x * scale;
        const double at_y = square.top + centre_y * scale;
        const double side = margin * std::max(box_w, box_h) * scale;
        best.side = std::max(24.0, side);
        best.left = std::clamp(at_x - best.side * 0.5, 0.0,
                               std::max(0.0, width - best.side));
        best.top = std::clamp(at_y - best.side * 0.5, 0.0,
                              std::max(0.0, height - best.side));
        best.score = score;
        best.anchor = static_cast<int>(index);
        for (int axis = 0; axis < 4; ++axis) best.raw[axis] = raw[axis];
    }
    return best;
}

// The ARKit eyeBlink weight a target carries closes the lid at 1.0, while the GNM mapper's
// own eyes_closed reads ~0.5 at a full blink (before the look-down trim leaves ~0.2-0.4)
// and is not zero when the gaze is merely down. `baseline` is the local slow level of the
// post-trim closure, so only the blink itself reads as closure.
void set_gnm_blink(float* arkit_row, float closed_left, float closed_right,
                   float baseline_left, float baseline_right) {
    static const int blink_left = [] {
        const std::vector<std::string>& names = face_arkit::canonical();
        for (size_t index = 0; index < names.size(); ++index)
            if (names[index] == "eyeBlink_L") return static_cast<int>(index);
        return -1;
    }();
    static const int blink_right = [] {
        const std::vector<std::string>& names = face_arkit::canonical();
        for (size_t index = 0; index < names.size(); ++index)
            if (names[index] == "eyeBlink_R") return static_cast<int>(index);
        return -1;
    }();
    const auto blink = [](float closed, float baseline) {
        return std::max(0.0f, std::min(1.0f, (closed - baseline - 0.06f) / 0.10f));
    };
    if (blink_left >= 0) arkit_row[blink_left] = blink(closed_left, baseline_left);
    if (blink_right >= 0) arkit_row[blink_right] = blink(closed_right, baseline_right);
}

// scipy `Rotation.as_euler('xyz')` of an axis-angle vector (the convention the eye
// look converter in gnm_openxr uses) and its inverse.
void euler_xyz_from_rotvec(const float* axis_angle, double out[3]) {
    const double a = axis_angle[0], b = axis_angle[1], c = axis_angle[2];
    const double norm2 = a * a + b * b + c * c;
    const double angle = std::sqrt(std::max(norm2, 1e-8));
    const double ax = a / angle, ay = b / angle, az = c / angle;
    const double sine = std::sin(angle), cosine = std::cos(angle);
    const double one = 1.0 - cosine;
    const double k[9] = {0.0, -az, ay, az, 0.0, -ax, -ay, ax, 0.0};
    double k2[9] = {0.0};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            for (int step = 0; step < 3; ++step)
                k2[row * 3 + column] += k[row * 3 + step] * k[step * 3 + column];
    double r[9];
    for (int cell = 0; cell < 9; ++cell)
        r[cell] = (cell % 4 == 0 ? 1.0 : 0.0) + sine * k[cell] + one * k2[cell];
    out[1] = std::asin(std::max(-1.0, std::min(1.0, -r[6])));
    if (std::fabs(r[6]) < 0.999999) {
        out[0] = std::atan2(r[7], r[8]);
        out[2] = std::atan2(r[3], r[0]);
    } else {
        out[0] = std::atan2(-r[5], r[4]);
        out[2] = 0.0;
    }
}

void rotvec_from_euler_xyz(double x, double y, double z, float out[3]) {
    const double cx = std::cos(x), sx = std::sin(x);
    const double cy = std::cos(y), sy = std::sin(y);
    const double cz = std::cos(z), sz = std::sin(z);
    // R = Rz(z) * Ry(y) * Rx(x)
    const double r[9] = {
        cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
        sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
        -sy,     cy * sx,                cy * cx};
    const double cosine = std::max(-1.0, std::min(1.0, (r[0] + r[4] + r[8] - 1.0) * 0.5));
    const double angle = std::acos(cosine);
    if (angle < 1e-6) {
        out[0] = out[1] = out[2] = 0.0f;
        return;
    }
    const double scale = angle / (2.0 * std::sin(angle));
    out[0] = static_cast<float>((r[7] - r[5]) * scale);
    out[1] = static_cast<float>((r[2] - r[6]) * scale);
    out[2] = static_cast<float>((r[3] - r[1]) * scale);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string project_text = option(argc, argv, "--project");
    const std::string out_text = option(argc, argv, "--out");
    if (project_text.empty() || out_text.empty()) {
        std::fprintf(stderr,
                     "usage: face_track --project <dir> [--person 1] [--root <dir>] "
                     "[--crop-side 0.44] [--crop-centre 0.132] --out <face_params.npz>\n"
                     "  the two models' conventions, each with the measured default first:\n"
                     "    --detector-anchors fixed|scaled   anchor layout of the face detector\n"
                     "    --detector-scale 255              feed the detector 0..255, not -1..1\n"
                     "    --face-margin 1.5                 detector box, in face widths\n"
                     "    --landmark-input raw|unit         feed the landmarker 0..255 or 0..1\n"
                     "  what the run measured, for the checks:\n"
                     "    --landmarks-out <npy>   the cloud in image space, per frame\n"
                     "    --squares-out <npy>     the square the landmarker saw, and the score\n"
                     "    --detector-raw <npy>    the winning anchor, its score and 4 regressors\n"
                     "    --presence-out <npy>    every one-element output, per frame\n"
                     "  the regression backend (default mediapipe):\n"
                     "    --backend mediapipe|smirk|auto|gnm   auto = smirk, per-frame fall back to mediapipe\n"
                     "    --smirk-model <onnx>    SMIRK graph (default <root>/models/face/smirk/smirk.onnx)\n"
                     "    --smirk-lmk-json <json> index sidecar (default <smirk-model>.lmk.json)\n"
                     "    --iris-gate 0.3         iris hold, as a fraction of eye width (0 disables)\n"
                     "  the GNM backend (GNM Prediction graphs, see docs/gnm-integration.md):\n"
                     "    --gnm-dir <dir>         graphs dir (default <root>/models/graphs/face/gnm)\n"
                     "    --gnm-glr small|large|off  landmark model (default large = the reference preset's vit_large)\n"
                     "    --gnm-cpu               run the GNM graphs on the CPU provider\n"
                     "    --gnm-out <npz>         GNM outputs (default beside face_params.npz)\n"
                     "    --gnm-fit <steps>       per-frame refinement steps (default 0 = off)\n"
                     "    --gnm-temporal <steps>  temporal chunk fitting steps per chunk (default 0 = off)\n"
                     "    --gnm-temporal-chunk <n>  frames per temporal chunk (default 65)\n"
                     "    --gnm-temporal-overlap <n>  overlap frames between chunks (default 1)\n"
                     "    --gnm-calibration <steps>  joint keyframe calibration steps (default 0 = off)\n");
        return 2;
    }
    const fs::path project(project_text);
    const std::string root_text = option(argc, argv, "--root");
    const fs::path root = root_text.empty() ? fs::path(services::app_root()) : fs::path(root_text);
    const int slot = option(argc, argv, "--person").empty()
                         ? 1
                         : std::stoi(option(argc, argv, "--person"));
    const double side_share = option(argc, argv, "--crop-side").empty()
                                  ? 0.44
                                  : std::stod(option(argc, argv, "--crop-side"));
    const double centre_share = option(argc, argv, "--crop-centre").empty()
                                    ? 0.132
                                    : std::stod(option(argc, argv, "--crop-centre"));
    // The detector's own input range, measured rather than assumed: `[-1, 1]` is
    // BlazeFace's training range and is the default; raw `0..255` is measurably worse on
    // the only take in the tree (3 of 12 frames at 0.61 confidence against 4 of 12 at
    // 0.66). That take is a screen recording of this application's window whose tracked
    // box sits on the 3D viewport, so it holds a mannequin rather than a face (see
    // docs/round2-flowhmr-retarget-face.md) — the comparison separates the two ranges but
    // says nothing about how well either works on a real face.
    const std::string detector_text = option(argc, argv, "--detector-scale");
    const double detector_scale = detector_text == "255" ? 255.0 : 127.5;
    const double detector_centre = detector_text == "255" ? 0.0 : 127.5;
    // The landmarker's own input range, as `--detector-scale` is the detector's. The stage
    // shipped feeding 0..255 because that was what the mannequin clip preferred, and on real
    // footage it is measurably wrong: raw 0..255 leaves only 22% of the returned landmarks
    // inside the crop the model was shown, against 89% for (x - 127.5)/127.5, which is the
    // range the model was trained on. The flag keeps `raw` and `unit` reachable for the
    // measurement that says so.
    const std::string landmark_input = option(argc, argv, "--landmark-input");
    const double landmark_centre =
        landmark_input == "raw" ? 0.0 : (landmark_input == "unit" ? 0.0 : 127.5);
    const double landmark_normalise =
        landmark_input == "raw" ? 1.0 : (landmark_input == "unit" ? 255.0 : 127.5);
    const double face_margin = option(argc, argv, "--face-margin").empty()
                                   ? 1.5
                                   : std::stod(option(argc, argv, "--face-margin"));
    // Which regression backend the landmarks come from. `mediapipe` is the stage's own
    // landmarker (unchanged). `smirk`/`auto` still run MediaPipe for the crop box, the iris
    // (SMIRK predicts no gaze) and — under `auto` — as a per-frame fallback, then replace
    // the 109 points SMIRK's FLAME surface covers with its own, projected into image space.
    const std::string backend_text = option(argc, argv, "--backend");
    if (!backend_text.empty() && backend_text != "mediapipe" && backend_text != "smirk" &&
        backend_text != "auto" && backend_text != "gnm") {
        std::fprintf(stderr, "error: --backend must be mediapipe, smirk, auto or gnm (got %s)\n",
                     backend_text.c_str());
        return 2;
    }
    const bool backend_smirk = backend_text == "smirk";
    const bool backend_auto = backend_text == "auto";
    const bool backend_gnm = backend_text == "gnm";
    const bool want_smirk = backend_smirk || backend_auto;
    const bool want_gnm = backend_gnm;
    const std::string gnm_dir = option(argc, argv, "--gnm-dir").empty()
                                    ? (root / "models" / "graphs" / "face" / "gnm")
                                          .generic_string()
                                    : option(argc, argv, "--gnm-dir");
    const std::string gnm_glr_mode = option(argc, argv, "--gnm-glr").empty()
                                         ? "large"
                                         : option(argc, argv, "--gnm-glr");
    const bool gnm_cpu = !option(argc, argv, "--gnm-cpu").empty();
    const std::string gnm_out_text =
        option(argc, argv, "--gnm-out").empty()
            ? (fs::path(out_text).parent_path() / "face_gnm.npz").generic_string()
            : option(argc, argv, "--gnm-out");
    const int gnm_fit_steps = option(argc, argv, "--gnm-fit").empty()
                                  ? 0
                                  : std::atoi(option(argc, argv, "--gnm-fit").c_str());
    const int gnm_temporal_steps = option(argc, argv, "--gnm-temporal").empty()
                                       ? 0
                                       : std::atoi(option(argc, argv, "--gnm-temporal").c_str());
    const int gnm_temporal_chunk = option(argc, argv, "--gnm-temporal-chunk").empty()
                                       ? 65
                                       : std::atoi(option(argc, argv, "--gnm-temporal-chunk").c_str());
    const int gnm_temporal_overlap =
        option(argc, argv, "--gnm-temporal-overlap").empty()
            ? 1
            : std::atoi(option(argc, argv, "--gnm-temporal-overlap").c_str());
    const int gnm_calibration_steps = option(argc, argv, "--gnm-calibration").empty()
                                          ? 0
                                          : std::atoi(option(argc, argv, "--gnm-calibration").c_str());
    bool gnm_fit_identity = false;
    bool gnm_fit_focal = false;
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--gnm-fit-identity") == 0) gnm_fit_identity = true;
        if (std::strcmp(argv[index], "--gnm-fit-focal") == 0) gnm_fit_focal = true;
    }
    const std::string gnm_shape_path =
        option(argc, argv, "--gnm-shape").empty()
            ? (fs::path(gnm_dir) / "gnm_head.npz").generic_string()
            : option(argc, argv, "--gnm-shape");
    const std::string gnm_glr_meta_path =
        option(argc, argv, "--gnm-glr-meta").empty()
            ? (fs::path(gnm_dir) / "glr_meta.json").generic_string()
            : option(argc, argv, "--gnm-glr-meta");
    const std::string smirk_model_default =
        (root / "models" / "face" / "smirk" / "smirk.onnx").generic_string();
    const std::string smirk_model = option(argc, argv, "--smirk-model").empty()
                                        ? smirk_model_default
                                        : option(argc, argv, "--smirk-model");
    const std::string smirk_json = option(argc, argv, "--smirk-lmk-json").empty()
                                       ? (smirk_model + ".lmk.json")
                                       : option(argc, argv, "--smirk-lmk-json");
    // Which anchor layout the detector graph encodes. `fixed` is MediaPipe's own setting;
    // `scaled` is the SSD-style per-layer size the code shipped with. Measured on the
    // supplied close-up, see the C1c note.
    const bool fixed_anchors = option(argc, argv, "--detector-anchors") != "scaled";
    const std::string raw_text = option(argc, argv, "--detector-raw");
    const std::string scores_text = option(argc, argv, "--detector-scores");
    std::vector<float> scores_store;
    const std::string presence_text = option(argc, argv, "--presence-out");
    std::vector<float> presence_store;
    std::vector<float> raw_store;

    std::string error;
    Value state;
    if (!Value::parse(read_text(project / "project.json"), state, error)) {
        std::fprintf(stderr, "error: project.json: %s\n", error.c_str());
        return 1;
    }
    int frames = state.find("frames") ? state.find("frames")->integer() : 0;
    const double fps = state.find("fps") ? state.find("fps")->number() : 30.0;
    // A take covers one window of the shared clip — `person_frames` names it, and the
    // tracking row for the take is already trimmed to that window. Reading the clip's own
    // frame count instead is what made this stage fail on a trimmed project: it demanded
    // 1760 boxes from a table that (correctly) holds 24.
    if (const Value* take = state.find("person_frames")) {
        const auto& bounds = take->items();
        if (bounds.size() == 2 && bounds[1].integer() > bounds[0].integer() &&
            bounds[0].integer() >= 0)
            frames = static_cast<int>(bounds[1].integer() - bounds[0].integer());
    }
    if (frames <= 0) {
        std::fprintf(stderr, "error: the project has no frames\n");
        return 1;
    }

    // The person's tracked boxes: the crop the face is taken from.
    char folder[24] = {0};
    std::snprintf(folder, sizeof(folder), "person_%04d", slot);
    artifacts::Archive tracking;
    if (!artifacts::load_any((project / "people" / folder / "tracking.npz").generic_string(),
                             tracking, error)) {
        std::fprintf(stderr, "error: tracking: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* boxes = tracking.find("boxes");
    if (boxes == nullptr || boxes->dtype != artifacts::Dtype::F32 || boxes->count() < frames * 4) {
        std::fprintf(stderr, "error: the tracking file has no boxes for %d frames\n", frames);
        return 1;
    }

    const std::string model = (root / "models" / "graphs" / "face" /
                               "face_landmarks_detector.onnx").generic_string();
    if (!fs::is_regular_file(model)) {
        std::fprintf(stderr, "error: no landmarker graph at %s\n", model.c_str());
        return 1;
    }
    Ort::Env environment(ORT_LOGGING_LEVEL_ERROR, "face_track");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    Ort::Session session(environment, platform::ort_path(model).c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;
    const std::string input_name = session.GetInputNameAllocated(0, allocator).get();
    std::vector<std::string> output_names;
    for (size_t index = 0; index < session.GetOutputCount(); ++index)
        output_names.push_back(session.GetOutputNameAllocated(index, allocator).get());
    const char* input_ptrs[1] = {input_name.c_str()};
    std::vector<const char*> output_ptrs;
    for (const std::string& name : output_names) output_ptrs.push_back(name.c_str());

    // The graph's type info declares dynamic dimensions (`-1,1,1,1434`, `-1,1,1,1`, `-1,1`),
    // so an element count computed from it is negative and every "find the output by element
    // count" test in this stage silently fell through to its default — which read presence
    // from whichever output happened to sit at the default index, and read a value the model
    // never meant as a presence (114 on a close-up, against a logit that lives near 0).
    // Counts are taken from the tensors a run returns, which are concrete, and resolved once.
    size_t landmark_output = 0;
    size_t score_output = 1;
    std::vector<size_t> singles;
    bool resolved = false;

    // The detector that finds the face inside the body square. MediaPipe's task runs it
    // for us upstream; here it is a second graph.
    const std::string detector_model = (root / "models" / "graphs" / "face" /
                                        "face_detector.onnx").generic_string();
    if (!fs::is_regular_file(detector_model)) {
        std::fprintf(stderr, "error: no face detector graph at %s\n",
                     detector_model.c_str());
        return 1;
    }
    Ort::Session detector(environment, platform::ort_path(detector_model).c_str(), options);
    std::vector<std::string> detector_names;
    for (size_t index = 0; index < detector.GetOutputCount(); ++index)
        detector_names.push_back(detector.GetOutputNameAllocated(index, allocator).get());
    std::vector<const char*> detector_ptrs;
    for (const std::string& name : detector_names) detector_ptrs.push_back(name.c_str());

    // The SMIRK backend: its own 224x224 graph plus the sidecar that says which of its 109
    // landmarks is which MediaPipe vertex. Loaded only when asked for; a missing file under
    // `auto` degrades to MediaPipe, under `smirk` it is an error.
    std::unique_ptr<Ort::Session> smirk;
    std::string smirk_input;
    std::vector<std::string> smirk_out_names;
    std::vector<const char*> smirk_out_ptrs;
    std::vector<int> smirk_index;
    std::vector<float> smirk_crop(static_cast<size_t>(224) * 224 * 3, 0.0f);
    const std::array<int64_t, 4> smirk_shape{1, 3, 224, 224};
    int smirk_lmk_out = -1;
    int smirk_cam_out = -1;
    // The FLAME coefficients SMIRK computed internally. A graph exported with them exposed
    // (names "betas"/"flame_pose"/"eyelid") lets the stage write flame_coeff.npz for the
    // native head forward; an older graph simply lacks them and the stage stays as before.
    int smirk_betas_out = -1;
    int smirk_pose_out = -1;
    int smirk_eyelid_out = -1;
    int flame_betas_width = 0;
    int flame_pose_width = 0;
    bool smirk_ready = false;
    if (want_smirk) {
        Value sidecar;
        std::string smirk_error;
        const bool have_json =
            Value::parse(read_text(smirk_json), sidecar, smirk_error) && sidecar.find("indices");
        if (!fs::is_regular_file(smirk_model) || !have_json) {
            if (backend_smirk) {
                std::fprintf(stderr, "error: smirk backend needs %s and %s (%s)\n",
                             smirk_model.c_str(), smirk_json.c_str(),
                             smirk_error.empty() ? "missing" : smirk_error.c_str());
                return 1;
            }
            std::fprintf(stderr, "warning: smirk model/sidecar missing, falling back to "
                                 "mediapipe for every frame\n");
        } else {
            for (const Value& item : sidecar.find("indices")->items())
                if (item.is_number())
                    smirk_index.push_back(static_cast<int>(item.integer64()));
            smirk.reset(new Ort::Session(environment, platform::ort_path(smirk_model).c_str(),
                                         options));
            smirk_input = smirk->GetInputNameAllocated(0, allocator).get();
            for (size_t index = 0; index < smirk->GetOutputCount(); ++index) {
                smirk_out_names.push_back(smirk->GetOutputNameAllocated(index, allocator).get());
                if (smirk_out_names.back() == "lmk") smirk_lmk_out = static_cast<int>(index);
                if (smirk_out_names.back() == "cam") smirk_cam_out = static_cast<int>(index);
                if (smirk_out_names.back() == "betas") smirk_betas_out = static_cast<int>(index);
                if (smirk_out_names.back() == "flame_pose") smirk_pose_out = static_cast<int>(index);
                if (smirk_out_names.back() == "eyelid") smirk_eyelid_out = static_cast<int>(index);
            }
            for (const std::string& name : smirk_out_names) smirk_out_ptrs.push_back(name.c_str());
            smirk_ready = smirk_index.size() == 109 && smirk_lmk_out >= 0 && smirk_cam_out >= 0;
            if (!smirk_ready) {
                if (backend_smirk) {
                    std::fprintf(stderr, "error: smirk graph/sidecar malformed "
                                         "(indices %zu, lmk %d, cam %d)\n",
                                 smirk_index.size(), smirk_lmk_out, smirk_cam_out);
                    return 1;
                }
                std::fprintf(stderr, "warning: smirk graph/sidecar malformed, using mediapipe\n");
            }
        }
    }

    // --- The GNM backend ------------------------------------------------------
    // GNM Prediction graphs converted to ONNX by tools/tflite2onnx_gnm.py: GMR
    // (identity / expression / rotations / translation from a 252x252 face crop),
    // the 383 -> 68 OpenXR mapper, and optionally GLR (the 448x448 landmark model
    // that refines the face box). GMR and GLR are ViT-L and take the GPU provider
    // when it loads; the mapper is 2.7 MB and stays on the CPU.
    std::unique_ptr<Ort::Session> gnm_gmr, gnm_mapper, gnm_glr;
    std::string gnm_gmr_input, gnm_mapper_input, gnm_glr_input;
    std::string gnm_gmr_camera_input;
    bool gnm_gmr_camera = false;
    std::string gnm_identity_name, gnm_expression_name, gnm_rotations_name,
        gnm_translation_name, gnm_glr_pixel_name, gnm_mapper_output;
    int gnm_gmr_identity = -1, gnm_gmr_expression = -1, gnm_gmr_rotations = -1,
        gnm_gmr_translation = -1;
    std::string gnm_glr_variance_name;
    int gnm_glr_pixel = -1;
    int gnm_glr_variance = -1;
    bool gnm_ready = false;
    if (want_gnm) {
        const auto open_graph = [&](const std::string& name,
                                    bool gpu) -> std::unique_ptr<Ort::Session> {
            const std::string path = (fs::path(gnm_dir) / name).generic_string();
            if (!fs::is_regular_file(path)) {
                std::fprintf(stderr, "error: gnm backend needs %s\n", path.c_str());
                return nullptr;
            }
            if (gpu && !gnm_cpu) {
                try {
                    Ort::SessionOptions gpu_options;
                    gpu_options.SetIntraOpNumThreads(4);
                    gpu_options.SetGraphOptimizationLevel(
                        GraphOptimizationLevel::ORT_ENABLE_ALL);
                    OrtCUDAProviderOptions cuda{};
                    cuda.device_id = 0;
                    gpu_options.AppendExecutionProvider_CUDA(cuda);
                    return std::unique_ptr<Ort::Session>(new Ort::Session(
                        environment, platform::ort_path(path).c_str(), gpu_options));
                } catch (const std::exception& problem) {
                    std::fprintf(stderr, "note: gnm CUDA provider unavailable (%s), using CPU\n",
                                 problem.what());
                }
            }
            Ort::SessionOptions cpu_options;
            cpu_options.SetIntraOpNumThreads(8);
            cpu_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            return std::unique_ptr<Ort::Session>(new Ort::Session(
                environment, platform::ort_path(path).c_str(), cpu_options));
        };
        // Prefer the camera-conditioned GMR graph when present: it predicts
        // pose consistent with the image intrinsics (the fitter's convention),
        // instead of the plain graph's implicit crop camera.
        if (fs::is_regular_file(fs::path(gnm_dir) / "gmr_head_camera.onnx"))
            gnm_gmr = open_graph("gmr_head_camera.onnx", true);
        else
            gnm_gmr = open_graph("gmr_head.onnx", true);
        gnm_mapper = open_graph("gnm_openxr_mapper.onnx", false);
        if (gnm_glr_mode == "small") gnm_glr = open_graph("glr_head_small.onnx", true);
        else if (gnm_glr_mode == "large") gnm_glr = open_graph("glr_head_large.onnx", true);
        else if (gnm_glr_mode != "off") {
            std::fprintf(stderr, "error: --gnm-glr must be small, large or off (got %s)\n",
                         gnm_glr_mode.c_str());
            return 2;
        }
        if (gnm_gmr && gnm_mapper) {
            for (size_t index = 0; index < gnm_gmr->GetInputCount(); ++index) {
                const std::string name =
                    gnm_gmr->GetInputNameAllocated(index, allocator).get();
                if (name == "camera_to_image") {
                    gnm_gmr_camera_input = name;
                    gnm_gmr_camera = true;
                } else {
                    gnm_gmr_input = name;
                }
            }
            for (size_t index = 0; index < gnm_gmr->GetOutputCount(); ++index) {
                const std::string name =
                    gnm_gmr->GetOutputNameAllocated(index, allocator).get();
                if (name == "identity.coefficients") {
                    gnm_gmr_identity = static_cast<int>(index);
                    gnm_identity_name = name;
                }
                if (name == "expression.coefficients") {
                    gnm_gmr_expression = static_cast<int>(index);
                    gnm_expression_name = name;
                }
                if (name == "rotations.rotmats") {
                    gnm_gmr_rotations = static_cast<int>(index);
                    gnm_rotations_name = name;
                }
                if (name == "translation.camera") {
                    gnm_gmr_translation = static_cast<int>(index);
                    gnm_translation_name = name;
                }
            }
            gnm_mapper_input = gnm_mapper->GetInputNameAllocated(0, allocator).get();
            gnm_mapper_output = gnm_mapper->GetOutputNameAllocated(0, allocator).get();
            if (gnm_glr) {
                gnm_glr_input = gnm_glr->GetInputNameAllocated(0, allocator).get();
                for (size_t index = 0; index < gnm_glr->GetOutputCount(); ++index) {
                    const std::string name =
                        gnm_glr->GetOutputNameAllocated(index, allocator).get();
                    if (name == "landmarks_pixel") {
                        gnm_glr_pixel = static_cast<int>(index);
                        gnm_glr_pixel_name = name;
                    }
                    if (name == "landmarks_variances") {
                        gnm_glr_variance = static_cast<int>(index);
                        gnm_glr_variance_name = name;
                    }
                }
            }
            gnm_ready = gnm_gmr_identity >= 0 && gnm_gmr_expression >= 0 &&
                        gnm_gmr_rotations >= 0 && gnm_gmr_translation >= 0 &&
                        (gnm_glr == nullptr || gnm_glr_pixel >= 0);
            if (!gnm_ready) {
                std::fprintf(stderr,
                             "error: gnm graphs lack the expected signature outputs "
                             "(identity %d, expression %d, rotations %d, translation %d, "
                             "glr %d)\n",
                             gnm_gmr_identity, gnm_gmr_expression, gnm_gmr_rotations,
                             gnm_gmr_translation, gnm_glr_pixel);
                return 1;
            }
        } else {
            return 1;
        }
    }
    // Optional refinement: the GNM shape model and the GLR landmark indices
    // (the metadata's `landmark_indices`: one model vertex per landmark).
    std::unique_ptr<gnm::Model> gnm_shape;
    std::vector<int32_t> gnm_landmark_indices;
    std::vector<double> gnm_identity_state;
    bool gnm_identity_seeded = false;
    double gnm_focal_state = 0.0;
    int gnm_calibration_frames = 0;
    bool gnm_fit_ready = false;
    // The GNM shape model and the GLR landmark indices (the metadata's
    // `landmark_indices`: one model vertex per landmark). Loaded for every GNM run
    // with GLR landmarks, like the reference pipeline, which always measures the
    // landmarks' precision weights and runs the PnP initializer even when no fitter
    // stage is requested.
    if (want_gnm) {
        if (!gnm_glr) {
            if (gnm_fit_steps > 0 || gnm_temporal_steps > 0 || gnm_calibration_steps > 0)
                std::fprintf(stderr,
                             "note: --gnm-fit needs GLR landmarks (--gnm-glr off disables it)\n");
        } else {
            gnm_shape.reset(new gnm::Model());
            if (!gnm_shape->load(gnm_shape_path, error)) {
                std::fprintf(stderr, "error: --gnm-fit shape model: %s\n", error.c_str());
                return 1;
            }
            Value meta;
            std::string meta_error;
            bool indices_ok = false;
            if (Value::parse(read_text(gnm_glr_meta_path), meta, meta_error)) {
                const Value* signatures = meta.find("signatures");
                const Value* tasks =
                    signatures && !signatures->items().empty()
                        ? signatures->items()[0].find("tasks")
                        : nullptr;
                const Value* landmarks =
                    tasks && !tasks->items().empty() ? tasks->items()[0].find("landmarks")
                                                     : nullptr;
                const Value* indices =
                    landmarks ? landmarks->find("landmark_indices") : nullptr;
                if (indices != nullptr)
                    for (const Value& item : indices->items())
                        if (item.is_number())
                            gnm_landmark_indices.push_back(
                                static_cast<int32_t>(item.integer64()));
                indices_ok = gnm_landmark_indices.size() == 729;
            }
            if (!indices_ok) {
                std::fprintf(stderr,
                             "error: %s has no 729-entry landmark_indices (%s)\n",
                             gnm_glr_meta_path.c_str(),
                             meta_error.empty() ? "count mismatch" : meta_error.c_str());
                return 1;
            }
            gnm_fit_ready = true;
        }
    }
    // Per-frame GNM outputs, written to `face_gnm.npz` beside face_params.npz.
    std::vector<float> gnm_identity(static_cast<size_t>(frames) * 253, 0.0f);
    std::vector<float> gnm_expression(static_cast<size_t>(frames) * 383, 0.0f);
    std::vector<float> gnm_rotations(static_cast<size_t>(frames) * 12, 0.0f);
    std::vector<float> gnm_translation(static_cast<size_t>(frames) * 3, 0.0f);
    std::vector<float> gnm_openxr(static_cast<size_t>(frames) * gnm_openxr::kCount, 0.0f);
    std::vector<float> gnm_arkit(static_cast<size_t>(frames) * gnm_openxr::kArkitCount, 0.0f);
    std::vector<float> gnm_glr_landmarks;
    if (gnm_glr) gnm_glr_landmarks.assign(static_cast<size_t>(frames) * 729 * 2, 0.0f);
    std::vector<uint8_t> gnm_valid(static_cast<size_t>(frames), 0);
    std::vector<float> gnm_focal(static_cast<size_t>(frames), 0.0f);
    // Per-frame observations kept for the temporal fitting stage.
    std::vector<float> gnm_targets(static_cast<size_t>(frames) * 729 * 2, 0.0f);
    std::vector<float> gnm_refit_weights(static_cast<size_t>(frames) * 729, 1.0f);
    std::vector<uint8_t> gnm_obs_ok(static_cast<size_t>(frames), 0);
    uint8_t gnm_temporal_targets_ok = 0;
    std::vector<uint8_t> gnm_gmr_roi(static_cast<size_t>(252) * 252 * 3, 0);
    std::vector<uint8_t> gnm_glr_roi(static_cast<size_t>(448) * 448 * 3, 0);
    const int gnm_look_left_l = gnm_openxr::index_of("eyes_look_left_l");
    const int gnm_look_left_r = gnm_openxr::index_of("eyes_look_left_r");
    const int gnm_look_right_l = gnm_openxr::index_of("eyes_look_right_l");
    const int gnm_look_right_r = gnm_openxr::index_of("eyes_look_right_r");
    const int gnm_look_up_l = gnm_openxr::index_of("eyes_look_up_l");
    const int gnm_look_up_r = gnm_openxr::index_of("eyes_look_up_r");
    const int gnm_look_down_l = gnm_openxr::index_of("eyes_look_down_l");
    const int gnm_look_down_r = gnm_openxr::index_of("eyes_look_down_r");
    // The reference post-processors, stateful across frames (see gnm_postprocess.h).
    gnm_post::SelectiveSmoothing gnm_smooth;
    gnm_post::Tongue gnm_tongue;
    gnm_post::EyeWink gnm_wink;

    // Widths come from the graph so an odd export never over-reads. The native head forward
    // wants [300 shape | 100 expr] betas (SMIRK supplies the leading 350) and a 15-DOF pose
    // (5 joints x 3: global, neck, jaw, eyeL, eyeR); eyelid is [left, right].
    const auto smirk_width = [&](int index) -> int {
        if (!smirk || index < 0) return 0;
        const auto info = smirk->GetOutputTypeInfo(index).GetTensorTypeAndShapeInfo().GetShape();
        return info.empty() ? 0 : static_cast<int>(info.back());
    };
    if (smirk_ready && smirk_betas_out >= 0 && smirk_pose_out >= 0) {
        flame_betas_width = smirk_width(smirk_betas_out);
        flame_pose_width = smirk_width(smirk_pose_out);
    }
    const bool have_flame_out = flame_betas_width > 0 && flame_pose_width > 0;
    std::vector<float> flame_betas(static_cast<size_t>(frames) * flame_betas_width, 0.0f);
    std::vector<float> flame_pose(static_cast<size_t>(frames) * flame_pose_width, 0.0f);
    std::vector<float> flame_eyelid(static_cast<size_t>(frames) * 2, 0.0f);

    video::Reader reader;
    if (!reader.open((project / "input.mp4").generic_string(), error)) {
        std::fprintf(stderr, "error: clip: %s\n", error.c_str());
        return 1;
    }
    const int width = reader.width();
    const int height = reader.height();

    if (!raw_text.empty()) raw_store.assign(static_cast<size_t>(frames) * 6, 0.0f);
    if (!scores_text.empty())
        scores_store.assign(static_cast<size_t>(frames) * face_anchors(fixed_anchors).size(),
                            -1e30f);
    const std::vector<std::string>& keys = face::names();
    std::vector<float> values(static_cast<size_t>(frames) * keys.size(), 0.0f);
    std::vector<uint8_t> valid(static_cast<size_t>(frames), 0);
    // Which backend produced each frame's parameters: 0 none, 1 MediaPipe, 2 SMIRK,
    // 3 GNM. Diagnostics for the A/B; consumers that do not know it ignore the array.
    std::vector<uint8_t> source(static_cast<size_t>(frames), 0);
    std::vector<float> head(static_cast<size_t>(frames) * 9, 0.0f);
    // Image-space landmarks, written only when asked for: they are what a wrong
    // index or a wrong output layout shows up in first.
    // Written beside the parameters by default: the tracked mesh is what the page draws over
    // the clip, and a stage that only produced 24 numbers per frame could not be checked by eye.
    const std::string landmarks_override = option(argc, argv, "--landmarks-out");
    const std::string landmarks_text =
        landmarks_override.empty()
            ? (fs::path(out_text).parent_path() / "face_landmarks.npy").generic_string()
            : landmarks_override;
    std::vector<float> landmark_store(static_cast<size_t>(frames) * face::kLandmarks * 3, 0.0f);
    // The square each frame was read from and the detector's score for it: with the
    // landmarks, this is everything needed to place a disagreement with MediaPipe's own
    // task on either the detector or the projection.
    const std::string squares_text = option(argc, argv, "--squares-out");
    std::vector<float> square_store(static_cast<size_t>(frames) * 4, 0.0f);
    std::vector<uint8_t> pixels;
    std::vector<float> crop_input(static_cast<size_t>(kCrop) * kCrop * 3, 0.0f);
    const std::array<int64_t, 4> shape{1, kCrop, kCrop, 3};

    int tracked = 0;
    int held = 0;
    int detected = 0;
    int smirk_frames = 0;
    double best_detection = 0.0;
    float best_presence = -1e30f;
    std::array<double, 24> last{};
    bool have_last = false;
    // The iris (468-477) is MediaPipe's even under SMIRK — FLAME has none — and on an
    // occluded or closed eye it regresses far off the face: the server A/B measured it up to 8
    // eye-radii from the eye centre and ~1.2 inter-ocular distances between adjacent frames,
    // against <0.07 IOD for every other landmark. Since both backends keep the iris, both drag
    // the eye contour across the face. The eye's own corner-to-corner width is a stable scale
    // (real gaze keeps the iris within ~0.15 of it of the corner midpoint), so an iris farther
    // than `iris_gate` of its eye width is pinned to its last accepted offset and rides the
    // eye — an absolute bound, because the fail is often a slow ramp a per-frame test would
    // wave through. It releases as soon as MediaPipe's iris returns inside the bound.
    static const std::array<int, 10> kIris = {468, 469, 470, 471, 472, 473,
                                              474, 475, 476, 477};
    const double iris_gate = option(argc, argv, "--iris-gate").empty()
                                 ? 0.3
                                 : std::stod(option(argc, argv, "--iris-gate"));
    std::array<float, 10 * 2> last_offset{};
    bool have_offset = false;
    for (int frame = 0; frame < frames; ++frame) {
        if (!reader.read(frame, 1, pixels, error)) {
            std::fprintf(stderr, "error: frame %d: %s\n", frame, error.c_str());
            return 1;
        }
        const Square body = body_square(boxes->f32() + static_cast<size_t>(frame) * 4,
                                        width, height, side_share, centre_share);
        // The detector's face when it finds one, the whole body square when it does not:
        // a landmarker shown the body square can still succeed on a close-up clip.
        const size_t per_frame = face_anchors(fixed_anchors).size();
        const Crop found_face = detect_face(
            detector, detector_ptrs, pixels.data(), width, height, body, detector_centre,
            detector_scale, face_margin, fixed_anchors,
            scores_store.empty() ? nullptr
                                 : scores_store.data() + static_cast<size_t>(frame) * per_frame);
        if (found_face.score > 0.0) {
            ++detected;
            best_detection = std::max(best_detection, found_face.score);
        }
        // The detector runs on the body square for its *score* (0.84-0.99 on a real face, 0.56-0.69
        // on the recorded take's mannequin, 0 on a wall) and not for its box: the regression side
        // of this conversion decodes to a square at the top of the frame instead of around the
        // face, so trusting it put every landmark above the actor's head.
        struct Attempt {
            float presence = -1e30f;
            std::vector<float> values;      // every one-element output of this run
            std::vector<float> landmarks;
            Square square;
        };
        const auto attempt = [&](const Square& candidate) {
            Attempt out;
            out.square = candidate;
            crop_square(pixels.data(), width, height, candidate.left, candidate.top,
                        candidate.side, landmark_centre, landmark_normalise, crop_input.data());
            Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input = Ort::Value::CreateTensor<float>(
                memory, crop_input.data(), crop_input.size(), shape.data(), shape.size());
            std::vector<Ort::Value> outputs = session.Run(
                Ort::RunOptions{nullptr}, input_ptrs, &input, 1, output_ptrs.data(),
                output_ptrs.size());
            if (!resolved) {
                singles.clear();
                for (size_t index = 0; index < outputs.size(); ++index) {
                    const size_t count =
                        outputs[index].GetTensorTypeAndShapeInfo().GetElementCount();
                    if (count == static_cast<size_t>(face::kLandmarks) * 3)
                        landmark_output = index;
                    if (count == 1) singles.push_back(index);
                }
                if (!singles.empty()) score_output = singles.front();
                // Sized here: the number of one-element outputs is not known until a run has
                // returned its tensors, so allocating from `singles` earlier allocated zero.
                if (!presence_text.empty() && !singles.empty())
                    presence_store.assign(static_cast<size_t>(frames) * singles.size(), 0.0f);
                resolved = true;
            }
            out.presence = *outputs[score_output].GetTensorData<float>();
            for (const size_t slot : singles)
                out.values.push_back(*outputs[slot].GetTensorData<float>());
            const float* data = outputs[landmark_output].GetTensorData<float>();
            out.landmarks.assign(data, data + static_cast<size_t>(face::kLandmarks) * 3);
            return out;
        };

        // The landmarker is trained on a *face-filled* crop — MediaPipe's own task hands it the
        // detector's box widened by 1.5. `detect_face` applies that margin, so its square is the
        // input; the body square is only the fallback for a frame the detector does not score.
        // Measured before this: the body square showed the face at 35-50 % of the frame, and the
        // model answered in crop space, so the image-space face swung with the body box — a face
        // that breathes and deforms, worst where the actor raised her hands and the box widened.
        Attempt best = attempt(found_face.score > 0.0 ? Square{found_face.left, found_face.top,
                                                               found_face.side}
                                                      : body);
        const Square& square = best.square;
        const float* landmarks = best.landmarks.data();
        const float presence = best.presence;
        if (!presence_store.empty() && best.values.size() == singles.size())
            for (size_t slot = 0; slot < singles.size(); ++slot)
                presence_store[static_cast<size_t>(frame) * singles.size() + slot] =
                    best.values[slot];
        best_presence = std::max(best_presence, presence);
        // What was measured about this frame, for the checks: the square the landmarker was
        // finally shown and the detector's score for the box it offered, and the winning
        // anchor with its four regressors (a wrong anchor layout shows up here first).
        if (!square_store.empty()) {
            float* out = square_store.data() + static_cast<size_t>(frame) * 4;
            out[0] = static_cast<float>(square.left);
            out[1] = static_cast<float>(square.top);
            out[2] = static_cast<float>(square.side);
            out[3] = static_cast<float>(found_face.score);
        }
        if (!raw_store.empty()) {
            float* out = raw_store.data() + static_cast<size_t>(frame) * 6;
            out[0] = static_cast<float>(found_face.anchor);
            out[1] = static_cast<float>(found_face.score);
            for (int axis = 0; axis < 4; ++axis)
                out[2 + axis] = static_cast<float>(found_face.raw[axis]);
        }
        // A face is present when the detector scores it above `kDetectorScore`. The
        // landmarker's own "face present" head cannot decide this on the conversion (above),
        // and `face::compute` still refuses a mesh that is not a face.
        const bool found = found_face.score >= kDetectorScore;

        if (found) {
            // Crop pixels -> image pixels, so the parameters are in one space even if
            // the crop moves between frames.
            //
            // Interleaved triplets, in the graph's own (x, y, z) order: x and y are the
            // crop's image axes with y downward, z is depth. The stage used to read (x,
            // depth, y-up) on the strength of a clip that holds no face; measured on the
            // supplied close-up with the input range the model wants, the eyes come out
            // level with the mouth in that reading and 120 px above it (on a 350 px face)
            // in this one. `face::compute` wants y down and z towards the camera, so only
            // the depth channel is rescaled here.
            const double scale = square.side / kCrop;
            std::vector<float> points(static_cast<size_t>(face::kLandmarks) * 3, 0.0f);
            for (int index = 0; index < face::kLandmarks; ++index) {
                const float* source = landmarks + static_cast<size_t>(index) * 3;
                points[static_cast<size_t>(index) * 3] =
                    static_cast<float>(square.left + source[0] * scale);
                points[static_cast<size_t>(index) * 3 + 1] =
                    static_cast<float>(square.top + source[1] * scale);
                // MediaPipe's z is smaller when closer to the camera, and `face::compute`
                // builds its frame from `cross(up, right)`, which points *out* of the face
                // only in a right-handed (x right, y down, z towards the camera) frame. The
                // sign is not cosmetic: passed through unchanged, a frontal face reads as
                // turned 180 degrees with its roll flipped.
                points[static_cast<size_t>(index) * 3 + 2] =
                    static_cast<float>(-source[2] * scale);
            }
            // MediaPipe produced these points; that is the frame's source unless SMIRK takes
            // over below. SMIRK then overwrites the 109 points its FLAME surface covers —
            // x and y only: its set has no iris (gaze stays MediaPipe's 468/473) and the
            // depth stays MediaPipe's, which the head frame is built from.
            source[static_cast<size_t>(frame)] = 1;
            if (smirk_ready) {
                double lx = 1e30, rx = -1e30, top_min = 1e30, bottom = -1e30;
                for (int index = 0; index < face::kLandmarks; ++index) {
                    const float x = points[static_cast<size_t>(index) * 3];
                    const float y = points[static_cast<size_t>(index) * 3 + 1];
                    lx = std::min(lx, static_cast<double>(x));
                    rx = std::max(rx, static_cast<double>(x));
                    top_min = std::min(top_min, static_cast<double>(y));
                    bottom = std::max(bottom, static_cast<double>(y));
                }
                // SMIRK's crop: the MediaPipe landmark bbox centre, 1.4x its mean of the two
                // spans (demo.py:crop_face), so the face fills the 224 graph as it was trained.
                const double old_size = ((rx - lx) + (bottom - top_min)) * 0.5;
                const double centre_x = rx - (rx - lx) * 0.5;
                const double centre_y = bottom - (bottom - top_min) * 0.5;
                const double smirk_side = std::max(8.0, old_size * 1.4);
                const double smirk_left = centre_x - smirk_side * 0.5;
                const double smirk_top = centre_y - smirk_side * 0.5;
                crop_smirk(pixels.data(), width, height, smirk_left, smirk_top, smirk_side,
                           smirk_crop.data());
                Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                Ort::Value input = Ort::Value::CreateTensor<float>(
                    memory, smirk_crop.data(), smirk_crop.size(),
                    smirk_shape.data(), smirk_shape.size());
                const char* smirk_in = smirk_input.c_str();
                std::vector<Ort::Value> outputs = smirk->Run(
                    Ort::RunOptions{nullptr}, &smirk_in, &input, 1,
                    smirk_out_ptrs.data(), smirk_out_ptrs.size());
                const float* lmk = outputs[smirk_lmk_out].GetTensorData<float>();
                const float* cam = outputs[smirk_cam_out].GetTensorData<float>();
                const bool shaped =
                    outputs[smirk_lmk_out].GetTensorTypeAndShapeInfo().GetElementCount() ==
                        static_cast<size_t>(109) * 3 &&
                    outputs[smirk_cam_out].GetTensorTypeAndShapeInfo().GetElementCount() == 3;
                if (shaped) {
                    const double sm_scale = cam[0], sm_tx = cam[1], sm_ty = cam[2];
                    // The overlay the page draws is MediaPipe's 468-point tessellation, so a
                    // FLAME landmark that disagrees with MediaPipe at the face's edge shears
                    // the triangles joining the two. Measured on the server A/B, the points
                    // SMIRK covers that lie on MediaPipe's face oval (chin 152, ear-lines
                    // 234/454, forehead 10 — the four the export approaches by projection)
                    // carry 7–18% of an inter-ocular distance of error, while the interior
                    // points sit within 2–3%. So the silhouette is left to MediaPipe — the
                    // same reliable source as a mediapipe-only run — and SMIRK supplies the
                    // interior expression, which its shipped embedding tracks well.
                    static const std::array<int, 36> kFaceOval = {
                        10,  21,  54,  58,  67,  93,  103, 109, 127, 132, 136, 148,
                        149, 150, 152, 162, 172, 176, 234, 251, 284, 288, 297, 323,
                        332, 338, 356, 361, 365, 377, 378, 379, 389, 397, 400, 454};
                    const auto on_face_oval = [](int slot) {
                        return std::binary_search(kFaceOval.begin(), kFaceOval.end(), slot);
                    };
                    // Renderer projection (renderer/util.py:batch_orth_proj + the y flip):
                    // proj = scale*(x+tx, -(y+ty)) in SMIRK's 224-normalised space, where
                    // pixel = norm*112 + 112, i.e. norm in [-1,1] spans the crop side.
                    for (size_t j = 0; j < smirk_index.size(); ++j) {
                        const int slot = smirk_index[j];
                        if (slot < 0 || slot >= face::kLandmarks) continue;
                        if (on_face_oval(slot)) continue;
                        const double u = sm_scale * (lmk[j * 3] + sm_tx);
                        const double v = -sm_scale * (lmk[j * 3 + 1] + sm_ty);
                        points[static_cast<size_t>(slot) * 3] =
                            static_cast<float>(smirk_left + (u + 1.0) * 0.5 * smirk_side);
                        points[static_cast<size_t>(slot) * 3 + 1] =
                            static_cast<float>(smirk_top + (v + 1.0) * 0.5 * smirk_side);
                    }
                    if (have_flame_out) {
                        const size_t bc =
                            outputs[smirk_betas_out].GetTensorTypeAndShapeInfo().GetElementCount();
                        const size_t pc =
                            outputs[smirk_pose_out].GetTensorTypeAndShapeInfo().GetElementCount();
                        if (bc >= static_cast<size_t>(flame_betas_width) &&
                            pc >= static_cast<size_t>(flame_pose_width)) {
                            const float* b = outputs[smirk_betas_out].GetTensorData<float>();
                            for (int i = 0; i < flame_betas_width; ++i)
                                flame_betas[static_cast<size_t>(frame) * flame_betas_width + i] =
                                    b[i];
                            const float* fp = outputs[smirk_pose_out].GetTensorData<float>();
                            for (int i = 0; i < flame_pose_width; ++i)
                                flame_pose[static_cast<size_t>(frame) * flame_pose_width + i] =
                                    fp[i];
                            if (smirk_eyelid_out >= 0 &&
                                outputs[smirk_eyelid_out]
                                        .GetTensorTypeAndShapeInfo()
                                        .GetElementCount() >= 2) {
                                const float* el =
                                    outputs[smirk_eyelid_out].GetTensorData<float>();
                                flame_eyelid[static_cast<size_t>(frame) * 2 + 0] = el[0];
                                flame_eyelid[static_cast<size_t>(frame) * 2 + 1] = el[1];
                            }
                        }
                    }
                    source[static_cast<size_t>(frame)] = 2;
                    ++smirk_frames;
                }
            }
            // Iris gate (rationale at `kIris` above): the eye's corner-to-corner width is the
            // scale, and its corner midpoint the origin; an iris whose offset from that midpoint
            // exceeds `iris_gate` of the width has flown, so it is held at its last accepted
            // offset (riding the eye) until MediaPipe's iris returns inside the bound. Runs
            // before `face::compute`, so gaze, which reads the iris, is cleaned too. `<= 0`
            // disables. Left iris 468-472 pairs with corners 33/133, right 473-477 with 362/263.
            const auto corner_pair = [&](int a, int b, double& x, double& y, double& scale) {
                const double ax = points[static_cast<size_t>(a) * 3];
                const double ay = points[static_cast<size_t>(a) * 3 + 1];
                const double bx = points[static_cast<size_t>(b) * 3];
                const double by = points[static_cast<size_t>(b) * 3 + 1];
                x = (ax + bx) * 0.5;
                y = (ay + by) * 0.5;
                scale = std::hypot(ax - bx, ay - by);
            };
            double left_x = 0.0, left_y = 0.0, left_scale = 0.0;
            double right_x = 0.0, right_y = 0.0, right_scale = 0.0;
            corner_pair(33, 133, left_x, left_y, left_scale);
            corner_pair(362, 263, right_x, right_y, right_scale);
            for (size_t slot = 0; slot < kIris.size(); ++slot) {
                const size_t base = static_cast<size_t>(kIris[slot]) * 3;
                const bool left = slot < 5;
                const double eye_x = left ? left_x : right_x;
                const double eye_y = left ? left_y : right_y;
                const double scale = left ? left_scale : right_scale;
                const double dx = points[base] - eye_x;
                const double dy = points[base + 1] - eye_y;
                if (iris_gate > 0.0 && have_offset && scale > 1e-3 &&
                    std::hypot(dx, dy) > iris_gate * scale) {
                    points[base] = static_cast<float>(eye_x + last_offset[slot * 2]);
                    points[base + 1] = static_cast<float>(eye_y + last_offset[slot * 2 + 1]);
                } else {
                    last_offset[slot * 2] = static_cast<float>(dx);
                    last_offset[slot * 2 + 1] = static_cast<float>(dy);
                }
            }
            have_offset = true;
            std::copy(points.begin(), points.end(),
                      landmark_store.begin() +
                          static_cast<size_t>(frame) * face::kLandmarks * 3);
            face::Params params;
            face::Frame frame_basis;
            std::string why;
            if (face::compute(points.data(), face::kLandmarks, params, frame_basis, why)) {
                const double table[] = {
                    params.jaw_open,        params.jaw_side,         params.jaw_forward,
                    params.blink_left,      params.blink_right,      params.squint_left,
                    params.squint_right,    params.brow_up_left,     params.brow_up_right,
                    params.brow_inner_left, params.brow_inner_right, params.mouth_corner_up_left,
                    params.mouth_corner_up_right, params.mouth_wide,  params.lip_pucker,
                    params.lip_roll_upper,  params.lip_roll_lower,   params.cheek_up_left,
                    params.cheek_up_right,  params.gaze_x,           params.gaze_y,
                    params.head_yaw,        params.head_pitch,       params.head_roll};
                std::copy(table, table + keys.size(), last.begin());
                std::copy(frame_basis.basis.begin(), frame_basis.basis.end(),
                          head.begin() + static_cast<size_t>(frame) * 9);
                valid[static_cast<size_t>(frame)] = 1;
                have_last = true;
                ++tracked;
            }
            if (gnm_ready) {
                // GNM Prediction. The detector's square is `face_margin` times the face
                // box, so undo the margin to recover the box GLR and GMR frame their own
                // ROIs from (aspect-fit to square, expand by 0.2).
                const double gnm_centre_x = found_face.left + found_face.side * 0.5;
                const double gnm_centre_y = found_face.top + found_face.side * 0.5;
                const double gnm_face_side = found_face.side / std::max(face_margin, 1e-3);
                gnm::Rect box{gnm_centre_x - gnm_face_side * 0.5,
                              gnm_centre_y - gnm_face_side * 0.5, gnm_face_side,
                              gnm_face_side};
                Ort::MemoryInfo gnm_memory =
                    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                bool gnm_ran = box.width >= 1.0 && box.height >= 1.0;
                std::vector<float> glr_image_points(static_cast<size_t>(729) * 2, 0.0f);
                bool glr_frame_ok = false;
                double glr_last_scale = 1.0;
                std::vector<float> glr_frame_variances(static_cast<size_t>(729), 0.0f);
                std::vector<float> refit_weights(static_cast<size_t>(729), 1.0f);
                if (gnm_ran && gnm_glr) {
                    // IterativeDetector: ROI from the box, run GLR, wrap the 729
                    // landmarks in a tight box, repeat; stop at IoU 0.95 or 3 passes.
                    for (int step = 0; step < 3; ++step) {
                        const gnm::Roi roi = gnm::roi_from_box(box, 448, 448, 0.2);
                        if (!(roi.source.width > 1.0) || !(roi.source.height > 1.0)) break;
                        gnm::extract_roi(pixels.data(), width, height, roi,
                                         gnm::Border::Constant, gnm_glr_roi.data());
                        const std::array<int64_t, 4> shape{1, 448, 448, 3};
                        Ort::Value image = Ort::Value::CreateTensor<uint8_t>(
                            gnm_memory, gnm_glr_roi.data(), gnm_glr_roi.size(),
                            shape.data(), shape.size());
                        const char* in_name = gnm_glr_input.c_str();
                        std::vector<Ort::Value> outputs;
                        if (gnm_glr_variance >= 0) {
                            const char* out_names[2] = {gnm_glr_pixel_name.c_str(),
                                                        gnm_glr_variance_name.c_str()};
                            outputs = gnm_glr->Run(Ort::RunOptions{nullptr}, &in_name, &image,
                                                   1, out_names, 2);
                        } else {
                            const char* out_name = gnm_glr_pixel_name.c_str();
                            outputs = gnm_glr->Run(Ort::RunOptions{nullptr}, &in_name, &image,
                                                   1, &out_name, 1);
                        }
                        const float* pixel_out = outputs[0].GetTensorData<float>();
                        gnm::map_roi_points_to_source(roi, pixel_out, 729,
                                                      glr_image_points.data());
                        glr_frame_ok = true;
                        glr_last_scale = roi.source.width / 448.0;
                        if (gnm_glr_variance >= 0 && outputs.size() >= 2 &&
                            outputs[1].GetTensorTypeAndShapeInfo().GetElementCount() >= 729)
                            std::memcpy(glr_frame_variances.data(),
                                        outputs[1].GetTensorData<float>(),
                                        729 * sizeof(float));
                        const gnm::Rect refined =
                            gnm::box_from_points(glr_image_points.data(), 729);
                        if (!(refined.width >= 1.0) || !(refined.height >= 1.0)) break;
                        const double overlap = gnm::iou(box, refined);
                        box = refined;
                        if (overlap >= 0.95) break;
                    }
                }
                if (gnm_fit_ready && glr_frame_ok && gnm_glr_variance >= 0) {
                    // Precision weights 0.5 / sigma^2 with the GLR variance in image
                    // pixels (the ROI crop scale maps ROI pixels to image pixels).
                    for (int l = 0; l < 729; ++l) {
                        const double sigma =
                            std::max(std::sqrt(std::max(glr_frame_variances[l], 0.0f)) *
                                         glr_last_scale,
                                     1e-3);
                        refit_weights[l] = static_cast<float>(0.5 / (sigma * sigma));
                        // Reference OutOfFrameWeightsProcessor (ZERO): a landmark
                        // whose observed point lies outside the image frame gets
                        // no weight.
                        const float px = glr_image_points[static_cast<size_t>(l) * 2];
                        const float py = glr_image_points[static_cast<size_t>(l) * 2 + 1];
                        if (!(px >= 0.0f) || px >= static_cast<float>(width) ||
                            !(py >= 0.0f) || py >= static_cast<float>(height))
                            refit_weights[static_cast<size_t>(l)] = 0.0f;
                    }
                    // Reference OutOfFrameWeightsProcessor (normalize=True): the
                    // surviving precision weights become
                    //   25000 / D^2 * (w / median(w))^0.25
                    // over the valid landmarks, D the diagonal of their 2D bounding
                    // box; invalid or degenerate frames get weight 0.
                    {
                        std::vector<double> valid_weights;
                        double x_min = 1e30, x_max = -1e30, y_min = 1e30, y_max = -1e30;
                        for (int l = 0; l < 729; ++l) {
                            const double w = refit_weights[static_cast<size_t>(l)];
                            const float px = glr_image_points[static_cast<size_t>(l) * 2];
                            const float py = glr_image_points[static_cast<size_t>(l) * 2 + 1];
                            if (!(w >= 1.17549435e-38) || !std::isfinite(w) ||
                                !std::isfinite(px) || !std::isfinite(py))
                                continue;
                            valid_weights.push_back(w);
                            x_min = std::min(x_min, static_cast<double>(px));
                            x_max = std::max(x_max, static_cast<double>(px));
                            y_min = std::min(y_min, static_cast<double>(py));
                            y_max = std::max(y_max, static_cast<double>(py));
                        }
                        const double diag_sq = (x_max - x_min) * (x_max - x_min) +
                                               (y_max - y_min) * (y_max - y_min);
                        if (valid_weights.empty() || !(diag_sq > 1e-6)) {
                            for (int l = 0; l < 729; ++l)
                                refit_weights[static_cast<size_t>(l)] = 0.0f;
                        } else {
                            std::sort(valid_weights.begin(), valid_weights.end());
                            const size_t count = valid_weights.size();
                            const double median = 0.5 * (valid_weights[(count - 1) / 2] +
                                                         valid_weights[count / 2]);
                            for (int l = 0; l < 729; ++l) {
                                const double w = refit_weights[static_cast<size_t>(l)];
                                const float px =
                                    glr_image_points[static_cast<size_t>(l) * 2];
                                const float py =
                                    glr_image_points[static_cast<size_t>(l) * 2 + 1];
                                if (!(w >= 1.17549435e-38) || !std::isfinite(w) ||
                                    !std::isfinite(px) || !std::isfinite(py)) {
                                    refit_weights[static_cast<size_t>(l)] = 0.0f;
                                    continue;
                                }
                                const double normalized =
                                    25000.0 / diag_sq * std::pow(w / median, 0.25);
                                refit_weights[static_cast<size_t>(l)] =
                                    static_cast<float>(normalized);
                            }
                        }
                    }
                }
                if (gnm_ran) {
                    const gnm::Roi roi = gnm::roi_from_box(box, 252, 252, 0.2);
                    if (roi.source.width > 1.0 && roi.source.height > 1.0) {
                        gnm::extract_roi(pixels.data(), width, height, roi,
                                         gnm::Border::Replicate, gnm_gmr_roi.data());
                        const std::array<int64_t, 4> shape{1, 252, 252, 3};
                        Ort::Value image = Ort::Value::CreateTensor<uint8_t>(
                            gnm_memory, gnm_gmr_roi.data(), gnm_gmr_roi.size(),
                            shape.data(), shape.size());
                        const char* out_names[4] = {gnm_identity_name.c_str(),
                                                    gnm_expression_name.c_str(),
                                                    gnm_rotations_name.c_str(),
                                                    gnm_translation_name.c_str()};
                        std::vector<Ort::Value> outputs;
                        if (gnm_gmr_camera) {
                            // camera_to_image in the crop pixel space of this ROI:
                            // the fitter's default intrinsics (focal = max image
                            // dimension, principal point at the image centre)
                            // mapped through source_to_roi.
                            double image_k[9];
                            gnm::image_intrinsics(width, height, image_k);
                            auto crop_k = std::array<float, 9>{};
                            gnm::crop_intrinsics(image_k, roi, crop_k.data());
                            const std::array<int64_t, 3> k_shape{1, 3, 3};
                            Ort::Value camera = Ort::Value::CreateTensor<float>(
                                gnm_memory, crop_k.data(), crop_k.size(), k_shape.data(),
                                k_shape.size());
                            const char* in_names[2] = {gnm_gmr_input.c_str(),
                                                       gnm_gmr_camera_input.c_str()};
                            Ort::Value inputs[2] = {std::move(image), std::move(camera)};
                            outputs = gnm_gmr->Run(Ort::RunOptions{nullptr}, in_names,
                                                   inputs, 2, out_names, 4);
                        } else {
                            const char* in_name = gnm_gmr_input.c_str();
                            outputs = gnm_gmr->Run(Ort::RunOptions{nullptr}, &in_name,
                                                   &image, 1, out_names, 4);
                        }
                        const float* identity = outputs[0].GetTensorData<float>();
                        const float* expression = outputs[1].GetTensorData<float>();
                        const float* rotmats = outputs[2].GetTensorData<float>();
                        const float* translation = outputs[3].GetTensorData<float>();
                        const bool shaped =
                            outputs[0].GetTensorTypeAndShapeInfo().GetElementCount() == 253 &&
                            outputs[1].GetTensorTypeAndShapeInfo().GetElementCount() == 383 &&
                            outputs[2].GetTensorTypeAndShapeInfo().GetElementCount() == 36 &&
                            outputs[3].GetTensorTypeAndShapeInfo().GetElementCount() == 3;
                        if (shaped) {
                            std::vector<float> flat_identity(identity, identity + 253);
                            // Reference GMRProcessor.max_identity_rms = 1.5: an identity
                            // prediction whose RMS exceeds it is scaled down.
                            double identity_square = 0.0;
                            for (int i = 0; i < 253; ++i)
                                identity_square += static_cast<double>(flat_identity[i]) *
                                                   flat_identity[i];
                            const double identity_rms =
                                std::sqrt(identity_square / 253.0);
                            if (identity_rms > 1.5) {
                                const double factor = 1.5 / std::max(identity_rms, 1e-8);
                                for (float& value : flat_identity)
                                    value = static_cast<float>(value * factor);
                            }
                            std::vector<float> flat_expression(expression, expression + 383);
                            std::vector<float> flat_translation(translation, translation + 3);
                            float rotvec[12];
                            gnm::rotation_matrices_to_rotvec(rotmats, 4, rotvec);
                            if (gnm_fit_ready && glr_frame_ok) {
                                std::memcpy(&gnm_targets[static_cast<size_t>(frame) * 729 * 2],
                                            glr_image_points.data(), 729 * 2 * sizeof(float));
                                std::memcpy(&gnm_refit_weights[static_cast<size_t>(frame) * 729],
                                            refit_weights.data(), 729 * sizeof(float));
                                gnm_obs_ok[static_cast<size_t>(frame)] = 1;
                                gnm_temporal_targets_ok = 1;
                                if (!gnm_identity_seeded) {
                                    gnm_identity_state.assign(flat_identity.begin(),
                                                              flat_identity.end());
                                    gnm_identity_seeded = true;
                                }
                                // Reference GNMPnPInitializer: replace the GMR root
                                // pose with the rigid pose solved from the neutral
                                // landmarks (the fitter then starts from it).
                                gnm::PnpOptions pnp;
                                pnp.model = gnm_shape.get();
                                pnp.landmark_indices = gnm_landmark_indices;
                                pnp.targets = glr_image_points.data();
                                pnp.weights = refit_weights.data();
                                pnp.count = 729;
                                pnp.image_width = width;
                                pnp.image_height = height;
                                pnp.identity = flat_identity.data();
                                pnp.expression = flat_expression.data();
                                pnp.rotations = rotvec;
                                pnp.translation = flat_translation.data();
                                std::string pnp_error;
                                gnm::refine_pose_pnp(pnp, pnp_error);
                            }
                            const std::array<int64_t, 2> map_shape{1, 383};
                            Ort::Value expression_tensor = Ort::Value::CreateTensor<float>(
                                gnm_memory, flat_expression.data(), flat_expression.size(),
                                map_shape.data(), map_shape.size());
                            const char* map_in = gnm_mapper_input.c_str();
                            const char* map_out = gnm_mapper_output.c_str();
                            std::vector<Ort::Value> mapped = gnm_mapper->Run(
                                Ort::RunOptions{nullptr}, &map_in, &expression_tensor, 1,
                                &map_out, 1);
                            const float* openxr_values = mapped[0].GetTensorData<float>();
                            std::array<float, gnm_openxr::kCount> openxr{};
                            std::memcpy(openxr.data(), openxr_values,
                                        openxr.size() * sizeof(float));
                            // The mapper leaves eyes_look_* at zero; fill them from the
                            // two eye joints (left_eye = joint 2, right_eye = joint 3).
                            gnm_openxr::fill_eye_look(openxr.data(), rotvec + 2 * 3,
                                                      rotvec + 3 * 3);
                            // Reference order (README): SelectiveSmoothing, Tongue, EyeWink.
                            gnm_smooth.apply(openxr);
                            gnm_tongue.apply(openxr);
                            gnm_wink.apply(openxr);
                            face::Params gnm_params = gnm_openxr::to_params(openxr.data());
                            gnm_params.gaze_x =
                                0.5 * (openxr[gnm_look_left_l] + openxr[gnm_look_left_r]) -
                                0.5 * (openxr[gnm_look_right_l] + openxr[gnm_look_right_r]);
                            gnm_params.gaze_y =
                                0.5 * (openxr[gnm_look_up_l] + openxr[gnm_look_up_r]) -
                                0.5 * (openxr[gnm_look_down_l] + openxr[gnm_look_down_r]);
                            constexpr double kDegrees = 180.0 / 3.14159265358979323846;
                            gnm_params.head_yaw = rotvec[1 * 3 + 1] * kDegrees;
                            gnm_params.head_pitch = rotvec[1 * 3 + 0] * kDegrees;
                            gnm_params.head_roll = rotvec[1 * 3 + 2] * kDegrees;
                            const double gtable[] = {
                                gnm_params.jaw_open,        gnm_params.jaw_side,
                                gnm_params.jaw_forward,     gnm_params.blink_left,
                                gnm_params.blink_right,     gnm_params.squint_left,
                                gnm_params.squint_right,    gnm_params.brow_up_left,
                                gnm_params.brow_up_right,   gnm_params.brow_inner_left,
                                gnm_params.brow_inner_right, gnm_params.mouth_corner_up_left,
                                gnm_params.mouth_corner_up_right, gnm_params.mouth_wide,
                                gnm_params.lip_pucker,      gnm_params.lip_roll_upper,
                                gnm_params.lip_roll_lower,  gnm_params.cheek_up_left,
                                gnm_params.cheek_up_right,  gnm_params.gaze_x,
                                gnm_params.gaze_y,          gnm_params.head_yaw,
                                gnm_params.head_pitch,      gnm_params.head_roll};
                            std::copy(gtable, gtable + keys.size(), last.begin());
                            if (valid[static_cast<size_t>(frame)] == 0) {
                                valid[static_cast<size_t>(frame)] = 1;
                                have_last = true;
                                ++tracked;
                            }
                            source[static_cast<size_t>(frame)] = 3;
                            gnm_valid[static_cast<size_t>(frame)] = 1;
                            const size_t base = static_cast<size_t>(frame);
                            std::memcpy(&gnm_identity[base * 253], flat_identity.data(),
                                        253 * sizeof(float));
                            std::memcpy(&gnm_expression[base * 383], flat_expression.data(),
                                        383 * sizeof(float));
                            std::memcpy(&gnm_rotations[base * 12], rotvec, 12 * sizeof(float));
                            std::memcpy(&gnm_translation[base * 3], flat_translation.data(),
                                        3 * sizeof(float));
                            std::memcpy(&gnm_openxr[base * gnm_openxr::kCount], openxr.data(),
                                        openxr.size() * sizeof(float));
                            std::vector<float> arkit_row = gnm_openxr::to_arkit(openxr.data());
                            set_gnm_blink(arkit_row.data(),
                                          openxr[static_cast<size_t>(
                                              gnm_openxr::index_of("eyes_closed_l"))],
                                          openxr[static_cast<size_t>(
                                              gnm_openxr::index_of("eyes_closed_r"))],
                                          0.0f, 0.0f);
                            std::memcpy(&gnm_arkit[base * gnm_openxr::kArkitCount],
                                        arkit_row.data(), arkit_row.size() * sizeof(float));
                            if (gnm_glr)
                                std::memcpy(&gnm_glr_landmarks[base * 729 * 2],
                                            glr_image_points.data(),
                                            729 * 2 * sizeof(float));
                        }
                    }
                }
            }
        }
        if (valid[static_cast<size_t>(frame)] == 0 && have_last) {
            // A gap repeats the last good sample instead of interpolating through it:
            // a face that is briefly lost must not invent a new expression.
            valid[static_cast<size_t>(frame)] = 2;
            ++held;
        }
        for (size_t index = 0; index < keys.size(); ++index)
            values[static_cast<size_t>(frame) * keys.size() + index] =
                static_cast<float>(last[index]);
    }

    // Re-map one GNM frame's expression / rotations to the OpenXR / ARKit
    // outputs and its 24 parameter row. Callers pass the post-processor state
    // so a whole re-run of the take keeps one sequential filter chain.
    Ort::MemoryInfo gnm_emit_memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const auto emit_gnm_frame = [&](int frame, gnm_post::SelectiveSmoothing& smooth,
                                    gnm_post::Tongue& tongue, gnm_post::EyeWink& wink) {
        constexpr int kExpression = 383, kRotation = 12;
        const size_t base = static_cast<size_t>(frame);
        std::vector<float> flat_expression(
            gnm_expression.begin() + base * kExpression,
            gnm_expression.begin() + base * kExpression + kExpression);
        const float* rotvec = &gnm_rotations[base * kRotation];
        const std::array<int64_t, 2> map_shape{1, 383};
        Ort::Value expression_tensor = Ort::Value::CreateTensor<float>(
            gnm_emit_memory, flat_expression.data(), flat_expression.size(), map_shape.data(),
            map_shape.size());
        const char* map_in = gnm_mapper_input.c_str();
        const char* map_out = gnm_mapper_output.c_str();
        std::vector<Ort::Value> mapped = gnm_mapper->Run(
            Ort::RunOptions{nullptr}, &map_in, &expression_tensor, 1, &map_out, 1);
        const float* openxr_values = mapped[0].GetTensorData<float>();
        std::array<float, gnm_openxr::kCount> openxr{};
        std::memcpy(openxr.data(), openxr_values, openxr.size() * sizeof(float));
        gnm_openxr::fill_eye_look(openxr.data(), rotvec + 2 * 3, rotvec + 3 * 3);
        smooth.apply(openxr);
        tongue.apply(openxr);
        wink.apply(openxr);
        face::Params gnm_params = gnm_openxr::to_params(openxr.data());
        gnm_params.gaze_x = 0.5 * (openxr[gnm_look_left_l] + openxr[gnm_look_left_r]) -
                            0.5 * (openxr[gnm_look_right_l] + openxr[gnm_look_right_r]);
        gnm_params.gaze_y = 0.5 * (openxr[gnm_look_up_l] + openxr[gnm_look_up_r]) -
                            0.5 * (openxr[gnm_look_down_l] + openxr[gnm_look_down_r]);
        constexpr double kDegrees = 180.0 / 3.14159265358979323846;
        gnm_params.head_yaw = rotvec[1 * 3 + 1] * kDegrees;
        gnm_params.head_pitch = rotvec[1 * 3 + 0] * kDegrees;
        gnm_params.head_roll = rotvec[1 * 3 + 2] * kDegrees;
        const double gtable[] = {
            gnm_params.jaw_open,        gnm_params.jaw_side,
            gnm_params.jaw_forward,     gnm_params.blink_left,
            gnm_params.blink_right,     gnm_params.squint_left,
            gnm_params.squint_right,    gnm_params.brow_up_left,
            gnm_params.brow_up_right,   gnm_params.brow_inner_left,
            gnm_params.brow_inner_right, gnm_params.mouth_corner_up_left,
            gnm_params.mouth_corner_up_right, gnm_params.mouth_wide,
            gnm_params.lip_pucker,      gnm_params.lip_roll_upper,
            gnm_params.lip_roll_lower,  gnm_params.cheek_up_left,
            gnm_params.cheek_up_right,  gnm_params.gaze_x,
            gnm_params.gaze_y,          gnm_params.head_yaw,
            gnm_params.head_pitch,      gnm_params.head_roll};
        for (size_t index = 0; index < keys.size(); ++index)
            values[base * keys.size() + index] = static_cast<float>(gtable[index]);
        source[base] = 3;
        std::memcpy(&gnm_openxr[base * gnm_openxr::kCount], openxr.data(),
                    openxr.size() * sizeof(float));
        std::vector<float> arkit_row = gnm_openxr::to_arkit(openxr.data());
        set_gnm_blink(arkit_row.data(),
                      openxr[static_cast<size_t>(gnm_openxr::index_of("eyes_closed_l"))],
                      openxr[static_cast<size_t>(gnm_openxr::index_of("eyes_closed_r"))],
                      0.0f, 0.0f);
        std::memcpy(&gnm_arkit[base * gnm_openxr::kArkitCount], arkit_row.data(),
                    arkit_row.size() * sizeof(float));
    };

    // Per-frame GNM refinement runs after the frame loop so frames can be refined
    // in parallel: the first frames (while identity / focal calibration is still
    // active) stay sequential, the rest run against the frozen state. The GNM
    // forward/LBS maths are CPU code; with 16 worker threads the wall time drops
    // by an order of magnitude on long clips.
    if (want_gnm && gnm_fit_steps > 0 && gnm_fit_ready && gnm_shape &&
        !gnm_landmark_indices.empty()) {
        constexpr int kExpression = 383, kRotation = 12;
        std::vector<int> refine_frames;
        for (int frame = 0; frame < frames; ++frame)
            if (gnm_obs_ok[static_cast<size_t>(frame)] != 0) refine_frames.push_back(frame);
        std::vector<double> expr_d(static_cast<size_t>(frames) * kExpression);
        std::vector<double> rot_d(static_cast<size_t>(frames) * kRotation);
        std::vector<double> trans_d(static_cast<size_t>(frames) * 3);
        std::vector<double> ident_d(static_cast<size_t>(frames) * 253);
        std::vector<uint8_t> refined(static_cast<size_t>(frames), 0);
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame);
            for (int e = 0; e < kExpression; ++e)
                expr_d[base * kExpression + e] = gnm_expression[base * kExpression + e];
            for (int k = 0; k < kRotation; ++k)
                rot_d[base * kRotation + k] = gnm_rotations[base * kRotation + k];
            for (int k = 0; k < 3; ++k)
                trans_d[base * 3 + k] = gnm_translation[base * 3 + k];
            for (int i = 0; i < 253; ++i)
                ident_d[base * 253 + i] = gnm_identity[base * 253 + i];
        }
        const std::string groups_dir =
            (fs::path(gnm_dir) / "vertex_groups").generic_string();
        const double default_focal = static_cast<double>(std::max(width, height));
        const auto refine_frame = [&](int frame, bool optimize_identity, bool optimize_focal,
                                      double* focal_value) -> bool {
            const size_t base = static_cast<size_t>(frame);
            gnm::RefineOptions refine;
            refine.model = gnm_shape.get();
            refine.landmark_indices = gnm_landmark_indices;
            refine.targets = gnm_targets.data() + base * 729 * 2;
            refine.weights = gnm_refit_weights.data() + base * 729;
            refine.count = 729;
            refine.image_width = width;
            refine.image_height = height;
            refine.steps = gnm_fit_steps;
            refine.optimize_identity = optimize_identity;
            refine.optimize_focal = optimize_focal;
            refine.vertex_groups_dir = groups_dir;
            std::string refine_error;
            if (!gnm::refine_landmarks(refine, gnm_identity_state.data(),
                                       &expr_d[base * kExpression],
                                       &rot_d[base * kRotation], &trans_d[base * 3],
                                       focal_value, refine_error))
                return false;
            if (gnm_fit_identity && gnm_identity_state.size() == 253)
                for (int i = 0; i < 253; ++i)
                    ident_d[base * 253 + static_cast<size_t>(i)] =
                        gnm_identity_state[static_cast<size_t>(i)];
            return true;
        };
        std::vector<int> parallel_frames;
        if (gnm_fit_identity || gnm_fit_focal) {
            size_t cursor = 0;
            while (cursor < refine_frames.size() && gnm_calibration_frames < 100) {
                const int frame = refine_frames[cursor++];
                double focal_value = gnm_focal_state > 0.0 ? gnm_focal_state : default_focal;
                if (refine_frame(frame, gnm_fit_identity, gnm_fit_focal, &focal_value)) {
                    gnm_focal_state = focal_value;
                    ++gnm_calibration_frames;
                    gnm_focal[static_cast<size_t>(frame)] = static_cast<float>(focal_value);
                    refined[static_cast<size_t>(frame)] = 1;
                }
            }
            for (; cursor < refine_frames.size(); ++cursor)
                parallel_frames.push_back(refine_frames[cursor]);
        } else {
            parallel_frames = refine_frames;
        }
        if (!parallel_frames.empty()) {
            std::atomic<size_t> next{0};
            int workers = static_cast<int>(std::thread::hardware_concurrency());
            if (workers < 1) workers = 1;
            if (workers > 16) workers = 16;
            if (static_cast<size_t>(workers) > parallel_frames.size())
                workers = static_cast<int>(parallel_frames.size());
            const double frozen_focal =
                gnm_focal_state > 0.0 ? gnm_focal_state : default_focal;
            const auto worker = [&]() {
                for (;;) {
                    const size_t index = next.fetch_add(1);
                    if (index >= parallel_frames.size()) break;
                    const int frame = parallel_frames[index];
                    double focal_value = frozen_focal;
                    if (refine_frame(frame, false, false, &focal_value)) {
                        refined[static_cast<size_t>(frame)] = 1;
                        gnm_focal[static_cast<size_t>(frame)] =
                            static_cast<float>(focal_value);
                    }
                }
            };
            if (workers <= 1) {
                worker();
            } else {
                std::vector<std::thread> pool;
                pool.reserve(static_cast<size_t>(workers));
                for (int index = 0; index < workers; ++index) pool.emplace_back(worker);
                for (std::thread& thread : pool) thread.join();
            }
        }
        bool any_refined = false;
        for (const int frame : refine_frames) {
            if (refined[static_cast<size_t>(frame)] == 0) continue;
            any_refined = true;
            const size_t base = static_cast<size_t>(frame);
            for (int e = 0; e < kExpression; ++e)
                gnm_expression[base * kExpression + e] =
                    static_cast<float>(expr_d[base * kExpression + e]);
            for (int k = 0; k < kRotation; ++k)
                gnm_rotations[base * kRotation + k] =
                    static_cast<float>(rot_d[base * kRotation + k]);
            for (int k = 0; k < 3; ++k)
                gnm_translation[base * 3 + k] =
                    static_cast<float>(trans_d[base * 3 + k]);
            if (gnm_fit_identity)
                for (int i = 0; i < 253; ++i)
                    gnm_identity[base * 253 + static_cast<size_t>(i)] =
                        static_cast<float>(ident_d[base * 253 + static_cast<size_t>(i)]);
        }
        if (any_refined) {
            gnm_post::SelectiveSmoothing smooth;
            gnm_post::Tongue tongue;
            gnm_post::EyeWink wink;
            for (int frame = 0; frame < frames; ++frame)
                if (gnm_valid[static_cast<size_t>(frame)] == 1)
                    emit_gnm_frame(frame, smooth, tongue, wink);
            // Keep the held / missing frames on the last tracked row, as the loop did.
            std::vector<float> last_row(keys.size(), 0.0f);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t base = static_cast<size_t>(frame);
                if (valid[base] == 1) {
                    for (size_t k = 0; k < keys.size(); ++k)
                        last_row[k] = values[base * keys.size() + k];
                } else {
                    for (size_t k = 0; k < keys.size(); ++k)
                        values[base * keys.size() + k] = last_row[k];
                }
            }
        }
    }

    // Video-preset calibration stage: jointly optimize the shared identity and
    // the uniformly sampled keyframes (see gnm_refine.h).
    if (want_gnm && gnm_calibration_steps > 0 && gnm_fit_ready && gnm_temporal_targets_ok) {
        constexpr int kExpression = 383, kRotation = 12;
        std::vector<double> expr_d(static_cast<size_t>(frames) * kExpression);
        std::vector<double> rot_d(static_cast<size_t>(frames) * kRotation);
        std::vector<double> trans_d(static_cast<size_t>(frames) * 3);
        std::vector<uint8_t> calibration_valid(static_cast<size_t>(frames), 0);
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame);
            if (gnm_valid[base] != 1) continue;
            calibration_valid[base] = 1;
            for (int e = 0; e < kExpression; ++e)
                expr_d[base * kExpression + e] = gnm_expression[base * kExpression + e];
            for (int k = 0; k < kRotation; ++k)
                rot_d[base * kRotation + k] = gnm_rotations[base * kRotation + k];
            for (int k = 0; k < 3; ++k)
                trans_d[base * 3 + k] = gnm_translation[base * 3 + k];
        }
        if (gnm_identity_state.size() != 253) {
            std::fprintf(stderr, "note: --gnm-calibration needs a seeded identity; skipped\n");
        } else {
            gnm::CalibrationOptions calibration;
            calibration.model = gnm_shape.get();
            calibration.landmark_indices = gnm_landmark_indices;
            calibration.targets = gnm_targets.data();
            calibration.weights = gnm_refit_weights.data();
            calibration.valid = calibration_valid.data();
            calibration.count = 729;
            calibration.frames = frames;
            calibration.image_width = width;
            calibration.image_height = height;
            calibration.focal = gnm_focal_state > 0.0
                                    ? gnm_focal_state
                                    : static_cast<double>(std::max(width, height));
            calibration.identity = gnm_identity_state.data();
            calibration.expression = expr_d.data();
            calibration.rotations = rot_d.data();
            calibration.translation = trans_d.data();
            calibration.steps = gnm_calibration_steps;
            calibration.vertex_groups_dir =
                (fs::path(gnm_dir) / "vertex_groups").generic_string();
            std::string calibration_error;
            if (gnm::refine_calibration(calibration, calibration_error)) {
                for (int frame = 0; frame < frames; ++frame) {
                    const size_t base = static_cast<size_t>(frame);
                    if (calibration_valid[base] == 0) continue;
                    for (int e = 0; e < kExpression; ++e)
                        gnm_expression[base * kExpression + e] =
                            static_cast<float>(expr_d[base * kExpression + e]);
                    for (int k = 0; k < kRotation; ++k)
                        gnm_rotations[base * kRotation + k] =
                            static_cast<float>(rot_d[base * kRotation + k]);
                    for (int k = 0; k < 3; ++k)
                        gnm_translation[base * 3 + k] =
                            static_cast<float>(trans_d[base * 3 + k]);
                    for (int i = 0; i < 253; ++i)
                        gnm_identity[base * 253 + i] =
                            static_cast<float>(gnm_identity_state[static_cast<size_t>(i)]);
                }
                gnm_post::SelectiveSmoothing smooth;
                gnm_post::Tongue tongue;
                gnm_post::EyeWink wink;
                for (int frame = 0; frame < frames; ++frame)
                    if (calibration_valid[static_cast<size_t>(frame)] != 0)
                        emit_gnm_frame(frame, smooth, tongue, wink);
            } else {
                std::fprintf(stderr, "note: gnm calibration skipped: %s\n",
                             calibration_error.c_str());
            }
        }
    }

    // Video-preset temporal fitting: jointly refine overlapping chunks of
    // frames with the temporal smoothness terms (see gnm_refine.h). Requires
    // GLR landmarks and the expression Gram matrix beside the shape model.
    if (want_gnm && gnm_temporal_steps > 0 && gnm_fit_ready && gnm_temporal_targets_ok) {
        constexpr int kExpression = 383, kRotation = 12;
        artifacts::Archive gram_archive;
        std::string gram_error;
        std::vector<double> gram;
        int components = 0;
        if (artifacts::load_npz(
                (fs::path(gnm_dir) / "gnm_expression_gram.npz").generic_string(),
                gram_archive, gram_error)) {
            const artifacts::Array* g = gram_archive.find("gram");
            const artifacts::Array* c = gram_archive.find("components");
            if (g != nullptr && g->dtype == artifacts::Dtype::F64 &&
                g->count() == kExpression * kExpression && c != nullptr &&
                c->dtype == artifacts::Dtype::I64 && c->count() == 1) {
                gram.assign(g->f64(), g->f64() + kExpression * kExpression);
                int64_t value = 0;
                std::memcpy(&value, c->bytes.data(), sizeof(value));
                components = static_cast<int>(value);
            }
        }
        if (components <= 0) {
            std::fprintf(stderr,
                         "note: --gnm-temporal needs gnm_expression_gram.npz; skipped\n");
        } else {
            std::vector<double> expr_d(static_cast<size_t>(frames) * kExpression);
            std::vector<double> rot_d(static_cast<size_t>(frames) * kRotation);
            std::vector<double> trans_d(static_cast<size_t>(frames) * 3);
            std::vector<uint8_t> temporal_valid(static_cast<size_t>(frames), 0);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t base = static_cast<size_t>(frame);
                if (gnm_valid[base] != 1) continue;
                temporal_valid[base] = 1;
                for (int e = 0; e < kExpression; ++e)
                    expr_d[base * kExpression + e] = gnm_expression[base * kExpression + e];
                for (int k = 0; k < kRotation; ++k)
                    rot_d[base * kRotation + k] = gnm_rotations[base * kRotation + k];
                for (int k = 0; k < 3; ++k)
                    trans_d[base * 3 + k] = gnm_translation[base * 3 + k];
            }
            gnm::TemporalOptions temporal;
            temporal.model = gnm_shape.get();
            temporal.landmark_indices = gnm_landmark_indices;
            temporal.targets = gnm_targets.data();
            temporal.weights = gnm_refit_weights.data();
            temporal.valid = temporal_valid.data();
            temporal.count = 729;
            temporal.frames = frames;
            temporal.image_width = width;
            temporal.image_height = height;
            temporal.focal = gnm_focal_state > 0.0
                                 ? gnm_focal_state
                                 : static_cast<double>(std::max(width, height));
            temporal.identity = gnm_identity_state.data();
            temporal.expression = expr_d.data();
            temporal.rotations = rot_d.data();
            temporal.translation = trans_d.data();
            temporal.expression_gram = gram.data();
            temporal.expression_components = components;
            temporal.chunk_size = gnm_temporal_chunk > 0 ? gnm_temporal_chunk : 65;
            temporal.overlap = gnm_temporal_overlap;
            temporal.steps_per_chunk = gnm_temporal_steps;
            temporal.vertex_groups_dir =
                (fs::path(gnm_dir) / "vertex_groups").generic_string();
            std::string temporal_error;
            if (gnm::refine_temporal(temporal, temporal_error)) {
                for (int frame = 0; frame < frames; ++frame) {
                    const size_t base = static_cast<size_t>(frame);
                    if (temporal_valid[base] == 0) continue;
                    for (int e = 0; e < kExpression; ++e)
                        gnm_expression[base * kExpression + e] =
                            static_cast<float>(expr_d[base * kExpression + e]);
                    for (int k = 0; k < kRotation; ++k)
                        gnm_rotations[base * kRotation + k] =
                            static_cast<float>(rot_d[base * kRotation + k]);
                    for (int k = 0; k < 3; ++k)
                        gnm_translation[base * 3 + k] =
                            static_cast<float>(trans_d[base * 3 + k]);
                    for (int i = 0; i < 253; ++i)
                        gnm_identity[base * 253 + i] =
                            static_cast<float>(gnm_identity_state[static_cast<size_t>(i)]);
                }
                gnm_post::SelectiveSmoothing smooth;
                gnm_post::Tongue tongue;
                gnm_post::EyeWink wink;
                for (int frame = 0; frame < frames; ++frame) {
                    const size_t base = static_cast<size_t>(frame);
                    if (temporal_valid[base] == 0) continue;
                    emit_gnm_frame(frame, smooth, tongue, wink);
                }
            } else {
                std::fprintf(stderr, "note: gnm temporal fitting skipped: %s\n",
                             temporal_error.c_str());
            }
        }
    }

    // A held frame (a gap repeated from the last tracked sample in the 24-channel
    // track) keeps the GNM arrays continuous too; leaving them zero made the 3-D head
    // and ARKit track jump to neutral for that one frame.
    {
        bool seeded = false;
        size_t last = 0;
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame);
            if (gnm_valid[base] == 1) {
                last = base;
                seeded = true;
                continue;
            }
            if (!seeded || valid[base] != 2) continue;
            std::memcpy(&gnm_identity[base * 253], &gnm_identity[last * 253],
                        253 * sizeof(float));
            std::memcpy(&gnm_expression[base * 383], &gnm_expression[last * 383],
                        383 * sizeof(float));
            std::memcpy(&gnm_rotations[base * 12], &gnm_rotations[last * 12],
                        12 * sizeof(float));
            std::memcpy(&gnm_translation[base * 3], &gnm_translation[last * 3],
                        3 * sizeof(float));
            std::memcpy(&gnm_openxr[base * gnm_openxr::kCount],
                        &gnm_openxr[last * gnm_openxr::kCount],
                        gnm_openxr::kCount * sizeof(float));
            std::memcpy(&gnm_arkit[base * gnm_openxr::kArkitCount],
                        &gnm_arkit[last * gnm_openxr::kArkitCount],
                        gnm_openxr::kArkitCount * sizeof(float));
            gnm_focal[base] = gnm_focal[last];
            if (gnm_glr)
                std::memcpy(&gnm_glr_landmarks[base * 729 * 2],
                            &gnm_glr_landmarks[last * 729 * 2], 729 * 2 * sizeof(float));
            for (size_t index = 0; index < keys.size(); ++index)
                values[base * keys.size() + index] = values[last * keys.size() + index];
            gnm_valid[base] = 2;
        }
    }

    // Offline temporal stabilisation of the fitted GNM track. Every frame is solved
    // against its own landmarks, so a small face (a wide shot) leaves a frame-to-frame
    // wobble in the 383 expression coefficients that the exported head and face track
    // show as shimmer. An edge-preserving (bilateral) symmetric window removes the
    // wobble while keeping real events (a blink, a jaw drop) at full height; a hard cut
    // breaks the window so a camera change is not smeared. The OpenXR / ARKit /
    // 24-channel outputs are then re-emitted from the smoothed track through the same
    // post-processors, the eye joints are made conjugate and smoothed (see the gaze
    // block), and the ARKit eyeBlink weight is rebuilt from the post-trim closure
    // relative to its local level so gaze down does not read as a partial blink.
    if (want_gnm) {
        constexpr int kExpression = 383, kRotation = 12;
        std::vector<int> tracked_frames;
        for (int frame = 0; frame < frames; ++frame)
            if (gnm_valid[static_cast<size_t>(frame)] == 1) tracked_frames.push_back(frame);
        if (tracked_frames.size() >= 3) {
            const auto median_of = [](std::vector<double> values) {
                if (values.empty()) return 0.0;
                const size_t mid = values.size() / 2;
                std::nth_element(values.begin(), values.begin() + mid, values.end());
                return values[mid];
            };
            std::vector<double> expr_steps, rot_steps;
            for (size_t index = 1; index < tracked_frames.size(); ++index) {
                const int previous = tracked_frames[index - 1];
                const int current = tracked_frames[index];
                if (current != previous + 1) continue;
                const size_t a = static_cast<size_t>(previous), b = static_cast<size_t>(current);
                double expression_sum = 0.0, rotation_sum = 0.0;
                for (int e = 0; e < kExpression; ++e) {
                    const double d = gnm_expression[b * kExpression + e] -
                                     gnm_expression[a * kExpression + e];
                    expression_sum += d * d;
                }
                for (int k = 0; k < kRotation; ++k) {
                    const double d =
                        gnm_rotations[b * kRotation + k] - gnm_rotations[a * kRotation + k];
                    rotation_sum += d * d;
                }
                expr_steps.push_back(std::sqrt(expression_sum));
                rot_steps.push_back(std::sqrt(rotation_sum));
            }
            const double expr_cut = 8.0 * median_of(expr_steps);
            const double rot_cut = 8.0 * median_of(rot_steps);
            const auto is_cut = [&](int previous, int current) {
                if (current != previous + 1) return true;
                if (expr_cut > 0.0) {
                    const size_t a = static_cast<size_t>(previous),
                                 b = static_cast<size_t>(current);
                    double sum = 0.0, rot = 0.0;
                    for (int e = 0; e < kExpression; ++e) {
                        const double d = gnm_expression[b * kExpression + e] -
                                         gnm_expression[a * kExpression + e];
                        sum += d * d;
                    }
                    for (int k = 0; k < kRotation; ++k) {
                        const double d = gnm_rotations[b * kRotation + k] -
                                         gnm_rotations[a * kRotation + k];
                        rot += d * d;
                    }
                    if (std::sqrt(sum) > expr_cut || (rot_cut > 0.0 && std::sqrt(rot) > rot_cut))
                        return true;
                }
                return false;
            };
            std::vector<std::pair<int, int>> segments;
            int begin = 0;
            for (size_t index = 1; index < tracked_frames.size(); ++index) {
                if (is_cut(tracked_frames[index - 1], tracked_frames[index])) {
                    segments.emplace_back(begin, static_cast<int>(index));
                    begin = static_cast<int>(index);
                }
            }
            segments.emplace_back(begin, static_cast<int>(tracked_frames.size()));
            // Edge-preserving (bilateral) 9-tap window. Neighbours that hold about
            // the same expression (landmark noise) average out, while a neighbour
            // that differs a lot — a blink, a jaw drop, a change of expression —
            // gets almost no weight, so real events keep their shape instead of
            // being flattened. The range scale is a multiple of the take's median
            // one-frame step. The inputs are read from the unsmoothed arrays so the
            // filter stays symmetric and one-shot.
            static const double kKernel[9] = {1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0};
            const double typical_step = median_of(expr_steps);
            const double range = 3.5 * typical_step;
            const double sigma2 = range > 0.0 ? range * range : 1e30;
            const std::vector<float> source_expression = gnm_expression;
            const std::vector<float> source_rotations = gnm_rotations;
            const std::vector<float> source_translation = gnm_translation;
            for (const auto& segment : segments) {
                for (int k = segment.first; k < segment.second; ++k) {
                    const int frame = tracked_frames[static_cast<size_t>(k)];
                    const size_t base = static_cast<size_t>(frame);
                    double weight_sum = 0.0;
                    std::array<double, kExpression> expression{};
                    std::array<double, kRotation> rotations{};
                    std::array<double, 3> translation{};
                    for (int offset = -4; offset <= 4; ++offset) {
                        const int at = k + offset;
                        if (at < segment.first || at >= segment.second) continue;
                        const size_t source_base =
                            static_cast<size_t>(tracked_frames[static_cast<size_t>(at)]);
                        double distance2 = 0.0;
                        for (int e = 0; e < kExpression; ++e) {
                            const double d = source_expression[source_base * kExpression + e] -
                                             source_expression[base * kExpression + e];
                            distance2 += d * d;
                        }
                        const double weight =
                            kKernel[offset + 4] * std::exp(-distance2 / (2.0 * sigma2));
                        weight_sum += weight;
                        for (int e = 0; e < kExpression; ++e)
                            expression[static_cast<size_t>(e)] +=
                                weight * source_expression[source_base * kExpression + e];
                        for (int r = 0; r < kRotation; ++r)
                            rotations[static_cast<size_t>(r)] +=
                                weight * source_rotations[source_base * kRotation + r];
                        for (int c = 0; c < 3; ++c)
                            translation[static_cast<size_t>(c)] +=
                                weight * source_translation[source_base * 3 + c];
                    }
                    for (int e = 0; e < kExpression; ++e)
                        gnm_expression[base * kExpression + e] = static_cast<float>(
                            expression[static_cast<size_t>(e)] / weight_sum);
                    for (int r = 0; r < kRotation; ++r)
                        gnm_rotations[base * kRotation + r] = static_cast<float>(
                            rotations[static_cast<size_t>(r)] / weight_sum);
                    for (int c = 0; c < 3; ++c)
                        gnm_translation[base * 3 + c] =
                            static_cast<float>(translation[static_cast<size_t>(c)] / weight_sum);
                }
            }
            // Conjugate gaze: the two eye joints are solved independently against a
            // small face and disagree by degrees from frame to frame, which the gaze
            // controls turn into a flickering stare. The eyes move together, so share
            // one pitch and yaw between them, median-filter the shared angle over five
            // frames (a fixation holds, a saccade is a step the median keeps) and
            // smooth with the 3-tap binomial.
            {
                constexpr int kEyeRotation = 12;
                const auto write_eye = [&](size_t base, double pitch, double yaw) {
                    float rotvec[3];
                    rotvec_from_euler_xyz(pitch, yaw, 0.0, rotvec);
                    std::memcpy(&gnm_rotations[base * kRotation + 2 * 3], rotvec,
                                3 * sizeof(float));
                    std::memcpy(&gnm_rotations[base * kRotation + 3 * 3], rotvec,
                                3 * sizeof(float));
                };
                for (const auto& segment : segments) {
                    const int count = segment.second - segment.first;
                    std::vector<std::array<double, 2>> angles(static_cast<size_t>(count));
                    for (int k = 0; k < count; ++k) {
                        const size_t base =
                            static_cast<size_t>(tracked_frames[static_cast<size_t>(
                                segment.first + k)]);
                        double left[3], right[3];
                        euler_xyz_from_rotvec(&gnm_rotations[base * kRotation + 2 * 3], left);
                        euler_xyz_from_rotvec(&gnm_rotations[base * kRotation + 3 * 3], right);
                        angles[static_cast<size_t>(k)] = {
                            0.5 * (left[0] + right[0]), 0.5 * (left[1] + right[1])};
                    }
                    std::vector<std::array<double, 2>> median(angles);
                    for (int k = 0; k < count; ++k) {
                        std::array<double, 5> pitch{}, yaw{};
                        for (int offset = -2; offset <= 2; ++offset) {
                            const int at = std::max(0, std::min(count - 1, k + offset));
                            pitch[static_cast<size_t>(offset + 2)] =
                                angles[static_cast<size_t>(at)][0];
                            yaw[static_cast<size_t>(offset + 2)] =
                                angles[static_cast<size_t>(at)][1];
                        }
                        std::sort(pitch.begin(), pitch.end());
                        std::sort(yaw.begin(), yaw.end());
                        median[static_cast<size_t>(k)] = {pitch[2], yaw[2]};
                    }
                    static const double kGazeKernel[3] = {1.0, 2.0, 1.0};
                    for (int k = 0; k < count; ++k) {
                        double total[2] = {0.0, 0.0}, weight_sum = 0.0;
                        for (int offset = -1; offset <= 1; ++offset) {
                            const int at = std::max(0, std::min(count - 1, k + offset));
                            const double weight = kGazeKernel[offset + 1];
                            weight_sum += weight;
                            total[0] += weight * median[static_cast<size_t>(at)][0];
                            total[1] += weight * median[static_cast<size_t>(at)][1];
                        }
                        const size_t base =
                            static_cast<size_t>(tracked_frames[static_cast<size_t>(
                                segment.first + k)]);
                        write_eye(base, total[0] / weight_sum, total[1] / weight_sum);
                    }
                }
            }
            {
                gnm_post::SelectiveSmoothing smooth;
                gnm_post::Tongue tongue;
                gnm_post::EyeWink wink;
                for (const int frame : tracked_frames)
                    emit_gnm_frame(frame, smooth, tongue, wink);
            }
            // Blink: the post-trim eyelid closure minus its local slow level, per segment.
            const int closed_left_index = gnm_openxr::index_of("eyes_closed_l");
            const int closed_right_index = gnm_openxr::index_of("eyes_closed_r");
            if (closed_left_index >= 0 && closed_right_index >= 0) {
                for (const auto& segment : segments) {
                    for (int k = segment.first; k < segment.second; ++k) {
                        const int frame = tracked_frames[static_cast<size_t>(k)];
                        std::vector<float> left, right;
                        for (int offset = -4; offset <= 4; ++offset) {
                            const int at = k + offset;
                            if (at < segment.first || at >= segment.second) continue;
                            const size_t source_base =
                                static_cast<size_t>(tracked_frames[static_cast<size_t>(at)]);
                            left.push_back(gnm_openxr[source_base * gnm_openxr::kCount +
                                                      static_cast<size_t>(closed_left_index)]);
                            right.push_back(gnm_openxr[source_base * gnm_openxr::kCount +
                                                       static_cast<size_t>(closed_right_index)]);
                        }
                        const auto baseline_of = [](std::vector<float> values) {
                            const size_t at = values.size() * 3 / 10;
                            std::nth_element(values.begin(), values.begin() + at, values.end());
                            return values[at];
                        };
                        const size_t base = static_cast<size_t>(frame);
                        float* row = &gnm_arkit[base * gnm_openxr::kArkitCount];
                        const float closed_left =
                            gnm_openxr[base * gnm_openxr::kCount +
                                       static_cast<size_t>(closed_left_index)];
                        const float closed_right =
                            gnm_openxr[base * gnm_openxr::kCount +
                                       static_cast<size_t>(closed_right_index)];
                        set_gnm_blink(row, closed_left, closed_right,
                                      baseline_of(left), baseline_of(right));
                    }
                }
            }
            // Held frames follow the last tracked frame, as the loop did before.
            {
                bool seeded = false;
                size_t last_tracked = 0;
                for (int frame = 0; frame < frames; ++frame) {
                    const size_t base = static_cast<size_t>(frame);
                    if (gnm_valid[base] == 1) {
                        last_tracked = base;
                        seeded = true;
                        continue;
                    }
                    if (!seeded || gnm_valid[base] != 2) continue;
                    std::memcpy(&gnm_identity[base * 253], &gnm_identity[last_tracked * 253],
                                253 * sizeof(float));
                    std::memcpy(&gnm_expression[base * 383],
                                &gnm_expression[last_tracked * 383], 383 * sizeof(float));
                    std::memcpy(&gnm_rotations[base * 12],
                                &gnm_rotations[last_tracked * 12], 12 * sizeof(float));
                    std::memcpy(&gnm_translation[base * 3],
                                &gnm_translation[last_tracked * 3], 3 * sizeof(float));
                    std::memcpy(&gnm_openxr[base * gnm_openxr::kCount],
                                &gnm_openxr[last_tracked * gnm_openxr::kCount],
                                gnm_openxr::kCount * sizeof(float));
                    std::memcpy(&gnm_arkit[base * gnm_openxr::kArkitCount],
                                &gnm_arkit[last_tracked * gnm_openxr::kArkitCount],
                                gnm_openxr::kArkitCount * sizeof(float));
                    gnm_focal[base] = gnm_focal[last_tracked];
                    if (gnm_glr)
                        std::memcpy(&gnm_glr_landmarks[base * 729 * 2],
                                    &gnm_glr_landmarks[last_tracked * 729 * 2],
                                    729 * 2 * sizeof(float));
                    for (size_t index = 0; index < keys.size(); ++index)
                        values[base * keys.size() + index] =
                            values[last_tracked * keys.size() + index];
                }
            }
        }
    }

    // Smooth each parameter across the take in capture order. The filter is causal, so
    // seeking and looping never change a frame; a held frame repeats the last smoothed
    // sample and a missing one stays neutral.
    {
        std::vector<one_euro::Filter> filters;
        filters.reserve(keys.size());
        for (const std::string& key : keys) filters.emplace_back(one_euro::settings_for(key));
        std::array<double, 24> smoothed{};
        const double dt = fps > 0.0 ? 1.0 / fps : 1.0 / 30.0;
        for (int frame = 0; frame < frames; ++frame) {
            const size_t base = static_cast<size_t>(frame) * keys.size();
            for (size_t index = 0; index < keys.size(); ++index) {
                if (valid[static_cast<size_t>(frame)] == 1)
                    smoothed[index] = filters[index].update(values[base + index], dt);
                values[base + index] = static_cast<float>(smoothed[index]);
            }
        }
    }

    // The tracked mesh gets the same treatment: the landmarker answers every frame on its own,
    // and a per-frame wobble of a few pixels reads as a shimmering, deforming face on the clip
    // overlay even when the parameters behind it are smooth. A causal exponential filter over
    // the 478 points (about a three-frame window) removes it without lagging the expression
    // past a tenth of a second; a frame the landmarker missed holds the previous points, exactly
    // as the parameters do.
    {
        constexpr double kCloudAlpha = 0.35;
        const size_t stride = static_cast<size_t>(face::kLandmarks) * 3;
        std::vector<float> held(stride, 0.0f);
        bool seeded = false;
        for (int frame = 0; frame < frames; ++frame) {
            float* points = landmark_store.data() + static_cast<size_t>(frame) * stride;
            if (valid[static_cast<size_t>(frame)] == 1) {
                // The first tracked frame seeds the filter; blending it against zeros would
                // shrink the mesh to a third of its size for one frame.
                if (!seeded) {
                    std::copy(points, points + stride, held.begin());
                    seeded = true;
                } else {
                    for (size_t index = 0; index < stride; ++index)
                        held[index] = static_cast<float>(
                            held[index] + kCloudAlpha * (points[index] - held[index]));
                }
            }
            std::copy(held.begin(), held.end(), points);
        }
    }

    artifacts::Archive archive;
    {
        artifacts::Array version = artifacts::Array::make_i64("version", {});
        const int64_t one = 1;
        std::memcpy(version.bytes.data(), &one, sizeof(one));
        archive.add(std::move(version));
    }
    {
        artifacts::Array rate = artifacts::Array::make_f32("fps", {});
        rate.f32()[0] = static_cast<float>(fps);
        archive.add(std::move(rate));
    }
    {
        artifacts::Array count = artifacts::Array::make_i64("frames", {});
        const int64_t total = frames;
        std::memcpy(count.bytes.data(), &total, sizeof(total));
        archive.add(std::move(count));
    }
    {
        artifacts::Array table = artifacts::Array::make_f32(
            "values", {frames, static_cast<int64_t>(keys.size())});
        std::memcpy(table.bytes.data(), values.data(), values.size() * sizeof(float));
        archive.add(std::move(table));
    }
    {
        artifacts::Array mask = artifacts::Array::make_u8("valid", {frames});
        std::memcpy(mask.bytes.data(), valid.data(), valid.size());
        archive.add(std::move(mask));
    }
    {
        artifacts::Array from = artifacts::Array::make_u8("source", {frames});
        std::memcpy(from.bytes.data(), source.data(), source.size());
        archive.add(std::move(from));
    }
    {
        artifacts::Array basis = artifacts::Array::make_f32("head", {frames, 3, 3});
        std::memcpy(basis.bytes.data(), head.data(), head.size() * sizeof(float));
        archive.add(std::move(basis));
    }
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (want_gnm) {
        // The raw GNM outputs: the parameters the expression map was computed from and
        // the per-frame GLR landmarks, so another sink (the FLAME/native head, an ARKit
        // export) can read GNM directly without recomputing the graphs.
        artifacts::Archive gnm_archive;
        {
            artifacts::Array version = artifacts::Array::make_i64("version", {});
            const int64_t one = 1;
            std::memcpy(version.bytes.data(), &one, sizeof(one));
            gnm_archive.add(std::move(version));
        }
        {
            artifacts::Array rate = artifacts::Array::make_f32("fps", {});
            rate.f32()[0] = static_cast<float>(fps);
            gnm_archive.add(std::move(rate));
        }
        {
            artifacts::Array count = artifacts::Array::make_i64("frames", {});
            const int64_t total = frames;
            std::memcpy(count.bytes.data(), &total, sizeof(total));
            gnm_archive.add(std::move(count));
        }
        const auto add_f32 = [&](const char* name, const std::vector<float>& values,
                                 std::vector<int64_t> shape) {
            artifacts::Array array = artifacts::Array::make_f32(name, std::move(shape));
            std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
            gnm_archive.add(std::move(array));
        };
        add_f32("identity", gnm_identity, {frames, 253});
        add_f32("expression", gnm_expression, {frames, 383});
        add_f32("rotations", gnm_rotations, {frames, 4, 3});
        add_f32("translation", gnm_translation, {frames, 3});
        add_f32("openxr", gnm_openxr, {frames, gnm_openxr::kCount});
        add_f32("arkit", gnm_arkit, {frames, gnm_openxr::kArkitCount});
        if (gnm_glr) add_f32("landmarks", gnm_glr_landmarks, {frames, 729, 2});
        add_f32("focal", gnm_focal, {frames});
        {
            artifacts::Array mask = artifacts::Array::make_u8("valid", {frames});
            std::memcpy(mask.bytes.data(), gnm_valid.data(), gnm_valid.size());
            gnm_archive.add(std::move(mask));
        }
        if (!artifacts::save_npz(gnm_out_text, gnm_archive, error)) {
            std::fprintf(stderr, "error: gnm out: %s\n", error.c_str());
            return 1;
        }
    }
    // Stabilise the per-frame SMIRK FLAME coefficients before they drive the head. SMIRK
    // solves each frame in isolation, so the raw series carries three artefacts that read
    // on the animated head as a deforming, jittering face: the identity (the leading shape
    // block) drifts frame to frame, the expression block is noisy, and the global head
    // rotation flails by tens of degrees between frames. Three passes, mirroring the
    // parameter smoothing above:
    //   1. hold the identity block at its median over tracked frames (one face for the take),
    //   2. despike (median-of-3) then one-euro each expression / pose / eyelid channel,
    //   3. drop the global head rotation (pose[0:3]) — the body take's head bone owns the
    //      head's orientation, and the per-frame SMIRK global is the worst offender.
    if (have_flame_out && smirk_frames > 0) {
        const int shape_dims = std::min(300, flame_betas_width);   // [0,300) identity, then expression
        const auto tracked = [&](int frame) { return source[static_cast<size_t>(frame)] == 2; };

        // (1) Identity: the median of each shape dim across every tracked frame. SMIRK's
        // per-frame shape estimate is what makes the whole head change build between frames,
        // so the take keeps one identity. Applied to all frames, so a held or untracked gap
        // still shows the right face.
        for (int dim = 0; dim < shape_dims; ++dim) {
            std::vector<float> column;
            column.reserve(static_cast<size_t>(smirk_frames));
            for (int frame = 0; frame < frames; ++frame)
                if (tracked(frame))
                    column.push_back(
                        flame_betas[static_cast<size_t>(frame) * flame_betas_width + dim]);
            float identity = 0.0f;
            if (!column.empty()) {
                const size_t mid = column.size() / 2;
                std::nth_element(column.begin(), column.begin() + mid, column.end());
                identity = column[mid];
            }
            for (int frame = 0; frame < frames; ++frame)
                flame_betas[static_cast<size_t>(frame) * flame_betas_width + dim] = identity;
        }

        // (2) Despike + smooth one channel in place over the tracked frames. The coefficients
        // are baked, not streamed, so the smoother is a zero-lag centred Gaussian (a causal
        // filter would lag every expression by its window). A median-of-3 first removes a
        // one-frame SMIRK glitch, then the Gaussian averages the residual noise; the sigma was
        // tuned on a real take to drop the frame-to-frame shimmer to ~8% high-frequency while
        // keeping a genuine one-frame expression. Held / untracked frames repeat the last
        // smoothed sample, and frames before the first tracked one hold zero.
        constexpr double kFlameSigma = 1.5;
        const int radius = static_cast<int>(std::ceil(3.0 * kFlameSigma));
        std::vector<double> kernel(static_cast<size_t>(2 * radius + 1));
        double kernel_sum = 0.0;
        for (int i = -radius; i <= radius; ++i) {
            const double weight = std::exp(-0.5 * (i / kFlameSigma) * (i / kFlameSigma));
            kernel[static_cast<size_t>(i + radius)] = weight;
            kernel_sum += weight;
        }
        for (double& weight : kernel) weight /= kernel_sum;

        const auto scrub = [&](std::vector<float>& series, int stride, int dim) {
            std::vector<int> at;
            std::vector<double> seq;
            for (int frame = 0; frame < frames; ++frame) {
                if (tracked(frame)) {
                    at.push_back(frame);
                    seq.push_back(series[static_cast<size_t>(frame) * stride + dim]);
                }
            }
            const int n = static_cast<int>(seq.size());
            std::vector<double> despiked(seq.size());
            for (int i = 0; i < n; ++i) {
                const double a = seq[static_cast<size_t>(i > 0 ? i - 1 : i)];
                const double b = seq[static_cast<size_t>(i)];
                const double c = seq[static_cast<size_t>(i + 1 < n ? i + 1 : i)];
                despiked[static_cast<size_t>(i)] =
                    std::max(std::min(a, b), std::min(std::max(a, b), c));
            }
            std::vector<double> smoothed(seq.size());
            for (int i = 0; i < n; ++i) {
                double value = 0.0;
                for (int j = -radius; j <= radius; ++j) {
                    const int sample = std::min(std::max(i + j, 0), n - 1);
                    value += kernel[static_cast<size_t>(j + radius)] *
                             despiked[static_cast<size_t>(sample)];
                }
                smoothed[static_cast<size_t>(i)] = value;
            }
            double last = 0.0;
            size_t next = 0;
            for (int frame = 0; frame < frames; ++frame) {
                if (next < at.size() && at[next] == frame) {
                    last = smoothed[next];
                    ++next;
                }
                series[static_cast<size_t>(frame) * stride + dim] = static_cast<float>(last);
            }
        };

        for (int dim = shape_dims; dim < flame_betas_width; ++dim)
            scrub(flame_betas, flame_betas_width, dim);
        for (int dim = 0; dim < flame_pose_width; ++dim)
            scrub(flame_pose, flame_pose_width, dim);
        for (int dim = 0; dim < 2; ++dim) scrub(flame_eyelid, 2, dim);

        // (3) The global head rotation is per-frame noise and the body take's head bone owns
        // it; zeroed, the head sits upright and the expression is all that moves.
        for (int frame = 0; frame < frames; ++frame) {
            float* pose = flame_pose.data() + static_cast<size_t>(frame) * flame_pose_width;
            pose[0] = 0.0f;
            pose[1] = 0.0f;
            pose[2] = 0.0f;
        }
    }

    if (have_flame_out && smirk_frames > 0) {
        // The per-frame FLAME coefficients SMIRK produced, so the native head forward
        // (flame_forward) animates the mesh across the take. The server's /face/flame route
        // reads this file beside face_params.npz; a frame SMIRK did not solve stays neutral.
        artifacts::Archive flame_archive;
        {
            artifacts::Array betas =
                artifacts::Array::make_f32("betas", {frames, flame_betas_width});
            std::memcpy(betas.bytes.data(), flame_betas.data(),
                        flame_betas.size() * sizeof(float));
            flame_archive.add(std::move(betas));
        }
        {
            artifacts::Array pose = artifacts::Array::make_f32("pose", {frames, flame_pose_width});
            std::memcpy(pose.bytes.data(), flame_pose.data(), flame_pose.size() * sizeof(float));
            flame_archive.add(std::move(pose));
        }
        {
            artifacts::Array eyelid = artifacts::Array::make_f32("eyelid", {frames, 2});
            std::memcpy(eyelid.bytes.data(), flame_eyelid.data(),
                        flame_eyelid.size() * sizeof(float));
            flame_archive.add(std::move(eyelid));
        }
        const std::string flame_text =
            (fs::path(out_text).parent_path() / "flame_coeff.npz").generic_string();
        if (!artifacts::save_npz(flame_text, flame_archive, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    if (!landmarks_text.empty()) {
        artifacts::Array cloud = artifacts::Array::make_f32(
            "landmarks", {frames, face::kLandmarks, 3});
        std::memcpy(cloud.bytes.data(), landmark_store.data(),
                    landmark_store.size() * sizeof(float));
        if (!artifacts::save_npy(landmarks_text, cloud, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    if (!scores_text.empty()) {
        const int64_t per_frame = static_cast<int64_t>(face_anchors(fixed_anchors).size());
        artifacts::Array table = artifacts::Array::make_f32("scores", {frames, per_frame});
        std::memcpy(table.bytes.data(), scores_store.data(),
                    scores_store.size() * sizeof(float));
        if (!artifacts::save_npy(scores_text, table, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    if (!presence_text.empty() && !singles.empty()) {
        artifacts::Array table = artifacts::Array::make_f32(
            "presence", {frames, static_cast<int64_t>(singles.size())});
        std::memcpy(table.bytes.data(), presence_store.data(),
                    presence_store.size() * sizeof(float));
        if (!artifacts::save_npy(presence_text, table, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    if (!raw_text.empty()) {
        artifacts::Array table = artifacts::Array::make_f32(
            "detector", {frames, static_cast<int64_t>(6)});
        std::memcpy(table.bytes.data(), raw_store.data(), raw_store.size() * sizeof(float));
        if (!artifacts::save_npy(raw_text, table, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    if (!squares_text.empty()) {
        artifacts::Array table = artifacts::Array::make_f32("squares", {frames, 4});
        std::memcpy(table.bytes.data(), square_store.data(),
                    square_store.size() * sizeof(float));
        if (!artifacts::save_npy(squares_text, table, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    std::printf("face: %d frames, %d tracked, %d held, %d found by the detector, "
                "best detection %.2f, best presence %.1f, %zu parameters, backend %s, "
                "%d smirk frames, %s\n",
                frames, tracked, held, detected, best_detection,
                static_cast<double>(best_presence), keys.size(),
                backend_text.empty() ? "mediapipe" : backend_text.c_str(),
                smirk_frames, out_text.c_str());
    return 0;
}
