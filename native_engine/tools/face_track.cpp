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
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "../src/artifacts.h"
#include "../src/face_params.h"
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
                     "    --backend mediapipe|smirk|auto   auto = smirk, per-frame fall back to mediapipe\n"
                     "    --smirk-model <onnx>    SMIRK graph (default <root>/models/face/smirk/smirk.onnx)\n"
                     "    --smirk-lmk-json <json> index sidecar (default <smirk-model>.lmk.json)\n"
                     "    --iris-gate 0.3         iris hold, as a fraction of eye width (0 disables)\n");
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
        backend_text != "auto") {
        std::fprintf(stderr, "error: --backend must be mediapipe, smirk or auto (got %s)\n",
                     backend_text.c_str());
        return 2;
    }
    const bool backend_smirk = backend_text == "smirk";
    const bool backend_auto = backend_text == "auto";
    const bool want_smirk = backend_smirk || backend_auto;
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
    // Which backend produced each frame's points: 0 none, 1 MediaPipe, 2 SMIRK. Diagnostics
    // for the A/B; consumers that do not know it ignore the array.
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
