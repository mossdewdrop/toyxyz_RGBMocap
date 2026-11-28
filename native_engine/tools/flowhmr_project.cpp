// Run the whole FlowHMR chain for one person, straight from the project.
//
// usage: flowhmr_project --project <dir> [--root <dir>] [--gpu] [--person 1]
//                        [--interval 1] [--resolution 512] [--steps 20]
//
// The clip is streamed three times rather than held in memory: once for the
// camera views, once for the SAM tokens, then the denoiser and the decode run off
// the tokens. That is what makes a 690-frame 1080p clip fit in the same box as an
// 8 GiB card.
#define NOMINMAX
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/platform.h"
#include "../src/progress.h"
#include "../src/artifacts.h"
#include "../src/gpu.h"
#include "../src/placement.h"
#include "../src/project.h"
#include "../src/camera_refine.h"
#include "../src/services.h"
#include "../src/flow_decode.h"
#include "../src/json.h"
#include "../src/services.h"
#include "../src/vram.h"
#include "../src/vggt.h"
#include "../src/frame_queue.h"
#include "../src/video.h"

namespace fs = std::filesystem;
using jsonlite::Value;

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

// The intrinsics the token stage and the placement fit must both use.
//
// The reference takes the element-wise median of the frames whose calibration is
// usable, and refuses a track with none of them: a focal guessed from the image
// size is only correct for a locked camera. `np.isclose` at a value of 1 allows
// about 1e-5, which is the tolerance the bottom row is compared with here.
bool feature_intrinsics(const std::vector<float>& full, int frames, float out[9],
                        std::string& error) {
    constexpr float kRowTolerance = 1e-5f;
    std::vector<float> valid;
    for (int frame = 0; frame < frames; ++frame) {
        const float* k = full.data() + static_cast<size_t>(frame) * 9;
        bool usable = k[0] > 0.0f && k[4] > 0.0f;
        for (int cell = 0; cell < 9 && usable; ++cell) usable = std::isfinite(k[cell]);
        usable = usable && std::fabs(k[6]) <= kRowTolerance &&
                 std::fabs(k[7]) <= kRowTolerance &&
                 std::fabs(k[8] - 1.0f) <= kRowTolerance;
        if (usable) valid.insert(valid.end(), k, k + 9);
    }
    if (valid.empty()) {
        error = "the camera track has no valid original-frame intrinsics; run the camera "
                "stage again";
        return false;
    }
    const int count = static_cast<int>(valid.size() / 9);
    std::vector<float> column(static_cast<size_t>(count));
    for (int cell = 0; cell < 9; ++cell) {
        for (int entry = 0; entry < count; ++entry)
            column[static_cast<size_t>(entry)] = valid[static_cast<size_t>(entry) * 9 + cell];
        std::sort(column.begin(), column.end());
        out[cell] = count % 2 == 1
                        ? column[static_cast<size_t>(count / 2)]
                        : 0.5f * (column[static_cast<size_t>(count / 2 - 1)] +
                                  column[static_cast<size_t>(count / 2)]);
    }
    return true;
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string person_folder(const fs::path& project, int slot) {
    const std::string number = slot < 10 ? std::string("000") + std::to_string(slot)
                                         : (slot < 100 ? std::string("00") + std::to_string(slot)
                                                      : std::to_string(slot));
    return "people/person_" + number;
}

}  // namespace

namespace {

// What the card looks like once a service has been stopped. The point of the
// sequential plan is that the next service starts from a free card, and this is
// what shows it did.
void report_free(const char* service) {
    const gpu::Info info = gpu::query();
    if (!info.available || info.devices.empty()) return;
    std::printf("vram: %s released, %llu MiB free\n", service,
                static_cast<unsigned long long>(info.devices[0].free_bytes / (1024ull * 1024)));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string project_text = option(argc, argv, "--project");
    if (project_text.empty() && option(argc, argv, "--intrinsics-probe").empty()) {
        std::fprintf(stderr, "usage: flowhmr_project --project <dir> [--root <dir>] [--gpu] "
                             "[--person 1] [--interval 1] [--resolution 512] [--steps 20] "
                             "[--camera-only] [--plan-only] [--out-dir <dir>]\n"
                             "       flowhmr_project --intrinsics-probe <camera.npz> "
                             "[--intrinsics-size WxH]\n");
        return 2;
    }
    const fs::path project(project_text);
    const std::string root_text = option(argc, argv, "--root");
    const std::string root =
        root_text.empty() ? services::app_root() : root_text;
    const bool gpu = flag(argc, argv, "--gpu");
    const int slot = option(argc, argv, "--person").empty()
                         ? 1
                         : std::stoi(option(argc, argv, "--person"));
    // -1 static camera, 0 automatic (at most 127 sampled views), N explicit.
    int requested_interval = 0;
    const std::string interval_text = option(argc, argv, "--interval");
    if (!interval_text.empty()) requested_interval = std::stoi(interval_text);
    const int resolution = option(argc, argv, "--resolution").empty()
                               ? 512
                               : std::stoi(option(argc, argv, "--resolution"));
    const int steps = option(argc, argv, "--steps").empty() ? 20
                                                           : std::stoi(option(argc, argv, "--steps"));
    // A checked person's results can live beside the clip in their own folder.
    const std::string out_dir_text = option(argc, argv, "--out-dir");

    // `--intrinsics-probe <camera.npz>` prints the median the token stage would feed,
    // so the rule can be checked without loading a model — the way `--plan-only`
    // checks the VRAM plan. `--intrinsics-size WxH` adds the shared-camera resolution
    // check, which needs a take size the probe does not otherwise have.
    const std::string probe_text = option(argc, argv, "--intrinsics-probe");
    if (!probe_text.empty()) {
        std::string probe_error;
        artifacts::Archive camera_file;
        if (!artifacts::load_any(probe_text, camera_file, probe_error)) {
            std::fprintf(stderr, "error: %s\n", probe_error.c_str());
            return 1;
        }
        if (const artifacts::Array* space = camera_file.find("k_space"))
            if (space->text() != "original_frame") {
                std::fprintf(stderr,
                             "error: the camera intrinsics are not in the original frame "
                             "(k_space = %s)\n",
                             space->text().c_str());
                return 1;
            }
        if (const std::string size_text = option(argc, argv, "--intrinsics-size");
            !size_text.empty()) {
            int want_width = 0;
            int want_height = 0;
            if (std::sscanf(size_text.c_str(), "%dx%d", &want_width, &want_height) != 2) {
                std::fprintf(stderr, "error: --intrinsics-size wants WxH\n");
                return 2;
            }
            if (const artifacts::Array* size = camera_file.find("image_size_hw"))
                if (size->dtype != artifacts::Dtype::I64 || size->count() != 2 ||
                    size->i64()[0] != want_height || size->i64()[1] != want_width) {
                    std::fprintf(stderr,
                                 "error: the camera was solved at a different resolution "
                                 "than %dx%d\n",
                                 want_width, want_height);
                    return 1;
                }
        }
        const artifacts::Array* k = camera_file.find("K");
        if (k == nullptr || k->dtype != artifacts::Dtype::F32 || k->shape.size() != 3 ||
            k->shape[1] != 3 || k->shape[2] != 3) {
            std::fprintf(stderr, "error: the camera file has no (frames, 3, 3) intrinsics\n");
            return 1;
        }
        const int count = static_cast<int>(k->shape[0]);
        const std::vector<float> track(k->f32(), k->f32() + static_cast<size_t>(count) * 9);
        float median[9] = {0};
        if (!feature_intrinsics(track, count, median, probe_error)) {
            std::fprintf(stderr, "error: %s\n", probe_error.c_str());
            return 1;
        }
        std::printf("intrinsics:");
        for (const float value : median) std::printf(" %.9g", value);
        std::printf("\n");
        return 0;
    }

    std::string error;
    Value state;
    if (!Value::parse(read_text(project / "project.json"), state, error)) {
        std::fprintf(stderr, "error: project.json: %s\n", error.c_str());
        return 1;
    }
    int frames = state.find("frames") ? state.find("frames")->integer() : 0;
    // Hand refinement every fourth frame, as the reference does by default; a
    // project can ask for every frame with `flow_options.sam_hand_stride4 = false`.
    bool hand_stride = true;
    if (const Value* options = state.find("flow_options"))
        if (const Value* saved = options->find("sam_hand_stride4"))
            if (saved->is_bool()) hand_stride = saved->boolean();
    if (interval_text.empty()) {
        if (const Value* options = state.find("flow_options")) {
            if (const Value* saved = options->find("camera_interval"))
                if (saved->is_number()) requested_interval = static_cast<int>(saved->integer64());
        }
    }
    const double fps = state.find("fps") ? state.find("fps")->number() : 30.0;
    const int width = state.find("width") ? state.find("width")->integer() : 0;
    const int height = state.find("height") ? state.find("height")->integer() : 0;
    if (frames <= 0 || width <= 0 || height <= 0) {
        std::fprintf(stderr, "error: project.json has no usable frame description\n");
        return 1;
    }
    // A take covers one window of the shared clip; `person_frames` names it, and
    // its tracking/prediction artifacts are already trimmed to that window.
    int first = 0;
    if (const Value* take = state.find("person_frames")) {
        const auto& bounds = take->items();
        if (bounds.size() == 2 && bounds[1].integer() > bounds[0].integer() &&
            bounds[0].integer() >= 0) {
            first = bounds[0].integer();
            frames = bounds[1].integer() - first;
        }
    }
    // The pinned model's temporal context is finite; the reference refuses longer
    // clips, and so does this, before any model loads.
    if (frames > 5000) {
        std::fprintf(stderr,
                     "error: FlowHMR supports up to 5000 frames (%.1f s at 30 fps); "
                     "trim the timeline clip\n",
                     5000.0 / 30.0);
        return 1;
    }

    // Where the models go is decided from the card, not fixed in the code: on a
    // machine that can hold SAM and VGGT together they overlap as they always did,
    // otherwise they load one after the other, with the smaller SAM graph set if
    // that is what makes them fit. A stage that cannot fit at all is refused here,
    // before a single model is loaded, so the message quotes numbers.
    const vram::Plan plan =
        vram::flowhmr_plan((fs::path(services::graph_dir(root)) / "sam").generic_string());
    std::puts(plan.text.c_str());
    if (!plan.fits) return 1;
    if (flag(argc, argv, "--plan-only")) return 0;
    const vram::Budget limit = vram::budget();
    if (limit.source == "MOCAP_VRAM_BUDGET")
        platform::set_env("RGB_MOCAP_GPU_MEM_LIMIT", std::to_string(limit.bytes));

    const fs::path output =
        out_dir_text.empty() ? project : fs::path(out_dir_text);
    {
        std::error_code code;
        fs::create_directories(output, code);
        if (!fs::is_directory(output, code)) {
            std::fprintf(stderr, "error: cannot create %s\n",
                         output.generic_string().c_str());
            return 1;
        }
    }
    const fs::path person = project / person_folder(project, slot);
    artifacts::Archive tracking;
    if (!artifacts::load_any((person / "tracking.npz").generic_string(), tracking, error)) {
        std::fprintf(stderr, "error: tracking: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* boxes = tracking.find("boxes");
    if (boxes == nullptr || boxes->shape.size() != 2 || boxes->shape[0] != frames ||
        boxes->shape[1] != 4) {
        std::fprintf(stderr, "error: tracking boxes do not match the clip\n");
        return 1;
    }
    const auto clock = std::chrono::steady_clock::now;
    const auto elapsed = [](auto started) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    };
    auto started = clock();

    video::Reader reader;
    if (!reader.open((project / "input.mp4").generic_string(), error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    // -- camera ------------------------------------------------------------
    // A scene solves its camera once and every actor is reconstructed against it;
    // `--camera-from` is that shared track, and the VGGT stage is skipped for it.
    const std::string camera_from = option(argc, argv, "--camera-from");
    const int budget = vram::view_budget(limit.bytes);
    const auto sample_count = [frames](int step) {
        const int size = std::max(1, step);
        int count = (frames + size - 1) / size;
        if ((frames - 1) % size != 0) ++count;
        return count;
    };
    int interval = requested_interval;
    if (interval < -1) interval = 0;
    if (!camera_from.empty()) {
        // Nothing to sample: the scene camera is fixed for this take.
    } else if (interval == 0) {
        interval = std::max(1, static_cast<int>(std::ceil((frames - 1) / 127.0)));
        // Step up until the sampled views actually fit, not just on average.
        while (sample_count(interval) > budget && interval < frames) ++interval;
        char note[160];
        std::snprintf(note, sizeof(note),
                      "camera: automatic %d-frame sampling (%d views; %d fit this card)",
                      interval, sample_count(interval), budget);
        std::puts(note);
    } else if (interval > 0 && sample_count(interval) > budget) {
        // An explicit choice is honoured: the allocation cap is lifted for this run
        // so the driver can page instead of refusing, exactly as a run without the
        // guard behaves. Automatic sampling never needs this because it fits.
        char note[224];
        std::snprintf(note, sizeof(note),
                      "camera: %d views exceed the %d this card holds; running anyway "
                      "(much slower). Automatic sampling or a larger interval keeps it fast",
                      sample_count(interval), budget);
        std::puts(note);
        platform::unset_env("RGB_MOCAP_GPU_MEM_LIMIT");
    }
    std::vector<float> camera_rt, yup, full_intrinsic;
    if (!camera_from.empty()) {
        // The scene's own camera: one solve for the whole cast, so every actor is
        // reconstructed against the same view instead of its own estimate.
        artifacts::Archive shared;
        if (!artifacts::load_any(camera_from, shared, error)) {
            std::fprintf(stderr, "error: shared camera: %s\n", error.c_str());
            return 1;
        }
        const auto copy = [&shared](const char* name, std::vector<float>& into) {
            const artifacts::Array* array = shared.find(name);
            if (array == nullptr || array->dtype != artifacts::Dtype::F32 ||
                array->count() != static_cast<int64_t>(into.size()))
                return false;
            std::memcpy(into.data(), array->f32(), into.size() * sizeof(float));
            return true;
        };
        camera_rt.assign(static_cast<size_t>(frames) * 16, 0.0f);
        yup.assign(static_cast<size_t>(frames) * 16, 0.0f);
        full_intrinsic.assign(static_cast<size_t>(frames) * 9, 0.0f);
        if (!copy("camera_RT", camera_rt) || !copy("camera_RT_yup", yup) ||
            !copy("K", full_intrinsic)) {
            std::fprintf(stderr,
                         "error: the shared camera does not match this take (%d frames)\n",
                         frames);
            return 1;
        }
        // The shared track has to describe this take, not just have the right shape:
        // original-frame intrinsics at this take's resolution are what the reference
        // refuses to build over.
        if (const artifacts::Array* space = shared.find("k_space")) {
            if (space->text() != "original_frame") {
                std::fprintf(stderr,
                             "error: the shared camera intrinsics are not in the original "
                             "frame (k_space = %s)\n",
                             space->text().c_str());
                return 1;
            }
        }
        if (const artifacts::Array* size = shared.find("image_size_hw")) {
            if (size->dtype != artifacts::Dtype::I64 || size->count() != 2 ||
                size->i64()[0] != height || size->i64()[1] != width) {
                std::fprintf(stderr,
                             "error: the shared camera was solved at a different resolution "
                             "than this take\n");
                return 1;
            }
        }
    } else if (requested_interval == -1) {
        // A locked camera: identity pose, one fixed focal, no VGGT at all.
        camera_rt.assign(static_cast<size_t>(frames) * 16, 0.0f);
        yup.assign(camera_rt.size(), 0.0f);
        for (int frame = 0; frame < frames; ++frame) {
            float* matrix = camera_rt.data() + static_cast<size_t>(frame) * 16;
            float* flipped = yup.data() + static_cast<size_t>(frame) * 16;
            for (int index = 0; index < 16; ++index) {
                matrix[index] = index % 5 == 0 ? 1.0f : 0.0f;
                flipped[index] = matrix[index];
            }
            flipped[5] = -1.0f;
            flipped[10] = -1.0f;
        }
        const float focal = std::hypot(static_cast<float>(width), static_cast<float>(height));
        full_intrinsic.assign(static_cast<size_t>(frames) * 9, 0.0f);
        for (int frame = 0; frame < frames; ++frame) {
            float* k = full_intrinsic.data() + static_cast<size_t>(frame) * 9;
            k[0] = focal;
            k[2] = static_cast<float>(width) / 2.0f;
            k[4] = focal;
            k[5] = static_cast<float>(height) / 2.0f;
            k[8] = 1.0f;
        }
    }
    // Loading the SAM graphs takes about ten seconds of the run, so the service is
    // started before the camera solve and loads while VGGT runs — but only when the
    // card can hold both. Otherwise it starts below, after VGGT is gone.
    services::Sam sam;
    bool sam_started = false;
    if (plan.overlap_sam_with_camera) {
        if (!sam.start(root, gpu, error, vram::layout_name(plan.sam_layout))) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        sam_started = true;
    }
    std::vector<uint8_t> frame_buffer;
    int samples = 0;
    if (camera_from.empty() && requested_interval != -1) {
        std::vector<int64_t> sample_indices;
        for (int frame = 0; frame < frames; frame += interval) sample_indices.push_back(frame);
        if (sample_indices.back() != frames - 1) sample_indices.push_back(frames - 1);
        samples = static_cast<int>(sample_indices.size());
        const vggt::ViewShape shape = vggt::target_shape(height, width, resolution);
        const size_t view_floats =
            3ull * static_cast<size_t>(shape.height) * static_cast<size_t>(shape.width);
        // Loading the VGGT weights takes about a second and a half, so the service
        // is started before the views are decoded and loaded while that runs.
        services::Vggt camera;
        if (!camera.start(root, gpu, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        std::vector<float> images(view_floats * static_cast<size_t>(samples));
        // Seeking costs about as much as decoding fifty frames, because the reader
        // restarts at the keyframe before the request. A dense sampling is
        // therefore collected during one walk over the clip.
        const bool walk = sample_indices.back() < 50 * static_cast<int64_t>(samples);
        auto prepare_view = [&](int index) {
            return vggt::preprocess(frame_buffer.data(), width, height, shape,
                                    images.data() + view_floats * static_cast<size_t>(index), error);
        };
        if (walk) {
            int picked = 0;
            for (int64_t frame = 0; frame <= sample_indices.back() && picked < samples; ++frame) {
                if (!reader.read(first + frame, 1, frame_buffer, error)) {
                    std::fprintf(stderr, "error: view %d: %s\n", picked, error.c_str());
                    return 1;
                }
                if (frame != sample_indices[static_cast<size_t>(picked)]) continue;
                if (!prepare_view(picked)) {
                    std::fprintf(stderr, "error: view %d: %s\n", picked, error.c_str());
                    return 1;
                }
                progress::report(++picked, samples, "camera");
            }
        } else {
            for (int index = 0; index < samples; ++index) {
                if (!reader.read(first + sample_indices[index], 1, frame_buffer, error)) {
                    std::fprintf(stderr, "error: view %d: %s\n", index, error.c_str());
                    return 1;
                }
                if (!prepare_view(index)) {
                    std::fprintf(stderr, "error: view %d: %s\n", index, error.c_str());
                    return 1;
                }
                progress::report(index + 1, samples, "camera");
            }
        }
        std::vector<float> pose_encoding;
        int dimension = 0;
        {
            const bool solved = camera.pose_encoding(images.data(), samples, shape.height, shape.width,
                                                     pose_encoding, dimension, error);
            camera.stop();
            report_free("vggt");
            if (!solved || dimension != 9) {
                std::fprintf(stderr, "error: camera: %s\n", error.c_str());
                return 1;
            }
        }
        images.clear();
        images.shrink_to_fit();
        std::vector<float> extrinsic, intrinsic, full_extrinsic;
        if (!vggt::decode(pose_encoding.data(), samples, height, width, extrinsic, intrinsic, error) ||
            !vggt::interpolate(extrinsic.data(), intrinsic.data(), sample_indices, frames,
                               full_extrinsic, full_intrinsic, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        camera_rt.assign(static_cast<size_t>(frames) * 16, 0.0f);
        for (int frame = 0; frame < frames; ++frame) {
            float* matrix = camera_rt.data() + static_cast<size_t>(frame) * 16;
            for (int index = 0; index < 16; ++index) matrix[index] = index % 5 == 0 ? 1.0f : 0.0f;
            std::memcpy(matrix, full_extrinsic.data() + static_cast<size_t>(frame) * 12,
                        12 * sizeof(float));
        }
        vggt::to_yup(camera_rt.data(), frames, yup);
    }
    // Refine Camera Rotation (upstream `mocap/camera_background.refine`): re-estimate the
    // track's *rotations* from the background the actors do not cover, before anything is
    // built against them. The camera centres and the intrinsics stay exactly as the solve
    // left them — that is the promise the pass makes, and the reason it is safe to run on a
    // take someone already looked at.
    // The project's own switch drives it too, so the option the page stores is no longer a
    // field nothing reads; `--refine-camera` stays for a one-off run on a take that never
    // had it set.
    bool refine_camera = flag(argc, argv, "--refine-camera");
    if (!refine_camera)
        if (const jsonlite::Value* options = state.find("flow_options"))
            if (const jsonlite::Value* toggle = options->find("background"))
                if (toggle->is_bool()) refine_camera = toggle->boolean();
    if (refine_camera) {
        camera_refine::RefineInput request;
        request.width = 960;
        request.height = std::max(
            1, static_cast<int>(std::lround(960.0 * height / std::max(1, width))));
        request.frames = frames;
        request.fps = fps;
        request.source_width = width;
        const double preview = 960.0 / std::max(1, width);
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                request.intrinsics[static_cast<size_t>(row * 3 + column)] =
                    full_intrinsic[static_cast<size_t>(row * 3 + column)] *
                    (row < 2 ? preview : 1.0);
        request.rotations.resize(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame)
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    request.rotations[static_cast<size_t>(frame)]
                                     [static_cast<size_t>(row * 3 + column)] =
                        camera_rt[static_cast<size_t>(frame) * 16 +
                                  static_cast<size_t>(row * 4 + column)];
        if (const artifacts::Array* boxes = tracking.find("boxes")) {
            if (boxes->dtype == artifacts::Dtype::F32 &&
                boxes->count() >= static_cast<int64_t>(frames) * 4) {
                camera_refine::BoxTrack entry;
                entry.start = 0;
                for (int frame = 0; frame < frames; ++frame)
                    entry.boxes.push_back(
                        {boxes->f32()[static_cast<size_t>(frame) * 4],
                         boxes->f32()[static_cast<size_t>(frame) * 4 + 1],
                         boxes->f32()[static_cast<size_t>(frame) * 4 + 2],
                         boxes->f32()[static_cast<size_t>(frame) * 4 + 3]});
                request.boxes.push_back(std::move(entry));
            }
        }
        const auto preview_of = [&](int index, std::vector<uint8_t>& grey) {
            std::vector<uint8_t> pixels;
            if (!reader.read(index, 1, pixels, error)) return false;
            camera_refine::grey_preview(pixels, reader.width(), reader.height(), request.width,
                                        grey);
            return true;
        };
        std::vector<camera_refine::Mat3> refined;
        const camera_refine::RefineReport report =
            camera_refine::refine(request, preview_of, refined);
        if (report.accepted > 0 && refined.size() == static_cast<size_t>(frames)) {
            // `vggt::to_yup` right-multiplies by diag(1, -1, -1, 1) — it negates columns 1
            // and 2 — so the same correction applies on the left of the Y-up track as of the
            // camera's own. No conjugation, and no second estimation to drift from this one.
            const auto multiply = [](const camera_refine::Mat3& first,
                                     const camera_refine::Mat3& second) {
                camera_refine::Mat3 out{};
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double sum = 0.0;
                        for (int step = 0; step < 3; ++step)
                            sum += first[static_cast<size_t>(row * 3 + step)] *
                                   second[static_cast<size_t>(step * 3 + column)];
                        out[static_cast<size_t>(row * 3 + column)] = sum;
                    }
                return out;
            };
            for (int frame = 0; frame < frames; ++frame) {
                camera_refine::Mat3 before{};
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        before[static_cast<size_t>(row * 3 + column)] =
                            camera_rt[static_cast<size_t>(frame) * 16 +
                                      static_cast<size_t>(row * 4 + column)];
                camera_refine::Mat3 inverse{};
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        inverse[static_cast<size_t>(row * 3 + column)] =
                            before[static_cast<size_t>(column * 3 + row)];
                const camera_refine::Mat3 correction =
                    multiply(refined[static_cast<size_t>(frame)], inverse);
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        camera_rt[static_cast<size_t>(frame) * 16 +
                                  static_cast<size_t>(row * 4 + column)] =
                            static_cast<float>(refined[static_cast<size_t>(frame)]
                                                       [static_cast<size_t>(row * 3 + column)]);
                camera_refine::Mat3 lifted{};
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        lifted[static_cast<size_t>(row * 3 + column)] =
                            yup[static_cast<size_t>(frame) * 16 +
                                static_cast<size_t>(row * 4 + column)];
                const camera_refine::Mat3 applied = multiply(correction, lifted);
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        yup[static_cast<size_t>(frame) * 16 +
                            static_cast<size_t>(row * 4 + column)] =
                            static_cast<float>(applied[static_cast<size_t>(row * 3 + column)]);
            }
        }
        char message[256];
        std::snprintf(message, sizeof(message),
                      "refine camera: %d samples, %d accepted, held-out %.3f -> %.3f px, "
                      "correction %.3f deg, %s",
                      report.samples, report.accepted, report.before_px, report.after_px,
                      report.correction_degrees, report.reason.c_str());
        std::puts(message);
    }

    {
        artifacts::Archive camera_file;
        const auto add = [&camera_file](const char* name, const std::vector<float>& values,
                                        std::vector<int64_t> size) {
            artifacts::Array array = artifacts::Array::make_f32(name, std::move(size));
            std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
            camera_file.add(std::move(array));
        };
        add("camera_RT", camera_rt, {frames, 4, 4});
        add("RT", camera_rt, {frames, 4, 4});
        add("RT_vggt", camera_rt, {frames, 4, 4});
        add("camera_RT_yup", yup, {frames, 4, 4});
        add("K", full_intrinsic, {frames, 3, 3});
        // The two fields the reference's reader validates before it hands a focal to
        // the features; written here so both implementations check the same things.
        camera_file.add(artifacts::Array::make_text("k_space", "original_frame"));
        {
            artifacts::Array size = artifacts::Array::make_i64("image_size_hw", {2});
            const int64_t resolution[2] = {height, width};
            std::memcpy(size.bytes.data(), resolution, sizeof(resolution));
            camera_file.add(std::move(size));
        }
        if (!artifacts::save_npz((output / "flow_camera.npz").generic_string(), camera_file,
                                 error)) {
            std::fprintf(stderr, "error: write camera: %s\n", error.c_str());
            return 1;
        }
    }
    if (!camera_from.empty()) {
        std::puts("camera: using the scene camera; VGGT skipped");
    } else if (requested_interval != -1) {
        char message[96];
        std::snprintf(message, sizeof(message), "camera: %d views solved in %.1fs",
                      samples, elapsed(started));
        std::puts(message);
    } else {
        std::puts("camera: locked static camera; VGGT skipped");
    }
    if (flag(argc, argv, "--camera-only")) return 0;

    // -- tokens ------------------------------------------------------------
    started = clock();
    if (!sam_started) {
        if (!sam.start(root, gpu, error, vram::layout_name(plan.sam_layout))) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        sam_started = true;
    }
    // A locked camera has nothing solved to feed; every other mode uses the median of
    // the camera track, which is what the reference passes to both the token stage and
    // the placement fit. A focal derived from the image size only matches a synthetic
    // view, so it is no longer the fallback for a solved camera.
    float intrinsic_values[9] = {0.0f, 0.0f, static_cast<float>(width) / 2.0f,
                                 0.0f, 0.0f, static_cast<float>(height) / 2.0f,
                                 0.0f, 0.0f, 1.0f};
    if (camera_from.empty() && requested_interval == -1) {
        const float focal = std::hypot(static_cast<float>(width), static_cast<float>(height));
        intrinsic_values[0] = focal;
        intrinsic_values[4] = focal;
    } else if (!feature_intrinsics(full_intrinsic, frames, intrinsic_values, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (intrinsic_values[0] != std::hypot(static_cast<float>(width), static_cast<float>(height))) {
        char note[160];
        std::snprintf(note, sizeof(note),
                      "camera: features and placement use the solved intrinsics "
                      "(fx %.1f, fy %.1f, cx %.1f, cy %.1f)",
                      intrinsic_values[0], intrinsic_values[4], intrinsic_values[2],
                      intrinsic_values[5]);
        std::puts(note);
    }
    std::vector<float> tokens(static_cast<size_t>(frames) * services::Sam::kTokenDim, 0.0f);
    // The SAM stage also proposes one box per hand; the HaMeR refinement pass
    // crops with them, so they are kept beside the project.
    std::vector<float> hand_boxes(static_cast<size_t>(frames) * 8, 0.0f);
    // Placement anchors: the pelvis in the original camera frame, from the head of
    // the clip only, which is what the shared-scene fit reads.
    std::vector<float> anchors;
    {
        std::vector<float> result;
        // The decoder runs a few frames ahead, and each request goes out before the
        // previous response is read, so the service warps frame N while it is still
        // computing N-1 instead of idling between two GPU passes.
        video::FrameQueue decoded(reader, first, frames, reader.frame_bytes());
        auto store = [&](int frame, const std::vector<float>& row) {
            std::memcpy(tokens.data() + static_cast<size_t>(frame) * services::Sam::kTokenDim,
                        row.data(), services::Sam::kTokenDim * sizeof(float));
            std::memcpy(hand_boxes.data() + static_cast<size_t>(frame) * 8,
                        row.data() + services::Sam::kTokenDim + 3 + 6, 8 * sizeof(float));
            if (frame < placement::kAnchorFrames) {
                // Mean of the two hip joints, plus the camera translation that puts
                // them in metres in the original frame; the same anchor the
                // reference takes as its MHR70 pelvis.
                const float* camera_translation = row.data() + services::Sam::kTokenDim;
                const float* hips = camera_translation + 3;
                float pelvis[3];
                for (int axis = 0; axis < 3; ++axis)
                    pelvis[axis] = (hips[axis] + hips[3 + axis]) * 0.5f + camera_translation[axis];
                bool usable = pelvis[2] > static_cast<float>(placement::kMinimumDepth);
                for (int axis = 0; axis < 3; ++axis)
                    usable = usable && std::isfinite(pelvis[axis]);
                if (usable) {
                    anchors.push_back(static_cast<float>(frame));
                    for (int axis = 0; axis < 3; ++axis) anchors.push_back(pelvis[axis]);
                }
            }
            progress::report(frame + 1, frames, "tokens");
        };
        for (int frame = 0; frame < frames; ++frame) {
            const std::vector<uint8_t>* pixels = decoded.get(frame, error);
            if (pixels == nullptr) {
                std::fprintf(stderr, "error: frame %d: %s\n", frame, error.c_str());
                sam.stop();
                return 1;
            }
            if (std::isnan(boxes->f32()[static_cast<size_t>(frame) * 4])) {
                std::fprintf(stderr, "error: frame %d has no person box\n", frame);
                sam.stop();
                return 1;
            }
            // Hands are the expensive half of the feature pass and change slowly:
            // refine them every fourth frame plus the last, then interpolate, which
            // is what the reference does by default.
            const bool hands_frame = !hand_stride || (frame % 4) == 0 || frame + 1 == frames;
            if (!sam.submit(pixels->data(), width, height,
                            boxes->f32() + static_cast<size_t>(frame) * 4, intrinsic_values,
                            error, hands_frame)) {
                std::fprintf(stderr, "error: frame %d: %s\n", frame, error.c_str());
                sam.stop();
                return 1;
            }
            decoded.release(frame);
            if (frame == 0) continue;
            if (!sam.collect(result, error)) {
                std::fprintf(stderr, "error: frame %d: %s\n", frame - 1, error.c_str());
                sam.stop();
                return 1;
            }
            store(frame - 1, result);
        }
        if (frames > 0) {
            if (!sam.collect(result, error)) {
                std::fprintf(stderr, "error: frame %d: %s\n", frames - 1, error.c_str());
                sam.stop();
                return 1;
            }
            store(frames - 1, result);
        }
        sam.stop();
        report_free("sam");

        // Fill the hand feature block (and the hand boxes HaMeR reads) between the
        // frames that were refined, exactly as the reference's interpolate_hands does.
        std::vector<int> anchors;
        for (int frame = 0; frame < frames; ++frame)
            if (!hand_stride || (frame % 4) == 0 || frame + 1 == frames) anchors.push_back(frame);
        for (size_t index = 0; index + 1 < anchors.size(); ++index) {
            const int left = anchors[index];
            const int right = anchors[index + 1];
            const double span = static_cast<double>(right - left);
            for (int frame = left + 1; frame < right; ++frame) {
                const double weight = static_cast<double>(frame - left) / span;
                for (int channel = services::Sam::kTokenDim / 3;
                     channel < services::Sam::kTokenDim; ++channel) {
                    const size_t a = static_cast<size_t>(left) * services::Sam::kTokenDim + channel;
                    const size_t b = static_cast<size_t>(right) * services::Sam::kTokenDim + channel;
                    const size_t at = static_cast<size_t>(frame) * services::Sam::kTokenDim + channel;
                    tokens[at] = static_cast<float>(tokens[a] * (1.0 - weight) + tokens[b] * weight);
                }
                for (int value = 0; value < 8; ++value) {
                    const size_t a = static_cast<size_t>(left) * 8 + value;
                    const size_t b = static_cast<size_t>(right) * 8 + value;
                    const size_t at = static_cast<size_t>(frame) * 8 + value;
                    hand_boxes[at] =
                        static_cast<float>(hand_boxes[a] * (1.0 - weight) + hand_boxes[b] * weight);
                }
            }
        }
    }
    {
        artifacts::Array boxes_file = artifacts::Array::make_f32("hand_boxes", {frames, 2, 4});
        std::memcpy(boxes_file.bytes.data(), hand_boxes.data(),
                    hand_boxes.size() * sizeof(float));
        if (!artifacts::save_npy((output / "flow_hand_boxes.npy").generic_string(), boxes_file,
                                 error)) {
            std::fprintf(stderr, "error: write hand boxes: %s\n", error.c_str());
            return 1;
        }
    }
    {
        // The anchors and the original-frame intrinsics the placement fit reads.
        jsonlite::Value record = jsonlite::Value::object();
        jsonlite::Value rows = jsonlite::Value::array();
        for (size_t at = 0; at + 3 < anchors.size(); at += 4) {
            jsonlite::Value row = jsonlite::Value::array();
            for (int index = 0; index < 4; ++index)
                row.push(jsonlite::Value(static_cast<double>(anchors[at + index])));
            rows.push(std::move(row));
        }
        record.set("camera_pelvis", std::move(rows));
        jsonlite::Value intrinsic = jsonlite::Value::array();
        for (int row = 0; row < 3; ++row) {
            jsonlite::Value line = jsonlite::Value::array();
            for (int column = 0; column < 3; ++column)
                line.push(jsonlite::Value(static_cast<double>(intrinsic_values[row * 3 + column])));
            intrinsic.push(std::move(line));
        }
        record.set("intrinsics", std::move(intrinsic));
        record.set("method",
                   jsonlite::Value("Constant X/Z placement from SAM MHR70 pelvis; native "
                                   "FlowHMR height and motion retained"));
        std::string write_error;
        if (!project::atomic_json((output / "flow_placement.json").generic_string(), record,
                                  write_error)) {
            std::fprintf(stderr, "error: write placement anchors: %s\n", write_error.c_str());
            return 1;
        }
    }
    std::printf("tokens: %d frames in %.1fs\n", frames, elapsed(started));

    // -- denoise and decode -------------------------------------------------
    started = clock();
    for (int frame = 0; frame < frames; ++frame) {
        const float value = boxes->f32()[static_cast<size_t>(frame) * 4];
        if (std::isnan(value)) {
            std::fprintf(stderr, "error: frame %d has no person box\n", frame);
            return 1;
        }
    }
    // The denoiser conditions on rotation relative to the first frame.
    std::vector<float> relative(static_cast<size_t>(frames) * 9, 0.0f);
    for (int frame = 0; frame < frames; ++frame) {
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                double value = 0.0;
                for (int step = 0; step < 3; ++step)
                    value += camera_rt[static_cast<size_t>(frame) * 16 + row * 4 + step] *
                             camera_rt[column * 4 + step];  // frame 0 sits at offset 0
                relative[static_cast<size_t>(frame) * 9 + row * 3 + column] =
                    static_cast<float>(value);
            }
    }
    std::vector<float> latent(static_cast<size_t>(frames) * 491, 0.0f);
    {
        uint32_t state_word = 0x9E3779B9u;
        const auto next = [&state_word]() {
            state_word ^= state_word << 13;
            state_word ^= state_word >> 17;
            state_word ^= state_word << 5;
            return (state_word >> 8) * (1.0f / 16777216.0f);
        };
        for (size_t index = 0; index < latent.size(); index += 2) {
            const float first = std::max(next(), 1e-7f);
            const float second = next();
            const float radius = std::sqrt(-2.0f * std::log(first));
            const float angle = 6.28318530718f * second;
            latent[index] = radius * std::cos(angle);
            if (index + 1 < latent.size()) latent[index + 1] = radius * std::sin(angle);
        }
    }
    std::vector<float> sampled;
    {
        services::Denoiser denoiser;
        if (!denoiser.start(root, gpu, steps, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        const bool ok = denoiser.sample(latent.data(), tokens.data(), relative.data(), frames,
                                        sampled, error);
        denoiser.stop();
        report_free("denoise");
        if (!ok) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }

    artifacts::Archive statistics;
    if (!artifacts::load_any((fs::path(services::data_dir(root)) / "flow" /
                              "decode_stats.npz").generic_string(), statistics, error)) {
        std::fprintf(stderr, "error: decode statistics: %s\n", error.c_str());
        return 1;
    }
    flow::Motion motion;
    if (!flow::decode(sampled.data(), frames, statistics, static_cast<float>(fps), motion,
                      error)) {
        std::fprintf(stderr, "error: decode: %s\n", error.c_str());
        return 1;
    }
    std::printf("flowhmr: %d frames denoised in %.1fs\n", frames, elapsed(started));

    artifacts::Archive result;
    const auto add = [&result](const char* name, const std::vector<float>& values,
                               std::vector<int64_t> size) {
        artifacts::Array array = artifacts::Array::make_f32(name, std::move(size));
        std::memcpy(array.bytes.data(), values.data(), values.size() * sizeof(float));
        result.add(std::move(array));
    };
    add("rot6d", motion.rot6d, {1, frames, 52, 6});
    add("shapes", motion.shapes, {1, 1, 16});
    add("trans", motion.trans, {1, frames, 3});
    add("root_rot6d", motion.root_rot6d, {1, frames, 6});
    add("body_rot6d", motion.body_rot6d, {1, frames, 51, 6});
    add("local_joints_positions", motion.local_joints_positions, {1, frames, 52, 3});
    add("foot_contacts", motion.foot_contacts, {1, frames, 4});
    add("smooth_root_pos", motion.smooth_root_pos, {1, frames, 3});
    add("pelvis_world", motion.pelvis_world, {1, frames, 3});
    if (!artifacts::save_npz((output / "flow_prediction.npz").generic_string(), result, error)) {
        std::fprintf(stderr, "error: write results: %s\n", error.c_str());
        return 1;
    }
    std::printf("wrote %s\n", (output / "flow_prediction.npz").generic_string().c_str());
    return 0;
}
