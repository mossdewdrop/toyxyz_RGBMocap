// Motion correction for one FlowHMR take, without Python in the loop.
//
// usage: correct_flow --model SMPLH.npz --prediction flow_prediction.npz
//                     --out corrected_initial.npz
//                     [--preset normal] [--mode flat] [--floor <height>]
//                     [--foot-lock 1] [--hand-lock 0] [--pelvis-offset 0]
//
// Mirrors the numeric core of `mocap/flow_correction.run`: the contact evidence
// is the regressed `foot_contacts` (clipped to [0, 1], not sigmoid logits), and
// only the trunk, foot and solved arm rotations are republished.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/correct.h"
#include "../src/mixamo.h"
#include "../src/smpl.h"
#include "../src/smpl_pose.h"
#include "../src/foot_records.h"
#include "../src/project.h"
#include "../src/json.h"
#include "../src/sole_geometry.h"

namespace {

constexpr int kJoints = 52;
constexpr int kBodyJoints = 22;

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

double value_at(const artifacts::Array* array, size_t index) {
    switch (array->dtype) {
        case artifacts::Dtype::F64:
            return array->f64()[index];
        case artifacts::Dtype::I64:
            return static_cast<double>(array->i64()[index]);
        case artifacts::Dtype::I32: {
            int32_t value = 0;
            std::memcpy(&value, array->bytes.data() + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
        case artifacts::Dtype::Bool:
            return array->u8()[index] != 0 ? 1.0 : 0.0;
        default:
            return array->f32()[index];
    }
}

void read(const artifacts::Archive& input, const char* name, std::vector<double>& out) {
    const artifacts::Array* array = input.find(name);
    if (array == nullptr) return;
    out.resize(static_cast<size_t>(array->count()));
    for (size_t index = 0; index < out.size(); ++index) out[index] = value_at(array, index);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_text = option(argc, argv, "--model");
    const std::string prediction_text = option(argc, argv, "--prediction");
    const std::string out_text = option(argc, argv, "--out");
    // An estimate reads the motion and answers with the floor; it writes nothing
    // but the number, so it needs no output motion.
    const bool estimate_floor = flag(argc, argv, "--estimate-floor");
    if (model_text.empty() || prediction_text.empty() || (out_text.empty() && !estimate_floor)) {
        std::fprintf(stderr, "usage: correct_flow --model <model.npz> --prediction "
                             "<flow_prediction.npz> --out <corrected_initial.npz>\n"
                             "       correct_flow --model <model.npz> --prediction "
                             "<motion.npz> --estimate-floor [--floor-out <json>]\n");
        return 2;
    }
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(prediction_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* rot6d = input.find("rot6d");
    const artifacts::Array* shapes = input.find("shapes");
    const artifacts::Array* trans = input.find("trans");
    const artifacts::Array* contacts = input.find("foot_contacts");
    if (rot6d == nullptr || shapes == nullptr || trans == nullptr || contacts == nullptr) {
        std::fprintf(stderr, "error: expected rot6d, shapes, trans and foot_contacts\n");
        return 1;
    }
    const int frames = static_cast<int>(trans->count() / 3);
    if (frames <= 0 || static_cast<int>(rot6d->count()) != frames * kJoints * 6 ||
        static_cast<int>(contacts->count()) != frames * 4 || shapes->count() != 16) {
        std::fprintf(stderr, "error: inconsistent prediction sizes\n");
        return 1;
    }

    std::vector<float> betas(16);
    for (int index = 0; index < 16; ++index) betas[static_cast<size_t>(index)] =
        static_cast<float>(value_at(shapes, static_cast<size_t>(index)));
    sole::Geometry geometry;
    if (!geometry.load(model_text, error) ||
        !geometry.prepare(betas.data(), 16, error, /*pose_blend=*/false)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const std::vector<std::array<double, 3>>& rest = geometry.rest();
    if (rest.size() < kBodyJoints) {
        std::fprintf(stderr, "error: the model has too few joints\n");
        return 1;
    }

    // Local rotations, projected to the nearest rotation exactly as the
    // reference's `proper_rotations` does before any long chain.
    std::vector<double> matrices(static_cast<size_t>(frames) * kJoints * 9, 0.0);
    smpl::rot6d_to_matrix(rot6d->f32(), frames * kJoints, matrices);
    std::vector<float> quats(static_cast<size_t>(frames) * kBodyJoints * 4, 0.0f);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < kBodyJoints; ++joint) {
            const size_t source =
                (static_cast<size_t>(frame) * kJoints + static_cast<size_t>(joint)) * 9;
            double proper[9];
            mixamo::orthonormalize(matrices.data() + source, proper);
            std::memcpy(matrices.data() + source, proper, sizeof(proper));
            double rotation[4];
            mixamo::quaternion(proper, rotation);
            const size_t slot =
                (static_cast<size_t>(frame) * kBodyJoints + static_cast<size_t>(joint)) * 4;
            for (int index = 0; index < 4; ++index)
                quats[slot + static_cast<size_t>(index)] = static_cast<float>(rotation[index]);
        }

    std::vector<float> roots(static_cast<size_t>(frames) * 3, 0.0f);
    for (int frame = 0; frame < frames; ++frame)
        for (int axis = 0; axis < 3; ++axis)
            roots[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] = static_cast<float>(
                value_at(trans, static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)) +
                rest[0][static_cast<size_t>(axis)]);

    std::vector<std::array<double, 3>> probes;
    geometry.sample(roots.data(), quats.data(), frames, probes);
    std::vector<double> probes_flat(static_cast<size_t>(frames) * 12, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int cell = 0; cell < 4; ++cell)
            for (int axis = 0; axis < 3; ++axis)
                probes_flat[static_cast<size_t>(frame) * 12 + static_cast<size_t>(cell) * 3 +
                            static_cast<size_t>(axis)] =
                    probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(cell)]
                          [static_cast<size_t>(axis)];

    correct::Request request;
    request.rest.assign(rest.begin(), rest.begin() + kBodyJoints);
    request.roots = roots;
    request.quats = quats;
    request.probes.resize(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot)
            for (int patch = 0; patch < 2; ++patch) {
                const size_t slot = static_cast<size_t>(frame) * 12 +
                                    static_cast<size_t>(foot * 2 + patch) * 3;
                request.probes[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                              [static_cast<size_t>(patch)] = {probes_flat[slot],
                                                              probes_flat[slot + 1],
                                                              probes_flat[slot + 2]};
            }
    // The regressed contacts are probabilities, clipped the same way.
    request.probabilities.resize(static_cast<size_t>(frames) * 4);
    for (size_t index = 0; index < request.probabilities.size(); ++index)
        request.probabilities[index] = std::min(1.0, std::max(0.0, value_at(contacts, index)));
    request.fps = 30.0;
    const std::string preset = option(argc, argv, "--preset");
    if (!preset.empty()) request.options.preset = preset;
    const std::string mode = option(argc, argv, "--mode");
    if (!mode.empty()) request.options.flat = mode == "flat";
    const std::string floor_text = option(argc, argv, "--floor");
    if (!floor_text.empty()) {
        request.options.has_floor = true;
        request.options.floor = std::stod(floor_text);
    }
    const std::string foot_lock = option(argc, argv, "--foot-lock");
    if (!foot_lock.empty()) request.options.foot_lock = foot_lock != "0";
    const std::string pelvis_text = option(argc, argv, "--pelvis-offset");
    if (!pelvis_text.empty()) {
        request.options.pelvis_offset = std::stod(pelvis_text);
        if (!std::isfinite(request.options.pelvis_offset) ||
            std::fabs(request.options.pelvis_offset) > 0.25) {
            std::fprintf(stderr, "error: pelvis offset must be within -0.25..0.25 m\n");
            return 2;
        }
    }
    const std::string hand_lock = option(argc, argv, "--hand-lock");
    request.options.hand_lock = !hand_lock.empty() && hand_lock != "0";
    if (request.options.hand_lock) geometry.palm_offsets(request.palm_offsets);

    // Saved foot/hand timing for this take, when the project has a record.
    const std::string project_text = option(argc, argv, "--project");
    if (!project_text.empty()) {
        // The contact gates are metres per second, so they run at the clip's own
        // frame rate; the reference reads it from the project manifest.
        jsonlite::Value manifest;
        bool manifest_found = false;
        std::string manifest_error;
        if (project::read_json((std::filesystem::path(project_text) / "project.json")
                                   .generic_string(),
                               manifest_found, manifest, manifest_error) &&
            manifest_found) {
            if (const jsonlite::Value* fps = manifest.find("fps"))
                if (fps->is_number() && fps->number() > 0.0) request.fps = fps->number();
        }
        foot_records::Context context;
        context.frames = frames;
        context.fps = request.fps;
        project::Stat receipt;
        if (project::file_stat(prediction_text, receipt)) {
            jsonlite::Value sources = jsonlite::Value::object();
            jsonlite::Value stamp = jsonlite::Value::array();
            stamp.push(jsonlite::Value(receipt.size));
            stamp.push(jsonlite::Value(receipt.modified));
            sources.set(std::filesystem::path(prediction_text).filename().string(),
                        std::move(stamp));
            context.sources = sources.dump();
        }
        std::vector<std::vector<std::array<int, 2>>> saved;
        std::string revision, warning;
        if (!foot_records::read_edit(project_text, "initial", context, saved, revision, warning,
                                     error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
        if (!saved.empty()) {
            request.has_ranges = true;
            request.ranges[0] = saved[0];
            if (saved.size() > 1) request.ranges[1] = saved[1];
            if (saved.size() > 3 && request.options.hand_lock) {
                request.hand_manual = true;
                request.hand_ranges[0] = saved[2];
                request.hand_ranges[1] = saved[3];
            }
        }
        if (!warning.empty()) std::printf("warning: %s\n", warning.c_str());
    }

    // `--estimate-floor` answers the scene's question about one actor: where does
    // this motion's ground sit? It mirrors `flow_floor.resolve` -- bounded windows
    // of the take, the sole height under every detected contact, and the fifth
    // percentile of those heights, so a few bad frames cannot move the plane. It
    // stops before the solve, so a scene can agree on one floor without touching
    // anybody's motion.
    const std::string floor_out = option(argc, argv, "--floor-out");
    if (estimate_floor) {
        correction::Preset settings;
        if (!correction::preset(request.options.preset, settings)) {
            std::fprintf(stderr, "error: correction: unknown preset\n");
            return 1;
        }
        const std::string budget_text = option(argc, argv, "--sample-budget");
        int budget = budget_text.empty() ? 512 : std::stoi(budget_text);
        if (budget < 1) budget = 1;
        // Adjacent windows keep the velocity gate meaningful; the total is bounded.
        std::vector<std::pair<int, int>> windows;
        if (frames <= budget) {
            windows.emplace_back(0, frames);
        } else {
            const int width = std::min(32, budget);
            const int count = std::max(1, budget / width);
            if (count == 1) {
                windows.emplace_back(0, width);
            } else {
                for (int index = 0; index < count; ++index) {
                    const int start = static_cast<int>(std::lround(
                        static_cast<double>(index) * static_cast<double>(frames - width) /
                        static_cast<double>(count - 1)));
                    windows.emplace_back(start, start + width);
                }
            }
        }
        std::vector<double> values;
        for (const auto& window : windows) {
            const int begin = window.first;
            const int span = window.second - window.first;
            if (span <= 0) continue;
            std::vector<std::array<double, 3>> probes(static_cast<size_t>(span) * 4);
            for (int frame = 0; frame < span; ++frame)
                for (int foot = 0; foot < 2; ++foot)
                    for (int patch = 0; patch < 2; ++patch)
                        probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2 +
                               static_cast<size_t>(patch)] =
                            request.probes[static_cast<size_t>(begin + frame)]
                                          [static_cast<size_t>(foot)][static_cast<size_t>(patch)];
            const std::vector<double> probabilities(
                request.probabilities.begin() + static_cast<size_t>(begin) * 4,
                request.probabilities.begin() + static_cast<size_t>(begin + span) * 4);
            correction::Plan plan;
            if (!correction::prepare(probes, probabilities, span, request.fps, settings,
                                     /*has_floor=*/false, 0.0, plan)) {
                std::fprintf(stderr, "error: correction: the contact plan rejected the input\n");
                return 1;
            }
            std::vector<char> active(static_cast<size_t>(span) * 2, 0);
            for (const correction::Segment& segment : plan.segments)
                for (int frame = segment.start; frame < segment.end; ++frame)
                    if (frame >= 0 && frame < span) active[static_cast<size_t>(frame) * 2 +
                                                          static_cast<size_t>(segment.foot)] = 1;
            for (int frame = 0; frame < span; ++frame)
                for (int foot = 0; foot < 2; ++foot) {
                    if (!active[static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)])
                        continue;
                    // The two sole patches of one foot; the lower one is on the ground.
                    const std::array<double, 3>& first_patch =
                        probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2];
                    const std::array<double, 3>& second_patch =
                        probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2 + 1];
                    values.push_back(std::min(first_patch[1], second_patch[1]));
                }
        }
        // An actor whose windows hold no contact has no estimate; the scene treats
        // that as "no samples", not as a failure, exactly as the reference does.
        double estimate = 0.0;
        bool has_estimate = false;
        if (!values.empty()) {
            std::sort(values.begin(), values.end());
            // `np.quantile(..., .05)` interpolates linearly between neighbours.
            const double position = 0.05 * static_cast<double>(values.size() - 1);
            const size_t lower = static_cast<size_t>(position);
            const double fraction = position - static_cast<double>(lower);
            estimate = lower + 1 < values.size()
                           ? values[lower] + (values[lower + 1] - values[lower]) * fraction
                           : values[lower];
            has_estimate = true;
            std::printf("floor_estimate: floor=%.6f samples=%d\n", estimate,
                        static_cast<int>(values.size()));
        } else {
            std::printf("floor_estimate: floor=none samples=0\n");
        }
        if (!floor_out.empty()) {
            jsonlite::Value record = jsonlite::Value::object();
            record.set("floor", has_estimate ? jsonlite::Value(estimate) : jsonlite::Value());
            record.set("frames", jsonlite::Value(int64_t{frames}));
            record.set("samples", jsonlite::Value(int64_t{static_cast<int64_t>(values.size())}));
            record.set("auto_floor", jsonlite::Value(true));
            if (!project::atomic_json(floor_out, record, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
        }
        return 0;
    }

    // An interrupted generation must never be previewed or exported: the marker is
    // written first and cleared only once the artifacts are on disk.
    const std::filesystem::path project_root = std::filesystem::path(out_text).parent_path();
    const std::string pending_path =
        (project_root / "corrected_initial_correct_pending.json").generic_string();
    {
        jsonlite::Value marker = jsonlite::Value::object();
        marker.set("stage", jsonlite::Value("correct"));
        if (!project::atomic_json(pending_path, marker, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }

    std::vector<float> out_roots, out_quats;
    correct::Report report;
    if (!correct::run(request, out_roots, out_quats, report, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    // How close the solved soles sit to their support level, before and after.
    std::vector<std::array<double, 3>> after_probes;
    geometry.sample(out_roots.data(), out_quats.data(), frames, after_probes);
    std::vector<int> active(static_cast<size_t>(frames) * 2, 0);
    std::vector<double> level(static_cast<size_t>(frames) * 2, report.floor);
    for (const correction::Segment& segment : report.contact_segments)
        for (int frame = segment.start; frame < segment.end; ++frame) {
            active[static_cast<size_t>(frame) * 2 + static_cast<size_t>(segment.foot)] = 1;
            if (!request.options.flat)
                level[static_cast<size_t>(frame) * 2 + static_cast<size_t>(segment.foot)] =
                    segment.anchor[1];
        }
    const auto sole_height = [&](const std::vector<std::array<double, 3>>& values) {
        double total = 0.0;
        int count = 0;
        for (int frame = 0; frame < frames; ++frame)
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot);
                if (!active[slot]) continue;
                const size_t base = static_cast<size_t>(frame) * 4 + static_cast<size_t>(foot) * 2;
                const double height = std::min(values[base][1], values[base + 1][1]);
                total += std::fabs(height - level[slot]);
                ++count;
            }
        return count == 0 ? 0.0 : total / static_cast<double>(count);
    };
    const double height_before = sole_height(probes);
    const double height_after = sole_height(after_probes);
    std::printf("correct_flow frames=%d contacts=%d segments=%d floor=%.5f y=%.5f xz=%.5f "
                "goal=%.5f ankle=%.4f deg hands=%d/%d\n",
                report.frames, report.contacts, report.segments, report.floor,
                report.max_root_y_offset, report.max_root_xz_offset,
                report.max_contact_goal_error, report.max_ankle_global_change,
                report.hands.contacts, report.hands.limited_frames);
    if (!report.warning.empty()) std::printf("warning: %s\n", report.warning.c_str());

    // Publish: the trunk always, the feet when contacts were solved, the arms
    // when hand contacts were solved.
    std::vector<float> published_rot6d(rot6d->f32(), rot6d->f32() + rot6d->count());
    std::vector<float> published_trans(static_cast<size_t>(frames) * 3, 0.0f);
    for (size_t index = 0; index < published_trans.size(); ++index)
        published_trans[index] = static_cast<float>(value_at(trans, index));
    const int trunk[6] = {1, 2, 4, 5, 7, 8};
    const int arms[8] = {13, 14, 16, 17, 18, 19, 20, 21};
    if (frames > 1) {
        std::vector<double> rotations(static_cast<size_t>(frames) * kBodyJoints * 9, 0.0);
        for (int frame = 0; frame < frames; ++frame)
            for (int joint = 0; joint < kBodyJoints; ++joint) {
                const size_t slot = (static_cast<size_t>(frame) * kBodyJoints +
                                     static_cast<size_t>(joint)) * 4;
                smpl_pose::rotation_of(out_quats[slot + 1], out_quats[slot + 2],
                                       out_quats[slot + 3], out_quats[slot],
                                       rotations.data() + (static_cast<size_t>(frame) * kBodyJoints +
                                                          static_cast<size_t>(joint)) * 9);
            }
        const auto publish = [&](int joint) {
            std::vector<double> frame_matrices(static_cast<size_t>(frames) * 9, 0.0);
            for (int frame = 0; frame < frames; ++frame) {
                const size_t source = (static_cast<size_t>(frame) * kBodyJoints +
                                       static_cast<size_t>(joint)) * 9;
                std::memcpy(frame_matrices.data() + static_cast<size_t>(frame) * 9,
                            rotations.data() + source, 9 * sizeof(double));
            }
            std::vector<float> encoded;
            smpl::matrix_to_rot6d(frame_matrices.data(), frames, encoded);
            for (int frame = 0; frame < frames; ++frame)
                for (int index = 0; index < 6; ++index)
                    published_rot6d[(static_cast<size_t>(frame) * kJoints +
                                     static_cast<size_t>(joint)) * 6 +
                                    static_cast<size_t>(index)] =
                        encoded[static_cast<size_t>(frame) * 6 + static_cast<size_t>(index)];
        };
        if (report.contacts)
            for (int joint : trunk) publish(joint);
        if (report.hands.contacts)
            for (int joint : arms) publish(joint);
        if (report.contacts)
            for (int frame = 0; frame < frames; ++frame)
                for (int axis = 0; axis < 3; ++axis)
                    published_trans[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                        static_cast<float>(out_roots[static_cast<size_t>(frame) * 3 +
                                                     static_cast<size_t>(axis)] -
                                           rest[0][static_cast<size_t>(axis)]);
    }

    artifacts::Archive result;
    artifacts::Array rot6d_array = artifacts::Array::make_f32("rot6d", {1, frames, kJoints, 6});
    std::memcpy(rot6d_array.bytes.data(), published_rot6d.data(),
                published_rot6d.size() * sizeof(float));
    result.add(std::move(rot6d_array));
    artifacts::Array trans_array = artifacts::Array::make_f32("trans", {1, frames, 3});
    std::memcpy(trans_array.bytes.data(), published_trans.data(),
                published_trans.size() * sizeof(float));
    result.add(std::move(trans_array));
    artifacts::Array shape_array = artifacts::Array::make_f32("shapes", {1, 1, 16});
    std::memcpy(shape_array.bytes.data(), betas.data(), betas.size() * sizeof(float));
    result.add(std::move(shape_array));
    artifacts::Array body_array =
        artifacts::Array::make_f32("body_rot6d", {1, frames, kJoints - 1, 6});
    std::memcpy(body_array.bytes.data(), published_rot6d.data() + 6,
                static_cast<size_t>(frames) * (kJoints - 1) * 6 * sizeof(float));
    result.add(std::move(body_array));
    artifacts::Array root_array = artifacts::Array::make_f32("root_rot6d", {1, frames, 6});
    float* root_data = reinterpret_cast<float*>(root_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame)
        for (int index = 0; index < 6; ++index)
            root_data[static_cast<size_t>(frame) * 6 + static_cast<size_t>(index)] =
                published_rot6d[static_cast<size_t>(frame) * kJoints * 6 +
                                static_cast<size_t>(index)];
    result.add(std::move(root_array));
    const int64_t count = static_cast<int64_t>(report.contact_segments.size());
    artifacts::Array segment_array = artifacts::Array::make_f64("segments", {count, 6});
    double* segment_data = reinterpret_cast<double*>(segment_array.bytes.data());
    for (size_t index = 0; index < report.contact_segments.size(); ++index) {
        double* row = segment_data + index * 6;
        row[0] = report.contact_segments[index].foot;
        row[1] = report.contact_segments[index].start;
        row[2] = report.contact_segments[index].end;
        for (int axis = 0; axis < 3; ++axis)
            row[3 + axis] = report.contact_segments[index].anchor[static_cast<size_t>(axis)];
    }
    result.add(std::move(segment_array));

    // The published diagnosis: sampled anchors and support weights, plus the
    // automatic stances and any handoff windows.
    const int sampled = std::min(frames, 4096);
    std::vector<int> indexes;
    for (int index = 0; index < sampled; ++index) {
        const int frame = (sampled <= 1)
                              ? 0
                              : static_cast<int>(static_cast<double>(frames - 1) * index /
                                                 static_cast<double>(sampled - 1));
        if (indexes.empty() || indexes.back() != frame) indexes.push_back(frame);
    }
    artifacts::Array anchor_frames =
        artifacts::Array::make_i64("anchor_frames", {static_cast<int64_t>(indexes.size())});
    int64_t* frame_data = reinterpret_cast<int64_t*>(anchor_frames.bytes.data());
    for (size_t index = 0; index < indexes.size(); ++index)
        frame_data[index] = indexes[index];
    result.add(std::move(anchor_frames));
    artifacts::Array trajectory =
        artifacts::Array::make_f32("anchor_trajectory",
                                   {static_cast<int64_t>(indexes.size()), 2, 3});
    float* trajectory_data = reinterpret_cast<float*>(trajectory.bytes.data());
    for (size_t index = 0; index < indexes.size(); ++index)
        for (int foot = 0; foot < 2; ++foot)
            for (int axis = 0; axis < 3; ++axis)
                trajectory_data[(index * 2 + static_cast<size_t>(foot)) * 3 +
                                static_cast<size_t>(axis)] = static_cast<float>(
                    report.debug_anchors[static_cast<size_t>(indexes[index])]
                                        [static_cast<size_t>(foot)][static_cast<size_t>(axis)]);
    result.add(std::move(trajectory));
    artifacts::Array weights =
        artifacts::Array::make_f32("support_weights",
                                   {static_cast<int64_t>(indexes.size()), 2});
    float* weight_data = reinterpret_cast<float*>(weights.bytes.data());
    for (size_t index = 0; index < indexes.size(); ++index)
        for (int foot = 0; foot < 2; ++foot)
            weight_data[index * 2 + static_cast<size_t>(foot)] = static_cast<float>(
                report.debug_weights[static_cast<size_t>(indexes[index])]
                                    [static_cast<size_t>(foot)]);
    result.add(std::move(weights));
    std::vector<std::array<int, 3>> handoffs;
    for (const correction::Segment& segment : report.contact_segments)
        if (segment.has_handoff)
            handoffs.push_back({segment.foot, segment.handoff[0], segment.handoff[1]});
    artifacts::Array handoff_array = artifacts::Array::make_i64(
        "handoffs", {static_cast<int64_t>(handoffs.size()), 3});
    int64_t* handoff_data = reinterpret_cast<int64_t*>(handoff_array.bytes.data());
    for (size_t index = 0; index < handoffs.size(); ++index)
        for (int column = 0; column < 3; ++column)
            handoff_data[index * 3 + static_cast<size_t>(column)] =
                handoffs[index][static_cast<size_t>(column)];
    result.add(std::move(handoff_array));
    std::vector<int64_t> automatic_flat;
    for (int foot = 0; foot < 2; ++foot)
        for (const std::array<int, 2>& run : report.automatic[static_cast<size_t>(foot)]) {
            automatic_flat.push_back(foot);
            automatic_flat.push_back(run[0]);
            automatic_flat.push_back(run[1]);
        }
    artifacts::Array automatic_array = artifacts::Array::make_i64(
        "automatic", {static_cast<int64_t>(automatic_flat.size() / 3), 3});
    std::memcpy(automatic_array.bytes.data(), automatic_flat.data(),
                automatic_flat.size() * sizeof(int64_t));
    result.add(std::move(automatic_array));
    artifacts::Array planner = artifacts::Array::make_i64("planner_version", {1});
    reinterpret_cast<int64_t*>(planner.bytes.data())[0] = 9;  // correction.VERSION
    result.add(std::move(planner));
    if (!artifacts::save_npz(out_text, result, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const std::string report_text = option(argc, argv, "--report");
    if (!report_text.empty()) {
        project::Stat source_receipt;
        const bool has_source = project::file_stat(prediction_text, source_receipt);
        project::Stat output_receipt;
        const bool has_output = project::file_stat(out_text, output_receipt);
        jsonlite::Value record = jsonlite::Value::object();
        record.set("version", jsonlite::Value(1));
        record.set("stage", jsonlite::Value("corrected_initial"));
        record.set("preset", jsonlite::Value(request.options.preset));
        record.set("mode", jsonlite::Value(request.options.flat ? "flat" : "multi_level"));
        record.set("frames", jsonlite::Value(report.frames));
        record.set("contacts", jsonlite::Value(report.contacts));
        record.set("segments", jsonlite::Value(report.segments));
        record.set("floor", jsonlite::Value(report.floor));
        record.set("auto_floor", jsonlite::Value(!request.options.has_floor));
        record.set("max_root_y_offset", jsonlite::Value(report.max_root_y_offset));
        record.set("max_root_xz_offset", jsonlite::Value(report.max_root_xz_offset));
        record.set("max_contact_goal_error", jsonlite::Value(report.max_contact_goal_error));
        record.set("max_ankle_global_change_deg",
                   jsonlite::Value(report.max_ankle_global_change));
        record.set("contact_sole_height_before_m", jsonlite::Value(height_before));
        record.set("contact_sole_height_after_m", jsonlite::Value(height_after));
        jsonlite::Value automatic = jsonlite::Value::array();
        for (int foot = 0; foot < 2; ++foot) {
            jsonlite::Value track = jsonlite::Value::array();
            for (const std::array<int, 2>& run : report.automatic[static_cast<size_t>(foot)]) {
                jsonlite::Value pair = jsonlite::Value::array();
                pair.push(jsonlite::Value(run[0]));
                pair.push(jsonlite::Value(run[1]));
                track.push(std::move(pair));
            }
            automatic.push(std::move(track));
        }
        record.set("automatic_ranges", std::move(automatic));
        jsonlite::Value hands = jsonlite::Value::object();
        hands.set("contacts", jsonlite::Value(report.hands.contacts));
        hands.set("tiles", jsonlite::Value(report.hands.tiles));
        hands.set("limited_frames", jsonlite::Value(report.hands.limited_frames));
        hands.set("palm_error_max_m",
                  jsonlite::Value(report.hands.full_lock_palm_error_max_m));
        hands.set("wrist_rotation_max_deg",
                  jsonlite::Value(report.hands.wrist_rotation_max_deg));
        record.set("hand_lock", std::move(hands));
        record.set("warning", jsonlite::Value(report.warning));
        if (has_source) {
            jsonlite::Value receipt = jsonlite::Value::array();
            receipt.push(jsonlite::Value(source_receipt.size));
            receipt.push(jsonlite::Value(source_receipt.modified));
            record.set("source", std::move(receipt));
        }
        if (has_output) {
            jsonlite::Value receipt = jsonlite::Value::array();
            receipt.push(jsonlite::Value(output_receipt.size));
            receipt.push(jsonlite::Value(output_receipt.modified));
            record.set("output", std::move(receipt));
        }
        if (!project::atomic_json(report_text, record, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    std::printf("wrote %s\n", out_text.c_str());
    std::error_code ignored;
    std::filesystem::remove(pending_path, ignored);
    const std::string probes_text = option(argc, argv, "--probes");
    if (!probes_text.empty()) {
        artifacts::Archive record;
        artifacts::Array probe_array = artifacts::Array::make_f64("probes", {frames, 4, 3});
        double* probe_data = reinterpret_cast<double*>(probe_array.bytes.data());
        for (int frame = 0; frame < frames; ++frame)
            for (int cell = 0; cell < 4; ++cell)
                for (int axis = 0; axis < 3; ++axis)
                    probe_data[(static_cast<size_t>(frame) * 4 + static_cast<size_t>(cell)) * 3 +
                               static_cast<size_t>(axis)] =
                        probes[static_cast<size_t>(frame) * 4 + static_cast<size_t>(cell)]
                              [static_cast<size_t>(axis)];
        record.add(std::move(probe_array));
        if (!artifacts::save_npz(probes_text, record, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    }
    return 0;
}
