// Motion correction for one take, without Python in the loop.
//
// usage: correct_take --input take.npz --out solved.npz [--report report.npz]
//
// `take.npz` holds `rest` (22, 3), `roots` (T, 3), `quats` (T, 22, 4) wxyz,
// `probes` (T, 4, 3), `probabilities` (T, 4), `fps` and optionally `floor`,
// `preset` (text), `pelvis_offset`, `foot_lock`.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/correct.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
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

double scalar(const artifacts::Archive& input, const char* name, double fallback) {
    std::vector<double> values;
    read(input, name, values);
    return values.empty() ? fallback : values[0];
}

}  // namespace

int main(int argc, char** argv) {
    const std::string input_text = option(argc, argv, "--input");
    const std::string out_text = option(argc, argv, "--out");
    if (input_text.empty() || out_text.empty()) {
        std::fprintf(stderr, "usage: correct_take --input take.npz --out solved.npz\n");
        return 2;
    }
    std::string error;
    artifacts::Archive input;
    if (!artifacts::load_any(input_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<double> rest_values, root_values, quat_values, probe_values, probability_values;
    read(input, "rest", rest_values);
    read(input, "roots", root_values);
    read(input, "quats", quat_values);
    read(input, "probes", probe_values);
    read(input, "probabilities", probability_values);
    const int frames = static_cast<int>(root_values.size() / 3);
    if (rest_values.size() != 66 || frames <= 0 ||
        static_cast<int>(quat_values.size()) != frames * 88 ||
        static_cast<int>(probe_values.size()) != frames * 12 ||
        static_cast<int>(probability_values.size()) != frames * 4) {
        std::fprintf(stderr, "error: expected rest (22,3), roots (T,3), quats (T,22,4), "
                             "probes (T,4,3), probabilities (T,4)\n");
        return 1;
    }
    correct::Request request;
    request.rest.resize(22);
    for (size_t joint = 0; joint < 22; ++joint)
        request.rest[joint] = {rest_values[joint * 3], rest_values[joint * 3 + 1],
                               rest_values[joint * 3 + 2]};
    request.roots.assign(root_values.begin(), root_values.end());
    request.quats.assign(quat_values.begin(), quat_values.end());
    request.probes.resize(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame)
        for (int foot = 0; foot < 2; ++foot)
            for (int patch = 0; patch < 2; ++patch) {
                const size_t slot = static_cast<size_t>(frame) * 12 +
                                    static_cast<size_t>(foot * 2 + patch) * 3;
                request.probes[static_cast<size_t>(frame)][static_cast<size_t>(foot)]
                              [static_cast<size_t>(patch)] = {probe_values[slot],
                                                              probe_values[slot + 1],
                                                              probe_values[slot + 2]};
            }
    request.probabilities.assign(probability_values.begin(), probability_values.end());
    std::vector<double> plan_shift_values, plan_offset_values, plan_transition_values;
    read(input, "plan_shift", plan_shift_values);
    read(input, "plan_offsets", plan_offset_values);
    read(input, "plan_transition", plan_transition_values);
    if (static_cast<int>(plan_shift_values.size()) == frames * 3) {
        request.has_plan = true;
        request.plan_shift.resize(static_cast<size_t>(frames));
        request.plan_offsets.resize(static_cast<size_t>(frames));
        request.plan_transition.resize(static_cast<size_t>(frames));
        for (int frame = 0; frame < frames; ++frame) {
            request.plan_shift[static_cast<size_t>(frame)] = {
                plan_shift_values[static_cast<size_t>(frame) * 3],
                plan_shift_values[static_cast<size_t>(frame) * 3 + 1],
                plan_shift_values[static_cast<size_t>(frame) * 3 + 2]};
            for (int foot = 0; foot < 2; ++foot) {
                const size_t slot = (static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)) * 3;
                request.plan_offsets[static_cast<size_t>(frame)][static_cast<size_t>(foot)] = {
                    plan_offset_values[slot], plan_offset_values[slot + 1],
                    plan_offset_values[slot + 2]};
                request.plan_transition[static_cast<size_t>(frame)][static_cast<size_t>(foot)] =
                    plan_transition_values[static_cast<size_t>(frame) * 2 +
                                           static_cast<size_t>(foot)] != 0.0;
            }
        }
    }
    // User foot-lock timing, when the record carries it.
    std::vector<double> contact_count_values, contact_range_values;
    read(input, "contact_counts", contact_count_values);
    read(input, "contact_ranges", contact_range_values);
    if (contact_count_values.size() == 2) {
        request.has_ranges = true;
        size_t cursor = 0;
        for (size_t track = 0; track < 2; ++track) {
            const size_t count = static_cast<size_t>(contact_count_values[track]);
            for (size_t index = 0; index < count; ++index) {
                if (cursor * 2 + 1 >= contact_range_values.size()) {
                    std::fprintf(stderr, "error: contact_ranges layout is invalid\n");
                    return 1;
                }
                request.ranges[track].push_back({static_cast<int>(contact_range_values[cursor * 2]),
                                                 static_cast<int>(contact_range_values[cursor * 2 + 1])});
                ++cursor;
            }
        }
    }
    request.fps = scalar(input, "fps", 30.0);
    const std::vector<double> floor_values = [&] {
        std::vector<double> values;
        read(input, "floor", values);
        return values;
    }();
    request.options.has_floor = !floor_values.empty();
    request.options.floor = floor_values.empty() ? 0.0 : floor_values[0];
    request.options.pelvis_offset = scalar(input, "pelvis_offset", 0.0);
    request.options.foot_lock = scalar(input, "foot_lock", 1.0) != 0.0;
    request.options.flat = scalar(input, "flat", 1.0) != 0.0;
    request.options.hand_lock = scalar(input, "hand_lock", 0.0) != 0.0;
    std::vector<double> offset_values;
    read(input, "palm_offsets", offset_values);
    if (offset_values.size() == 6) {
        request.palm_offsets.resize(2);
        for (int hand = 0; hand < 2; ++hand)
            request.palm_offsets[static_cast<size_t>(hand)] = {
                offset_values[hand * 3], offset_values[hand * 3 + 1], offset_values[hand * 3 + 2]};
    }
    std::vector<double> hand_count_values, hand_range_values;
    read(input, "hand_counts", hand_count_values);
    read(input, "hand_ranges", hand_range_values);
    if (hand_count_values.size() == 2) {
        request.hand_manual = true;
        size_t cursor = 0;
        for (size_t track = 0; track < 2; ++track) {
            const size_t count = static_cast<size_t>(hand_count_values[track]);
            for (size_t index = 0; index < count; ++index) {
                if (cursor * 2 + 1 >= hand_range_values.size()) {
                    std::fprintf(stderr, "error: hand_ranges layout is invalid\n");
                    return 1;
                }
                request.hand_ranges[track].push_back(
                    {static_cast<int>(hand_range_values[cursor * 2]),
                     static_cast<int>(hand_range_values[cursor * 2 + 1])});
                ++cursor;
            }
        }
    }
    if (const artifacts::Array* preset = input.find("preset")) request.options.preset = preset->text();

    std::vector<float> roots, quats;
    correct::Report report;
    if (!correct::run(request, roots, quats, report, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf(
        "correct frames=%d contacts=%d segments=%d floor=%.5f y=%.5f xz=%.5f "
        "goal=%.5f transition=%.5f ankle=%.4f deg knee=%.3f/%.3f/%.3f deg\n",
        report.frames, report.contacts, report.segments, report.floor, report.max_root_y_offset,
        report.max_root_xz_offset, report.max_contact_goal_error,
        report.max_transition_goal_error, report.max_ankle_global_change,
        report.max_added_knee_off_axis, report.max_added_knee_rotation,
        report.max_corrected_knee_flex);
    if (request.options.hand_lock)
        std::printf("hands contacts=%d tiles=%d error=%.6f partial=%.6f limited=%d "
                    "speed=%.6f/%.6f wrist=%.6f\n",
                    report.hands.contacts, report.hands.tiles,
                    report.hands.full_lock_palm_error_max_m,
                    report.hands.partial_lock_palm_error_max_m, report.hands.limited_frames,
                    report.hands.palm_speed_before_p95_mps,
                    report.hands.palm_speed_after_p95_mps, report.hands.wrist_rotation_max_deg);
    if (!report.warning.empty()) std::printf("warning: %s\n", report.warning.c_str());

    artifacts::Archive archive;
    artifacts::Array root_array = artifacts::Array::make_f32("roots", {frames, 3});
    artifacts::Array quat_array = artifacts::Array::make_f32("quats", {frames, 22, 4});
    std::memcpy(root_array.bytes.data(), roots.data(), roots.size() * sizeof(float));
    std::memcpy(quat_array.bytes.data(), quats.data(), quats.size() * sizeof(float));
    archive.add(std::move(root_array));
    archive.add(std::move(quat_array));
    artifacts::Array shift_array = artifacts::Array::make_f64("shift", {frames, 3});
    artifacts::Array offset_array = artifacts::Array::make_f64("offsets", {frames, 2, 3});
    double* shift_data = reinterpret_cast<double*>(shift_array.bytes.data());
    double* offset_data = reinterpret_cast<double*>(offset_array.bytes.data());
    for (int frame = 0; frame < frames; ++frame) {
        for (int axis = 0; axis < 3; ++axis)
            shift_data[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                report.debug_shift[static_cast<size_t>(frame)][static_cast<size_t>(axis)];
        for (int foot = 0; foot < 2; ++foot)
            for (int axis = 0; axis < 3; ++axis)
                offset_data[(static_cast<size_t>(frame) * 2 + static_cast<size_t>(foot)) * 3 +
                            static_cast<size_t>(axis)] =
                    report.debug_offsets[static_cast<size_t>(frame)]
                                        [static_cast<size_t>(foot)][static_cast<size_t>(axis)];
    }
    archive.add(std::move(shift_array));
    archive.add(std::move(offset_array));
    artifacts::Array report_array = artifacts::Array::make_f64("report", {18});
    double* values = reinterpret_cast<double*>(report_array.bytes.data());
    const double numbers[18] = {
        static_cast<double>(report.frames),   static_cast<double>(report.contacts),
        static_cast<double>(report.segments), report.floor,
        report.max_root_y_offset,             report.max_root_xz_offset,
        report.max_contact_goal_error,        report.max_transition_goal_error,
        report.max_reach_pelvis_drop,         report.max_reach_pelvis_raise,
        report.max_pelvis_lift,               report.max_pelvis_lower,
        report.max_ankle_global_change,        report.max_added_knee_rotation,
        report.max_corrected_knee_flex,       static_cast<double>(report.transition_frames),
        static_cast<double>(report.airborne_frames),
        static_cast<double>(report.air_clearance_frames)};
    for (int index = 0; index < 18; ++index) values[index] = numbers[index];
    archive.add(std::move(report_array));
    if (!artifacts::save_npz(out_text, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    return 0;
}
