#include "gnm_openxr.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "face_arkit.h"
#include "face_params.h"

namespace gnm_openxr {
namespace {

const float kParamsBridge[24][68] = {
#include "gnm_openxr_params.inc"
};

constexpr double kPi = 3.14159265358979323846;

struct Source {
    const char* openxr;
    float weight;
};

struct ArkitMap {
    const char* arkit;
    Source sources[4];
};

// ARKit name -> the OpenXR channels that make it. Channels ARKit splits stay
// single; channels OpenXR splits merge by mean (equal weights summing to 1).
const ArkitMap kArkitTable[] = {
    {"browDown_L", {{"brow_lowerer_l", 1.0f}}},
    {"browDown_R", {{"brow_lowerer_r", 1.0f}}},
    {"browInnerUp", {{"inner_brow_raiser_l", 0.5f}, {"inner_brow_raiser_r", 0.5f}}},
    {"browOuterUp_L", {{"outer_brow_raiser_l", 1.0f}}},
    {"browOuterUp_R", {{"outer_brow_raiser_r", 1.0f}}},
    {"cheekPuff", {{"cheek_puff_l", 0.5f}, {"cheek_puff_r", 0.5f}}},
    {"cheekSquint_L", {{"cheek_raiser_l", 1.0f}}},
    {"cheekSquint_R", {{"cheek_raiser_r", 1.0f}}},
    {"eyeBlink_L", {{"eyes_closed_l", 1.0f}}},
    {"eyeBlink_R", {{"eyes_closed_r", 1.0f}}},
    {"eyeLookDown_L", {{"eyes_look_down_l", 1.0f}}},
    {"eyeLookDown_R", {{"eyes_look_down_r", 1.0f}}},
    {"eyeLookIn_L", {{"eyes_look_right_l", 1.0f}}},
    {"eyeLookIn_R", {{"eyes_look_left_r", 1.0f}}},
    {"eyeLookOut_L", {{"eyes_look_left_l", 1.0f}}},
    {"eyeLookOut_R", {{"eyes_look_right_r", 1.0f}}},
    {"eyeLookUp_L", {{"eyes_look_up_l", 1.0f}}},
    {"eyeLookUp_R", {{"eyes_look_up_r", 1.0f}}},
    {"eyeSquint_L", {{"lid_tightener_l", 1.0f}}},
    {"eyeSquint_R", {{"lid_tightener_r", 1.0f}}},
    {"eyeWide_L", {{"upper_lid_raiser_l", 1.0f}}},
    {"eyeWide_R", {{"upper_lid_raiser_r", 1.0f}}},
    {"jawForward", {{"jaw_thrust", 1.0f}}},
    {"jawLeft", {{"jaw_sideways_left", 1.0f}}},
    {"jawOpen", {{"jaw_drop", 1.0f}}},
    {"jawRight", {{"jaw_sideways_right", 1.0f}}},
    {"mouthClose", {{"lips_toward", 1.0f}}},
    {"mouthDimple_L", {{"dimpler_l", 1.0f}}},
    {"mouthDimple_R", {{"dimpler_r", 1.0f}}},
    {"mouthFrown_L", {{"lip_corner_depressor_l", 1.0f}}},
    {"mouthFrown_R", {{"lip_corner_depressor_r", 1.0f}}},
    {"mouthFunnel", {{"lip_funneler_lb", 0.25f}, {"lip_funneler_lt", 0.25f},
                     {"lip_funneler_rb", 0.25f}, {"lip_funneler_rt", 0.25f}}},
    {"mouthLeft", {{"mouth_left", 1.0f}}},
    {"mouthLowerDown_L", {{"lower_lip_depressor_l", 1.0f}}},
    {"mouthLowerDown_R", {{"lower_lip_depressor_r", 1.0f}}},
    {"mouthPress_L", {{"lip_pressor_l", 1.0f}}},
    {"mouthPress_R", {{"lip_pressor_r", 1.0f}}},
    {"mouthPucker", {{"lip_pucker_l", 0.5f}, {"lip_pucker_r", 0.5f}}},
    {"mouthRight", {{"mouth_right", 1.0f}}},
    {"mouthRollLower", {{"lip_suck_lb", 0.5f}, {"lip_suck_rb", 0.5f}}},
    {"mouthRollUpper", {{"lip_suck_lt", 0.5f}, {"lip_suck_rt", 0.5f}}},
    {"mouthShrugLower", {{"chin_raiser_b", 1.0f}}},
    {"mouthShrugUpper", {{"chin_raiser_t", 1.0f}}},
    {"mouthSmile_L", {{"lip_corner_puller_l", 1.0f}}},
    {"mouthSmile_R", {{"lip_corner_puller_r", 1.0f}}},
    {"mouthStretch_L", {{"lip_stretcher_l", 1.0f}}},
    {"mouthStretch_R", {{"lip_stretcher_r", 1.0f}}},
    {"mouthUpperUp_L", {{"upper_lip_raiser_l", 1.0f}}},
    {"mouthUpperUp_R", {{"upper_lip_raiser_r", 1.0f}}},
    {"noseSneer_L", {{"nose_wrinkler_l", 1.0f}}},
    {"noseSneer_R", {{"nose_wrinkler_r", 1.0f}}},
    {"tongueOut", {{"tongue_out", 1.0f}}},
};

void euler_xyz(const float* axis_angle, double& x, double& y, double& z) {
    const double a = axis_angle ? axis_angle[0] : 0.0;
    const double b = axis_angle ? axis_angle[1] : 0.0;
    const double c = axis_angle ? axis_angle[2] : 0.0;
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
    // scipy `Rotation.as_euler('xyz')`: extrinsic x, then y, then z, R = Rz Ry Rx.
    y = std::asin(std::max(-1.0, std::min(1.0, -r[6])));
    if (std::fabs(r[6]) < 0.999999) {
        x = std::atan2(r[7], r[8]);
        z = std::atan2(r[3], r[0]);
    } else {
        x = std::atan2(-r[5], r[4]);
        z = 0.0;
    }
}

double clamp01(double value) { return std::max(0.0, std::min(1.0, value)); }

void fill_eye(float* openxr, bool left, const float* rotation) {
    double ex, ey, ez;
    euler_xyz(rotation, ex, ey, ez);
    const double up_scale = 1.0 / (15.0 * kPi / 180.0);
    const double down_scale = 1.0 / (30.0 * kPi / 180.0);
    const double in_scale = 1.0 / (30.0 * kPi / 180.0);
    const double out_scale = 1.0 / (35.0 * kPi / 180.0);
    const double cutoff = 0.5;
    const char* side = left ? "_l" : "_r";
    const auto slot = [&](const std::string& stem) {
        return index_of(stem + side);
    };
    const int closed_index = slot("eyes_closed");
    const double closed = openxr[closed_index];
    const double damp =
        std::max(1.0 - std::max(closed - cutoff, 0.0) / (1.0 - cutoff), 0.0);
    const double look_down = clamp01(ex * down_scale * damp);
    openxr[slot("eyes_look_down")] = static_cast<float>(look_down);
    openxr[slot("eyes_look_up")] = static_cast<float>(clamp01(-ex * up_scale * damp));
    if (left) {
        openxr[slot("eyes_look_left")] = static_cast<float>(clamp01(ey * out_scale * damp));
        openxr[slot("eyes_look_right")] = static_cast<float>(clamp01(-ey * in_scale * damp));
    } else {
        openxr[slot("eyes_look_left")] = static_cast<float>(clamp01(ey * in_scale * damp));
        openxr[slot("eyes_look_right")] = static_cast<float>(clamp01(-ey * out_scale * damp));
    }
    openxr[closed_index] = static_cast<float>(std::max(closed - cutoff * look_down, 0.0));
}

}  // namespace

const std::vector<std::string>& names() {
    static const std::vector<std::string> list = {
        "brow_lowerer_l", "brow_lowerer_r", "cheek_puff_l", "cheek_puff_r",
        "cheek_raiser_l", "cheek_raiser_r", "cheek_suck_l", "cheek_suck_r",
        "chin_raiser_b", "chin_raiser_t", "dimpler_l", "dimpler_r",
        "eyes_closed_l", "eyes_closed_r",
        "eyes_look_down_l", "eyes_look_down_r",
        "eyes_look_left_l", "eyes_look_left_r",
        "eyes_look_right_l", "eyes_look_right_r",
        "eyes_look_up_l", "eyes_look_up_r",
        "inner_brow_raiser_l", "inner_brow_raiser_r",
        "jaw_drop", "jaw_sideways_left", "jaw_sideways_right", "jaw_thrust",
        "lid_tightener_l", "lid_tightener_r",
        "lip_corner_depressor_l", "lip_corner_depressor_r",
        "lip_corner_puller_l", "lip_corner_puller_r",
        "lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt",
        "lip_pressor_l", "lip_pressor_r", "lip_pucker_l", "lip_pucker_r",
        "lip_stretcher_l", "lip_stretcher_r",
        "lip_suck_lb", "lip_suck_lt", "lip_suck_rb", "lip_suck_rt",
        "lip_tightener_l", "lip_tightener_r", "lips_toward",
        "lower_lip_depressor_l", "lower_lip_depressor_r",
        "mouth_left", "mouth_right",
        "nose_wrinkler_l", "nose_wrinkler_r",
        "outer_brow_raiser_l", "outer_brow_raiser_r",
        "upper_lid_raiser_l", "upper_lid_raiser_r",
        "upper_lip_raiser_l", "upper_lip_raiser_r",
        "tongue_out", "tongue_left", "tongue_right", "tongue_up", "tongue_down",
    };
    return list;
}

int index_of(const std::string& name) {
    const std::vector<std::string>& list = names();
    for (size_t index = 0; index < list.size(); ++index)
        if (list[index] == name) return static_cast<int>(index);
    return -1;
}

const std::vector<ArkitEntry>& arkit_table() {
    static const std::vector<ArkitEntry> table = [] {
        std::vector<ArkitEntry> out;
        for (const ArkitMap& entry : kArkitTable) {
            ArkitEntry item;
            item.arkit = entry.arkit;
            for (const Source& source : entry.sources) {
                if (source.openxr == nullptr) break;
                item.sources.push_back({source.openxr, source.weight});
            }
            out.push_back(std::move(item));
        }
        return out;
    }();
    return table;
}

std::vector<float> to_arkit(const float* openxr) {
    static const std::vector<std::string>& canonical = face_arkit::canonical();
    std::vector<float> out(canonical.size(), 0.0f);
    for (size_t position = 0; position < canonical.size(); ++position) {
        for (const ArkitMap& row : kArkitTable) {
            if (std::strcmp(row.arkit, canonical[position].c_str()) != 0) continue;
            double value = 0.0;
            for (const Source& source : row.sources) {
                if (source.openxr == nullptr) continue;
                const int slot = index_of(source.openxr);
                if (slot >= 0) value += source.weight * openxr[slot];
            }
            out[position] = static_cast<float>(value);
            break;
        }
    }
    return out;
}

face::Params to_params(const float* openxr) {
    double values[24];
    for (int row = 0; row < 24; ++row) {
        double sum = 0.0;
        for (int column = 0; column < kCount; ++column)
            sum += static_cast<double>(kParamsBridge[row][column]) * openxr[column];
        values[row] = sum;
    }
    face::Params out;
    face::from_values(values, 24, out);
    return out;
}

void fill_eye_look(float* openxr, const float* left_rotation, const float* right_rotation) {
    fill_eye(openxr, true, left_rotation);
    fill_eye(openxr, false, right_rotation);
}

}  // namespace gnm_openxr
