#include "gnm_postprocess.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace gnm_post {
namespace {

// XR_ANDROID_face_tracking parameter indices, matching gnm_openxr::names().
constexpr int kEyesClosedL = 12;
constexpr int kEyesClosedR = 13;
constexpr int kJawDrop = 24;
constexpr int kLidTightenerL = 28;
constexpr int kLidTightenerR = 29;
constexpr int kLipsToward = 50;
constexpr int kTongueOut = 63;
constexpr int kTongueUp = 66;
constexpr int kTongueDown = 67;

void open_mouth_for_tongue(Frame& output, int expression_index, double min_jaw_drop,
                           double low_threshold, double high_threshold) {
    const double jaw = output[kJawDrop];
    const double tongue_out = output[kTongueOut];
    const double value = output[expression_index];
    if (jaw < min_jaw_drop && (tongue_out > low_threshold || value > low_threshold)) {
        double t = (std::max(value, tongue_out) - low_threshold) /
                   (high_threshold - low_threshold);
        t = std::clamp(t, 0.0, 1.0);
        output[kJawDrop] = static_cast<float>(std::max(jaw, t * min_jaw_drop + (1.0 - t) * jaw));
    }
}

void apply_tongue_rules(Frame& frame) {
    constexpr float kMaxTongueOutForLipsToward = 0.5f;
    constexpr float kMinJawForTongueOut = 0.3f;
    constexpr float kMinJawForTongueDown = 0.45f;
    constexpr float kMinJawForTongueUp = 0.55f;
    constexpr float kTongueDownLow = 0.15f;
    constexpr float kTongueDownHigh = 0.3f;
    constexpr float kTongueUpLow = 0.1f;
    constexpr float kTongueUpHigh = 0.25f;
    open_mouth_for_tongue(frame, kTongueDown, kMinJawForTongueDown, kTongueDownLow,
                          kTongueDownHigh);
    open_mouth_for_tongue(frame, kTongueUp, kMinJawForTongueUp, kTongueUpLow, kTongueUpHigh);
    const float current_tongue_out = frame[kTongueOut];
    const float current_jaw_drop = frame[kJawDrop];
    const float current_tongue_down = frame[kTongueDown];
    const float current_tongue_up = frame[kTongueUp];
    const float current_lips_toward = frame[kLipsToward];
    const float new_tongue_out =
        std::min(current_jaw_drop / kMinJawForTongueOut, current_tongue_out);
    const float new_tongue_down =
        std::min(current_tongue_down, new_tongue_out * new_tongue_out);
    const float new_tongue_up =
        std::min(current_tongue_up, new_tongue_out * new_tongue_out);
    const float new_lips_toward =
        std::min(current_lips_toward,
                 std::max(0.0f, 1.0f - new_tongue_out / kMaxTongueOutForLipsToward));
    frame[kTongueOut] = new_tongue_out;
    frame[kTongueDown] = new_tongue_down;
    frame[kTongueUp] = new_tongue_up;
    frame[kLipsToward] = new_lips_toward;
}

double interpolate_eye_close(double eye_closed, double lid_tightener, double close_threshold,
                             double start_closing) {
    const double eye_wink = std::min(1.0, eye_closed + lid_tightener * 0.5);
    if (eye_wink > close_threshold) return 1.0 - lid_tightener * 0.5;
    if (eye_wink > start_closing) {
        const double factor = (eye_wink - start_closing) / (close_threshold - start_closing);
        const double fully_closed = 1.0 - lid_tightener * 0.5;
        return eye_closed * (1.0 - factor) + fully_closed * factor;
    }
    return eye_closed;
}

}  // namespace

void SelectiveSmoothing::apply(Frame& frame) {
    if (!has_previous_) {
        previous_ = frame;
        has_previous_ = true;
        return;
    }
    constexpr int kIndices[2] = {kJawDrop, kTongueOut};
    constexpr double kMaxSmoothing = 0.8;
    constexpr double kMomentum = 0.75;
    for (const int index : kIndices) {
        const double curr = frame[index];
        const double prev = previous_[index];
        const double term1 = std::fabs(0.5 - curr);
        const double term2 = std::fabs(0.5 - prev);
        const double term3 = kMomentum * std::fabs(0.5 - (prev + curr) / 2.0);
        const double inner_max = std::max(term1, std::max(term2, term3));
        const double clamped = std::clamp(2.0 * inner_max, 0.0, 1.0);
        const double weight = (1.0 - clamped) * (1.0 - clamped);
        const double factor = weight * kMaxSmoothing;
        frame[index] = static_cast<float>(prev * factor + curr * (1.0 - factor));
    }
    previous_ = frame;
}

void Tongue::apply(Frame& frame) {
    history_.push_back(frame[kTongueOut]);
    while (history_.size() > 9) history_.pop_front();
    if (history_.size() >= 3) {
        std::vector<float> sorted(history_.begin(), history_.end());
        std::sort(sorted.begin(), sorted.end());
        const size_t middle = sorted.size() / 2;
        // statistics.median: even counts average the two middle values.
        frame[kTongueOut] = sorted.size() % 2 == 1
                                ? sorted[middle]
                                : 0.5f * (sorted[middle - 1] + sorted[middle]);
    }
    apply_tongue_rules(frame);
}

void EyeWink::apply(Frame& frame) {
    frame[kEyesClosedL] = static_cast<float>(interpolate_eye_close(
        frame[kEyesClosedL], frame[kLidTightenerL], close_threshold_, start_closing_));
    frame[kEyesClosedR] = static_cast<float>(interpolate_eye_close(
        frame[kEyesClosedR], frame[kLidTightenerR], close_threshold_, start_closing_));
}

}  // namespace gnm_post
