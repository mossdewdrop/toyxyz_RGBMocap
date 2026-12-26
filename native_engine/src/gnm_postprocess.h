// The GNM OpenXR reference post-processors for the 68 expression channels:
// SelectiveSmoothing (JAW_DROP / TONGUE_OUT), Tongue (tongue-out median over
// 9 frames + jaw/lip interaction rules) and EyeWink (full closure between two
// eyelid thresholds). Stateful across frames, mirroring the Python
// `animation_signal_postprocessor` module one call per frame.
// Indices refer to gnm_openxr::names().
#pragma once

#include <array>
#include <cstdint>
#include <deque>

namespace gnm_post {

using Frame = std::array<float, 68>;

class SelectiveSmoothing {
public:
    void apply(Frame& frame);
    void reset() { has_previous_ = false; }

private:
    Frame previous_{};
    bool has_previous_ = false;
};

class Tongue {
public:
    void apply(Frame& frame);
    void reset() { history_.clear(); }

private:
    std::deque<float> history_;   // last 9 TONGUE_OUT values
};

class EyeWink {
public:
    explicit EyeWink(double close_threshold = 0.80, double start_closing = 0.70)
        : close_threshold_(close_threshold), start_closing_(start_closing) {}
    void apply(Frame& frame);

private:
    double close_threshold_;
    double start_closing_;
};

}  // namespace gnm_post
