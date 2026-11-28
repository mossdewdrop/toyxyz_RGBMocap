#include "one_euro.h"

#include <algorithm>
#include <cmath>

namespace one_euro {

double alpha(double cutoff, double dt) {
    const double rate = 2.0 * 3.14159265358979323846 * cutoff * dt;
    return rate / (1.0 + rate);
}

Settings settings_for(const std::string& parameter) {
    // Lids and gaze move in tens of milliseconds; the jaw and the mouth corners in
    // hundreds; everything else is slow enough to filter hard.
    if (parameter == "blink_left" || parameter == "blink_right" ||
        parameter == "squint_left" || parameter == "squint_right" ||
        parameter == "gaze_x" || parameter == "gaze_y")
        return Settings{9.0, 3.2, 32.0};
    if (parameter == "jaw_open" || parameter == "jaw_side" || parameter == "jaw_forward" ||
        parameter == "mouth_corner_up_left" || parameter == "mouth_corner_up_right" ||
        parameter == "mouth_wide" || parameter == "lip_pucker" ||
        parameter == "lip_roll_upper" || parameter == "lip_roll_lower")
        return Settings{4.5, 1.8, 24.0};
    return Settings{2.4, 0.9, 16.0};
}

double Filter::update(double value, double dt) {
    if (!started_ || !(dt > 0.0) || dt > 0.25) {
        started_ = true;
        raw_ = value;
        value_ = value;
        derivative_ = 0.0;
        return value_;
    }
    const double slope = (value - raw_) / dt;
    derivative_ += alpha(1.0, dt) * (slope - derivative_);
    const double cutoff =
        std::min(settings_.max_cutoff, settings_.min_cutoff + settings_.beta *
                                                              std::fabs(derivative_));
    value_ += alpha(cutoff, dt) * (value - value_);
    raw_ = value;
    return value_;
}

}  // namespace one_euro
