// One Euro filter for face parameters (Casiez et al., CHI 2012).
//
// MediaPipe's mesh is accurate but noisy frame to frame, and every face sink shows that
// noise directly: a jittering jaw or a lid that flickers looks broken in a way a
// slightly late one never does. One Euro is the standard answer because its cutoff
// follows the signal's own speed — slow parameters get smoothed hard, fast ones pass —
// and it is causal, so seeking or looping never changes a frame's value.
#pragma once

#include <string>
#include <vector>

namespace one_euro {

// min_cutoff smooths the quiet case, beta opens the cutoff as the parameter speeds up,
// and max_cutoff bounds how responsive it can become to a noisy derivative.
struct Settings {
    double min_cutoff = 2.4;
    double beta = 0.9;
    double max_cutoff = 16.0;
};

// The profile a named face parameter uses. The three groups are the design's: lids and
// gaze are fast and need the widest band, the jaw and mouth sit in the middle, and
// everything else is slow enough to take the tightest.
Settings settings_for(const std::string& parameter);

// `alpha` in the paper's form, shared with the reference's `mocap/pear/temporal_filter.py`.
double alpha(double cutoff, double dt);

// One scalar series. The first sample seeds the filter unchanged, so a take never
// starts with a ramp; a gap (dt <= 0 or dt > 0.25 s) reseeds instead of smearing across
// it.
class Filter {
public:
    explicit Filter(Settings settings) : settings_(settings) {}
    double update(double value, double dt);

private:
    Settings settings_;
    bool started_ = false;
    double raw_ = 0.0;
    double value_ = 0.0;
    double derivative_ = 0.0;
};

}  // namespace one_euro
