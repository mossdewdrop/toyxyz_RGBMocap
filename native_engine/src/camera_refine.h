// Background rotation refinement for the camera track.
//
// Port of `mocap/camera_background.py: fit_rotation` — the estimator behind upstream's
// "Refine Camera Rotation". The display camera a take carries can be a degree or two off;
// this re-estimates the *rotation* from the background the actors do not cover, keeping
// the camera centres where the solve put them. The whole point of the reference's design is
// that it must not be trusted: the fit is made on half the matches and accepted only on the
// other half, with the acceptance thresholds below. A rejected sample keeps the saved
// rotation — a refinement that can only improve on a held-out set is worth having.
#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>

namespace camera_refine {

using Mat3 = std::array<double, 9>;   // row-major

struct Fit {
    bool accepted = false;
    Mat3 rotation{};        // the fitted *absolute* frame (`delta * saved`), row-major
    std::string reason;
    int matches = 0;        // correspondences left after the homography consensus
    double before_px = 0.0; // median held-out error of the saved rotation
    double after_px = 0.0;  // median held-out error of the fitted rotation
    double p90_px = 0.0;
    double correction_degrees = 0.0;
};

// `a` and `b` are background pixels tracked from the reference frame to the sampled one.
// `k` is the 3x3 intrinsic matrix at the measurement size; `saved` is the rotation the
// track already holds, so the fit only has to explain the *change*. Accepts only when the
// held-out error falls to 0.8x the saved error and the correction stays within 2 degrees.
Fit fit_rotation(const std::vector<std::array<double, 2>>& a,
                 const std::vector<std::array<double, 2>>& b, const Mat3& k,
                 const Mat3& saved, int width, int height);

// The thresholds the acceptance uses, exposed so a check can assert them rather than
// hard-coding copies of the numbers.
inline constexpr int kMinimumMatches = 60;
inline constexpr int kMinimumCells = 6;
inline constexpr double kInlierPixels = 1.5;
inline constexpr double kAcceptCorrectionDegrees = 2.0;
inline constexpr double kAcceptAfterPixels = 2.5;
inline constexpr double kAcceptP90Pixels = 5.0;
inline constexpr double kAcceptImprovement = 0.8;
inline constexpr double kAcceptMarginPixels = 0.2;

// One take's tracked boxes, in the *source* clip's pixels: `x1, y1, x2, y2` per frame,
// starting at `start` on the take's own timeline.
struct BoxTrack {
    int start = 0;
    std::vector<std::array<double, 4>> boxes;
};

struct MaskSpec {
    int width = 0;         // measurement width (the bounded preview)
    int height = 0;
    int source_width = 0;  // the width the boxes were measured at
    int begin = 0;         // the exported take's first frame
};

// 255 where the background is visible and 0 over every tracked actor, for the corner
// detector to read. Every known actor is masked, not just the exported one — a background
// rotation estimated through somebody else's silhouette is not a background rotation.
// Padding is `max(10, 8% of the box width)` in measurement pixels, as the reference does.
std::vector<uint8_t> background_mask(const std::vector<BoxTrack>& tracks, int index,
                                     const MaskSpec& spec);

// Frames the rotation search samples: about five per second, capped so a long clip does not
// turn into a thousand refinements.
int sample_stride(double fps, int frames);

// BGR frame -> the measurement-size grey preview the search reads, with the ratio kept.
// Shared by the pipeline pass and its probe so the two cannot drift apart.
void grey_preview(const std::vector<uint8_t>& bgr, int source_width, int source_height,
                  int width, std::vector<uint8_t>& grey);

// The corners the search tracks, on the reference frame's grey image. 8-bit grey in,
// `(x, y)` pixels out, strongest first: the smallest eigenvalue of the 3x3 structure
// tensor (the reference's `goodFeaturesToTrack` default block size), a quality threshold
// relative to the best corner, a square exclusion of `minimum_distance` pixels, and only
// where `mask` is non-zero. At most `maximum` are returned.
std::vector<std::array<double, 2>> background_corners(const std::vector<uint8_t>& grey,
                                                      int width, int height,
                                                      const std::vector<uint8_t>& mask,
                                                      int maximum, double quality,
                                                      double minimum_distance);

inline constexpr int kMaximumCorners = 1200;
inline constexpr double kCornerQuality = 0.01;
inline constexpr double kCornerDistance = 10.0;

// Where the background corners went, and whether the round trip agrees well enough to
// believe it. `status` is 1 only when the forward and the backward track both stayed
// inside the frame, both converged, and the backward position came within
// `kRoundTripPixels` of where it started — the reference's keep rule, which is what stops a
// foreground passer-by or a repeated texture from being read as a camera rotation.
struct Flow {
    std::vector<std::array<double, 2>> to;
    std::vector<uint8_t> status;
};

Flow track(const std::vector<uint8_t>& first, const std::vector<uint8_t>& second, int width,
           int height, const std::vector<std::array<double, 2>>& points);

inline constexpr int kFlowWindow = 31;      // pixels, the reference's winSize
inline constexpr int kFlowLevels = 4;       // pyramid levels below the first
inline constexpr int kFlowIterations = 30;
inline constexpr double kFlowEpsilon = 0.01;  // sub-pixel convergence
inline constexpr double kRoundTripPixels = 1.0;

// The rotation vector of a rotation matrix — the inverse of the exponential the rest of this
// file builds, needed to interpolate corrections.
std::array<double, 3> rotation_vector(const Mat3& rotation);

// Spherical interpolation between two rotations, `fraction` in [0, 1]. The reference
// interpolates the per-sample corrections this way (scipy's `Slerp`), which is what keeps a
// correction from being applied as a linear blend of matrices.
Mat3 slerp(const Mat3& from, const Mat3& to, double fraction);

// What the whole pass found. `reason` is the reference's own sentence, so a project's log
// says why nothing was refined rather than leaving it to be guessed.
struct RefineReport {
    int samples = 0;       // frames the search looked at
    int accepted = 0;      // of those, how many passed the held-out test
    int matches = 0;       // tracked correspondences on the last sample
    double before_px = 0.0;  // median held-out error before, last sample
    double after_px = 0.0;
    double correction_degrees = 0.0;  // the last sample's correction
    std::string reason;
};

struct RefineInput {
    int width = 0;   // the bounded preview's size
    int height = 0;
    int frames = 0;
    double fps = 0.0;
    Mat3 intrinsics{};                 // scaled to the preview size
    std::vector<Mat3> rotations{};     // one per frame, the camera the take already carries
    std::vector<BoxTrack> boxes{};
    int begin = 0;
    int source_width = 0;              // the width the boxes were measured at
};

// The refinement itself. `frame(index, grey)` fills a `width * height` grey preview; it is a
// callback so the pipeline can decode lazily and a check can synthesise frames. `out` is the
// corrected rotation track: the one handed in, with a validated correction interpolated over
// it — untouched when nothing was accepted.
RefineReport refine(const RefineInput& input,
                    const std::function<bool(int, std::vector<uint8_t>&)>& frame,
                    std::vector<Mat3>& out);

}  // namespace camera_refine
