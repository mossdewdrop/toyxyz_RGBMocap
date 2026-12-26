// Per-frame refinement of the GMR estimate against the 729 GLR landmarks: a
// lightweight C++ counterpart of the GNM Prediction Fitter's single-image
// preset (Adam, warmup-cosine schedule, the same landmark reprojection term
// and expression / head-pose priors), without the JAX dependency.
//
// Model: identity is held at the GMR estimate; expression (383), joint
// rotations (4 x 3 axis-angle, camera space) and root translation (3) are
// optimised. The camera is the fitter's default: identity orientation at the
// origin, focal = max(image width, height), principal point at the image centre
// (see gnm::image_intrinsics). Observations are the GLR landmark pixel
// coordinates in image space with precision weights 0.5 / sigma^2 (GLR
// variances mapped back to image pixels), zeroed outside the image frame.
//
// Loss (matching build_face_loss defaults):
//   2.0 * sum(w * |proj - target|^2) / sum(w)
// + 0.05 * mean(expression^2)
// + 0.1 * mean(|rotation of joint 1 ('head')|^2).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gnm {

class Model;

struct RefineOptions {
    const Model* model = nullptr;
    std::vector<int32_t> landmark_indices;   // model vertex per landmark
    const float* targets = nullptr;          // count * 2 image pixels
    const float* weights = nullptr;          // count weights, or null for ones
    int count = 0;
    int image_width = 0;
    int image_height = 0;
    int steps = 0;                           // Adam iterations; 0 disables
    bool optimize_identity = false;          // also refine identity (single-image style)
    bool optimize_focal = false;             // also refine the focal length (video preset)
    double landmark_weight = 2.0;
    double expression_prior = 5e-2;
    double pose_prior = 1e-1;
    double identity_prior = 1e-3;
    // Sticky-lips anatomical term (reference StickyLipsLoss defaults).
    bool sticky_lips = true;
    double sticky_lips_weight = 1e-3;
    double sticky_lips_gap = 0.0015;
    // Eyeball contact / intersection terms (reference weights 1e5 each).
    bool eyeball_collision = true;
    double eyeball_contact_weight = 1e5;
    double eyeball_intersection_weight = 1e5;
    // Directory with the fitter vertex groups (eyelid_shrinkwrap, ...); the
    // eyeball and convex-hull terms stay off when empty.
    std::string vertex_groups_dir;
    // Teeth / tongue convex-hull intersection terms (reference weights 1e8 /
    // 1e5; the tests are loaded from convex_hull_tests.npz).
    bool convex_hull = true;
    double learning_rate_start = 1e-3;
    double learning_rate_peak = 3e-2;
    double learning_rate_end = 6e-4;
};

// Updates identity (identity_dim), expression (expression_dim), rotations
// (joints * 3), translation (3) and focal (1, pixels; may be null to use the
// default max(width, height)) in place; identity and focal change only when
// options.optimize_identity / options.optimize_focal are set. Returns false
// with `error` on inconsistent inputs.
bool refine_landmarks(const RefineOptions& options, double* identity, double* expression,
                      double* rotations, double* translation, double* focal,
                      std::string& error);

// Reference GNMPnPInitializer: rigid root pose (root joint rotation + camera-space
// translation) from the neutral (bind-pose) landmarks against the observed 2D
// landmarks, with the observed landmarks outside the image or with zero weight
// excluded (reference OutOfFrameWeightsProcessor / PnP bounds check) and an 8 px
// inlier threshold (cv2.solvePnPRansac defaults). Neutral keeps the identity,
// expression and the non-root joint rotations and zeroes the root rotation and
// translation. Updates rotations[0..2] and translation (GNM parameter convention:
// translation = t_cam + R * root_bind - root_bind). Returns false when fewer than
// 4 valid landmarks exist or the solve fails, leaving the inputs unchanged.
struct PnpOptions {
    const Model* model = nullptr;
    std::vector<int32_t> landmark_indices;   // model vertex per landmark
    const float* targets = nullptr;          // count * 2 image pixels
    const float* weights = nullptr;          // count weights, or null for ones
    int count = 0;
    int image_width = 0;
    int image_height = 0;
    double focal = 0.0;                      // <= 0 uses max(width, height)
    const float* identity = nullptr;         // identity_dim
    const float* expression = nullptr;       // expression_dim
    float* rotations = nullptr;              // joints * 3 (root rotation updated)
    float* translation = nullptr;            // 3 (updated)
    bool optimize_rotation = true;
    bool optimize_translation = true;
};
bool refine_pose_pnp(const PnpOptions& options, std::string& error);

// Video-preset temporal fitting: sequential overlapping chunks of frames are
// jointly optimized (per-frame expression, rotations and translation; identity
// and focal frozen) with the reference temporal smoothness terms enabled:
//   - pose_temporal (rotation matrices, order 1, weight 1.0; joint weights:
//     eyes 0.1, jaw 1.0, other joints 10.0),
//   - translation_temporal (translation, order 1, weight 1e4),
//   - temporal vertex velocity (order 1) and acceleration (order 2) on the
//     bind-pose expression vertices, weight 5e4 each, evaluated through the
//     precomputed expression Gram matrix (B^T B) so the vertex dimension never
//     appears explicitly,
// plus the single-frame loss of refine_landmarks for every frame (landmark
// reprojection with its precision weights, expression / head-pose priors and
// the anatomical terms when the vertex group directory is given).
// Chunks follow the reference ChunkSampler: chunk_size frames, stride
// chunk_size - overlap, the last chunk clamped, and chunks after the first
// freezing the frames before start + overlap. Only runs of valid frames are
// optimized; invalid frames are left untouched.
struct TemporalOptions {
    const Model* model = nullptr;
    std::vector<int32_t> landmark_indices;    // 729 GLR landmarks
    const float* targets = nullptr;           // frames * count * 2 image pixels
    const float* weights = nullptr;           // frames * count, or null for ones
    const uint8_t* valid = nullptr;           // frames, or null for all valid
    int count = 0;
    int frames = 0;
    int image_width = 0;
    int image_height = 0;
    double focal = 0.0;                       // <= 0 uses max(width, height)
    const double* identity = nullptr;         // identity_dim, shared and frozen
    double* expression = nullptr;             // frames * expression_dim (in/out)
    double* rotations = nullptr;              // frames * joints * 3 (in/out)
    double* translation = nullptr;            // frames * 3 (in/out)
    const double* expression_gram = nullptr;  // E * E row-major B^T B
    int expression_components = 0;            // V * 3
    int chunk_size = 65;
    int overlap = 1;
    int steps_per_chunk = 2000;
    double landmark_weight = 2.0;
    double expression_prior = 5e-2;
    double pose_prior = 1e-1;
    double pose_temporal_weight = 1.0;
    double translation_temporal_weight = 1e4;
    double vertex_temporal_weight = 5e4;
    bool anatomical = true;
    std::string vertex_groups_dir;
    int threads = 0;                          // 0 = hardware concurrency (cap 16)
    // Optional: written at the start of the first chunk with the weighted
    // temporal losses [pose, translation, vertex velocity, vertex acceleration].
    double* reported_temporal_terms = nullptr;
};
bool refine_temporal(const TemporalOptions& options, std::string& error);

// Video-preset calibration stage: jointly optimizes the shared identity and
// the per-frame expression / rotations / translation of up to 100 uniformly
// sampled keyframes (temporal terms disabled, expression prior weight 1.0 as
// in the reference calibration stage, focal fixed). The refined identity is
// written back and is then used for every frame; only the keyframes' frame
// parameters change.
struct CalibrationOptions {
    const Model* model = nullptr;
    std::vector<int32_t> landmark_indices;
    const float* targets = nullptr;           // frames * count * 2
    const float* weights = nullptr;           // frames * count, or null
    const uint8_t* valid = nullptr;           // frames, or null for all valid
    int count = 0;
    int frames = 0;
    int image_width = 0;
    int image_height = 0;
    double focal = 0.0;                       // <= 0 uses max(width, height)
    double* identity = nullptr;               // identity_dim (in/out, shared)
    double* expression = nullptr;             // frames * expression_dim (in/out)
    double* rotations = nullptr;              // frames * joints * 3 (in/out)
    double* translation = nullptr;            // frames * 3 (in/out)
    int max_frames = 100;                     // keyframes sampled uniformly
    int steps = 2000;
    double landmark_weight = 2.0;
    double expression_prior = 1.0;
    double pose_prior = 1e-1;
    double identity_prior = 1e-3;
    bool anatomical = true;
    std::string vertex_groups_dir;
    int threads = 0;
};
bool refine_calibration(const CalibrationOptions& options, std::string& error);

}  // namespace gnm
