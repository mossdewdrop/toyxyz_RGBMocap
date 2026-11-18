// Mixamo rig container and forward kinematics.
//
// The rig is 52 joints: the 22 body joints in source order followed by thirty
// finger joints. `rig['rest']` holds world positions in the bind pose, so a
// joint's offset is the difference to its parent.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace mixamo {

struct Rig {
    std::vector<std::string> names;
    std::vector<int> parents;
    std::vector<std::array<double, 3>> rest;   // world bind positions
    std::vector<std::array<double, 3>> ends;   // leaf offsets, one per joint
    int joints() const { return static_cast<int>(parents.size()); }
};

// The fixed part of the hierarchy: the body joints Mixamo expects, in source order.
const std::vector<std::string>& body_names();
const std::vector<int>& body_parents();

// Small vector helpers the retargeting uses everywhere.
std::array<double, 3> unit(const std::array<double, 3>& vector,
                           const std::array<double, 3>& fallback = {0.0, 1.0, 0.0});
std::array<double, 3> perpendicular(const std::array<double, 3>& vector,
                                    const std::array<double, 3>& direction,
                                    const std::array<double, 3>& fallback);

// Small vector and 3x3 helpers the retargeting uses everywhere. Matrices are
// row-major; `rotate` turns a vector and `rotate_transposed` turns it back.
double dot(const std::array<double, 3>& first, const std::array<double, 3>& second);
std::array<double, 3> cross(const std::array<double, 3>& first,
                            const std::array<double, 3>& second);
std::array<double, 3> add(const std::array<double, 3>& first,
                          const std::array<double, 3>& second);
std::array<double, 3> subtract(const std::array<double, 3>& first,
                               const std::array<double, 3>& second);
std::array<double, 3> scaled(const std::array<double, 3>& vector, double factor);
double length(const std::array<double, 3>& vector);
void multiply(const double* first, const double* second, double* out);
void transpose(const double* input, double* output);
std::array<double, 3> rotate(const double* matrix, const std::array<double, 3>& vector);
std::array<double, 3> rotate_transposed(const double* matrix,
                                         const std::array<double, 3>& vector);

// Shortest proper rotation taking `from` to `to`, row-major 3x3. Antiparallel
// inputs pick a deterministic axis instead of dividing by zero.
void align(const std::array<double, 3>& from, const std::array<double, 3>& to, double* matrix);

// Rotation quaternion (w, x, y, z) of a rotation matrix, normalised with w >= 0.
// The largest-component branch stays accurate at half a revolution.
void quaternion(const double* matrix, double* out);

// The matrix the reference decomposes: rotations are stored as quaternions, so
// every consumer sees a re-orthonormalised matrix rather than the raw product.
void orthonormalize(const double* matrix, double* out);

// Rotation matrix of a rotation vector (axis times angle), row-major 3x3.
void from_rotation_vector(const std::array<double, 3>& vector, double* matrix);

// Euler angles of a rotation matrix for one axis triple, mirroring the
// reference's `as_euler(seq)`: `first`/`middle`/`last` are axis indices (0=x,
// 1=y, 2=z), `extrinsic` selects the lowercase convention. `angles[1]` is the
// middle rotation; inside the gimbal band `angles[2]` is zero.
void euler_axes(const double* matrix, int first, int middle, int last, bool extrinsic,
                double* angles);

// Forward kinematics for one frame: `local` is joints * 9 (row-major 3x3), and
// `world` returns the same layout. The root rotation is the local rotation of
// joint 0, translated by `root_translation`.
void forward(const Rig& rig, const double* root_translation, const double* local,
             std::vector<double>& positions, std::vector<double>& world);

// The export change of basis: `out = basis[parent]^T * (local * basis[joint])`.
// It preserves the animated pose while moving each bone into its reference frame.
void local_frames(const std::vector<double>& local, const std::vector<double>& basis,
                  const std::vector<int>& parents, int frames, std::vector<double>& out);

// The export skeleton fitted to one actor's 22-joint source rest pose.
//
// `rest` carries the canonical T-pose (rounded spine, straight limbs, canonical
// finger lay-out) while every limb keeps the actor's own segment lengths.
// `alignment[j]` is the hinge frame that moves joint j's source offset into that
// limb's canonical frame. The reference implementation stores `rest` and `ends`
// as float32, so they are rounded here as well and widened back to double.
struct Skeleton {
    Rig rig;
    std::vector<double> alignment;   // 22 * 9, row-major
    double scale = 1.0;
};

// Fits `source_rest` (22 * 3 joint positions) to the Mixamo hierarchy.
// `source_joints` is optional and may be null: three SMPL-X finger joints per
// finger in anatomy ordering, which supply each actor's hand lengths and palm
// shape. Returns false when the rest pose is not finite or the finger indices
// fall outside `source_count`.
bool skeleton(const double* source_rest, const double* source_joints, int source_count,
              bool source_anchors, Skeleton& out);

// Builds the export rig for a source-animation take: the fitted skeleton from the
// 22 body joints, each actor's finger pivots from the full joint list, fingertip
// and head leaf ends from the registered surface, then the source-faithful rest.
// `joints` is the model's 52 rest joints, `vertices` its V surface points and
// `skin` the V x 52 skinning weights. `mapping` reports the source joint each
// target finger joint copies its world frame from.
bool target_rig(const double* source_rest, const double* joints, const double* vertices,
                const double* skin, int vertex_count, Skeleton& out,
                std::vector<int>& mapping);

// Rewrites the fitted rest into the source-faithful animation rig: the torso and
// every pivot take the registered source pose, the limbs are straightened again
// from those pivots, and the fingers follow their hand. `alignment` is re-derived
// exactly as the fit does, so the animation stage can restore each limb frame.
// Returns false on a zero-length registered limb.
bool source_rig(const Skeleton& fitted, const double* source_rest, Skeleton& out);

// Joint positions implied by world rotations alone, which is what the retarget
// stage needs before it has local rotations.
void points_from_world(const Rig& rig, const std::vector<std::array<double, 3>>& roots,
                       const std::vector<double>& world,
                       std::vector<std::array<double, 3>>& positions);

// One retargeted sequence: `local` and `absolute` are frames * joints * 9
// row-major, `points` frames * joints world positions.
struct Pose {
    std::vector<double> local;
    std::vector<double> absolute;
    std::vector<std::array<double, 3>> points;
};

// Moves an animation from the inferred skeleton's world rotations into the
// fitted rig: hinge frames are applied per limb root, the torso keeps the source
// pose relative to neutral, and the fingers inherit their hand. With `constrain`
// the knee/elbow planes are then solved by `constrain_hinges`; `anatomical_legs`
// and `anatomical_arms` keep the calibrated proximal poles instead of re-deriving
// a plane from the observed bend, and `landmarks` (may be null) are the observed
// positions that plane estimate uses.
bool from_source(const Rig& rig, const std::vector<double>& alignment,
                 const std::vector<double>& roots, const std::vector<double>& world, int frames,
                 bool constrain, Pose& out, const double* landmarks = nullptr,
                 bool anatomical_legs = false, bool anatomical_arms = false);

// Solves the knee/elbow planes of an already-retargeted sequence. `pose` holds
// the absolute rotations and joint positions on entry and the local rotations,
// solved absolute rotations and recomputed positions on exit. `landmarks` are
// optional per-frame observed positions (frames * 22 * 3) used to estimate the
// bend plane while the skeleton keeps its own geometry; `leg_poles`/`arm_poles`
// are the calibrated proximal poles (frames * 2 * 3). The pole carries state
// from frame to frame, so the sequence must be solved in order.
void constrain_hinges(const Rig& rig, const std::vector<double>& roots, int frames,
                      const double* landmarks, const double* leg_poles, const double* arm_poles,
                      bool preserve_arms, Pose& pose);

// Carries a pre-correction leg hinge through the thigh's swing, without roll.
// `reference` is frames * 2 * (hip-to-ankle direction, hinge normal) x 3 and
// `points` the frames * 52 joint positions; `out` gets frames * 2 * 3 normals.
void transport_leg_poles(const std::vector<double>& reference,
                         const std::vector<std::array<double, 3>>& points, int frames,
                         std::vector<double>& out);

}  // namespace mixamo
