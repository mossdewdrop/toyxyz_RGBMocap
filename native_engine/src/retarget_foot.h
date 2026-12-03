// Foot contacts on the character: the leg half of the reference retargeter's
// contact solve (`mocap/retarget/solver.py`: `setup_targets`, `refine`,
// `root_plan`, `reachable_root_xz`, `two_bone`, `release_to_fk`,
// `free_clearance`, `polish_feet`), run after the rotation transfer.
//
// The transfer copies joint angles, so a character whose proportions differ from
// the source's slides, floats or sinks while the source's foot is planted. This
// pass pins the character's own sole where it stood at the middle of each stance
// (the plan's timing, the character's geometry), lets the hips move just enough
// for both legs to reach, and keeps the ankle's world rotation as the transfer
// produced it. Hands are not solved here.
//
// Everything is expressed on the 22-slot chain the transfer drives: `world[j]`
// is the rotation that carries joint j's rest offset, which is the reference's
// `world` and what a reader of the take calls the frame measured from rest.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace retarget_foot {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;   // row-major 3x3
constexpr int kJoints = 22;
extern const std::array<int, kJoints> kParents;
constexpr std::array<int, 4> kLegs{1, 2, 4, 5};   // hips, knees — the only joints rotated here

// One skinned foot: the vertices the ankle and toe carry, their weights, and the
// heel/toe patches the sole samples come from.
struct Foot {
    std::vector<Vec3> vertices;                   // rest positions, take space (Y up)
    std::vector<std::array<double, 2>> weights;   // (ankle, toe) per vertex; the rest stays put
    std::vector<int> heel;                        // indices into `vertices`
    std::vector<int> toe;
    bool valid = false;                           // both patches non-empty
};

struct Geometry {
    std::array<Foot, 2> feet;
    bool valid = false;
};

// A take on the slot chain.
struct Pose {
    int frames = 0;
    std::vector<Vec3> root;      // frames
    std::vector<Mat3> world;     // frames * 22
    std::vector<Vec3> points;    // frames * 22, filled by forward_kinematics()
};

// The source take the rotation transfer read: the knee pole priors, the flight
// test and the pose-aware root blend all reason about it.
struct Source {
    std::vector<Mat3> world;     // frames * 22, rest-relative
    std::vector<Vec3> points;    // frames * 22
    double floor = 0.0;          // the source world's floor
};

// One stance from the correction's plan: the timing is what is used, the anchor's
// height (above the source floor) is a multi-level stance's level.
struct Contact {
    int foot = 0;
    int start = 0;
    int end = 0;
    Vec3 anchor{0.0, 0.0, 0.0};
};

struct Settings {
    double fps = 30.0;
    double scale = 1.0;          // the transfer's leg-length ratio
    int first_frame = 0;         // frames before it (a T-pose prefix) are never touched
    bool debug = false;          // prints the plan and every iteration to stdout
};

struct Report {
    bool solved = false;
    std::string reason;                        // why not, when `solved` is false
    int segments = 0;
    int planted[2] = {0, 0};
    double floor = 0.0;                        // the take's floor, estimated
    // XZ speed of the weighted sole material across each planted edge, as
    // `correction::material_slip` measures it: metres per second, and per frame.
    double slide_before_mps[2] = {0.0, 0.0};
    double slide_after_mps[2] = {0.0, 0.0};
    double slide_before_cm[2] = {0.0, 0.0};
    double slide_after_cm[2] = {0.0, 0.0};
    // The largest move any ankle makes between two frames, planted or not: what a
    // snapping lock shows up as.
    double worst_step_before_cm = 0.0;
    double worst_step_after_cm = 0.0;
    double planted_direction_deg = 0.0;        // thigh/shin against the source, planted frames
    double root_shift_max_cm = 0.0;
    int unreachable[2] = {0, 0};
    int iterations = 0;
    double contact_error_max_mm = 0.0;
    double root_iterations = 0;
    double root_conflicting_frames = 0;
    double seconds = 0.0;
};

// Forward kinematics on the slot chain: a joint sits at its parent plus its rest
// offset carried by the parent's frame.
void forward_kinematics(Pose& pose, const std::vector<Vec3>& rest);

// Solves the foot contacts of `base` (the transferred take) and writes the result
// to `out`. Returns false only for a take it cannot describe (no usable slots);
// a take with nothing to do returns true with `Report::solved` false and a reason.
bool solve(const Pose& base, const std::vector<Vec3>& rest, const Geometry& geometry,
           const Source& source, const std::vector<Contact>& contacts, const Settings& settings,
           Pose& out, Report& report);

}  // namespace retarget_foot
