// Arm contact planning primitives.
//
// Mirrors `mocap/contact_arm_plan.py`: the batched alignment used inside the
// planner's prediction and the geometry-only reach gap that decides how much of
// a palm target is physically attainable with the bounded collar circle and
// elbow axis.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "palm_tracks.h"

namespace arm_plan {

// Batched shortest-arc alignment of `from[i]` onto `to[i]`, row-major 3x3 each.
// Antiparallel pairs fall back to the single-vector routine so the choice of axis
// stays deterministic.
void align_many(const std::vector<std::array<double, 3>>& from,
                const std::vector<std::array<double, 3>>& to, std::vector<double>& out);

// Distance gap (metres) between the requested palm target and what the bounded
// collar circle plus elbow axis can reach, per frame.
void reach_gap(const std::vector<std::array<double, 3>>& rest,
               const std::vector<std::array<double, 3>>& joints, const std::vector<double>& world,
               const std::vector<double>& local, int frames, int hand,
               const std::vector<std::array<double, 3>>& target,
               const std::vector<std::array<double, 3>>& sample, double collar_degrees,
               double elbow_degrees, std::vector<double>& out);

// One requested hand stance, in window-local frames plus its global interval.
struct Contact {
    int hand = 0;
    int start = 0;
    int end = 0;
    int stance = 0;
    int global_start = 0;
    int global_end = 0;
    std::array<double, 3> anchor{0.0, 0.0, 0.0};
    std::array<double, 3> anchor_end{0.0, 0.0, 0.0};
};

// Everything one bounded window's arm solve needs. `take_quats` calibrates the
// elbow branch over each whole stance; `phase_anchors` are the palm supports in
// take coordinates, indexed by stance.
struct SolveRequest {
    std::vector<std::array<double, 3>> rest;  // 22
    std::vector<float> roots;                 // frames * 3
    std::vector<float> quats;                 // frames * 22 * 4, w first (source == output)
    std::vector<float> take_quats;            // take_frames * 22 * 4
    std::vector<std::array<double, 3>> palm_offsets;  // 2
    palm_tracks::Tracks tracks;                       // palm supports, take frames
    std::array<std::vector<std::array<int, 2>>, 2> ranges;  // global intervals per hand
    double fps = 30.0;
    double strength = 1.0;
    int first = 0;  // window start inside the take
};

struct SolveReport {
    int hand = 0;
    int contacts = 0;
    bool bypassed = false;
    double cost_before = 0.0;
    double cost_after = 0.0;
    int iterations = 0;
    bool converged = false;
    double surface_contact_error_max = 0.0;
    int unresolved_full_contact_frames = 0;
    double selected_elbow_limit_deg = 0.0;
    bool bidirectional_collar = false;
    double collar_depression_max_deg = 0.0;
    double arm_swivel_max_deg = 0.0;
    double max_added_elbow_deg = 0.0;
    double shoulder_position_change_max_m = 0.0;
    double reach_gap_max_m = 0.0;
    double reach_gain_min = 1.0;
    int geometry_unreachable_frames = 0;
    int infeasible_requested_frames = 0;
    double reach_lower_bound_max_m = 0.0;
};

// Plans and solves both hands over the window. `quats` receives the source motion
// with the shoulder/elbow/wrist rotations replaced wherever a contact was asked
// for; `contacts` reports the solved stances.
bool solve(const SolveRequest& request, std::vector<float>& quats,
           std::vector<SolveReport>& reports, std::vector<Contact>& contacts,
           std::string& error);

}  // namespace arm_plan
