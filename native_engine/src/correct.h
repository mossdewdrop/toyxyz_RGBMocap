// The motion-correction pipeline: contact plan -> reach limits -> pose plan ->
// anatomical leg solve, over bounded windows.
//
// Mirrors `mocap.correction.correct_arrays` (flat ground, automatic timing). The
// solver itself is `motion_correction`, which links the upstream Kimodo sources.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "correction.h"
#include "palm_contacts.h"

namespace correct {

// Two sole patches per foot, two feet per frame.
using SoleSamples = std::array<std::array<std::array<double, 3>, 2>, 2>;

struct Options {
    std::string preset = "normal";
    bool flat = true;       // mode == 'flat'
    bool foot_lock = true;  // false disables every automatic contact
    bool has_floor = false;
    double floor = 0.0;
    double pelvis_offset = 0.0;
    bool hand_lock = false;  // run the palm contact stage after the foot pass
};

struct Request {
    std::vector<std::array<double, 3>> rest;  // 22 joints
    std::vector<float> roots;                 // frames * 3
    std::vector<float> quats;                 // frames * 22 * 4, w first
    std::vector<SoleSamples> probes;          // frames, foot, patch
    std::vector<double> probabilities;        // frames * 4
    double fps = 30.0;
    Options options;
    // Optional precomputed plan; skips the pose planner so the assembly can
    // be checked against a reference plan.
    // Optional user foot-lock timing, which replaces the detected stances.
    bool has_ranges = false;
    std::array<std::vector<std::array<int, 2>>, 2> ranges;
    // Palm surface offsets and optional user timing for the hand stage.
    std::vector<std::array<double, 3>> palm_offsets;  // 2
    bool hand_manual = false;
    std::array<std::vector<std::array<int, 2>>, 2> hand_ranges;
    bool has_plan = false;
    std::vector<std::array<double, 3>> plan_shift;
    std::vector<std::array<std::array<double, 3>, 2>> plan_offsets;
    std::vector<std::array<bool, 2>> plan_transition;
};

struct Report {
    int frames = 0;
    int contacts = 0;         // contact cells
    int segments = 0;
    int transition_frames = 0;
    int airborne_frames = 0;
    double floor = 0.0;
    double max_root_y_offset = 0.0;
    double max_root_xz_offset = 0.0;
    double max_contact_goal_error = 0.0;
    double max_transition_goal_error = 0.0;
    double max_reach_pelvis_drop = 0.0;
    double max_reach_pelvis_raise = 0.0;
    double max_pelvis_lift = 0.0;
    double max_pelvis_lower = 0.0;
    double max_ankle_global_change = 0.0;  // degrees
    double max_added_knee_off_axis = 0.0;  // degrees
    double max_added_knee_rotation = 0.0;  // degrees
    double max_corrected_knee_flex = 0.0;  // degrees
    double max_transition_offset_speed = 0.0;
    int fast_transition_steps = 0;
    int air_clearance_frames = 0;
    double max_air_clearance_lift = 0.0;
    int swing_clearance_frames = 0;
    double max_swing_clearance_lift = 0.0;
    std::string warning;
    // The palm contact stage, filled only when `options.hand_lock` is set.
    palm_contacts::Report hands;
    // The solved foot stances, for the published contact record.
    std::vector<correction::Segment> contact_segments;
    // The detected stances before any user timing replaced them.
    std::array<std::vector<std::array<int, 2>>, 2> automatic;
    // The plan handed to the solver, for parity work.
    std::vector<std::array<double, 2>> debug_weights;
    std::vector<std::array<std::array<double, 3>, 2>> debug_anchors;
    std::vector<std::array<double, 3>> debug_shift;
    std::vector<std::array<std::array<double, 3>, 2>> debug_offsets;
    std::vector<std::array<bool, 2>> debug_transition;
};

// Corrects `request.roots`/`request.quats` into `roots`/`quats`. Contact goals,
// the anatomical solver and the root plan stay as the reference defines them.
bool run(const Request& request, std::vector<float>& roots, std::vector<float>& quats,
         Report& report, std::string& error);

}  // namespace correct
