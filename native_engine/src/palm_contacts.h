// Bounded palm-only contact trajectories over a whole take.
//
// Mirrors `mocap/palm_contact.py:apply`: detect the palm stances, then tile the
// take into 256-frame cores with a halo and hand each tile to the arm solve, so
// no window ever sees a partial stance or a truncated transition.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace palm_contacts {

struct Request {
    std::vector<std::array<double, 3>> rest;  // 22
    std::vector<float> source_roots;          // frames * 3
    std::vector<float> source_quats;          // frames * 22 * 4, w first
    std::vector<float> roots;                 // frames * 3, already corrected
    std::vector<float> quats;                 // frames * 22 * 4, in and out
    std::vector<std::array<double, 3>> offsets;  // 2 palm offsets
    double fps = 30.0;
    bool flat = true;
    double floor = 0.0;
    bool weak = false;
    double strength = 1.0;
    bool enabled = true;
    bool manual = false;
    std::array<std::vector<std::array<int, 2>>, 2> ranges;  // requested timing, if manual
};

// One registered palm stance, in take frames.
struct Segment {
    int hand = 0;
    int start = 0;
    int end = 0;
    std::array<double, 3> anchor{0.0, 0.0, 0.0};
};

struct Report {
    bool bypassed = false;
    int contacts = 0;
    int tiles = 0;
    std::string warning;
    double full_lock_palm_error_max_m = 0.0;
    double partial_lock_palm_error_max_m = 0.0;
    double palm_speed_before_p95_mps = 0.0;
    double palm_speed_after_p95_mps = 0.0;
    double wrist_rotation_max_deg = 0.0;
    int limited_frames = 0;
    std::vector<Segment> segments;
    std::array<std::vector<std::array<int, 2>>, 2> automatic;
};

// `quats` is read and rewritten in place, as the reference does.
bool run(Request& request, Report& report, std::string& error);

}  // namespace palm_contacts
