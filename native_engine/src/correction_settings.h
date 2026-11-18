// Correction settings and foot-lock timing records.
//
// Mirrors `mocap/correction_settings.py` and the pure parts of
// `mocap/foot_contacts.py`: option validation and interval normalisation.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "correction.h"

namespace correction_settings {

struct Request {
    bool has_mode = false;
    std::string mode = "flat";
    bool has_preset = false;
    std::string preset = "normal";
    bool has_auto_floor = false;
    bool auto_floor = true;
    bool has_floor = false;
    double floor = 0.0;
    bool has_pelvis_offset = false;
    double pelvis_offset = 0.0;
    bool has_foot_lock = false;
    bool foot_lock = true;
    bool has_hand_lock = false;
    bool hand_lock = false;
};

struct Options {
    bool auto_floor = true;
    double floor = 0.0;
    std::string preset = "normal";
    double pelvis_offset = 0.0;
    std::string mode = "flat";
    bool foot_lock = true;
    bool hand_lock = false;
};

// Validates and fills in the defaults; unknown modes, unknown presets and
// out-of-range numbers are rejected exactly as the reference does.
bool options(const Request& request, Options& out, std::string& error);

}  // namespace correction_settings

namespace foot_contacts {

// Two foot or four foot/hand tracks. Pairs are sorted and overlapping or
// touching intervals are merged; anything outside [0, frames] is rejected.
bool normalize(const std::vector<std::vector<std::array<int, 2>>>& ranges, int frames,
               std::vector<std::vector<std::array<int, 2>>>& out, std::string& error);

// Stance intervals per foot, taken from contact segments.
void from_segments(const std::vector<correction::Segment>& segments,
                   std::vector<std::vector<std::array<int, 2>>>& out);

}  // namespace foot_contacts
