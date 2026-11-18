#include "correction_settings.h"

#include <algorithm>
#include <cmath>

namespace correction_settings {

bool options(const Request& request, Options& out, std::string& error) {
    error.clear();
    out = Options{};
    out.mode = request.has_mode ? request.mode : "flat";
    if (out.mode != "flat" && out.mode != "multi_level") {
        error = "Unknown Motion Correction mode: " + out.mode;
        return false;
    }
    out.preset = request.has_preset ? request.preset : "normal";
    correction::Preset preset;
    if (!correction::preset(out.preset, preset)) {
        error = "Unknown Motion Correction preset: " + out.preset;
        return false;
    }
    out.auto_floor = request.has_auto_floor ? request.auto_floor : true;
    out.floor = (out.auto_floor || !request.has_floor) ? 0.0 : request.floor;
    if (!std::isfinite(out.floor)) {
        error = "Correction floor must be finite";
        return false;
    }
    out.pelvis_offset = request.has_pelvis_offset ? request.pelvis_offset : 0.0;
    if (!std::isfinite(out.pelvis_offset) || std::fabs(out.pelvis_offset) > 0.25) {
        error = "Pelvis height offset must be between -0.25 and +0.25 meters";
        return false;
    }
    out.foot_lock = request.has_foot_lock ? request.foot_lock : true;
    out.hand_lock = request.has_hand_lock ? request.hand_lock : false;
    return true;
}

}  // namespace correction_settings
