// The shared floor configuration of one scene.
//
// Mirrors `mocap/scene_floor.py`: a versioned `scene_floor.json` holding the
// automatic/manual floor choice and, for multi-level scenes, the correction
// mode. Settings are normalised so equivalent inputs produce identical records.
#pragma once

#include <string>

namespace scene_floor {

struct Options {
    bool auto_floor = true;
    double floor = 0.0;
    std::string mode = "flat";
};

// `auto_floor` forces the height to zero; a non-finite manual height is
// rejected, exactly as the reference does.
bool floor_options(bool auto_floor, double floor, const std::string& mode, Options& out,
                   std::string& error);

// `found` stays false when the record does not exist yet.
bool read_config(const std::string& root, bool& found, Options& out, std::string& error);

// Writes only when the record would change.
bool save_config(const std::string& root, const Options& options, std::string& error);

// Reads the record, or migrates it from the reference actor's `project.json`.
bool ensure_config(const std::string& root, Options& out, std::string& error);

}  // namespace scene_floor
