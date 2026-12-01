// Semantic slot inference for an imported character rig.
//
// The descriptor `rig_import.py` writes has no vocabulary to trust on a converted
// or game-ripped character: Anna's 149 bones are all `jnt_NNN`. So the mapping is
// derived from geometry — where a bone sits, how deep its chain goes, which side
// of the body it is on — and every slot carries a confidence so the assembly UI
// can ask about the uncertain ones instead of showing a plausible wrong answer.
//
// `infer()` is pure: it takes the descriptor's bones and rest positions and
// returns slots by name. It decides nothing about retargeting.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "json.h"

namespace rig_map {

// The 22 body slots the export rig uses, in the order `mixamo::body_names()`
// lists them. Reusing that order keeps the source skeleton names and this mapping
// the same thing.
inline constexpr int kBodySlots = 22;
inline constexpr int kFingerSlots = 30;   // 5 fingers x 3 phalanges x 2 sides

extern const std::array<const char*, kBodySlots> kBodyNames;
extern const std::array<const char*, kFingerSlots> kFingerNames;

struct Bone {
    std::string name;
    // The importer's vocabulary hint: `body`, `finger`, `accessory`, or empty when the
    // name says nothing (a rig of `Bone_NNN` is the normal case). Geometry decides first;
    // a hint only breaks ties and keeps cloth out of a limb.
    std::string hint;
    int parent = -1;
    int depth = 0;
    double length = 0.0;
    int leaves = 0;
    std::string topology;
    std::array<double, 3> rest{0.0, 0.0, 0.0};
    // The bone's rest orientation, parent-relative, row-major 3x3. Rotation transfer
    // needs it: a source rotation is a delta from the source's rest, and it has to be
    // applied to the target's own rest frame or every limb lands twisted.
    std::array<double, 9> rest_rotation{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};
};

struct Rig {
    std::vector<Bone> bones;
    std::vector<std::vector<int>> children;
    int root = -1;
    double floor = 0.0;
    double height = 0.0;
};

// Reads a descriptor directory (`rig.json` plus `rig.bin`). The rest positions come
// from the binary buffer, which the importer already verified against the local
// chain, so nothing has to be recomposed here.
bool load(const std::string& folder, Rig& rig, std::string& error);

struct Slot {
    std::string bone;
    double confidence = 0.0;
};

struct Map {
    std::array<Slot, kBodySlots> body{};
    std::array<Slot, kFingerSlots> fingers{};
    double height = 0.0;
    double arm_length = 0.0;
    double leg_length = 0.0;
    double shoulder_width = 0.0;
    // Which side `+x` turned out to be, so the UI can offer one click to flip it.
    bool plus_x_is_left = true;
};

Map infer(const Rig& rig);

// The whole document the assembly UI and the export stage read.
jsonlite::Value document(const Map& map, const std::string& rig_file);

}  // namespace rig_map
