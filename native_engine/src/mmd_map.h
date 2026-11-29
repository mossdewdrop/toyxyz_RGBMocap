// The explicit take-joint -> PMX bone table for the 52-joint SMPL-H/Mixamo take.
//
// This is a spelling table, not an inference: the PMX names are the MMD standard
// bone vocabulary (センター, 上半身, 左ひじ …), so the mapping is a translation
// between two fixed vocabularies rather than something geometry could decide more
// honestly. The exporter still measures that every destination exists in the PMX
// it was given, and reports the take joints with no destination.
//
// `Spine2` is deliberately absent. The PMX has two spine bones above the pelvis
// (上半身, 上半身2); the take has three (Spine, Spine1, Spine2). Spine2's motion is
// not lost: the exporter builds every keyed bone's rotation from its *desired world
// orientation*, so Spine2 is folded into the local rotation of 首 (whose world is
// the take's Neck). The coverage report says so instead of claiming a home for it.
#pragma once

#include <string>
#include <vector>

namespace mmd_map {

struct Entry {
    const char* take;  // joint name as the 52-joint take spells it
    const char* bone;  // PMX local bone name
};

const std::vector<Entry>& table();

// The PMX name for a take joint, or an empty string when the table has no entry.
std::string lookup(const std::string& take_joint);

}  // namespace mmd_map
