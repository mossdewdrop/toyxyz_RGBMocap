#include "mmd_map.h"

namespace mmd_map {

const std::vector<Entry>& table() {
    static const std::vector<Entry> entries = {
        // Body. Hips carries both the root translation (to センター's own channel)
        // and the root rotation, so the whole model turns about the pelvis.
        {"Hips", "センター"},
        {"Spine", "上半身"},
        {"Spine1", "上半身2"},
        // Spine2: no PMX bone of its own; folded into 首 by the exporter (see header).
        {"Neck", "首"},
        {"Head", "頭"},
        {"LeftShoulder", "左肩"},
        {"LeftArm", "左腕"},
        {"LeftForeArm", "左ひじ"},
        {"LeftHand", "左手首"},
        {"RightShoulder", "右肩"},
        {"RightArm", "右腕"},
        {"RightForeArm", "右ひじ"},
        {"RightHand", "右手首"},
        {"LeftUpLeg", "左足"},
        {"LeftLeg", "左ひざ"},
        {"LeftFoot", "左足首"},
        {"LeftToeBase", "左つま先"},
        {"RightUpLeg", "右足"},
        {"RightLeg", "右ひざ"},
        {"RightFoot", "右足首"},
        {"RightToeBase", "右つま先"},
        // Left hand. MMD's thumb has three segments 親指０/１/２.
        {"LeftHandThumb1", "左親指０"},
        {"LeftHandThumb2", "左親指１"},
        {"LeftHandThumb3", "左親指２"},
        {"LeftHandIndex1", "左人指１"},
        {"LeftHandIndex2", "左人指２"},
        {"LeftHandIndex3", "左人指３"},
        {"LeftHandMiddle1", "左中指１"},
        {"LeftHandMiddle2", "左中指２"},
        {"LeftHandMiddle3", "左中指３"},
        {"LeftHandRing1", "左薬指１"},
        {"LeftHandRing2", "左薬指２"},
        {"LeftHandRing3", "左薬指３"},
        {"LeftHandPinky1", "左小指１"},
        {"LeftHandPinky2", "左小指２"},
        {"LeftHandPinky3", "左小指３"},
        // Right hand.
        {"RightHandThumb1", "右親指０"},
        {"RightHandThumb2", "右親指１"},
        {"RightHandThumb3", "右親指２"},
        {"RightHandIndex1", "右人指１"},
        {"RightHandIndex2", "右人指２"},
        {"RightHandIndex3", "右人指３"},
        {"RightHandMiddle1", "右中指１"},
        {"RightHandMiddle2", "右中指２"},
        {"RightHandMiddle3", "右中指３"},
        {"RightHandRing1", "右薬指１"},
        {"RightHandRing2", "右薬指２"},
        {"RightHandRing3", "右薬指３"},
        {"RightHandPinky1", "右小指１"},
        {"RightHandPinky2", "右小指２"},
        {"RightHandPinky3", "右小指３"},
    };
    return entries;
}

std::string lookup(const std::string& take_joint) {
    for (const Entry& entry : table())
        if (take_joint == entry.take) return entry.bone;
    return {};
}

}  // namespace mmd_map
