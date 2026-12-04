#include "vrma.h"

#include <cmath>
#include <cstdio>

namespace vrma {

namespace {

// One entry per VRM humanoid bone: its VRM name, the SMPL-H joint it follows, and its VRM
// parent. `-1` marks the root. The order is the tree's own (parents before children).
struct Mapping {
    const char* bone;
    int joint;
    const char* parent;
};

const Mapping kHumanoid[] = {
    {"hips", 0, nullptr},
    {"spine", 3, "hips"},
    {"chest", 6, "spine"},
    {"upperChest", 9, "chest"},
    {"neck", 12, "upperChest"},
    {"head", 15, "neck"},
    {"leftShoulder", 13, "upperChest"},
    {"leftUpperArm", 16, "leftShoulder"},
    {"leftLowerArm", 18, "leftUpperArm"},
    {"leftHand", 20, "leftLowerArm"},
    {"rightShoulder", 14, "upperChest"},
    {"rightUpperArm", 17, "rightShoulder"},
    {"rightLowerArm", 19, "rightUpperArm"},
    {"rightHand", 21, "rightLowerArm"},
    {"leftUpperLeg", 1, "hips"},
    {"leftLowerLeg", 4, "leftUpperLeg"},
    {"leftFoot", 7, "leftLowerLeg"},
    {"leftToes", 10, "leftFoot"},
    {"rightUpperLeg", 2, "hips"},
    {"rightLowerLeg", 5, "rightUpperLeg"},
    {"rightFoot", 8, "rightLowerLeg"},
    {"rightToes", 11, "rightFoot"},
    // Left hand: SMPL-H's 15 finger joints start at 22, thumb first.
    {"leftThumbMetacarpal", 22, "leftHand"},
    {"leftThumbProximal", 23, "leftThumbMetacarpal"},
    {"leftThumbDistal", 24, "leftThumbProximal"},
    {"leftIndexProximal", 25, "leftHand"},
    {"leftIndexIntermediate", 26, "leftIndexProximal"},
    {"leftIndexDistal", 27, "leftIndexIntermediate"},
    {"leftMiddleProximal", 28, "leftHand"},
    {"leftMiddleIntermediate", 29, "leftMiddleProximal"},
    {"leftMiddleDistal", 30, "leftMiddleIntermediate"},
    {"leftRingProximal", 31, "leftHand"},
    {"leftRingIntermediate", 32, "leftRingProximal"},
    {"leftRingDistal", 33, "leftRingIntermediate"},
    {"leftLittleProximal", 34, "leftHand"},
    {"leftLittleIntermediate", 35, "leftLittleProximal"},
    {"leftLittleDistal", 36, "leftLittleIntermediate"},
    // Right hand: 37..51.
    {"rightThumbMetacarpal", 37, "rightHand"},
    {"rightThumbProximal", 38, "rightThumbMetacarpal"},
    {"rightThumbDistal", 39, "rightThumbProximal"},
    {"rightIndexProximal", 40, "rightHand"},
    {"rightIndexIntermediate", 41, "rightIndexProximal"},
    {"rightIndexDistal", 42, "rightIndexIntermediate"},
    {"rightMiddleProximal", 43, "rightHand"},
    {"rightMiddleIntermediate", 44, "rightMiddleProximal"},
    {"rightMiddleDistal", 45, "rightMiddleIntermediate"},
    {"rightRingProximal", 46, "rightHand"},
    {"rightRingIntermediate", 47, "rightRingProximal"},
    {"rightRingDistal", 48, "rightRingIntermediate"},
    {"rightLittleProximal", 49, "rightHand"},
    {"rightLittleIntermediate", 50, "rightLittleProximal"},
    {"rightLittleDistal", 51, "rightLittleIntermediate"},
};

constexpr size_t kBones = sizeof(kHumanoid) / sizeof(kHumanoid[0]);

int index_of(const std::string& name) {
    for (size_t index = 0; index < kBones; ++index)
        if (name == kHumanoid[index].bone) return static_cast<int>(index);
    return -1;
}

}  // namespace

bool document(const Input& input, glb::Document& out, std::string& error) {
    error.clear();
    if (input.frames <= 0) {
        error = "the take has no frames";
        return false;
    }
    if (input.rotations == nullptr ||
        input.rotations->size() < static_cast<size_t>(input.frames) * 52 * 4) {
        error = "the take has no 52-joint rotations";
        return false;
    }
    if (input.hips == nullptr || input.hips->size() < static_cast<size_t>(input.frames) * 3) {
        error = "the take has no pelvis translation";
        return false;
    }

    out = glb::Document{};
    out.animation = "take";
    out.nodes.resize(kBones);
    for (size_t index = 0; index < kBones; ++index) {
        glb::Node& node = out.nodes[index];
        node.name = kHumanoid[index].bone;
        const std::string parent = kHumanoid[index].parent ? kHumanoid[index].parent : "";
        node.parent = parent.empty() ? -1 : index_of(parent);
        if (input.rest != nullptr && input.rest->size() >= 52 * 3) {
            const Mapping& mapping = kHumanoid[index];
            const std::array<double, 3> own{(*input.rest)[static_cast<size_t>(mapping.joint) * 3 + 0],
                                            (*input.rest)[static_cast<size_t>(mapping.joint) * 3 + 1],
                                            (*input.rest)[static_cast<size_t>(mapping.joint) * 3 + 2]};
            std::array<double, 3> above{0.0, 0.0, 0.0};
            if (node.parent >= 0) {
                const Mapping& up = kHumanoid[static_cast<size_t>(node.parent)];
                above = {(*input.rest)[static_cast<size_t>(up.joint) * 3 + 0],
                         (*input.rest)[static_cast<size_t>(up.joint) * 3 + 1],
                         (*input.rest)[static_cast<size_t>(up.joint) * 3 + 2]};
            }
            node.translation = {own[0] - above[0], own[1] - above[1], own[2] - above[2]};
        }
    }

    for (size_t index = 0; index < kBones; ++index) {
        const Mapping& mapping = kHumanoid[index];
        glb::Channel rotation;
        rotation.path = "rotation";
        rotation.node = static_cast<int>(index);
        rotation.times.resize(static_cast<size_t>(input.frames));
        rotation.values.resize(static_cast<size_t>(input.frames) * 4);
        for (int frame = 0; frame < input.frames; ++frame) {
            rotation.times[static_cast<size_t>(frame)] =
                static_cast<float>(frame / input.fps);
            for (int component = 0; component < 4; ++component) {
                rotation.values[static_cast<size_t>(frame) * 4 + static_cast<size_t>(component)] =
                    (*input.rotations)[(static_cast<size_t>(frame) * 52 +
                                        static_cast<size_t>(mapping.joint)) * 4 +
                                       static_cast<size_t>(component)];
            }
        }
        out.channels.push_back(std::move(rotation));
    }

    // The pelvis moves; every other bone only turns.
    glb::Channel translation;
    translation.path = "translation";
    translation.node = index_of("hips");
    translation.times.resize(static_cast<size_t>(input.frames));
    translation.values.resize(static_cast<size_t>(input.frames) * 3);
    for (int frame = 0; frame < input.frames; ++frame) {
        translation.times[static_cast<size_t>(frame)] = static_cast<float>(frame / input.fps);
        for (int component = 0; component < 3; ++component) {
            translation.values[static_cast<size_t>(frame) * 3 + static_cast<size_t>(component)] =
                (*input.hips)[static_cast<size_t>(frame) * 3 + static_cast<size_t>(component)];
        }
    }
    out.channels.push_back(std::move(translation));

    // The extension: one node per humanoid bone, by VRM name.
    std::string human;
    for (size_t index = 0; index < kBones; ++index) {
        human += std::string(index == 0 ? "" : ", ") + "\"" + kHumanoid[index].bone + "\": {\"node\": " +
                 std::to_string(index) + "}";
    }
    out.extension_json = "{\"VRMC_vrm_animation\": {\"specVersion\": \"1.0\", \"humanoid\": "
                         "{\"humanBones\": {" + human + "}}}}";
    out.extensions_used = {"VRMC_vrm_animation"};
    return true;
}

}  // namespace vrma
