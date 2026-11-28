#include "rig_map.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <vector>

namespace rig_map {

const std::array<const char*, kBodySlots> kBodyNames = {
    "Hips",       "LeftUpLeg",   "RightUpLeg",  "Spine",      "LeftLeg",
    "RightLeg",   "Spine1",      "LeftFoot",    "RightFoot",  "Spine2",
    "LeftToeBase", "RightToeBase", "Neck",       "LeftShoulder", "RightShoulder",
    "Head",       "LeftArm",     "RightArm",    "LeftForeArm", "RightForeArm",
    "LeftHand",   "RightHand"};

const std::array<const char*, kFingerSlots> kFingerNames = {
    "LeftHandThumb1",   "LeftHandThumb2",   "LeftHandThumb3",
    "LeftHandIndex1",   "LeftHandIndex2",   "LeftHandIndex3",
    "LeftHandMiddle1",  "LeftHandMiddle2",  "LeftHandMiddle3",
    "LeftHandRing1",    "LeftHandRing2",    "LeftHandRing3",
    "LeftHandPinky1",   "LeftHandPinky2",   "LeftHandPinky3",
    "RightHandThumb1",  "RightHandThumb2",  "RightHandThumb3",
    "RightHandIndex1",  "RightHandIndex2",  "RightHandIndex3",
    "RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3",
    "RightHandRing1",   "RightHandRing2",   "RightHandRing3",
    "RightHandPinky1",  "RightHandPinky2",  "RightHandPinky3"};

namespace {

std::string read_text(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

double distance(const std::array<double, 3>& first, const std::array<double, 3>& second) {
    const double x = first[0] - second[0];
    const double y = first[1] - second[1];
    const double z = first[2] - second[2];
    return std::sqrt(x * x + y * y + z * z);
}

std::array<double, 3> normalize(const std::array<double, 3>& value) {
    const double length = std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
    if (length <= 1e-9) return {0.0, 0.0, 1.0};
    return {value[0] / length, value[1] / length, value[2] / length};
}

std::array<double, 3> direction(const std::array<double, 3>& from,
                                const std::array<double, 3>& to) {
    return normalize({to[0] - from[0], to[1] - from[1], to[2] - from[2]});
}

double dot(const std::array<double, 3>& first, const std::array<double, 3>& second) {
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

// The bone whose subtree reaches highest, from `bone` down, following one child.
int highest_child(const Rig& rig, const std::vector<double>& max_z, int bone) {
    int best = -1;
    double best_z = -1e18;
    for (const int child : rig.children[static_cast<size_t>(bone)]) {
        if (max_z[static_cast<size_t>(child)] > best_z) {
            best_z = max_z[static_cast<size_t>(child)];
            best = child;
        }
    }
    return best;
}

int deepest_child(const Rig& rig, const std::vector<int>& depth, int bone) {
    int best = -1;
    int best_depth = -1;
    for (const int child : rig.children[static_cast<size_t>(bone)]) {
        if (depth[static_cast<size_t>(child)] > best_depth) {
            best_depth = depth[static_cast<size_t>(child)];
            best = child;
        }
    }
    return best;
}

bool subtree_has_fan(const Rig& rig, int bone) {
    if (rig.children[static_cast<size_t>(bone)].size() >= 4) return true;
    for (const int child : rig.children[static_cast<size_t>(bone)])
        if (subtree_has_fan(rig, child)) return true;
    return false;
}

int subtree_min_x_sign(const Rig& rig, int bone) { return rig.bones[static_cast<size_t>(bone)].rest[0] < 0.0 ? -1 : 1; }

}  // namespace

bool load(const std::string& folder, Rig& rig, std::string& error) {
    const std::string header = folder + "/rig.json";
    const std::string blob_path = folder + "/rig.bin";
    const std::string text = read_text(header);
    if (text.empty()) {
        error = "rig.json is missing or empty in " + folder;
        return false;
    }
    jsonlite::Value document_value;
    if (!jsonlite::Value::parse(text, document_value, error)) {
        error = "rig.json: " + error;
        return false;
    }
    const jsonlite::Value* armatures = document_value.find("armatures");
    if (armatures == nullptr || !armatures->is_array() || armatures->items().empty()) {
        error = "rig.json has no armature";
        return false;
    }
    const jsonlite::Value& armature = armatures->items().front();
    const jsonlite::Value* bones = armature.find("bones");
    if (bones == nullptr || !bones->is_array() || bones->items().empty()) {
        error = "rig.json has no bones";
        return false;
    }

    rig = Rig{};
    for (const jsonlite::Value& entry : bones->items()) {
        Bone bone;
        if (const jsonlite::Value* value = entry.find("name")) bone.name = value->text();
        if (const jsonlite::Value* value = entry.find("parent")) bone.parent = value->integer();
        if (const jsonlite::Value* value = entry.find("depth")) bone.depth = value->integer();
        if (const jsonlite::Value* value = entry.find("length")) bone.length = value->number();
        if (const jsonlite::Value* value = entry.find("leaves")) bone.leaves = value->integer();
        if (const jsonlite::Value* value = entry.find("topology"))
            bone.topology = value->text();
        // `rest_local` is a 4x4 row-major matrix; only its rotation part is kept.
        if (const jsonlite::Value* value = entry.find("rest_local"))
            if (value->is_array() && value->items().size() == 16)
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        bone.rest_rotation[static_cast<size_t>(row * 3 + column)] =
                            value->items()[static_cast<size_t>(row * 4 + column)].number();
        rig.bones.push_back(std::move(bone));
    }
    const int count = static_cast<int>(rig.bones.size());

    // The rest positions live in the binary blob; the table in the JSON says where.
    const std::string blob = read_text(blob_path);
    if (blob.empty()) {
        error = "rig.bin is missing or empty in " + folder;
        return false;
    }
    const jsonlite::Value* table = document_value.find("buffers");
    const jsonlite::Value* rest_entry = nullptr;
    if (table != nullptr && table->is_array())
        for (const jsonlite::Value& entry : table->items()) {
            const jsonlite::Value* name = entry.find("name");
            if (name != nullptr && name->text() == "armature_0_rest") rest_entry = &entry;
        }
    if (rest_entry == nullptr) {
        error = "rig.bin has no armature_0_rest buffer";
        return false;
    }
    const int64_t offset = rest_entry->find("offset") ? rest_entry->find("offset")->integer64() : -1;
    const int64_t stored = rest_entry->find("count") ? rest_entry->find("count")->integer64() : -1;
    const std::string dtype = rest_entry->find("dtype") ? rest_entry->find("dtype")->text() : "";
    if (offset < 0 || dtype != "f32" || stored != static_cast<int64_t>(count) * 3 ||
        offset + stored * 4 > static_cast<int64_t>(blob.size())) {
        error = "the rest buffer does not match the bone count";
        return false;
    }
    for (int index = 0; index < count; ++index) {
        float values[3] = {0, 0, 0};
        std::memcpy(values, blob.data() + offset + static_cast<int64_t>(index) * 12, sizeof(values));
        rig.bones[static_cast<size_t>(index)].rest = {values[0], values[1], values[2]};
    }

    rig.children.assign(static_cast<size_t>(count), {});
    rig.root = -1;
    for (int index = 0; index < count; ++index) {
        const int parent = rig.bones[static_cast<size_t>(index)].parent;
        if (parent < 0) {
            if (rig.root < 0) rig.root = index;
            continue;
        }
        if (parent >= count) {
            error = "a bone names a parent outside the list";
            return false;
        }
        rig.children[static_cast<size_t>(parent)].push_back(index);
    }
    if (rig.root < 0) {
        error = "the rig has no root bone";
        return false;
    }
    double low = 1e18;
    double high = -1e18;
    for (const Bone& bone : rig.bones) {
        low = std::min(low, bone.rest[2]);
        high = std::max(high, bone.rest[2]);
    }
    rig.floor = low;
    rig.height = high - low;
    if (!(rig.height > 1e-3)) {
        error = "the rig has no vertical extent";
        return false;
    }
    return true;
}

Map infer(const Rig& rig) {
    Map map;
    const int count = static_cast<int>(rig.bones.size());
    const double height = rig.height > 0.0 ? rig.height : 1.0;

    // Subtree extents, in one reverse pass: the importer guarantees that a parent
    // precedes its children, so children are always settled before the parent.
    std::vector<double> max_z(static_cast<size_t>(count), 0.0);
    std::vector<double> min_z(static_cast<size_t>(count), 0.0);
    std::vector<int> depth(static_cast<size_t>(count), 1);
    for (int index = 0; index < count; ++index) {
        max_z[static_cast<size_t>(index)] = rig.bones[static_cast<size_t>(index)].rest[2];
        min_z[static_cast<size_t>(index)] = rig.bones[static_cast<size_t>(index)].rest[2];
    }
    for (int index = count - 1; index >= 0; --index) {
        const int parent = rig.bones[static_cast<size_t>(index)].parent;
        if (parent < 0) continue;
        max_z[static_cast<size_t>(parent)] =
            std::max(max_z[static_cast<size_t>(parent)], max_z[static_cast<size_t>(index)]);
        min_z[static_cast<size_t>(parent)] =
            std::min(min_z[static_cast<size_t>(parent)], min_z[static_cast<size_t>(index)]);
        depth[static_cast<size_t>(parent)] =
            std::max(depth[static_cast<size_t>(parent)], depth[static_cast<size_t>(index)] + 1);
    }

    // -- the spine: follow the highest-reaching child, then drop the hair tips ---
    std::vector<int> spine;
    int cursor = rig.root;
    spine.push_back(cursor);
    while (true) {
        const int next = highest_child(rig, max_z, cursor);
        if (next < 0) break;
        spine.push_back(next);
        cursor = next;
        if (spine.size() > 64) break;
    }
    // Trailing bones shorter than 3% of the body are tips (hair, a head-end helper),
    // not part of the spine the mapping cares about.
    while (spine.size() > 1) {
        const Bone& last = rig.bones[static_cast<size_t>(spine.back())];
        if (last.length > 0.03 * height) break;
        spine.pop_back();
    }

    // Slots by anatomy, not by rank: the hips are the last chain bone still at pelvis
    // height, the neck is the first one at shoulder-of-head height, and the three
    // spine slots spread over whatever sits between them. A rig with a long spine and
    // a rig with three bones both come out monotonic.
    const auto name_of = [&](int bone) { return rig.bones[static_cast<size_t>(bone)].name; };
    const auto at_height = [&](int bone) {
        return rig.bones[static_cast<size_t>(bone)].rest[2];
    };
    int hips_bone = spine.front();
    for (const int bone : spine)
        if (at_height(bone) < rig.floor + 0.62 * height) hips_bone = bone;
    int neck_bone = -1;
    int head_bone = -1;
    for (size_t index = 0; index < spine.size(); ++index) {
        if (at_height(spine[index]) >= rig.floor + 0.78 * height) {
            neck_bone = spine[index];
            head_bone = index + 1 < spine.size() ? spine[index + 1] : spine[index];
            break;
        }
    }
    if (neck_bone < 0) {
        neck_bone = spine.back();
        head_bone = spine.back();
    }
    std::vector<int> torso;
    bool between = false;
    for (const int bone : spine) {
        if (bone == hips_bone) {
            between = true;
            continue;
        }
        if (bone == neck_bone) break;
        if (between) torso.push_back(bone);
    }
    if (torso.empty()) torso.push_back(hips_bone);
    static constexpr int kTorsoSlots[3] = {3, 6, 9};   // Spine, Spine1, Spine2
    for (int rank = 0; rank < 3; ++rank) {
        const int position = static_cast<int>(std::lround(
            static_cast<double>(rank) * static_cast<double>(torso.size() - 1) / 2.0));
        const int bone = torso[static_cast<size_t>(std::min(
            std::max(position, 0), static_cast<int>(torso.size()) - 1))];
        map.body[static_cast<size_t>(kTorsoSlots[rank])] = {name_of(bone), 0.85};
    }
    map.body[0] = {name_of(hips_bone), 0.9};      // Hips
    map.body[12] = {name_of(neck_bone), 0.85};    // Neck
    map.body[15] = {name_of(head_bone), 0.8};     // Head

    // -- legs: the children of the hips whose subtree reaches the floor ---------
    const double floor_limit = rig.floor + 0.12 * height;
    std::vector<int> legs;
    for (const int child : rig.children[static_cast<size_t>(hips_bone)])
        if (min_z[static_cast<size_t>(child)] <= floor_limit) legs.push_back(child);
    std::sort(legs.begin(), legs.end(), [&](int first, int second) {
        return depth[static_cast<size_t>(first)] > depth[static_cast<size_t>(second)];
    });
    if (legs.size() > 2) legs.resize(2);

    struct Limb {
        int root = -1;
        std::vector<int> chain;
    };
    std::map<int, Limb> leg_by_side;   // +1 = the character's left
    for (const int leg : legs) {
        Limb limb;
        limb.root = leg;
        int walk = leg;
        for (int step = 0; step < 4 && walk >= 0; ++step) {
            limb.chain.push_back(walk);
            walk = deepest_child(rig, depth, walk);
        }
        leg_by_side[subtree_min_x_sign(rig, leg)] = limb;
    }
    auto fill_leg = [&](int sign, int up_slot, int knee_slot, int foot_slot, int toe_slot) {
        const auto found = leg_by_side.find(sign);
        if (found == leg_by_side.end()) return;
        const std::vector<int>& chain_bones = found->second.chain;
        const int slots[4] = {up_slot, knee_slot, foot_slot, toe_slot};
        for (int index = 0; index < 4; ++index) {
            if (index >= static_cast<int>(chain_bones.size())) continue;
            map.body[static_cast<size_t>(slots[index])] = {
                rig.bones[static_cast<size_t>(chain_bones[static_cast<size_t>(index)])].name,
                index < 3 ? 0.95 : 0.8};
        }
    };
    fill_leg(map.plus_x_is_left ? +1 : -1, 1, 4, 7, 10);    // LeftUpLeg, LeftLeg, LeftFoot, LeftToeBase
    fill_leg(map.plus_x_is_left ? -1 : +1, 2, 5, 8, 11);    // Right...

    // -- arms: children of the chest whose subtree owns a finger fan ------------
    // The chest is whichever spine slot the anatomy pass filled (Spine2 first).
    int chest_bone = hips_bone;
    for (const int slot : {9, 6, 3}) {
        const std::string& wanted = map.body[static_cast<size_t>(slot)].bone;
        if (wanted.empty()) continue;
        for (int index = 0; index < count; ++index)
            if (rig.bones[static_cast<size_t>(index)].name == wanted) chest_bone = index;
        break;
    }
    struct Candidate {
        int bone = -1;
        double reach = 0.0;
        bool fan = false;
    };
    std::vector<Candidate> arms;
    for (const int child : rig.children[static_cast<size_t>(chest_bone)]) {
        double reach = 0.0;
        for (int index = 0; index < count; ++index) {
            bool inside = false;
            for (int walk = index; walk >= 0; walk = rig.bones[static_cast<size_t>(walk)].parent)
                if (walk == child) {
                    inside = true;
                    break;
                }
            if (inside) reach = std::max(reach, std::fabs(rig.bones[static_cast<size_t>(index)].rest[0]));
        }
        arms.push_back({child, reach, subtree_has_fan(rig, child)});
    }
    std::sort(arms.begin(), arms.end(), [](const Candidate& first, const Candidate& second) {
        if (first.fan != second.fan) return first.fan;
        return first.reach > second.reach;
    });
    if (arms.size() > 2) arms.resize(2);

    std::map<int, Limb> arm_by_side;
    for (const Candidate& arm : arms) {
        Limb limb;
        limb.root = arm.bone;
        int walk = arm.bone;
        limb.chain.push_back(walk);
        // Walk down to the hand, which is the fan the fingers hang from, and keep it
        // in the chain: shoulder, upper arm, forearm, hand.
        for (int step = 0; step < 8; ++step) {
            if (rig.children[static_cast<size_t>(walk)].size() >= 4) break;
            const int next = deepest_child(rig, depth, walk);
            if (next < 0) break;
            limb.chain.push_back(next);
            walk = next;
        }
        if (limb.chain.size() > 4) limb.chain.resize(4);
        arm_by_side[subtree_min_x_sign(rig, arm.bone)] = limb;
    }
    auto fill_arm = [&](int sign, int shoulder_slot, int arm_slot, int forearm_slot,
                        int hand_slot) {
        const auto found = arm_by_side.find(sign);
        if (found == arm_by_side.end()) return;
        const std::vector<int>& chain_bones = found->second.chain;
        const int slots[4] = {shoulder_slot, arm_slot, forearm_slot, hand_slot};
        for (int index = 0; index < 4; ++index) {
            if (index >= static_cast<int>(chain_bones.size())) continue;
            // A missing clavicle means the first bone is the upper arm, so the slots
            // shift down by one rather than naming the wrong bone.
            const int slot = chain_bones.size() < 4 ? slots[index + (4 - static_cast<int>(chain_bones.size()))] : slots[index];
            map.body[static_cast<size_t>(slot)] = {
                rig.bones[static_cast<size_t>(chain_bones[static_cast<size_t>(index)])].name,
                index == 0 ? 0.85 : 0.9};
        }
    };
    fill_arm(map.plus_x_is_left ? +1 : -1, 13, 16, 18, 20);   // LeftShoulder, LeftArm, LeftForeArm, LeftHand
    fill_arm(map.plus_x_is_left ? -1 : +1, 14, 17, 19, 21);   // Right...

    // -- fingers: the fan under each hand ---------------------------------------
    auto fill_fingers = [&](int sign, int side_index) {
        const auto found = arm_by_side.find(sign);
        if (found == arm_by_side.end()) return;
        const std::vector<int>& chain_bones = found->second.chain;
        if (chain_bones.empty()) return;
        const int hand = chain_bones.back();
        const std::vector<int>& roots = rig.children[static_cast<size_t>(hand)];
        if (roots.empty()) return;

        // Each finger root, ordered around the hand's own axis so both hands read
        // the same way. The most deviating chain is the thumb.
        const std::array<double, 3> hand_point = rig.bones[static_cast<size_t>(hand)].rest;
        struct Finger {
            int root = -1;
            std::vector<int> chain;
            double angle = 0.0;
            double deviation = 0.0;
        };
        std::vector<Finger> fingers;
        std::array<double, 3> mean{0.0, 0.0, 0.0};
        for (const int root : roots) {
            Finger finger;
            finger.root = root;
            int walk = root;
            while (walk >= 0 && finger.chain.size() < 4) {
                finger.chain.push_back(walk);
                walk = deepest_child(rig, depth, walk);
            }
            const std::array<double, 3> direction_to = direction(hand_point, rig.bones[static_cast<size_t>(root)].rest);
            for (int axis = 0; axis < 3; ++axis) mean[axis] += direction_to[axis];
            finger.angle = std::atan2(direction_to[1], direction_to[0]);
            finger.deviation = 0.0;
            fingers.push_back(std::move(finger));
        }
        const std::array<double, 3> mean_direction = normalize(mean);
        for (Finger& finger : fingers)
            finger.deviation = 1.0 - dot(
                mean_direction,
                direction(hand_point, rig.bones[static_cast<size_t>(finger.root)].rest));
        std::sort(fingers.begin(), fingers.end(), [](const Finger& first, const Finger& second) {
            return first.angle < second.angle;
        });

        // The thumb is the outlier; the other four keep their angular order.
        size_t thumb = 0;
        for (size_t index = 1; index < fingers.size(); ++index)
            if (fingers[index].deviation > fingers[thumb].deviation) thumb = index;
        std::vector<size_t> order;
        order.push_back(thumb);
        for (size_t index = 0; index < fingers.size(); ++index)
            if (index != thumb) order.push_back(index);

        static constexpr int kFirstSlot[5] = {0, 3, 6, 9, 12};   // Thumb/Index/Middle/Ring/Pinky
        for (size_t finger = 0; finger < order.size() && finger < 5; ++finger) {
            const Finger& source = fingers[order[finger]];
            for (size_t segment = 0; segment < source.chain.size() && segment < 3; ++segment) {
                const int slot = side_index * 15 + kFirstSlot[finger] + static_cast<int>(segment);
                map.fingers[static_cast<size_t>(slot)] = {
                    rig.bones[static_cast<size_t>(source.chain[segment])].name, 0.6};
            }
        }
    };
    fill_fingers(map.plus_x_is_left ? +1 : -1, 0);
    fill_fingers(map.plus_x_is_left ? -1 : +1, 1);

    // -- measurements the mapper uses to keep proportions -----------------------
    map.height = height;
    const auto position = [&](int slot) {
        const std::string& name = map.body[static_cast<size_t>(slot)].bone;
        for (const Bone& bone : rig.bones)
            if (bone.name == name) return bone.rest;
        return std::array<double, 3>{0.0, 0.0, 0.0};
    };
    if (!map.body[16].bone.empty() && !map.body[20].bone.empty())
        map.arm_length = distance(position(16), position(20));
    if (!map.body[1].bone.empty() && !map.body[7].bone.empty())
        map.leg_length = distance(position(1), position(7));
    // The clavicles sit near the midline, so the shoulder width is measured between
    // the upper-arm roots when they exist.
    if (!map.body[16].bone.empty() && !map.body[17].bone.empty())
        map.shoulder_width = distance(position(16), position(17));
    else if (!map.body[13].bone.empty() && !map.body[14].bone.empty())
        map.shoulder_width = distance(position(13), position(14));
    return map;
}

jsonlite::Value document(const Map& map, const std::string& rig_file) {
    jsonlite::Value root = jsonlite::Value::object();
    root.set("schema", jsonlite::Value("rgbmocap.rigmap/1"));
    root.set("rig", jsonlite::Value(rig_file));
    root.set("root", jsonlite::Value(map.body[0].bone));

    jsonlite::Value body = jsonlite::Value::object();
    jsonlite::Value confidence = jsonlite::Value::object();
    for (int slot = 0; slot < kBodySlots; ++slot) {
        const Slot& entry = map.body[static_cast<size_t>(slot)];
        body.set(kBodyNames[static_cast<size_t>(slot)],
                 entry.bone.empty() ? jsonlite::Value() : jsonlite::Value(entry.bone));
        confidence.set(kBodyNames[static_cast<size_t>(slot)], jsonlite::Value(entry.confidence));
    }
    root.set("body", std::move(body));
    jsonlite::Value fingers = jsonlite::Value::object();
    for (int slot = 0; slot < kFingerSlots; ++slot) {
        const Slot& entry = map.fingers[static_cast<size_t>(slot)];
        fingers.set(kFingerNames[static_cast<size_t>(slot)],
                    entry.bone.empty() ? jsonlite::Value() : jsonlite::Value(entry.bone));
        confidence.set(kFingerNames[static_cast<size_t>(slot)], jsonlite::Value(entry.confidence));
    }
    root.set("fingers", std::move(fingers));
    root.set("confidence", std::move(confidence));
    jsonlite::Value proportions = jsonlite::Value::object();
    proportions.set("height", jsonlite::Value(map.height));
    proportions.set("arm", jsonlite::Value(map.arm_length));
    proportions.set("leg", jsonlite::Value(map.leg_length));
    proportions.set("shoulder", jsonlite::Value(map.shoulder_width));
    root.set("proportions", std::move(proportions));
    jsonlite::Value assumptions = jsonlite::Value::object();
    assumptions.set("forward", jsonlite::Value("0,-1,0"));
    assumptions.set("side", jsonlite::Value(map.plus_x_is_left ? "+x is the character's left"
                                                              : "+x is the character's right"));
    assumptions.set("method", jsonlite::Value(
        "geometric: spine by highest child, legs by floor reach, arms by reach and "
        "finger fan, fingers by angular order with the deviating chain as the thumb"));
    root.set("assumptions", std::move(assumptions));
    return root;
}

}  // namespace rig_map
