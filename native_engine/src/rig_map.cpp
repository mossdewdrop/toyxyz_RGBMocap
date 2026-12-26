#include "rig_map.h"

#include <algorithm>
#include <cctype>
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

// The child `from` reaches furthest away, with that distance. Distance rather than the
// projection along the limb's axis: a foot reaches forward as well as down, and judging its
// toe by the projection made the toe look half as long as it is.
int furthest_child(const Rig& rig, int from, double& away_out, bool skip_helpers = false) {
    int best = -1;
    double best_away = -1.0;
    const std::array<double, 3>& here = rig.bones[static_cast<std::size_t>(from)].rest;
    for (const int child : rig.children[static_cast<std::size_t>(from)]) {
        // A controller parked at the end of a limb (腕xcIK.L sits past the elbow) is the
        // furthest child and would end the chain on itself; the limb continues through
        // the bones that deform.
        if (skip_helpers && rig.bones[static_cast<std::size_t>(child)].hint == "helper") continue;
        const double away = distance(here, rig.bones[static_cast<std::size_t>(child)].rest);
        if (away > best_away) {
            best_away = away;
            best = child;
        }
    }
    if (best < 0 && skip_helpers) return furthest_child(rig, from, away_out, false);
    away_out = best_away;
    return best;
}

// Follows a limb outward from its root: at every joint the child that carries the limb
// furthest along `axis` wins, and the walk ends at the palm or the ball of the foot — the
// joint that fans out into several outward branches, however long they are. Detecting the
// hand as "the first joint with four children" misreads real rigs: this one hangs a ring of
// twelve helper bones off each wrist and three more off each elbow, so the arm stopped at
// its clavicle and the shoulder, upper arm and forearm slots came out empty. A rig that
// splits its wrist or ankle — a hair-thin joint feeding the hand or foot — is followed
// through it; the caller drops the joint the slots have no room for.
std::vector<int> limb_chain(const Rig& rig, int start, const std::array<double, 3>& axis) {
    const auto outward = [&](int bone) {
        int count = 0;
        const std::array<double, 3>& at = rig.bones[static_cast<size_t>(bone)].rest;
        for (const int child : rig.children[static_cast<size_t>(bone)]) {
            const std::array<double, 3>& point = rig.bones[static_cast<size_t>(child)].rest;
            if (dot({point[0] - at[0], point[1] - at[1], point[2] - at[2]}, axis) > 1e-6)
                ++count;
        }
        return count;
    };
    constexpr double kShort = 0.25;
    std::vector<int> chain{start};
    double previous = 0.0;
    int walk = start;
    for (int step = 0; step < 8; ++step) {
        if (chain.size() >= 3 && outward(walk) >= 3) break;
        double away = 0.0;
        const int next = furthest_child(rig, walk, away, true);
        if (next < 0) break;
        if (previous > 1e-6 && away < kShort * previous) {
            // Too short to be a segment. It is the palm itself when it fans out, which is
            // where a split wrist lands: the forearm ends on the joint and the hand starts
            // a couple of centimetres past it. Otherwise the limb has already ended.
            if (outward(next) >= 3) {
                chain.push_back(next);
                break;
            }
            double beyond = 0.0;
            const int past = furthest_child(rig, next, beyond, true);
            if (past < 0 || beyond < kShort * previous) break;
            chain.push_back(next);
            chain.push_back(past);
            walk = past;
            previous = beyond;
            continue;
        }
        chain.push_back(next);
        walk = next;
        previous = away;
    }
    return chain;
}

// The point a limb reaches furthest out, which sets the direction it runs in.
std::array<double, 3> limb_axis(const Rig& rig, int root) {
    std::array<double, 3> best = rig.bones[static_cast<size_t>(root)].rest;
    double best_reach = 0.0;
    const std::array<double, 3> origin = rig.bones[static_cast<size_t>(root)].rest;
    std::vector<int> queue{root};
    while (!queue.empty()) {
        const int bone = queue.back();
        queue.pop_back();
        const std::array<double, 3>& point = rig.bones[static_cast<size_t>(bone)].rest;
        const std::array<double, 3> delta{point[0] - origin[0], point[1] - origin[1],
                                          point[2] - origin[2]};
        const double reach = std::sqrt(dot(delta, delta));
        if (reach > best_reach) {
            best_reach = reach;
            best = point;
        }
        for (const int child : rig.children[static_cast<size_t>(bone)]) queue.push_back(child);
    }
    return direction(origin, best);
}

// More joints than slots. A joint the limb passes straight through — the forearm ends on
// it, the hand starts a hair past it — is a split wrist or ankle and goes first; otherwise
// the tip goes, which is the end of a toe. The root is never dropped.
void trim_chain(const Rig& rig, std::vector<int>& chain) {
    const auto rest_of = [&](size_t index) {
        return rig.bones[static_cast<size_t>(chain[index])].rest;
    };
    while (chain.size() > 4) {
        size_t drop = chain.size() - 1;
        for (size_t index = 1; index + 1 < chain.size(); ++index) {
            const double incoming = distance(rest_of(index - 1), rest_of(index));
            const double outgoing = distance(rest_of(index), rest_of(index + 1));
            if (outgoing < 0.15 * incoming) {
                drop = index;
                break;
            }
        }
        chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(drop));
    }
}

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
        if (const jsonlite::Value* value = entry.find("name_hint"))
            bone.hint = value->text();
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

// A vocabulary pass, run before geometry and only for bones whose names say something.
// Mixamo, VRM, MMD and the DCCs' default humanoids name their joints with the same few words,
// in English or Japanese, so a name is worth a slot at high confidence. Geometry still fills
// every slot a name does not claim: a rig of `Bone_NNN` gets exactly the answer it got before.
struct NameRule {
    const char* token;
    int slot;     // body slot, the left one for a side rule
    bool sided;
};

const NameRule kNameRules[] = {
    {"forearm", 18, true},  {"lowerarm", 18, true}, {"elbow", 18, true},
    {"ひじ", 18, true},      {"肘", 18, true},
    {"upleg", 1, true},     {"upperleg", 1, true},  {"thigh", 1, true},
    {"太もも", 1, true},      {"もも", 1, true},
    {"shoulder", 13, true}, {"clavicle", 13, true}, {"collar", 13, true}, {"肩", 13, true},
    {"hand", 20, true},     {"wrist", 20, true},    {"手首", 20, true},
    {"arm", 16, true},      {"腕", 16, true},
    {"foot", 7, true},      {"ankle", 7, true},     {"足首", 7, true},
    {"toe", 10, true},      {"つま先", 10, true},
    {"shin", 4, true},      {"calf", 4, true},      {"knee", 4, true},
    {"すね", 4, true},       {"ひざ", 4, true},
    {"leg", 4, true},
    {"head", 15, false},    {"頭", 15, false},
    {"neck", 12, false},    {"首", 12, false},
    {"spine2", 9, false},   {"spine1", 6, false},   {"spine", 3, false},
    {"上半身2", 6, false},   {"上半身", 3, false},
    {"hips", 0, false},     {"pelvis", 0, false},   {"hip", 0, false},
    {"下半身", 0, false},    {"骨盤", 0, false},
};

std::string lowered(std::string text) {
    for (char& letter : text) letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
    return text;
}

// A bare side letter only counts as its own token: "_l" must not fire inside "_lowerarm".
bool has_side_token(const std::string& name, char letter) {
    size_t start = 0;
    while (start < name.size()) {
        size_t stop = start;
        while (stop < name.size() && name[stop] != '_' && name[stop] != '.' &&
               name[stop] != '-' && name[stop] != ' ' && name[stop] != ':')
            ++stop;
        if (stop - start == 1 && name[start] == letter) return true;
        start = stop + 1;
    }
    return false;
}

bool mentions_left(const std::string& name) {
    return name.find("left") != std::string::npos || name.find("左") != std::string::npos ||
           has_side_token(name, 'l');
}

bool mentions_right(const std::string& name) {
    return name.find("right") != std::string::npos || name.find("右") != std::string::npos ||
           has_side_token(name, 'r');
}

// The body slot a bone's own name claims, or -1. Sides come from the name, never from the
// geometry: a named rig states its own left, and the geometry pass is the one that guesses.
int slot_from_name(const std::string& raw) {
    const std::string name = lowered(raw);
    const bool left = mentions_left(name);
    const bool right = mentions_right(name);
    for (const NameRule& rule : kNameRules) {
        if (name.find(rule.token) == std::string::npos) continue;
        if (!rule.sided) return rule.slot;
        if (left == right) return -1;   // a side word is required, and only one
        return rule.slot + (left ? 0 : 1);
    }
    return -1;
}

Map infer(const Rig& rig) {
    Map map;
    const int count = static_cast<int>(rig.bones.size());
    const double height = rig.height > 0.0 ? rig.height : 1.0;
    // Names first: a bone whose own name claims a slot keeps it, and geometry fills the rest.
    // A rig that names both a chest and an upper chest (VRM humanoids: Spine, Chest,
    // UpperChest) has three spine segments for the three torso slots, so the chest takes
    // Spine1 and the upper chest Spine2. A lone chest claims the top slot instead.
    {
        int upper = -1;
        int chest = -1;
        for (int index = 0; index < count; ++index) {
            const std::string name = lowered(rig.bones[static_cast<size_t>(index)].name);
            const bool is_upper = name.find("upperchest") != std::string::npos ||
                                  name.find("upper_chest") != std::string::npos ||
                                  name.find("upper chest") != std::string::npos;
            if (is_upper) {
                if (upper < 0) upper = index;
            } else if (name.find("chest") != std::string::npos && chest < 0) {
                chest = index;
            }
        }
        if (upper >= 0)
            map.body[9] = {rig.bones[static_cast<size_t>(upper)].name, 0.95};
        if (chest >= 0)
            map.body[upper >= 0 ? 6 : 9] = {rig.bones[static_cast<size_t>(chest)].name, 0.95};
    }
    for (const Bone& bone : rig.bones) {
        const int slot = slot_from_name(bone.name);
        if (slot < 0) continue;
        if (!map.body[static_cast<size_t>(slot)].bone.empty()) continue;
        map.body[static_cast<size_t>(slot)] = {bone.name, 0.95};
    }
    // Geometry writes only into slots no name claimed.
    const auto place = [&](int slot, const std::string& name, double confidence) {
        if (!map.body[static_cast<size_t>(slot)].bone.empty()) return;
        map.body[static_cast<size_t>(slot)] = {name, confidence};
    };
    // Cloth and controllers both sit where anatomy sits: a skirt reaches the floor from the
    // pelvis, and so does an MMD IK parent (足IK親), which used to take the thigh slot from
    // the real leg. The importer's hint is what tells them apart from a limb; a rig whose
    // names say nothing keeps the geometry-only answer.
    const auto not_anatomy = [&](int bone) {
        const std::string& hint = rig.bones[static_cast<size_t>(bone)].hint;
        return hint == "accessory" || hint == "helper";
    };
    // A thigh is the knee's parent. When a name claimed the knee (ひざ.L) the bone it hangs
    // off is the thigh, and that is the one fact a symmetric-pair search cannot see on an MMD
    // rig: its thighs hang off 腰キャンセル under 下半身, which is a sibling of the spine's
    // 上半身 and never on the spine the pair search walks.
    for (const std::array<int, 2>& pair : {std::array<int, 2>{1, 4}, std::array<int, 2>{2, 5}}) {
        if (!map.body[static_cast<size_t>(pair[0])].bone.empty()) continue;
        const std::string& knee = map.body[static_cast<size_t>(pair[1])].bone;
        if (knee.empty()) continue;
        for (int index = 0; index < count; ++index) {
            if (rig.bones[static_cast<size_t>(index)].name != knee) continue;
            const int parent = rig.bones[static_cast<size_t>(index)].parent;
            if (parent >= 0 && !not_anatomy(parent))
                map.body[static_cast<size_t>(pair[0])] = {
                    rig.bones[static_cast<size_t>(parent)].name, 0.9};
            break;
        }
    }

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

    // -- the pelvis: where the legs leave the spine -----------------------------
    // A height ratio names the pelvis badly — a hip joint a centimetre either side of the
    // threshold takes both legs with it, because they hang from the bone above the one the
    // slot picked. The legs are the chains that reach the floor, so the pelvis is the
    // spine bone they come from and the ratio is only the fallback.
    const double floor_limit = rig.floor + 0.12 * height;
    std::vector<int> legs;
    int hips_bone = -1;
    for (const int bone : spine) {
        if (bone == neck_bone) break;
        std::vector<int> here;
        for (const int child : rig.children[static_cast<size_t>(bone)])
            if (min_z[static_cast<size_t>(child)] <= floor_limit &&
                at_height(child) <= at_height(bone) + 0.02 * height)
                here.push_back(child);
        // A skirt or a cape reaches the floor from the pelvis too, and so does an MMD IK
        // parent (足IK親, a child of the master root at floor height). A candidate set that
        // is nothing but those is not where the legs leave the spine — keep walking instead
        // of naming a controller a thigh.
        if (std::all_of(here.begin(), here.end(), not_anatomy)) continue;
        here.erase(std::remove_if(here.begin(), here.end(), not_anatomy), here.end());
        // A pair on opposite sides of the midline and far enough apart to be two legs.
        // Taking any two floor-reaching children named a stray helper chain hanging beside
        // the pelvis as the left leg.
        std::vector<int> pair;
        for (const int first : here)
            for (const int second : here)
                if (pair.empty() && first != second &&
                    rig.bones[static_cast<size_t>(first)].rest[0] *
                            rig.bones[static_cast<size_t>(second)].rest[0] < 0.0 &&
                    std::fabs(rig.bones[static_cast<size_t>(first)].rest[0] -
                              rig.bones[static_cast<size_t>(second)].rest[0]) >
                        0.06 * height)
                    pair = {first, second};
        if (pair.empty()) continue;
        std::sort(pair.begin(), pair.end(), [&](int first, int second) {
            return depth[static_cast<size_t>(first)] > depth[static_cast<size_t>(second)];
        });
        legs = pair;
        hips_bone = bone;
        break;
    }
    if (hips_bone < 0) {
        hips_bone = spine.front();
        for (const int bone : spine)
            if (at_height(bone) < rig.floor + 0.62 * height) hips_bone = bone;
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
        place(kTorsoSlots[rank], name_of(bone), 0.85);
    }
    place(0, name_of(hips_bone), 0.9);            // Hips
    place(12, name_of(neck_bone), 0.85);          // Neck
    place(15, name_of(head_bone), 0.8);           // Head

    // -- legs -------------------------------------------------------------------
    if (legs.size() > 2) legs.resize(2);

    struct Limb {
        int root = -1;
        std::vector<int> chain;
    };
    std::map<int, Limb> leg_by_side;   // +1 = the character's left
    for (const int leg : legs) {
        Limb limb;
        limb.root = leg;
        limb.chain = limb_chain(rig, leg, limb_axis(rig, leg));
        trim_chain(rig, limb.chain);
        leg_by_side[subtree_min_x_sign(rig, leg)] = limb;
    }
    // Which way the character faces, from its own legs: the toe sits ahead of the ankle, and
    // with no toe bones the knee still bends forward. The map's whole convention hangs on it —
    // facing -y, +x is the character's left; facing +y the sides are mirrored — and a rig
    // authored the other way round used to get every left slot filled from the right.
    {
        std::array<double, 3> sum{0.0, 0.0, 0.0};
        int counted = 0;
        for (const auto& entry : leg_by_side) {
            const std::vector<int>& chain = entry.second.chain;
            if (chain.size() < 3) continue;
            const std::array<double, 3>& hip = rig.bones[static_cast<size_t>(chain[0])].rest;
            const std::array<double, 3>& knee = rig.bones[static_cast<size_t>(chain[1])].rest;
            const size_t ankle_at = chain.size() >= 4 ? 2 : chain.size() - 1;
            const std::array<double, 3>& ankle =
                rig.bones[static_cast<size_t>(chain[ankle_at])].rest;
            if (chain.size() >= 4) {
                const std::array<double, 3>& toe =
                    rig.bones[static_cast<size_t>(chain[3])].rest;
                sum[0] += toe[0] - ankle[0];
                sum[1] += toe[1] - ankle[1];
            } else {
                // No toe: the knee led forward of the hip-to-ankle line, by how much is what
                // says which way the leg bends.
                const std::array<double, 3> line{ankle[0] - hip[0], ankle[1] - hip[1],
                                                 ankle[2] - hip[2]};
                const double length = std::sqrt(dot(line, line));
                if (length < 1e-6) continue;
                const std::array<double, 3> unit{line[0] / length, line[1] / length,
                                                 line[2] / length};
                const std::array<double, 3> knee_out{knee[0] - hip[0], knee[1] - hip[1],
                                                     knee[2] - hip[2]};
                const double along = dot(knee_out, unit);
                sum[0] += knee_out[0] - unit[0] * along;
                sum[1] += knee_out[1] - unit[1] * along;
            }
            ++counted;
        }
        const double forward_y = counted > 0 ? sum[1] : -1.0;
        // Facing -y keeps the convention the map is written in; facing +y mirrors the sides.
        if (forward_y > 0.0) map.plus_x_is_left = false;
    }

    auto fill_leg = [&](int sign, int up_slot, int knee_slot, int foot_slot, int toe_slot) {
        const auto found = leg_by_side.find(sign);
        if (found == leg_by_side.end()) return;
        const std::vector<int>& chain_bones = found->second.chain;
        const int slots[4] = {up_slot, knee_slot, foot_slot, toe_slot};
        for (int index = 0; index < 4; ++index) {
            if (index >= static_cast<int>(chain_bones.size())) continue;
            place(slots[index],
                  rig.bones[static_cast<size_t>(chain_bones[static_cast<size_t>(index)])].name,
                  index < 3 ? 0.95 : 0.8);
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
    // VRM rigs hang the arms off an UpperChest that only extends the chest; walk down
    // through single-child anatomy extensions until the fan-bearing arm forks appear.
    int arms_root = chest_bone;
    while (true) {
        int only = -1;
        int anatomy_children = 0;
        for (const int child : rig.children[static_cast<size_t>(arms_root)]) {
            if (not_anatomy(child)) continue;
            ++anatomy_children;
            only = child;
        }
        if (anatomy_children != 1 || !subtree_has_fan(rig, only)) break;
        arms_root = only;
    }
    struct Candidate {
        int bone = -1;
        double reach = 0.0;
        bool fan = false;
    };
    std::vector<Candidate> arms;
    for (const int child : rig.children[static_cast<size_t>(arms_root)]) {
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
    std::sort(arms.begin(), arms.end(), [&](const Candidate& first, const Candidate& second) {
        const bool left_accessory = not_anatomy(first.bone);
        const bool right_accessory = not_anatomy(second.bone);
        if (left_accessory != right_accessory) return right_accessory;
        if (first.fan != second.fan) return first.fan;
        return first.reach > second.reach;
    });
    if (arms.size() > 2) arms.resize(2);

    std::map<int, Limb> arm_by_side;
    for (const Candidate& arm : arms) {
        Limb limb;
        limb.root = arm.bone;
        // Shoulder, upper arm, forearm, hand — plus whatever the rig splits its wrist into.
        limb.chain = limb_chain(rig, arm.bone, limb_axis(rig, arm.bone));
        trim_chain(rig, limb.chain);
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
            place(slot,
                  rig.bones[static_cast<size_t>(chain_bones[static_cast<size_t>(index)])].name,
                  index == 0 ? 0.85 : 0.9);
        }
    };
    fill_arm(map.plus_x_is_left ? +1 : -1, 13, 16, 18, 20);   // LeftShoulder, LeftArm, LeftForeArm, LeftHand
    fill_arm(map.plus_x_is_left ? -1 : +1, 14, 17, 19, 21);   // Right...

    // -- fingers: the fan under each hand ---------------------------------------
    auto fill_fingers = [&](int sign, int side_index) {
        const auto found = arm_by_side.find(sign);
        // The hand a name claimed is the hand. The chain walk can stop short on a rig whose
        // wrist is split by twist bones (MMD's 腕捩/手捩), and the finger roots hang off the
        // bone the map already names — so that bone is asked first, the chain second.
        int hand = -1;
        {
            const int slot_hand = side_index == 0 ? 20 : 21;
            const std::string& named = map.body[static_cast<std::size_t>(slot_hand)].bone;
            for (int index = 0; !named.empty() && index < count; ++index)
                if (rig.bones[static_cast<std::size_t>(index)].name == named) {
                    hand = index;
                    break;
                }
        }
        if (hand < 0) {
            if (found == arm_by_side.end()) return;
            const std::vector<int>& chain_bones = found->second.chain;
            if (chain_bones.empty()) return;
            hand = chain_bones.back();
        }
        const std::vector<int>& roots = rig.children[static_cast<std::size_t>(hand)];
        if (roots.empty()) return;

        // A hand whose fingers are named says which is which; the angular order below is the
        // fallback for the anonymous ones. MMD and Mixamo both name them, in their own ways.
        {
            static const std::pair<const char*, int> kFingerWords[] = {
                {"thumb", 0}, {"index", 1}, {"middle", 2}, {"ring", 3}, {"pinky", 4},
                {"little", 4}, {"親指", 0}, {"人指", 1}, {"中指", 2}, {"薬指", 3},
                {"小指", 4}};
            const int first_slot[5] = {0, 3, 6, 9, 12};
            int named = 0;
            for (const int root : roots) {
                const std::string name = lowered(rig.bones[static_cast<size_t>(root)].name);
                int finger = -1;
                for (const auto& [word, index] : kFingerWords)
                    if (name.find(word) != std::string::npos) {
                        finger = index;
                        break;
                    }
                if (finger < 0) continue;
                int walk = root;
                for (int segment = 0; segment < 3 && walk >= 0; ++segment) {
                    const int slot = side_index * 15 + first_slot[finger] + segment;
                    if (map.fingers[static_cast<size_t>(slot)].bone.empty())
                        map.fingers[static_cast<size_t>(slot)] = {
                            rig.bones[static_cast<size_t>(walk)].name, 0.9};
                    walk = deepest_child(rig, depth, walk);
                }
                ++named;
            }
            if (named > 0) return;
        }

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
        "geometric: spine by highest child, pelvis where the two floor-reaching legs "
        "leave the spine, limbs by the child furthest from each joint until a palm or "
        "foot fans out, split wrists and ankles folded back to the slot count, fingers by "
        "angular order with the deviating chain as the thumb"));
    root.set("assumptions", std::move(assumptions));
    return root;
}

}  // namespace rig_map
