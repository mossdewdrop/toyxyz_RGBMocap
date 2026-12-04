#include "face_arkit.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>

#include "face_params.h"

namespace face_arkit {
namespace {

int channel_of(const char* wanted) {
    const std::vector<std::string>& names = face::names();
    for (size_t index = 0; index < names.size(); ++index)
        if (names[index] == wanted) return static_cast<int>(index);
    return -1;
}

}  // namespace

const std::vector<Weight>& weights() {
    // A positive scale uses the channel as it is; a negative one uses its mirror, so a channel that
    // drives a pair of weights in opposite directions (a gaze, a jaw that slides either way) appears
    // twice and each copy is rectified. A channel that only ever travelled together stays one
    // weight: the two brows inner-up are the same motion in this stage, and so are the cheek raisers
    // of a wide mouth.
    static const std::vector<Weight> table = {
        {"jawOpen", channel_of("jaw_open"), 1.0},
        {"jawLeft", channel_of("jaw_side"), -1.0},
        {"jawRight", channel_of("jaw_side"), 1.0},
        {"jawForward", channel_of("jaw_forward"), 1.0},
        {"eyeBlink_L", channel_of("blink_left"), 1.0},
        {"eyeBlink_R", channel_of("blink_right"), 1.0},
        {"eyeSquint_L", channel_of("squint_left"), 1.0},
        {"eyeSquint_R", channel_of("squint_right"), 1.0},
        {"browOuterUp_L", channel_of("brow_up_left"), 1.0},
        {"browOuterUp_R", channel_of("brow_up_right"), 1.0},
        {"browInnerUp", channel_of("brow_inner_left"), 1.0},
        {"mouthSmile_L", channel_of("mouth_corner_up_left"), 1.0},
        {"mouthSmile_R", channel_of("mouth_corner_up_right"), 1.0},
        {"mouthStretch_L", channel_of("mouth_wide"), 1.0},
        {"mouthStretch_R", channel_of("mouth_wide"), 1.0},
        {"mouthPucker", channel_of("lip_pucker"), 1.0},
        {"mouthRollUpper", channel_of("lip_roll_upper"), 1.0},
        {"mouthRollLower", channel_of("lip_roll_lower"), 1.0},
        {"cheekSquint_L", channel_of("cheek_up_left"), 1.0},
        {"cheekSquint_R", channel_of("cheek_up_right"), 1.0},
        {"eyeLookOut_L", channel_of("gaze_x"), 1.0},
        {"eyeLookIn_R", channel_of("gaze_x"), 1.0},
        {"eyeLookIn_L", channel_of("gaze_x"), -1.0},
        {"eyeLookOut_R", channel_of("gaze_x"), -1.0},
        {"eyeLookUp_L", channel_of("gaze_y"), 1.0},
        {"eyeLookUp_R", channel_of("gaze_y"), 1.0},
        {"eyeLookDown_L", channel_of("gaze_y"), -1.0},
        {"eyeLookDown_R", channel_of("gaze_y"), -1.0},
    };
    return table;
}

const std::vector<std::string>& canonical() {
    // Apple's list (ARFaceAnchor.BlendShapeLocation), alphabetical as the API reports it.
    static const std::vector<std::string> names{
        "browDown_L", "browDown_R", "browInnerUp", "browOuterUp_L", "browOuterUp_R",
        "cheekPuff", "cheekSquint_L", "cheekSquint_R",
        "eyeBlink_L", "eyeBlink_R", "eyeLookDown_L", "eyeLookDown_R", "eyeLookIn_L",
        "eyeLookIn_R", "eyeLookOut_L", "eyeLookOut_R", "eyeLookUp_L", "eyeLookUp_R",
        "eyeSquint_L", "eyeSquint_R", "eyeWide_L", "eyeWide_R",
        "jawForward", "jawLeft", "jawOpen", "jawRight",
        "mouthClose", "mouthDimple_L", "mouthDimple_R", "mouthFrown_L", "mouthFrown_R",
        "mouthFunnel", "mouthLeft", "mouthLowerDown_L", "mouthLowerDown_R", "mouthPress_L",
        "mouthPress_R", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
        "mouthShrugLower", "mouthShrugUpper", "mouthSmile_L", "mouthSmile_R",
        "mouthStretch_L", "mouthStretch_R", "mouthUpperUp_L", "mouthUpperUp_R",
        "noseSneer_L", "noseSneer_R", "tongueOut"};
    return names;
}

const std::vector<std::string>& pose_channels() {
    static const std::vector<std::string> names{"head_yaw", "head_pitch", "head_roll"};
    return names;
}

const std::vector<MmdMorph>& mmd_morphs() {
    // まばたき is the blink, the vowels are the mouth shapes MMD animates, ジト目 narrows the
    // eyes, 笑い raises the cheeks, びっくり lifts the brows. A side pair takes the larger of
    // the two, which the consumers apply.
    static const std::vector<MmdMorph> table = {
        {"まばたき", "eyeBlink_L", "eyeBlink_R"}, {"あ", "jawOpen", nullptr},
        {"い", "mouthStretch_L", "mouthStretch_R"}, {"う", "mouthPucker", nullptr},
        {"左嘴角上", "mouthSmile_L", nullptr},      {"右嘴角上", "mouthSmile_R", nullptr},
        {"ジト目", "eyeSquint_L", "eyeSquint_R"},   {"笑い", "cheekSquint_L", "cheekSquint_R"},
        {"びっくり", "browOuterUp_L", "browOuterUp_R"},
    };
    return table;
}

std::vector<float> compute(const std::vector<float>& values, int64_t frames) {
    const size_t channels = face::names().size();
    const std::vector<Weight>& table = weights();
    std::vector<float> out(static_cast<size_t>(frames) * table.size(), 0.0f);
    for (int64_t frame = 0; frame < frames; ++frame) {
        const size_t row = static_cast<size_t>(frame) * channels;
        if (row + channels > values.size()) break;
        for (size_t index = 0; index < table.size(); ++index) {
            const Weight& weight = table[index];
            if (weight.channel < 0) continue;
            const double value = weight.scale * values[row + static_cast<size_t>(weight.channel)];
            out[static_cast<size_t>(frame) * table.size() + index] =
                static_cast<float>(std::min(1.0, std::max(0.0, value)));
        }
    }
    return out;
}

std::string key(const std::string& name) {
    // A side is spelled `_L` (Blender, Unreal), `L` or `Left` (Apple's own API) and the rest of
    // the name is camelCased or not: `browDown_L`, `browDownL` and `browDownLeft` are one weight.
    std::string flat;
    for (const char letter : name)
        if (letter != '_' && letter != ' ' && letter != '-' && letter != '.')
            flat.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(letter))));
    std::string side;
    for (const char* word : {"left", "right"}) {
        const std::string suffix(word);
        if (flat.size() > suffix.size() && flat.compare(flat.size() - suffix.size(),
                                                        suffix.size(), suffix) == 0) {
            side = suffix;
            flat.resize(flat.size() - suffix.size());
            break;
        }
    }
    if (side.empty() && flat.size() > 1 && (flat.back() == 'l' || flat.back() == 'r')) {
        side = flat.back() == 'l' ? "left" : "right";
        flat.pop_back();
    }
    return flat + "|" + side;
}

std::vector<std::string> missing(const std::vector<std::string>& model_names) {
    std::set<std::string> shown;
    for (const std::string& name : model_names) shown.insert(key(name));
    std::vector<std::string> absent;
    for (const Weight& weight : weights())
        if (shown.count(key(weight.name)) == 0) absent.push_back(weight.name);
    return absent;
}

}  // namespace face_arkit
