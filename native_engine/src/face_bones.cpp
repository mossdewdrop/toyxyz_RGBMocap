#include "face_bones.h"

#include <algorithm>

namespace face_bones {
namespace {

// The table, in one place: name, rest position in interocular distances, and the
// ranges the drives below may reach. Numbers are anthropometry in interocular units —
// one unit is about 6.3 cm on an adult face, so 0.24 is the 1.5 cm the design allows a
// jaw slide and 0.25 the 1.6 cm an upper lid travels.
struct Entry {
    const char* name;
    double at[3];
    bool rotates;
    bool translates;
    double limit_shift;
    double limit_rotate;
};

constexpr Entry kTable[kCount] = {
    // The jaw has a hinge, so it rotates; its slide is a separate point so a rig may
    // bind the translation without reconstructing the rotation.
    {"jaw",          {0.0, 0.55, -0.30}, true,  false, 0.0,  22.0},
    {"jawSlide",     {0.0, 0.85, 0.30},  false, true,  0.24, 0.0},
    // The eyeballs sit one interocular distance apart, a little behind the lids.
    {"eye.L",        {-0.50, 0.05, -0.20}, true, false, 0.0, 25.0},
    {"eye.R",        {0.50, 0.05, -0.20},  true, false, 0.0, 25.0},
    // Lids and brows are surface points: moved, never rotated. The upper lid starts
    // just above the eyeball's centre line and the lower lid below it, so a blink
    // closes the aperture from both sides the way a real lid pair does.
    {"lidUpper.L",   {-0.50, -0.01, 0.15}, false, true, 0.25, 0.0},
    {"lidUpper.R",   {0.50, -0.01, 0.15},  false, true, 0.25, 0.0},
    {"lidLower.L",   {-0.50, 0.11, 0.15},  false, true, 0.15, 0.0},
    {"lidLower.R",   {0.50, 0.11, 0.15},   false, true, 0.15, 0.0},
    {"browInner.L",  {-0.16, -0.22, 0.10}, false, true, 0.19, 0.0},
    {"browInner.R",  {0.16, -0.22, 0.10},  false, true, 0.19, 0.0},
    {"browOuter.L",  {-0.55, -0.20, 0.05}, false, true, 0.19, 0.0},
    {"browOuter.R",  {0.55, -0.20, 0.05},  false, true, 0.19, 0.0},
    {"mouthCorner.L", {-0.45, 0.42, 0.15}, false, true, 0.24, 0.0},
    {"mouthCorner.R", {0.45, 0.42, 0.15},  false, true, 0.24, 0.0},
    {"lipUpperMid",  {0.0, 0.33, 0.30},   false, true, 0.16, 0.0},
    {"lipLowerMid",  {0.0, 0.45, 0.28},   false, true, 0.16, 0.0},
    {"cheek.L",      {-0.45, 0.15, 0.10}, false, true, 0.24, 0.0},
    {"cheek.R",      {0.45, 0.15, 0.10},  false, true, 0.24, 0.0},
    // The nose tip carries the squint and the cheek lift a rigger wants to see there.
    {"nose",         {0.0, 0.0, 0.55},    true, false, 0.0, 4.0},
    // Reserved: nothing drives it yet, so it is exported at rest and never keyed.
    {"tongue",       {0.0, 0.45, 0.25},   false, true, 0.0, 0.0},
};

// Where each bone sits in kTable, by name, so the drives below read as the design
// rather than as indices.
enum Slot {
    kJaw, kJawSlide, kEyeL, kEyeR, kLidUpperL, kLidUpperR, kLidLowerL, kLidLowerR,
    kBrowInnerL, kBrowInnerR, kBrowOuterL, kBrowOuterR, kMouthCornerL, kMouthCornerR,
    kLipUpperMid, kLipLowerMid, kCheekL, kCheekR, kNose, kTongue,
};

double clamp(double value, double low, double high) {
    return std::max(low, std::min(high, value));
}

// The jaw opens by swinging the chin down and back: a negative rotation about the
// face's +x axis (y is down, z towards the camera, so -x turns the chin away).
void drive_jaw(const face::Params& values, Pose& pose) {
    pose.rotate[kJaw][0] = -22.0 * clamp(values.jaw_open, 0.0, 1.0);
    pose.shift[kJawSlide][0] = 0.24 * clamp(values.jaw_side, -1.0, 1.0);
    pose.shift[kJawSlide][2] = 0.24 * clamp(values.jaw_forward, -1.0, 1.0);
}

void drive_eyes(const face::Params& values, Pose& pose) {
    // Gaze is the one parameter the stage can withhold, so an all-zero pair means the
    // eyes are not driven rather than that they look straight ahead.
    const double across = clamp(values.gaze_x, -1.0, 1.0);
    const double down = clamp(values.gaze_y, -1.0, 1.0);
    for (const int eye : {kEyeL, kEyeR}) {
        pose.rotate[eye][0] = -25.0 * down;
        pose.rotate[eye][1] = 25.0 * across;
    }
}

void drive_lids(const face::Params& values, Pose& pose) {
    const auto lid = [&](int upper, int lower, double blink, double squint) {
        const double shut = clamp(blink, 0.0, 1.0);
        const double tight = clamp(squint, 0.0, 1.0);
        pose.shift[upper][1] = 0.25 * shut;
        pose.shift[lower][1] = -0.095 * (shut + 0.5 * tight);
    };
    lid(kLidUpperL, kLidLowerL, values.blink_left, values.squint_left);
    lid(kLidUpperR, kLidLowerR, values.blink_right, values.squint_right);
}

void drive_brows(const face::Params& values, Pose& pose) {
    const auto brow = [&](int inner, int outer, double sign, double up, double toward) {
        // y up is negative in the face frame; the inner end also travels towards the
        // nose, which is -x on the subject's left and +x on the right.
        const double lift = -0.19 * clamp(up, -1.0, 1.0);
        pose.shift[inner][1] = lift;
        pose.shift[outer][1] = lift;
        pose.shift[inner][0] = -0.19 * sign * clamp(toward, -1.0, 1.0);
    };
    brow(kBrowInnerL, kBrowOuterL, +1.0, values.brow_up_left, values.brow_inner_left);
    brow(kBrowInnerR, kBrowOuterR, -1.0, values.brow_up_right, values.brow_inner_right);
}

void drive_mouth(const face::Params& values, Pose& pose) {
    const auto corner = [&](int bone, double sign, double up, double wide) {
        pose.shift[bone][1] = -0.24 * clamp(up, -1.0, 1.0);
        pose.shift[bone][0] = sign * 0.24 * clamp(wide, -1.0, 1.0);
    };
    corner(kMouthCornerL, -1.0, values.mouth_corner_up_left, values.mouth_wide);
    corner(kMouthCornerR, +1.0, values.mouth_corner_up_right, values.mouth_wide);
    // The lips meet in the middle under a pucker and roll over themselves otherwise.
    const double pucker = clamp(values.lip_pucker, -1.0, 1.0);
    pose.shift[kLipUpperMid][1] = -0.16 * 0.5 * clamp(values.lip_roll_upper, 0.0, 1.0) -
                                  0.16 * 0.5 * std::max(0.0, pucker);
    pose.shift[kLipLowerMid][1] = -0.16 * 0.5 * clamp(values.lip_roll_lower, 0.0, 1.0) +
                                  0.16 * 0.5 * std::max(0.0, pucker);
}

void drive_cheeks(const face::Params& values, Pose& pose) {
    pose.shift[kCheekL][1] = -0.24 * clamp(values.cheek_up_left, 0.0, 1.0);
    pose.shift[kCheekR][1] = -0.24 * clamp(values.cheek_up_right, 0.0, 1.0);
    const double tight = 0.5 * (clamp(values.squint_left, 0.0, 1.0) +
                                clamp(values.squint_right, 0.0, 1.0));
    const double lifted = 0.5 * (clamp(values.cheek_up_left, 0.0, 1.0) +
                                 clamp(values.cheek_up_right, 0.0, 1.0));
    pose.rotate[kNose][0] = -4.0 * (0.5 * tight + 0.5 * lifted);
}

}  // namespace

const std::vector<std::string>& names() {
    static const std::vector<std::string> list = [] {
        std::vector<std::string> names;
        for (const Entry& entry : kTable) names.emplace_back(entry.name);
        return names;
    }();
    return list;
}

const std::vector<Rest>& rest() {
    static const std::vector<Rest> list = [] {
        std::vector<Rest> rests;
        for (const Entry& entry : kTable) {
            Rest bone;
            bone.at = {entry.at[0], entry.at[1], entry.at[2]};
            bone.rotates = entry.rotates;
            bone.translates = entry.translates;
            rests.push_back(bone);
        }
        return rests;
    }();
    return list;
}

const std::vector<Range>& limits() {
    static const std::vector<Range> list = [] {
        std::vector<Range> ranges;
        for (const Entry& entry : kTable) {
            Range range;
            range.shift = entry.limit_shift;
            range.rotate = entry.limit_rotate;
            ranges.push_back(range);
        }
        return ranges;
    }();
    return list;
}

Pose pose(const face::Params& values) {
    Pose result;
    drive_jaw(values, result);
    drive_eyes(values, result);
    drive_lids(values, result);
    drive_brows(values, result);
    drive_mouth(values, result);
    drive_cheeks(values, result);
    result.gaze_driven = values.gaze_x != 0.0 || values.gaze_y != 0.0;
    return result;
}

}  // namespace face_bones
