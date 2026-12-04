// Writes a VMD for a PMX character from a retargeted take.
//
// usage: vmd_export --pmx <model.pmx> --take <take.bvh> --out <out.vmd>
//                   [--label <name>] [--print-map] [--quiet]
//
// The take is BVH. Its joints are matched to PMX bones by the explicit 52-joint
// table in src/mmd_map.cpp; a take whose joints already use PMX names is matched by
// identity, so a take written on the PMX's own hierarchy works too.
//
// What makes the file *load correctly* rather than merely parse:
//   * only bones the PMX actually has are keyed;
//   * structural bones are never keyed: a bone carrying a PMX additional-transform grant
//     (付与), the root-cancellation bone 全ての親, an IK bone and an unrotatable one. A take
//     on the PMX's own hierarchy carries them at rest, so they are *skipped*; a take that
//     actually turns one is refused, because MMD would add that motion on top of its own;
//   * every PMX IK bone is written *disabled* at frame 0, so the baked FK legs
//     are not re-solved against unanimated IK targets;
//   * each key carries the bone's rotation *relative to the nearest keyed ancestor*,
//     expressed in the bone's own rest frame, so a take joint with no PMX bone of its own
//     (Spine2) still reaches its descendants and a bone the take leaves still stays still.
//
// The coordinate change is a single documented one — take (right-handed, Y up) to
// MMD (left-handed, Y up): x, y kept, z negated for positions and a quaternion
// conjugated by diag(1,1,-1). Whether that lands the character facing the way MMD
// expects is *not* tested here; no MMD was run.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_arkit.h"
#include "../src/face_params.h"
#include "../src/mixamo.h"
#include "../src/json.h"
#include "../src/mmd_map.h"
#include "../src/pmx_axes.h"
#include "../src/sjis.h"

using jsonlite::Value;
#include "../src/pmx.h"
#include "../src/vmd_writer.h"

namespace {

using Mat3 = std::array<double, 9>;
constexpr Mat3 kIdentity{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool has_flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

std::string read_text(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

int axis_of(char letter) {
    if (letter == 'X') return 0;
    if (letter == 'Y') return 1;
    return 2;
}

Mat3 axis_rotation(int axis, double degrees) {
    const double angle = degrees * 3.14159265358979323846 / 180.0;
    const double sine = std::sin(angle);
    const double cosine = std::cos(angle);
    Mat3 out = kIdentity;
    const int a = (axis + 1) % 3;
    const int b = (axis + 2) % 3;
    out[static_cast<size_t>(a * 3 + a)] = cosine;
    out[static_cast<size_t>(a * 3 + b)] = -sine;
    out[static_cast<size_t>(b * 3 + a)] = sine;
    out[static_cast<size_t>(b * 3 + b)] = cosine;
    return out;
}

Mat3 matrix_from_order(const std::string& order, const double angles[3]) {
    Mat3 out = kIdentity;
    for (size_t index = 0; index < 3 && index < order.size(); ++index) {
        const Mat3 rotation = axis_rotation(axis_of(order[index]), angles[index]);
        Mat3 next{};
        mixamo::multiply(out.data(), rotation.data(), next.data());
        out = next;
    }
    return out;
}

// D * R * D with D = diag(1, 1, -1): the handedness change from the take's
// right-handed Y-up space to MMD's left-handed one.
Mat3 mirror_z(const Mat3& matrix) {
    Mat3 out = matrix;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            if ((row == 2) != (column == 2))
                out[static_cast<size_t>(row * 3 + column)] = -out[static_cast<size_t>(row * 3 + column)];
    return out;
}

// The reconstructed view in the terms an MMD camera key wants: where the eye is, which way it
// looks and which way is up — all in MMD axes (Y-up, left-handed, z mirrored) and PMX units.
struct CameraPose {
    std::array<double, 3> eye{{0.0, 0.0, 0.0}};
    std::array<double, 3> forward{{0.0, 0.0, 1.0}};
    std::array<double, 3> up{{0.0, 1.0, 0.0}};
    double fov = 30.0;
};

// The euler angles an MMD camera key stores for a given view. MMD's camera looks along +Z with
// +Y up, while this engine's view is a basis in a Z-up frame — the same relationship MMD Tools
// uses when it writes and reads these keys: rotation_euler in Blender's YXZ convention, which
// is R = Rz * Rx * Ry, with its y and z components swapped back into MMD's order.
std::array<double, 3> mmd_camera_rotation(const std::array<double, 3>& forward_in,
                                          const std::array<double, 3>& up_in) {
    const auto unit = [](const std::array<double, 3>& value) {
        const double size =
            std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
        if (!(size > 1e-12)) return std::array<double, 3>{{0.0, 0.0, 1.0}};
        return std::array<double, 3>{{value[0] / size, value[1] / size, value[2] / size}};
    };
    const std::array<double, 3> forward = unit(forward_in);
    std::array<double, 3> up = up_in;
    const double along = up[0] * forward[0] + up[1] * forward[1] + up[2] * forward[2];
    up = unit({up[0] - forward[0] * along, up[1] - forward[1] * along,
               up[2] - forward[2] * along});
    // Right = up x forward, so (right, up, forward) is the proper rotation whose third column
    // is where the camera looks.
    const std::array<double, 3> right{{up[1] * forward[2] - up[2] * forward[1],
                                       up[2] * forward[0] - up[0] * forward[2],
                                       up[0] * forward[1] - up[1] * forward[0]}};
    const double basis[3][3] = {{right[0], up[0], forward[0]},
                                {right[1], up[1], forward[1]},
                                {right[2], up[2], forward[2]}};
    double swapped[3][3];
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            const int from_row = row == 0 ? 0 : (row == 1 ? 2 : 1);
            const int from_column = column == 0 ? 0 : (column == 1 ? 2 : 1);
            swapped[row][column] = basis[from_row][from_column];
        }
    const double a = std::asin(std::clamp(swapped[2][1], -1.0, 1.0));
    if (std::fabs(swapped[2][1]) > 1.0 - 1e-9)
        return {{a, 0.0, std::atan2(swapped[1][0], swapped[0][0])}};
    const double b = std::atan2(-swapped[2][0], swapped[2][2]);
    const double c = std::atan2(-swapped[0][1], swapped[1][1]);
    return {{a, c, b}};
}

double distance(const std::array<double, 3>& first, const std::array<double, 3>& second) {
    const double x = first[0] - second[0];
    const double y = first[1] - second[1];
    const double z = first[2] - second[2];
    return std::sqrt(x * x + y * y + z * z);
}

// --- BVH take ---------------------------------------------------------------
struct Joint {
    std::string name;
    int parent = -1;
    std::array<double, 3> offset{{0.0, 0.0, 0.0}};
    bool end_site = false;
    bool has_translation = false;
    std::string order = "ZXY";
    int value_at = 0;   // offset into a frame row
};

struct Take {
    std::vector<Joint> joints;
    std::map<std::string, int> by_name;
    int frames = 0;
    double frame_time = 1.0 / 30.0;
    int channels = 0;
    std::vector<double> values;
    int root = -1;
};

bool read_bvh(const std::string& path, Take& take, std::string& error) {
    std::istringstream text(read_text(path));
    if (!text) {
        error = "cannot read " + path;
        return false;
    }
    std::vector<int> stack;
    std::string token;
    bool inside_end = false;
    while (text >> token) {
        if (token == "MOTION") break;
        if (token == "ROOT" || token == "JOINT") {
            std::string name;
            text >> name;
            Joint joint;
            joint.name = name;
            joint.parent = stack.empty() ? -1 : stack.back();
            if (token == "ROOT") take.root = static_cast<int>(take.joints.size());
            take.by_name[name] = static_cast<int>(take.joints.size());
            take.joints.push_back(joint);
            stack.push_back(static_cast<int>(take.joints.size()) - 1);
        } else if (token == "End") {
            std::string site;
            text >> site;
            inside_end = true;
            Joint end;
            end.end_site = true;
            end.name = "End_Site_" + std::to_string(take.joints.size());
            end.parent = stack.empty() ? -1 : stack.back();
            take.joints.push_back(end);
        } else if (token == "OFFSET") {
            double x = 0, y = 0, z = 0;
            text >> x >> y >> z;
            if (!take.joints.empty()) take.joints.back().offset = {x, y, z};
        } else if (token == "CHANNELS") {
            int count = 0;
            text >> count;
            std::string order;
            bool translation = false;
            for (int index = 0; index < count; ++index) {
                std::string channel;
                text >> channel;
                if (channel.find("position") != std::string::npos)
                    translation = true;
                else if (channel.size() > 8)
                    order += channel[0];
            }
            if (!take.joints.empty()) {
                Joint& joint = take.joints.back();
                joint.has_translation = translation;
                if (order.size() == 3) joint.order = order;
            }
        } else if (token == "}") {
            if (inside_end)
                inside_end = false;
            else if (!stack.empty())
                stack.pop_back();
        }
    }
    std::string label;
    if (!(text >> label) || label != "Frames:" || !(text >> take.frames)) {
        error = "the BVH has no MOTION section";
        return false;
    }
    std::string word;
    if (!(text >> word) || word != "Frame" || !(text >> word) || !(text >> take.frame_time)) {
        error = "the BVH has no frame time";
        return false;
    }
    int per_frame = 0;
    for (Joint& joint : take.joints) {
        if (joint.end_site) continue;
        joint.value_at = per_frame;
        per_frame += joint.has_translation ? 6 : 3;
    }
    take.channels = per_frame;
    take.values.assign(static_cast<size_t>(take.frames) * static_cast<size_t>(per_frame), 0.0);
    for (double& value : take.values)
        if (!(text >> value)) {
            error = "the BVH motion rows are short";
            return false;
        }
    return true;
}

// Rest world positions: the sum of offsets down the chain (BVH has no rotations at
// rest, so this is the bind pose the take was authored against).
std::vector<std::array<double, 3>> rest_positions(const Take& take) {
    std::vector<std::array<double, 3>> out(take.joints.size());
    for (size_t index = 0; index < take.joints.size(); ++index) {
        const Joint& joint = take.joints[index];
        out[index] = joint.offset;
        if (joint.parent >= 0)
            for (int axis = 0; axis < 3; ++axis)
                out[index][static_cast<size_t>(axis)] +=
                    out[static_cast<size_t>(joint.parent)][static_cast<size_t>(axis)];
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (has_flag(argc, argv, "--print-map")) {
        for (const mmd_map::Entry& entry : mmd_map::table())
            std::printf("%s\t%s\n", entry.take, entry.bone);
        const int direct = static_cast<int>(mmd_map::table().size());
        std::printf("# direct=%d folded=Spine2->首 take_joints=52\n", direct);
        return 0;
    }
    const std::string pmx_path = option(argc, argv, "--pmx");
    const std::string take_path = option(argc, argv, "--take");
    const std::string out_path = option(argc, argv, "--out");
    const std::string label = option(argc, argv, "--label");
    // `--face` adds the expression track: the morph names are the PMX's own, so a model
    // without them writes none rather than a track MMD would ignore in silence.
    const std::string face_path = option(argc, argv, "--face");
    // The target model's rest frames, as MMD derives them. Optional: without it the writer
    // assumes every bone's rest frame is the world frame, which only holds for a model whose
    // bones all point along the same axis.
    const std::string axes_path = option(argc, argv, "--axes");
    const std::string axes_out = option(argc, argv, "--axes-out");
    const std::string report_path = option(argc, argv, "--report");
    // `--camera` writes the reconstructed view as MMD camera keys beside the bone track, so the
    // file carries the camera the motion was filmed with instead of leaving MMD a static one.
    const std::string camera_path = option(argc, argv, "--camera");
    // How the root travels, for the two audiences a VMD has: `reference` (the default) writes
    // the take's whole path on センター, which is what a hand-off to MMD wants; `in-place`
    // keeps the height and freezes the horizontal, which is what an engine that drives the
    // root itself wants — without it a walking character slides.
    const std::string root_motion = option(argc, argv, "--root-motion");
    const bool root_in_place = root_motion == "in-place";
    if (!root_motion.empty() && root_motion != "in-place" && root_motion != "reference") {
        std::fprintf(stderr, "vmd_export: --root-motion takes reference or in-place\n");
        return 1;
    }
    if (pmx_path.empty() || take_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: vmd_export --pmx <model.pmx> --take <take.bvh> --out <out.vmd> "
                     "[--label <name>] [--face <face_params.npz>] [--axes <bones.json>] "
                     "[--camera <flow_camera.npz>]\n");
        return 2;
    }

    pmx::Model model;
    std::string error;
    if (!pmx::read(pmx_path, model, error)) {
        std::fprintf(stderr, "vmd_export: PMX: %s\n", error.c_str());
        return 1;
    }
    Take take;
    std::map<std::string, std::array<double, 9>> rest_frames;
    if (!axes_path.empty()) {
        std::ifstream axes_file(axes_path, std::ios::binary);
        const std::string axes_text((std::istreambuf_iterator<char>(axes_file)),
                                    std::istreambuf_iterator<char>());
        Value axes;
        if (!Value::parse(axes_text, axes, error)) {
            std::fprintf(stderr, "vmd_export: axes: %s\n", error.c_str());
            return 1;
        }
        if (const Value* bones = axes.find("bones")) {
            for (const Value& row : bones->items()) {
                const Value* name = row.find("name");
                const Value* rotation = row.find("rot");
                if (name == nullptr || !name->is_string() || rotation == nullptr ||
                    rotation->items().size() != 9)
                    continue;
                std::array<double, 9> values{};
                for (size_t index = 0; index < 9; ++index)
                    values[index] = rotation->items()[index].number();
                rest_frames[name->text()] = values;
            }
        }
        if (rest_frames.empty()) {
            std::fprintf(stderr, "vmd_export: axes: %s holds no usable bone rotations\n",
                         axes_path.c_str());
            return 1;
        }
    }
    if (rest_frames.empty()) {
        // No file: derive the frames from the model the way MMD does. A bone's frame is its own
        // (Y along the bone, Z up, the fixed/local axes when the file states them) composed with
        // its parent's — the same thing `mmd_tools` puts in `bone.matrix_local`.
        std::string axes_error;
        const std::vector<std::array<double, 9>> derived = pmx::rest_frames(model, axes_error);
        for (size_t index = 0; index < model.bones.size(); ++index)
            rest_frames[model.bones[index].name] = derived[index];
    }
    if (!axes_out.empty()) {
        Value document = Value::object();
        Value rows = Value::array();
        for (const pmx::Bone& bone : model.bones) {
            Value row = Value::object();
            row.set("name", Value(bone.name));
            Value rotation = Value::array();
            const std::array<double, 9>& frame = rest_frames[bone.name];
            for (double value : frame) rotation.push(Value(value));
            row.set("rot", std::move(rotation));
            row.set("parent", bone.parent >= 0 ? Value(int64_t{bone.parent}) : Value());
            Value position = Value::array();
            for (double value : bone.position) position.push(Value(value));
            row.set("position", std::move(position));
            row.set("tail_is_bone", Value(bone.tail_is_bone));
            row.set("tail_bone", Value(int64_t{bone.tail_bone}));
            Value tail = Value::array();
            for (double value : bone.tail_offset) tail.push(Value(value));
            row.set("tail_offset", std::move(tail));
            row.set("fixed", Value(bone.has_fixed_axis));
            row.set("local", Value(bone.has_local_axis));
            rows.push(std::move(row));
        }
        document.set("bones", std::move(rows));
        std::ofstream out_file(axes_out, std::ios::binary);
        out_file << document.dump();
    }
    if (!read_bvh(take_path, take, error)) {
        std::fprintf(stderr, "vmd_export: take: %s\n", error.c_str());
        return 1;
    }
    if (take.frames <= 0) {
        std::fprintf(stderr, "vmd_export: the take has no frames\n");
        return 1;
    }
    const double fps = take.frame_time > 0.0 ? 1.0 / take.frame_time : 0.0;
    // VMD is a fixed 30 Hz format. A take on a whole multiple of 30 is decimated — the frames
    // already sit on the grid — and anything else is resampled between frames: a 25 fps clip is
    // the common case, dropping every frame there would retime the motion, and refusing the
    // export leaves the deliverable unreachable for the very clips MMD users have.
    if (!(fps > 1e-3)) {
        std::fprintf(stderr, "vmd_export: the take declares no frame rate\n");
        return 1;
    }
    // A take written with seven decimals ("Frame Time: 0.0333333") reads back as 30.0000003
    // fps, and a ratio a hair above 1 puts the last frame past the 30 Hz clock — a 12-frame
    // take came out as 11 keys. A ratio within a millionth of a whole number is that number.
    double ratio = fps / 30.0;
    const double whole = std::round(ratio);
    if (whole > 0.0 && std::fabs(ratio - whole) < 1e-6) ratio = whole;
    const int output_frames = static_cast<int>(std::floor((take.frames - 1) / ratio)) + 1;
    if (std::fabs(ratio - 1.0) > 1e-6)
        std::printf("resampled %.4f -> 30 Hz: %d frames from %d\n", fps, output_frames,
                    take.frames);

    // --- resolve take joints to PMX bones -------------------------------------
    std::vector<int> destination(take.joints.size(), -1);
    std::vector<std::string> how(take.joints.size());
    std::vector<int> take_of(model.bones.size(), -1);
    int direct_table = 0;
    int identity = 0;
    for (size_t index = 0; index < take.joints.size(); ++index) {
        const Joint& joint = take.joints[index];
        if (joint.end_site) continue;
        std::string bone = mmd_map::lookup(joint.name);
        std::string resolved_by = "table";
        if (bone.empty()) {
            bone = joint.name;
            resolved_by = "identity";
        }
        const int bone_index = pmx::find_bone(model, bone);
        if (bone_index < 0) {
            how[index] = bone.empty() ? "none" : "missing:" + bone;
            continue;
        }
        destination[index] = bone_index;
        how[index] = resolved_by;
        if (take_of[static_cast<size_t>(bone_index)] < 0)
            take_of[static_cast<size_t>(bone_index)] = static_cast<int>(index);
        if (resolved_by == "table") ++direct_table; else ++identity;
    }

    // --- bones that must not be keyed -----------------------------------------
    // 全ての親, a granted (付与) bone, an unrotatable one and an IK bone are structural: a key
    // on them doubles MMD's own maths or fights its IK. A take already written on the PMX's own
    // hierarchy carries all of them at rest, so their presence is not an error — they are
    // skipped, and only a take that actually *turns* one is refused (measured after the frames
    // below), which is the case where a key would change what MMD adds on top.
    std::vector<std::string> structural(model.bones.size());
    for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index) {
        if (take_of[bone_index] < 0) continue;
        const pmx::Bone& bone = model.bones[bone_index];
        if (bone.name == "全ての親") {
            structural[bone_index] =
                "the root-cancellation bone 全ての親, which MMD expects to stay at identity";
        } else if (bone.has_grant) {
            std::ostringstream why;
            why << "an additional-transform grant (付与) from '"
                << (bone.grant_parent >= 0
                        ? model.bones[static_cast<size_t>(bone.grant_parent)].name.c_str()
                        : "<none>")
                << "' at rate " << bone.grant_rate;
            structural[bone_index] = why.str();
        } else if (!bone.rotatable()) {
            structural[bone_index] = "a bone the PMX marks unrotatable";
        } else if (bone.is_ik) {
            structural[bone_index] =
                "an IK bone, written disabled so the baked FK legs are kept";
        }
    }

    // --- scale, from the legs (the same measure the retargeter scales travel by) --
    std::vector<std::array<double, 3>> rest = rest_positions(take);
    const auto pmx_bone = [&](const char* name) -> const pmx::Bone* {
        const int index = pmx::find_bone(model, name);
        return index < 0 ? nullptr : &model.bones[static_cast<size_t>(index)];
    };
    // The take joints that ended up on 足 and 足首, whichever way they were named:
    // the table's LeftUpLeg/LeftFoot, or the PMX names themselves.
    const auto take_for_bone = [&](const char* name) -> int {
        const int index = pmx::find_bone(model, name);
        return index < 0 ? -1 : take_of[static_cast<size_t>(index)];
    };
    double pmx_leg = 0.0;
    double take_leg = 0.0;
    int legs = 0;
    for (const auto& side : {std::pair<const char*, const char*>("左足", "左足首"),
                             std::pair<const char*, const char*>("右足", "右足首")}) {
        const pmx::Bone* upper = pmx_bone(side.first);
        const pmx::Bone* lower = pmx_bone(side.second);
        if (upper == nullptr || lower == nullptr) continue;
        const int a = take_for_bone(side.first);
        const int b = take_for_bone(side.second);
        if (a < 0 || b < 0) continue;
        pmx_leg += distance(upper->position, lower->position);
        take_leg += distance(rest[static_cast<size_t>(a)], rest[static_cast<size_t>(b)]);
        ++legs;
    }
    if (legs == 0 || take_leg <= 1e-9 || pmx_leg <= 1e-9) {
        std::fprintf(stderr,
                     "vmd_export: cannot measure a leg on both the PMX and the take, so the "
                     "root travel has no scale. Refusing rather than guessing 1.0.\n");
        return 1;
    }
    const double scale = pmx_leg / take_leg;

    // --- per-frame desired world orientations ---------------------------------
    std::vector<vmd::BoneFrame> bone_frames;
    bone_frames.reserve(static_cast<size_t>(take.frames) * model.bones.size() / 2);
    std::vector<std::array<double, 4>> previous(model.bones.size(),
                                                std::array<double, 4>{{0.0, 0.0, 0.0, 1.0}});
    std::vector<bool> has_previous(model.bones.size(), false);
    // Root travel is measured from the take's *first frame*, so the character starts
    // at its PMX rest position. A capture whose root is displaced from its declared
    // OFFSET (this tree's recorded take sits ~10 m down +Z) would otherwise export a
    // character MMD has no scene to place; the travel between frames is what root
    // motion means, and it is preserved exactly.
    std::array<double, 3> root_anchor{{0.0, 0.0, 0.0}};
    bool root_translates = false;
    if (take.root >= 0) {
        const Joint& root = take.joints[static_cast<size_t>(take.root)];
        root_translates = root.has_translation;
        root_anchor = root.offset;
        if (root_translates) {
            const double* numbers = take.values.data() + root.value_at;
            root_anchor = {numbers[0], numbers[1], numbers[2]};
        }
    }

    std::vector<Mat3> source_world(take.joints.size(), kIdentity);
    double peak_travel = 0.0;
    // Which take joints carry a structural bone, and how far each turned from its rest pose.
    // A turn of one of those is the case this writer refuses; everything else about them is
    // skipped when the keys are written.
    std::vector<int> watched(take.joints.size(), -1);
    for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index) {
        const int at = take_of[bone_index];
        if (at < 0 || structural[bone_index].empty()) continue;
        watched[static_cast<size_t>(at)] = static_cast<int>(bone_index);
    }
    std::vector<double> turned(model.bones.size(), 0.0);
    for (int key_frame = 0; key_frame < output_frames; ++key_frame) {
        // The take's frame this key sits on, and how far between that frame and the next it
        // falls: an exact 30 Hz take lands on whole frames and reads one row.
        const double position = static_cast<double>(key_frame) * ratio;
        int first = static_cast<int>(std::floor(position));
        if (first < 0) first = 0;
        if (first > take.frames - 1) first = take.frames - 1;
        const int second = (std::min)(first + 1, take.frames - 1);
        const double alpha = position - first;
        const double* row = take.values.data() + static_cast<size_t>(first) * take.channels;
        const double* following =
            take.values.data() + static_cast<size_t>(second) * take.channels;
        const auto blend = [&](int offset) {
            const double here = row[offset];
            return here + (following[offset] - here) * alpha;
        };
        for (size_t index = 0; index < take.joints.size(); ++index) {
            const Joint& joint = take.joints[index];
            if (joint.end_site) continue;
            const int at = joint.value_at + (joint.has_translation ? 3 : 0);
            const double angles[3] = {blend(at), blend(at + 1), blend(at + 2)};
            const Mat3 local = matrix_from_order(joint.order, angles);
            if (watched[index] >= 0) {
                double& worst = turned[static_cast<size_t>(watched[index])];
                for (int cell = 0; cell < 9; ++cell)
                    worst = (std::max)(worst, std::fabs(local[cell] - kIdentity[cell]));
            }
            if (joint.parent < 0) {
                source_world[index] = local;
            } else {
                Mat3 next{};
                mixamo::multiply(source_world[static_cast<size_t>(joint.parent)].data(),
                                 local.data(), next.data());
                source_world[index] = next;
            }
        }

        std::array<double, 3> root_position = root_anchor;
        if (take.root >= 0 && root_translates) {
            const Joint& root = take.joints[static_cast<size_t>(take.root)];
            root_position = {blend(root.value_at), blend(root.value_at + 1),
                             blend(root.value_at + 2)};
        }
        // Take -> MMD: z negated, root travel scaled into PMX units. `in-place` keeps the
        // vertical — a crouch is still a crouch — and freezes the horizontal, so an engine
        // that drives the root does not get the path twice.
        const std::array<double, 3> travel{
            (root_position[0] - root_anchor[0]) * scale,
            (root_position[1] - root_anchor[1]) * scale,
            -(root_position[2] - root_anchor[2]) * scale};
        const std::array<double, 3> root_offset{
            root_in_place ? 0.0 : travel[0], travel[1], root_in_place ? 0.0 : travel[2]};
        peak_travel = (std::max)(peak_travel,
                                 std::sqrt(travel[0] * travel[0] + travel[2] * travel[2]));

        // Desired world of every keyed PMX bone, in MMD axes.
        std::vector<Mat3> desired(model.bones.size(), kIdentity);
        std::vector<bool> mapped(model.bones.size(), false);
        for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index) {
            if (take_of[bone_index] < 0) continue;
            // A structural bone is not keyed, so it must not serve as the frame its descendants
            // are written against either — they attach to the nearest bone that is.
            if (!structural[bone_index].empty()) continue;
            desired[bone_index] = mirror_z(source_world[static_cast<size_t>(take_of[bone_index])]);
            mapped[bone_index] = true;
        }

        for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index) {
            if (!mapped[bone_index]) continue;
            const pmx::Bone& bone = model.bones[bone_index];
            // Nearest mapped ancestor's desired world is the frame the local rotation
            // is relative to; unmapped bones between inherit identity.
            int ancestor = bone.parent;
            Mat3 parent_world = kIdentity;
            int guard = 0;
            while (ancestor >= 0 && guard++ < 512) {
                if (mapped[static_cast<size_t>(ancestor)]) {
                    parent_world = desired[static_cast<size_t>(ancestor)];
                    break;
                }
                ancestor = model.bones[static_cast<size_t>(ancestor)].parent;
            }
            Mat3 local{};
            if (rest_frames.empty()) {
                Mat3 parent_inverse{};
                mixamo::transpose(parent_world.data(), parent_inverse.data());
                mixamo::multiply(parent_inverse.data(), desired[bone_index].data(), local.data());
            } else {
                // MMD applies a key in the bone's own rest frame, not the world frame, and the
                // take says how far the bone turned *relative to its mapped ancestor* — that
                // relative rotation is what the model must reproduce:
                //     K = rest^T * D_ancestor^T * D_bone * rest
                // The earlier form (rest^T D_anc^T rest D_bone) transferred the take's absolute
                // world orientation instead. It is identical only where the rest frames are the
                // identity, which is true for the spine and false for everything else: measured
                // on 聖園ミカ with a take that only turns 上半身2 by 30 degrees, the static
                // children came out twisted — 肩.L by 33.8 and 腕.L by 46.7 degrees — where the
                // take has them rigid. With the relative form the same probe reads 0.0 on both.
                const auto rotation_of = [&rest_frames](const std::string& name) {
                    const auto found = rest_frames.find(name);
                    return found == rest_frames.end()
                               ? std::array<double, 9>{{1, 0, 0, 0, 1, 0, 0, 0, 1}}
                               : found->second;
                };
                const std::string ancestor_name =
                    ancestor >= 0 ? model.bones[static_cast<size_t>(ancestor)].name
                                  : std::string();
                const std::array<double, 9> ancestor_rotation = rotation_of(ancestor_name);
                const std::array<double, 9> bone_rotation = rotation_of(bone.name);
                Mat3 ancestor_inverse{};
                mixamo::transpose(ancestor_rotation.data(), ancestor_inverse.data());
                Mat3 rest{};
                mixamo::multiply(ancestor_inverse.data(), bone_rotation.data(), rest.data());
                Mat3 rest_inverse{};
                mixamo::transpose(rest.data(), rest_inverse.data());
                Mat3 parent_transpose{};
                mixamo::transpose(parent_world.data(), parent_transpose.data());
                Mat3 relative{};
                mixamo::multiply(parent_transpose.data(), desired[bone_index].data(),
                                 relative.data());
                Mat3 left{};
                mixamo::multiply(rest_inverse.data(), relative.data(), left.data());
                mixamo::multiply(left.data(), rest.data(), local.data());
            }

            double quaternion[4] = {1.0, 0.0, 0.0, 0.0};  // w, x, y, z
            mixamo::quaternion(local.data(), quaternion);
            std::array<double, 4> xyzw{{quaternion[1], quaternion[2], quaternion[3],
                                         quaternion[0]}};
            const double norm = std::sqrt(xyzw[0] * xyzw[0] + xyzw[1] * xyzw[1] +
                                          xyzw[2] * xyzw[2] + xyzw[3] * xyzw[3]);
            if (norm > 1e-12)
                for (double& value : xyzw) value /= norm;
            if (has_previous[bone_index]) {
                const std::array<double, 4>& last = previous[bone_index];
                const double dot = xyzw[0] * last[0] + xyzw[1] * last[1] +
                                   xyzw[2] * last[2] + xyzw[3] * last[3];
                if (dot < 0.0)
                    for (double& value : xyzw) value = -value;
            }
            previous[bone_index] = xyzw;
            has_previous[bone_index] = true;

            vmd::BoneFrame entry;
            entry.name = bone.name;
            entry.frame = static_cast<uint32_t>(key_frame);
            entry.position[0] = 0.0;
            entry.position[1] = 0.0;
            entry.position[2] = 0.0;
            // The root's translation belongs on センター, the bone MMD animates for
            // whole-body travel; nothing else carries a positional channel.
            if (bone.name == "センター") {
                for (int axis = 0; axis < 3; ++axis)
                    entry.position[axis] = root_offset[static_cast<size_t>(axis)];
            }
            for (int axis = 0; axis < 4; ++axis)
                entry.rotation[axis] = xyzw[static_cast<size_t>(axis)];
            bone_frames.push_back(std::move(entry));
        }
    }

    // A structural bone the take leaves at rest is skipped (above); one the take turns cannot be
    // skipped silently — that motion would vanish — and cannot be keyed either, so it is refused.
    for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index) {
        if (structural[bone_index].empty() || turned[bone_index] <= 1e-6) continue;
        std::fprintf(stderr,
                     "vmd_export: refusing to key '%s': the take turns it and it is %s, so MMD "
                     "would add that motion on top of the key or fight it.\n",
                     model.bones[bone_index].name.c_str(), structural[bone_index].c_str());
        return 1;
    }

    // --- IK: keep MMD from re-solving the baked legs --------------------------
    vmd::File file;
    file.model_name = label.empty() ? model.name : label;
    file.bone_frames = std::move(bone_frames);
    std::vector<std::string> ik_names;
    for (const pmx::Bone& bone : model.bones)
        if (bone.is_ik) ik_names.push_back(bone.name);
    if (!ik_names.empty()) {
        vmd::IkFrame frame;
        frame.frame = 0;
        frame.visible = true;
        for (const std::string& name : ik_names) frame.states.push_back({name, false});
        file.ik_frames.push_back(std::move(frame));
    }

    // --- camera: the reconstructed view as MMD camera keys ---------------------
    //
    // Without these MMD opens the file on whatever static camera the user left there; with
    // them the take carries the camera it was filmed with. The scene's camera is
    // world-to-camera in OpenCV's frame (+Z forward, +Y down) over a Y-up world, so the eye and
    // the view come out of its inverse and only z is mirrored.
    if (!camera_path.empty()) {
        artifacts::Archive camera_file;
        if (!artifacts::load_any(camera_path, camera_file, error)) {
            std::fprintf(stderr, "vmd_export: camera: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* poses = camera_file.find("camera_RT_yup");
        const artifacts::Array* intrinsics = camera_file.find("K");
        double height_px = 0.0;
        if (const artifacts::Array* size = camera_file.find("image_size_hw"))
            if (size->count() == 2) height_px = static_cast<double>(size->i64()[0]);
        const bool poses_ok = poses != nullptr && poses->dtype == artifacts::Dtype::F32 &&
                              poses->shape.size() == 3 && poses->shape[0] >= 1 &&
                              poses->shape[1] == 4 && poses->shape[2] == 4;
        const bool intrinsics_ok = intrinsics != nullptr &&
                                   intrinsics->dtype == artifacts::Dtype::F32 &&
                                   intrinsics->shape.size() == 3 &&
                                   intrinsics->shape[0] >= 1 &&
                                   intrinsics->shape[1] == 3 && intrinsics->shape[2] == 3;
        if (!poses_ok || !intrinsics_ok || !(height_px > 0.0)) {
            std::fprintf(stderr,
                         "vmd_export: the camera file needs (frames,4,4) poses, (frames,3,3) "
                         "intrinsics and an image size for every frame of the take\n");
            return 1;
        }
        // The camera track can be a frame shorter than the take (the reconstruction solves one
        // view per analysed frame); the last view then covers the tail.
        const int camera_count = static_cast<int>(poses->shape[0]);
        std::vector<CameraPose> views(static_cast<size_t>(take.frames));
        for (int frame = 0; frame < take.frames; ++frame) {
            const int source = (std::min)(frame, camera_count - 1);
            const float* pose = poses->f32() + static_cast<size_t>(source) * 16;
            const float* k = intrinsics->f32() +
                             static_cast<size_t>((std::min)(source,
                                                            static_cast<int>(intrinsics->shape[0]) - 1)) * 9;
            CameraPose& view = views[static_cast<size_t>(frame)];
            for (int axis = 0; axis < 3; ++axis) {
                // Camera-to-world rotation is the transpose of world-to-camera, so its columns
                // are that matrix's rows: +Z forwards, and up is -Y (OpenCV counts y down).
                view.forward[static_cast<size_t>(axis)] = pose[axis * 4 + 2];
                view.up[static_cast<size_t>(axis)] = -pose[axis * 4 + 1];
                double eye = 0.0;
                for (int column = 0; column < 3; ++column)
                    eye -= pose[column * 4 + axis] * pose[column * 4 + 3];
                view.eye[static_cast<size_t>(axis)] = eye;
            }
            // Scene (Y-up, right-handed) -> MMD (Y-up, left-handed), then into the PMX's units.
            view.eye[2] = -view.eye[2];
            view.forward[2] = -view.forward[2];
            view.up[2] = -view.up[2];
            for (double& value : view.eye) value *= scale;
            const double fy = k[4];
            view.fov = fy > 1e-6 ? 2.0 * std::atan(0.5 * height_px / fy) * 180.0 / 3.14159265358979323846
                                 : 30.0;
        }
        // MMD units: how far the eye sits from the point the key stores. It is what MMD orbits
        // around, not a measurement, so any sane positive value draws the same picture.
        constexpr double kCameraDistance = 20.0;
        for (int key_frame = 0; key_frame < output_frames; ++key_frame) {
            const double position = static_cast<double>(key_frame) * ratio;
            int first = static_cast<int>(std::floor(position));
            if (first < 0) first = 0;
            if (first > take.frames - 1) first = take.frames - 1;
            const int second = (std::min)(first + 1, take.frames - 1);
            const double alpha = position - first;
            const CameraPose& a = views[static_cast<size_t>(first)];
            const CameraPose& b = views[static_cast<size_t>(second)];
            CameraPose key;
            for (size_t axis = 0; axis < 3; ++axis) {
                key.eye[axis] = a.eye[axis] + (b.eye[axis] - a.eye[axis]) * alpha;
                key.forward[axis] = a.forward[axis] + (b.forward[axis] - a.forward[axis]) * alpha;
                key.up[axis] = a.up[axis] + (b.up[axis] - a.up[axis]) * alpha;
            }
            key.fov = a.fov + (b.fov - a.fov) * alpha;
            const double reach = std::sqrt(key.forward[0] * key.forward[0] +
                                           key.forward[1] * key.forward[1] +
                                           key.forward[2] * key.forward[2]);
            if (reach > 1e-9)
                for (double& value : key.forward) value /= reach;
            const std::array<double, 3> rotation = mmd_camera_rotation(key.forward, key.up);
            vmd::CameraFrame camera_key;
            camera_key.frame = static_cast<uint32_t>(key_frame);
            camera_key.distance = kCameraDistance;
            camera_key.rotation[0] = rotation[0];
            camera_key.rotation[1] = rotation[1];
            camera_key.rotation[2] = rotation[2];
            // The key stores the point the camera looks at: the eye sits `distance` further
            // along the view, which is where MMD puts it.
            for (size_t axis = 0; axis < 3; ++axis)
                camera_key.eye[axis] =
                    key.eye[axis] - kCameraDistance * key.forward[axis];
            camera_key.fov = key.fov;
            file.camera_frames.push_back(camera_key);
        }
        std::printf("camera: %d keys, fov %.1f..%.1f deg\n",
                    static_cast<int>(file.camera_frames.size()), views.front().fov,
                    views.back().fov);
    }

    // --- expressions: the face parameters as morph keys -----------------------
    //
    // One key per frame per mapped morph, on the face track's own clock. A morph the model
    // does not have is skipped and counted: writing a name the PMX lacks is a track that
    // loads and animates nothing, which is the failure mode this mapping exists to avoid.
    if (!face_path.empty()) {
        artifacts::Archive face;
        if (!artifacts::load_any(face_path, face, error)) {
            std::fprintf(stderr, "vmd_export: face: %s", error.c_str());
            std::fprintf(stderr, "\n");
            return 1;
        }
        // The keys are written on the VMD clock, so a face track at another rate is sampled
        // between its frames the same way the body is: one key per 30 Hz frame, lerped.
        double face_ratio = 1.0;
        if (const artifacts::Array* rate = face.find("fps")) {
            double face_fps = 0.0;
            if (rate->count() > 0) face_fps = rate->dtype == artifacts::Dtype::F64
                                                  ? rate->f64()[0]
                                                  : rate->f32()[0];
            if (face_fps > 0.0) {
                face_ratio = face_fps / 30.0;
                // Same rounding as the body clock: a rate written with a few decimals lands a
                // hair either side of the whole number, and the last frame falls off.
                const double whole = std::round(face_ratio);
                if (whole > 0.0 && std::fabs(face_ratio - whole) < 1e-6) face_ratio = whole;
                if (std::fabs(face_ratio - 1.0) > 1e-6)
                    std::printf("faces: resampled %.4f -> 30 Hz between frames\n", face_fps);
            }
        }
        const artifacts::Array* values = face.find("values");
        if (values == nullptr || values->dtype != artifacts::Dtype::F32) {
            std::fprintf(stderr, "vmd_export: the face file has no values");
            std::fprintf(stderr, "\n");
            return 1;
        }
        struct MorphMap {
            std::string morph;
            int first;      // channel index; a second when the morph is a side pair
            int second;
        };
        // The MMD morph names and their ARKit sources are one shared table (face_arkit), the
        // same one the PMX vocabulary path reads. Each source is resolved to the face channel
        // its ARKit weight reads; where both sides read one channel the pair is the same value
        // twice, so the max below still picks it.
        std::vector<MorphMap> mapping;
        for (const face_arkit::MmdMorph& entry : face_arkit::mmd_morphs()) {
            MorphMap map{entry.morph, -1, -1};
            for (const char* source : {entry.first, entry.second}) {
                if (source == nullptr) continue;
                for (const face_arkit::Weight& weight : face_arkit::weights())
                    if (std::strcmp(weight.name, source) == 0) {
                        if (map.first < 0) map.first = weight.channel;
                        else if (weight.channel != map.first) map.second = weight.channel;
                        break;
                    }
            }
            if (map.first < 0) continue;
            mapping.push_back(std::move(map));
        }
        const int64_t count = static_cast<int64_t>(face::names().size());
        const int64_t frames = values->shape.empty() ? 0 : values->shape[0];
        std::vector<std::string> known;
        for (const pmx::Morph& morph : model.morphs) known.push_back(morph.name);
        const auto present = [&known](const std::string& name) {
            return std::find(known.begin(), known.end(), name) != known.end();
        };
        int written = 0;
        int skipped = 0;
        // The expression track keeps its own clock: VMD morph frames are independent of the bone
        // frames, and a face take can be longer than the body take (a close-up is). Capping the
        // morph keys at the body's frame count silently cut the tail of such a track.
        const int face_out =
            frames > 0 ? static_cast<int>(std::floor(
                             static_cast<double>(frames - 1) / face_ratio)) + 1
                       : 0;
        for (const MorphMap& entry : mapping) {
            const std::string name(entry.morph);
            if (!present(name)) {
                ++skipped;
                continue;
            }
            for (int key_frame = 0; key_frame < face_out; ++key_frame) {
                const double position = static_cast<double>(key_frame) * face_ratio;
                if (position > static_cast<double>(frames - 1) + 1e-9) break;
                int first = static_cast<int>(std::floor(position));
                if (first < 0) first = 0;
                if (first > frames - 1) first = frames - 1;
                const int64_t second = (std::min)(static_cast<int64_t>(first) + 1, frames - 1);
                const double alpha = position - first;
                const float* row = values->f32() + static_cast<int64_t>(first) * count;
                const float* following = values->f32() + second * count;
                const auto weight_at = [&](int channel) {
                    const double here = row[channel];
                    return here + (following[channel] - here) * alpha;
                };
                double weight = weight_at(entry.first);
                if (entry.second >= 0) weight = std::max(weight, weight_at(entry.second));
                vmd::MorphFrame key;
                key.name = name;
                key.frame = static_cast<uint32_t>(key_frame);
                key.weight = std::clamp(weight, 0.0, 1.0);
                file.morph_frames.push_back(std::move(key));
                ++written;
            }
        }
        std::printf("faces: %lld frames, %d morph keys over %d morphs (%d not in this model)",
                    static_cast<long long>(frames), written,
                    static_cast<int>(mapping.size()) - skipped, skipped);
        std::printf("\n");
    }

    // A VMD names its bones in CP932, and a model may carry names that codec cannot encode —
    // this PMX's Chinese-modified hair bones (后发…, U+53D1) do, and a take on the model's own
    // hierarchy carries every one of them. A name with no CP932 form cannot be keyed at all, so
    // those bones are dropped and counted instead of failing the whole file.
    {
        std::vector<vmd::BoneFrame> kept;
        kept.reserve(file.bone_frames.size());
        int unnameable = 0;
        for (auto& frame : file.bone_frames) {
            std::string bytes;
            std::string why;
            if (cp932::encode(frame.name, bytes, why)) kept.push_back(std::move(frame));
            else ++unnameable;
        }
        if (unnameable)
            std::printf("bones: %d not keyed, their names have no CP932 form\n", unnameable);
        file.bone_frames = std::move(kept);
    }

    if (!vmd::write(out_path, file, error)) {
        std::fprintf(stderr, "vmd_export: %s\n", error.c_str());
        return 1;
    }

    // --- report --------------------------------------------------------------
    int take_joints = 0;
    int with_home = 0;
    std::vector<std::string> without;
    for (size_t index = 0; index < take.joints.size(); ++index) {
        if (take.joints[index].end_site) continue;
        ++take_joints;
        if (destination[index] >= 0)
            ++with_home;
        else
            without.push_back(take.joints[index].name);
    }
    int keyed = 0;
    for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index)
        if (take_of[bone_index] >= 0 && structural[bone_index].empty()) ++keyed;
    std::printf("mapped=%d/%d direct=%d identity=%d folded=%d bones=%d frames=%d fps=30 scale=%.6f ik=%d\n",
                with_home, take_joints, direct_table, identity,
                static_cast<int>(without.size()), keyed, output_frames, scale,
                static_cast<int>(ik_names.size()));
    if (!report_path.empty()) {
        Value report = Value::object();
        report.set("fps_in", Value(fps));
        report.set("fps_out", Value(30.0));
        report.set("resampled", Value(std::fabs(ratio - 1.0) > 1e-6));
        report.set("ratio", Value(ratio));
        report.set("frames_in", Value(static_cast<int64_t>(take.frames)));
        report.set("frames_out", Value(static_cast<int64_t>(output_frames)));
        // The travel the take has, whether or not this file carries it: the dialog shows the
        // number, and `in-place` is a choice about the file, not about the motion.
        report.set("root_motion", Value(root_in_place ? "in-place" : "reference"));
        report.set("travel", Value(peak_travel));
        std::ofstream report_file(report_path, std::ios::binary);
        report_file << report.dump();
    }
    if (peak_travel > 1e-9)
        std::printf("root travel: %.4f PMX units%s\n", peak_travel,
                    root_in_place ? " in the take, frozen in this file (in-place)" : "");
    if (!without.empty()) {
        std::printf("no_home=");
        for (size_t index = 0; index < without.size(); ++index)
            std::printf("%s%s", index == 0 ? "" : ",", without[index].c_str());
        std::printf(" (folded into their descendants' world orientation)\n");
    }
    return 0;
}
