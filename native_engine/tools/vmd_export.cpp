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
//   * a bone that carries a PMX additional-transform grant (付与) is refused,
//     because MMD would add its grant parent's motion on top of the key;
//   * the root-cancellation bone 全ての親 is never keyed;
//   * every PMX IK bone is written *disabled* at frame 0, so the baked FK legs
//     are not re-solved against unanimated IK targets;
//   * rotations are built from each keyed bone's desired world orientation, so a
//     take joint with no PMX bone of its own (Spine2) still reaches its
//     descendants' keys instead of being dropped.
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
#include "../src/face_params.h"
#include "../src/mixamo.h"
#include "../src/mmd_map.h"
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
    if (pmx_path.empty() || take_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: vmd_export --pmx <model.pmx> --take <take.bvh> --out <out.vmd> "
                     "[--label <name>] [--face <face_params.npz>]\n");
        return 2;
    }

    pmx::Model model;
    std::string error;
    if (!pmx::read(pmx_path, model, error)) {
        std::fprintf(stderr, "vmd_export: PMX: %s\n", error.c_str());
        return 1;
    }
    Take take;
    if (!read_bvh(take_path, take, error)) {
        std::fprintf(stderr, "vmd_export: take: %s\n", error.c_str());
        return 1;
    }
    if (take.frames <= 0) {
        std::fprintf(stderr, "vmd_export: the take has no frames\n");
        return 1;
    }
    const double fps = take.frame_time > 0.0 ? 1.0 / take.frame_time : 0.0;
    if (std::fabs(fps - 30.0) > 1e-3) {
        std::fprintf(stderr,
                     "vmd_export: the take is %.4f fps; VMD is a fixed 30 Hz format and this "
                     "writer does not resample. Refusing rather than changing the frame count.\n",
                     fps);
        return 1;
    }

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

    // --- refusals: the things that make a VMD animate wrongly -----------------
    for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index) {
        if (take_of[bone_index] < 0) continue;
        const pmx::Bone& bone = model.bones[bone_index];
        if (bone.name == "全ての親") {
            std::fprintf(stderr,
                         "vmd_export: refusing to key 全ての親 (the root-cancellation bone); "
                         "MMD expects it to stay at identity.\n");
            return 1;
        }
        if (bone.has_grant) {
            std::fprintf(stderr,
                         "vmd_export: refusing to key '%s': the PMX gives it an additional-"
                         "transform grant (付与) from '%s' at rate %.3f, and MMD would add that "
                         "motion on top of the key.\n",
                         bone.name.c_str(),
                         bone.grant_parent >= 0
                             ? model.bones[static_cast<size_t>(bone.grant_parent)].name.c_str()
                             : "<none>",
                         bone.grant_rate);
            return 1;
        }
        if (!bone.rotatable()) {
            std::fprintf(stderr, "vmd_export: refusing to key '%s': the PMX marks it unrotatable.\n",
                         bone.name.c_str());
            return 1;
        }
        if (bone.is_ik) {
            std::fprintf(stderr,
                         "vmd_export: refusing to key the IK bone '%s'; IK is written disabled "
                         "so the baked FK legs are kept.\n",
                         bone.name.c_str());
            return 1;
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
    for (int frame = 0; frame < take.frames; ++frame) {
        const double* row = take.values.data() + static_cast<size_t>(frame) * take.channels;
        for (size_t index = 0; index < take.joints.size(); ++index) {
            const Joint& joint = take.joints[index];
            if (joint.end_site) continue;
            const double* numbers = row + joint.value_at + (joint.has_translation ? 3 : 0);
            const double angles[3] = {numbers[0], numbers[1], numbers[2]};
            const Mat3 local = matrix_from_order(joint.order, angles);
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
            const double* numbers = row + root.value_at;
            root_position = {numbers[0], numbers[1], numbers[2]};
        }
        // Take -> MMD: z negated, root travel scaled into PMX units.
        const std::array<double, 3> root_offset{
            (root_position[0] - root_anchor[0]) * scale,
            (root_position[1] - root_anchor[1]) * scale,
            -(root_position[2] - root_anchor[2]) * scale};

        // Desired world of every keyed PMX bone, in MMD axes.
        std::vector<Mat3> desired(model.bones.size(), kIdentity);
        std::vector<bool> mapped(model.bones.size(), false);
        for (size_t bone_index = 0; bone_index < model.bones.size(); ++bone_index) {
            if (take_of[bone_index] < 0) continue;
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
            Mat3 parent_inverse{};
            mixamo::transpose(parent_world.data(), parent_inverse.data());
            Mat3 local{};
            mixamo::multiply(parent_inverse.data(), desired[bone_index].data(), local.data());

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
            entry.frame = static_cast<uint32_t>(frame);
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
        const artifacts::Array* values = face.find("values");
        if (values == nullptr || values->dtype != artifacts::Dtype::F32) {
            std::fprintf(stderr, "vmd_export: the face file has no values");
            std::fprintf(stderr, "\n");
            return 1;
        }
        struct MorphMap {
            const char* morph;
            int first;      // channel index; a second when the morph is a side pair
            int second;
        };
        // まばたき is the blink, the vowels are the mouth shapes MMD animates, ジト目 narrows
        // the eyes, 笑い raises the cheeks, びっくり lifts the brows. A side pair takes the
        // larger of the two, so a one-sided blink still shows.
        const MorphMap mapping[] = {
            {"まばたき", 3, 4},  {"あ", 0, -1},        {"い", 13, -1},
            {"う", 14, -1},      {"左嘴角上", 11, -1}, {"右嘴角上", 12, -1},
            {"ジト目", 5, 6},    {"笑い", 17, 18},     {"びっくり", 7, 8},
        };
        const int64_t count = static_cast<int64_t>(face::names().size());
        const int64_t frames = values->shape.empty() ? 0 : values->shape[0];
        std::vector<std::string> known;
        for (const pmx::Morph& morph : model.morphs) known.push_back(morph.name);
        const auto present = [&known](const std::string& name) {
            return std::find(known.begin(), known.end(), name) != known.end();
        };
        int written = 0;
        int skipped = 0;
        for (const MorphMap& entry : mapping) {
            const std::string name(entry.morph);
            if (!present(name)) {
                ++skipped;
                continue;
            }
            for (int64_t frame = 0; frame < frames; ++frame) {
                const float* row = values->f32() + frame * count;
                double weight = row[entry.first];
                if (entry.second >= 0)
                    weight = std::max(weight, static_cast<double>(row[entry.second]));
                vmd::MorphFrame key;
                key.name = name;
                key.frame = static_cast<uint32_t>(frame);
                key.weight = std::clamp(weight, 0.0, 1.0);
                file.morph_frames.push_back(std::move(key));
                ++written;
            }
        }
        std::printf("faces: %lld frames, %d morph keys over %d morphs (%d not in this model)",
                    static_cast<long long>(frames), written,
                    static_cast<int>(sizeof(mapping) / sizeof(mapping[0])) - skipped, skipped);
        std::printf("\n");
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
    for (const int index : take_of)
        if (index >= 0) ++keyed;
    std::printf("mapped=%d/%d direct=%d identity=%d folded=%d bones=%d frames=%d fps=30 scale=%.6f ik=%d\n",
                with_home, take_joints, direct_table, identity,
                static_cast<int>(without.size()), keyed, take.frames, scale,
                static_cast<int>(ik_names.size()));
    if (!without.empty()) {
        std::printf("no_home=");
        for (size_t index = 0; index < without.size(); ++index)
            std::printf("%s%s", index == 0 ? "" : ",", without[index].c_str());
        std::printf(" (folded into their descendants' world orientation)\n");
    }
    return 0;
}
