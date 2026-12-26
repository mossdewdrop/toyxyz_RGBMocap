// Retarget a source take onto an imported character, as a BVH for its own rig.
//
// usage: retarget_rig --source <motion.bvh> --rig <characters/<name>>
//                     [--face-head <face_gnm.npz> --camera <flow_camera.npz>]
//                     [--map <map.json>] [--align-hands] --out <motion.bvh>
//                     [--foot-lock --contacts <corrected_initial.npz>
//                      [--source-floor <y>] [--prefix-frames <n>]]
//
// The rotation a source bone carries is a delta from the source's rest pose, so it
// is applied to the *target* bone's rest frame: that is what keeps a hand or a foot
// pointing the right way on a rig whose bone axes differ. Bones the map does not
// name keep their rest local rotation and inherit their parent's motion; the root
// travels along the source path scaled by the leg-length ratio, which is the rule
// the reference retargeter uses for walk travel.
//
// `--foot-lock` then runs the reference's contact solve on the character's own legs
// (`src/retarget_foot.cpp`): with the correction's stances as timing and the
// character's skinned soles as geometry, each planted foot is pinned where the
// transfer put it at the middle of its stance, the hips move just enough for both
// legs to reach, and only the hip and knee turn. Angles are copied by the transfer;
// positions are what a different proportion loses, and this is what puts them back.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifdef _DEBUG
#include <crtdbg.h>
#endif

#include "../src/artifacts.h"
#include "../src/bvh.h"
#include "../src/face_bones.h"
#include "../src/face_params.h"
#include "../src/json.h"
#include "../src/fbx_frames.h"
#include "../src/fbx_writer.h"
#include "../src/mixamo.h"
#include "../src/retarget_foot.h"
#include "../src/rig_map.h"

namespace {

using Mat3 = std::array<double, 9>;
constexpr int kMostChildren = 8;  // five fingers per palm, and room to spare
constexpr Mat3 kIdentity{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}};

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::string read_text(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

Mat3 multiply(const Mat3& first, const Mat3& second) {
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int step = 0; step < 3; ++step)
                sum += first[static_cast<size_t>(row * 3 + step)] *
                       second[static_cast<size_t>(step * 3 + column)];
            out[static_cast<size_t>(row * 3 + column)] = sum;
        }
    return out;
}

Mat3 transpose(const Mat3& value) {
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            out[static_cast<size_t>(row * 3 + column)] =
                value[static_cast<size_t>(column * 3 + row)];
    return out;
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

int axis_of(char letter) {
    if (letter == 'X') return 0;
    if (letter == 'Y') return 1;
    return 2;
}

// The channels list an intrinsic order: the first letter's rotation is applied in
// the joint's own frame, then the next about the new frame, and so on.
Mat3 matrix_from_order(const std::string& order, const double angles[3]) {
    Mat3 out = kIdentity;
    for (size_t index = 0; index < 3 && index < order.size(); ++index)
        out = multiply(out, axis_rotation(axis_of(order[index]), angles[index]));
    return out;
}

// Direction helpers for the clavicle calibration, which reasons about segment
// directions rather than frames. Up is +Y in both spaces it sees: the BVH source and the
// character after the descriptor's Blender-to-Y-up change of basis below.
std::array<double, 3> subtract(const std::array<double, 3>& first,
                               const std::array<double, 3>& second) {
    return {first[0] - second[0], first[1] - second[1], first[2] - second[2]};
}

double length(const std::array<double, 3>& value) {
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

std::array<double, 3> cross(const std::array<double, 3>& first,
                            const std::array<double, 3>& second) {
    return {first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0]};
}

// Small vector helpers the IK below needs and the rest of this file did not.
double dot_of(const std::array<double, 3>& first, const std::array<double, 3>& second) {
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

std::array<double, 3> unit_of(const std::array<double, 3>& value) {
    const double size = length(value);
    if (!(size > 1e-9)) return {0.0, 1.0, 0.0};
    return {value[0] / size, value[1] / size, value[2] / size};
}

// Rodrigues. The calibration multiplies an axis by an already-masked angle, so a zero
// angle has to come back as the identity rather than as a zero matrix.
Mat3 rotation_from_axis_angle(const std::array<double, 3>& axis, double angle) {
    const double sine = std::sin(angle);
    const double cosine = std::cos(angle);
    const double rest = 1.0 - cosine;
    const double x = axis[0];
    const double y = axis[1];
    const double z = axis[2];
    return Mat3{{cosine + x * x * rest,     x * y * rest - z * sine, x * z * rest + y * sine,
                 y * x * rest + z * sine, cosine + y * y * rest,     y * z * rest - x * sine,
                 z * x * rest - y * sine, z * y * rest + x * sine,   cosine + z * z * rest}};
}

// How far a direction points above the horizontal, in radians.
double elevation(const std::array<double, 3>& direction) {
    return std::atan2(direction[1], std::sqrt(direction[0] * direction[0] +
                                              direction[2] * direction[2]));
}



// Intrinsic Z-X-Y decomposition of R = Rz(z) * Rx(x) * Ry(y), the order the BVH
// channels declare. Derived here rather than delegated: the shared helper's axis
// convention does not invert this composition.
//
// The decomposition has two solutions because `Rx` and `Ry` only ever enter through
// their sine and cosine product with `Rz`; the principal one is not always the right
// one, so the caller's composition is checked and the other branch taken when it
// fits better. A silent wrong branch writes a plausible but wrong take.
void angles_from_zxy(const Mat3& matrix, double out[3]) {
    const double sine_x = std::max(-1.0, std::min(1.0, matrix[7]));   // R[2][1] = sin x
    const double cosine_x = std::sqrt(std::max(0.0, 1.0 - sine_x * sine_x));
    const double x = std::asin(sine_x);
    double y = 0.0;
    double z = 0.0;
    if (cosine_x > 1e-6) {
        y = std::atan2(-matrix[6], matrix[8]);   // -R[2][0], R[2][2]
        z = std::atan2(-matrix[1], matrix[4]);   // -R[0][1], R[1][1]
    } else {
        // Gimbal: y is the angle that becomes undetermined, so it folds to zero and the
        // combined rotation goes into z.
        z = std::atan2(matrix[3], matrix[0]);    // R[1][0], R[0][0]
    }
    const double degrees = 180.0 / 3.14159265358979323846;
    // The slots are the order the caller composes with — `matrix_from_order("ZXY")` reads
    // it as (z, x, y). Filling them (y, x, z) instead made every residual test disagree
    // with a matrix that decomposes exactly, which is what kept B5a parked: the refine
    // loop never converged because it was measuring its own slot mix-up.
    out[0] = z * degrees;
    out[1] = x * degrees;
    out[2] = y * degrees;
}

// How far `matrix_from_order("ZXY", angles)` is from `matrix`.
double zxy_residual(const Mat3& matrix, const double angles[3]) {
    const Mat3 back = matrix_from_order("ZXY", angles);
    double worst = 0.0;
    for (int cell = 0; cell < 9; ++cell)
        worst = std::max(worst, std::fabs(back[static_cast<size_t>(cell)] -
                                          matrix[static_cast<size_t>(cell)]));
    return worst;
}

// The decomposition refined numerically, and its residual returned so a caller cannot
// write a triple it never verified. The analytic solution has two branches: the principal
// one and the same rotation with `x` reflected through 90 degrees and `z, y` turned half a
// revolution. Near gimbal the second is the exact one, and refining from the wrong branch
// walks away from the answer instead of towards it — measured on the character take,
// eight bones ended up a whole revolution out (channel values of -411 and -522 degrees).
// Both branches are therefore scored by their own residual before any refinement.
double angles_best(const Mat3& matrix, double out[3]) {
    angles_from_zxy(matrix, out);
    const double alternative[3] = {out[0] + 180.0, 180.0 - out[1], out[2] + 180.0};
    if (zxy_residual(matrix, alternative) < zxy_residual(matrix, out))
        for (int index = 0; index < 3; ++index) out[index] = alternative[index];
    double best = zxy_residual(matrix, out);
    for (int step = 0; step < 6 && best > 1e-7; ++step) {
        // Numerical Jacobian of the composed matrix with respect to each channel.
        double jacobian[9][3];
        for (int channel = 0; channel < 3; ++channel) {
            double probe[3] = {out[0], out[1], out[2]};
            probe[channel] += 0.25;
            const Mat3 forward = matrix_from_order("ZXY", probe);
            const Mat3 back = matrix_from_order("ZXY", out);
            for (int cell = 0; cell < 9; ++cell)
                jacobian[cell][channel] =
                    (forward[static_cast<size_t>(cell)] - back[static_cast<size_t>(cell)]) / 0.25;
        }
        const Mat3 back = matrix_from_order("ZXY", out);
        // Normal equations for the 3 unknowns: (J^T J) d = J^T e.
        double normal[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        double right[3] = {0, 0, 0};
        for (int cell = 0; cell < 9; ++cell) {
            const double difference = matrix[static_cast<size_t>(cell)] -
                                      back[static_cast<size_t>(cell)];
            for (int row = 0; row < 3; ++row) {
                right[row] += jacobian[cell][row] * difference;
                for (int column = 0; column < 3; ++column)
                    normal[row][column] += jacobian[cell][row] * jacobian[cell][column];
            }
        }
        const double determinant =
            normal[0][0] * (normal[1][1] * normal[2][2] - normal[1][2] * normal[2][1]) -
            normal[0][1] * (normal[1][0] * normal[2][2] - normal[1][2] * normal[2][0]) +
            normal[0][2] * (normal[1][0] * normal[2][1] - normal[1][1] * normal[2][0]);
        if (std::fabs(determinant) < 1e-12) break;
        const auto inverse_row = [&](int row) {
            const int a = (row + 1) % 3;
            const int b = (row + 2) % 3;
            return std::array<double, 3>{
                (normal[a][a] * normal[b][b] - normal[a][b] * normal[b][a]) / determinant,
                (normal[row][b] * normal[b][a] - normal[row][a] * normal[b][b]) / determinant,
                (normal[row][a] * normal[a][b] - normal[row][b] * normal[a][a]) / determinant};
        };
        double delta[3] = {0, 0, 0};
        for (int row = 0; row < 3; ++row) {
            const std::array<double, 3> coefficient = inverse_row(row);
            for (int column = 0; column < 3; ++column)
                delta[row] += coefficient[static_cast<size_t>(column)] * right[column];
        }
        // A step is only taken when it improves the residual. The matrices arriving here
        // are orthonormal to about 1e-6 after a long product of rotations, so a target
        // tolerance below that is unreachable and Gauss-Newton would wander — near gimbal
        // it walked whole turns away and left channels of -400 and -500 degrees.
        const double candidate[3] = {out[0] + delta[0], out[1] + delta[1], out[2] + delta[2]};
        const double residual = zxy_residual(matrix, candidate);
        if (!(residual < best)) break;
        for (int index = 0; index < 3; ++index) out[index] = candidate[index];
        best = residual;
    }
    return best;
}

struct SourceJoint {
    std::string name;
    int parent = -1;
    std::array<double, 3> offset{0.0, 0.0, 0.0};
    bool root = false;
    bool end_site = false;
    bool channels = false;
    bool has_translation = false;
    std::string order = "ZXY";
};

struct SourceTake {
    std::vector<SourceJoint> joints;
    std::map<std::string, int> by_name;
    int frames = 0;
    double frame_time = 1.0 / 30.0;
    std::vector<double> values;   // frames * per-frame channel count
    int channels = 0;
};

// A BVH reader for the take the export stage wrote: hierarchy first, then one row
// of channel values per frame, in the order the joints declared them.
bool read_bvh(const std::string& path, SourceTake& take, std::string& error) {
    std::istringstream text(read_text(path));
    if (!text) {
        error = "cannot read " + path;
        return false;
    }
    std::vector<int> stack;
    std::string token;
    // `End Site { OFFSET ... }` sits inside its joint's block and adds no joint to the
    // hierarchy, so its closing brace must not pop the joint that owns it. Popping it
    // emptied the stack at the first toe and made every joint parsed afterwards a root:
    // measured on the recorded take, `RightUpLeg` and `Spine` both came out parent -1,
    // which dropped the hips' motion from the right leg and the whole spine.
    bool inside_end = false;
    while (text >> token) {
        if (token == "MOTION") break;
        if (token == "ROOT" || token == "JOINT") {
            std::string name;
            text >> name;
            SourceJoint joint;
            joint.name = name;
            joint.parent = stack.empty() ? -1 : stack.back();
            joint.root = token == "ROOT";
            take.by_name[name] = static_cast<int>(take.joints.size());
            take.joints.push_back(joint);
            stack.push_back(static_cast<int>(take.joints.size()) - 1);
        } else if (token == "End") {
            std::string site;
            text >> site;   // "Site"
            inside_end = true;
            SourceJoint end;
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
                if (channel.find("position") != std::string::npos) translation = true;
                else if (channel.size() > 8 && channel.compare(0, 1, "X") == 0) order += 'X';
                else if (channel.size() > 8 && channel.compare(0, 1, "Y") == 0) order += 'Y';
                else if (channel.size() > 8) order += 'Z';
            }
            if (!take.joints.empty()) {
                SourceJoint& joint = take.joints.back();
                joint.channels = count > 0;
                joint.has_translation = translation;
                if (order.size() == 3) joint.order = order;
            }
        } else if (token == "}") {
            if (inside_end) inside_end = false;
            else if (!stack.empty()) stack.pop_back();
        }
    }
    std::string label;
    if (!(text >> label) || label != "Frames:") {
        error = "the BVH has no MOTION section";
        return false;
    }
    if (!(text >> take.frames)) {
        error = "the BVH frame count is missing";
        return false;
    }
    // "Frame Time: 0.0333333333" — the label is two tokens, so it cannot be read as
    // one word before the number.
    std::string word;
    if (!(text >> word) || word != "Frame" || !(text >> word) || !(text >> take.frame_time)) {
        error = "the BVH has no frame time";
        return false;
    }
    int per_frame = 0;
    for (const SourceJoint& joint : take.joints) {
        if (joint.end_site) continue;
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

// Reads one slot section of the map the assembly panel saved ("body" or "fingers"); a
// missing file means "infer".
bool read_map(const std::string& path, const char* section, const char* const* names,
              size_t count, std::vector<std::string>& out, std::string& error) {
    out.assign(count, std::string{});
    if (path.empty()) return true;
    jsonlite::Value document;
    if (!jsonlite::Value::parse(read_text(path), document, error)) return false;
    const jsonlite::Value* body = document.find(section);
    if (body == nullptr || !body->is_object()) {
        error = std::string("the map has no ") + section;
        return false;
    }
    for (size_t slot = 0; slot < count; ++slot) {
        const jsonlite::Value* value = body->find(names[slot]);
        if (value != nullptr && value->is_string()) out[slot] = value->text();
    }
    return true;
}

// Thigh plus shin, averaged over the legs the take has, which is the length the root
// travel is scaled by. The reference measures exactly this (`pipeline.py`:
// `rest[[4,5]] - rest[[1,2]]` plus `rest[[7,8]] - rest[[4,5]]`), so both rigs get
// compared like with like. The previous version summed four offsets down to the toe on
// the source and one straight hip-to-foot hop on the target, which is why the scale
// came out at 0.8168 against an honest 1.07.
double leg_length(const std::vector<SourceJoint>& joints, const std::map<std::string, int>& by_name) {
    static const char* sides[2] = {"Left", "Right"};
    static const char* segments[2] = {"Leg", "Foot"};
    double total = 0.0;
    int counted = 0;
    for (const char* side : sides) {
        if (by_name.find(std::string(side) + "UpLeg") == by_name.end()) continue;
        double length = 0.0;
        bool complete = true;
        for (const char* segment : segments) {
            const auto found = by_name.find(std::string(side) + segment);
            if (found == by_name.end()) {
                complete = false;
                break;
            }
            const std::array<double, 3>& offset = joints[static_cast<size_t>(found->second)].offset;
            length += std::sqrt(offset[0] * offset[0] + offset[1] * offset[1] +
                                offset[2] * offset[2]);
        }
        if (!complete) continue;
        total += length;
        ++counted;
    }
    return counted > 0 ? total / static_cast<double>(counted) : 0.0;
}

// The source's rest position of a joint, accumulated from the root's offset down.
std::array<double, 3> rest_position(const std::vector<SourceJoint>& joints, int joint) {
    std::array<double, 3> at{0.0, 0.0, 0.0};
    for (int index = joint; index >= 0; index = joints[static_cast<size_t>(index)].parent) {
        const std::array<double, 3>& offset = joints[static_cast<size_t>(index)].offset;
        at = {at[0] + offset[0], at[1] + offset[1], at[2] + offset[2]};
    }
    return at;
}

// The correction's stances: one row per stance with its foot, its half-open frame
// interval and the anchor's world position. `correct_flow` writes them into
// `corrected_initial.npz`; the reference's `corrected_initial_contacts.npz` has
// the same array.
bool read_contacts(const std::string& path, std::vector<retarget_foot::Contact>& contacts,
                   std::string& error) {
    artifacts::Archive archive;
    if (!artifacts::load_any(path, archive, error)) return false;
    const artifacts::Array* rows = archive.find("segments");
    if (rows == nullptr || rows->dtype != artifacts::Dtype::F64 || rows->count() % 6 != 0) {
        error = "the contact file has no segments";
        return false;
    }
    const double* values = rows->f64();
    contacts.clear();
    for (int64_t index = 0; index < rows->count() / 6; ++index) {
        const double* row = values + index * 6;
        retarget_foot::Contact contact;
        contact.foot = row[0] >= 0.5 ? 1 : 0;
        contact.start = static_cast<int>(row[1]);
        contact.end = static_cast<int>(row[2]);
        contact.anchor = {row[3], row[4], row[5]};
        contacts.push_back(contact);
    }
    return true;
}

// The character's skinned feet, from the descriptor the importer wrote: the
// vertices the ankle and the toe carry (through whatever unmapped helpers sit
// between, which inherit their parent's motion), and the heel and toe patches
// the sole samples come from — the lowest skin, split where the ankle-to-toe
// direction says the ball of the foot is, as the reference's foot calibration
// splits it.
bool load_foot_geometry(const std::string& folder, const rig_map::Rig& rig,
                        const std::vector<int>& bone_of_slot,
                        const std::vector<int>& slot_of_bone,
                        const std::vector<std::array<double, 3>>& rest, bool yawed,
                        retarget_foot::Geometry& geometry, std::string& error) {
    geometry = retarget_foot::Geometry{};
    const std::string header = read_text(folder + "/rig.json");
    jsonlite::Value document;
    if (header.empty() || !jsonlite::Value::parse(header, document, error)) {
        error = "cannot read the character's rig.json";
        return false;
    }
    const std::string blob = read_text(folder + "/rig.bin");
    if (blob.empty()) {
        error = "cannot read the character's rig.bin";
        return false;
    }
    std::map<std::string, const jsonlite::Value*> table;
    if (const jsonlite::Value* buffers = document.find("buffers"))
        if (buffers->is_array())
            for (const jsonlite::Value& entry : buffers->items()) {
                const jsonlite::Value* name = entry.find("name");
                if (name != nullptr) table[name->text()] = &entry;
            }
    const auto slice_of = [&](const std::string& name, int64_t& count) -> const char* {
        count = -1;
        const auto found = table.find(name);
        if (found == table.end()) return nullptr;
        const jsonlite::Value& entry = *found->second;
        const int64_t offset = entry.find("offset") ? entry.find("offset")->integer64() : -1;
        count = entry.find("count") ? entry.find("count")->integer64() : -1;
        const std::string dtype = entry.find("dtype") ? entry.find("dtype")->text() : "";
        const int64_t width = dtype == "u16" ? 2 : dtype == "u8" ? 1 : 4;
        if (offset < 0 || count < 0) return nullptr;
        if (offset + count * width > static_cast<int64_t>(blob.size())) return nullptr;
        return blob.data() + offset;
    };
    // The nearest mapped slot above every bone: a helper or a twist bone carries
    // its mapped ancestor's motion, so skin on it follows that slot.
    std::vector<int> nearest(rig.bones.size(), -1);
    for (size_t bone = 0; bone < rig.bones.size(); ++bone)
        for (int at = static_cast<int>(bone); at >= 0; at = rig.bones[static_cast<size_t>(at)].parent)
            if (slot_of_bone[static_cast<size_t>(at)] >= 0) {
                nearest[bone] = slot_of_bone[static_cast<size_t>(at)];
                break;
            }
    std::vector<std::array<double, 3>> vertices;   // Y-up, like `rest`
    std::vector<std::array<double, 2>> weights;    // (left ankle+toe, right ankle+toe) is split below
    std::vector<std::array<double, 4>> per_vertex;  // ankle L, toe L, ankle R, toe R
    if (const jsonlite::Value* meshes = document.find("meshes"))
        if (meshes->is_array())
            for (const jsonlite::Value& entry : meshes->items()) {
                const jsonlite::Value* buffers = entry.find("buffers");
                if (buffers == nullptr) continue;
                const auto name_of = [&](const char* key) {
                    const jsonlite::Value* value = buffers->find(key);
                    return value == nullptr ? std::string() : value->text();
                };
                int64_t position_count = 0, weight_count = 0, pair_count = 0;
                const char* positions = slice_of(name_of("positions"), position_count);
                const char* weights_bytes = slice_of(name_of("weights"), weight_count);
                const char* pairs = slice_of(name_of("pairs"), pair_count);
                if (positions == nullptr || weights_bytes == nullptr || pairs == nullptr ||
                    weight_count == 0 || pair_count != weight_count * 2)
                    continue;
                const size_t base = vertices.size();
                vertices.resize(base + static_cast<size_t>(position_count / 3));
                per_vertex.resize(vertices.size(), {0.0, 0.0, 0.0, 0.0});
                for (int64_t index = 0; index < position_count / 3; ++index) {
                    float values[3] = {0, 0, 0};
                    std::memcpy(values, positions + index * 12, sizeof(values));
                    // The descriptor is Blender space (Z up); the take is Y up. A rest the
                    // transfer yawed carries the same flip here, so the skin lines up with
                    // the bones: descriptor flip then basis change is one composition.
                    vertices[base + static_cast<size_t>(index)] =
                        yawed ? std::array<double, 3>{-values[0], -values[2], values[1]}
                              : std::array<double, 3>{values[0], values[2], -values[1]};
                }
                for (int64_t index = 0; index < weight_count; ++index) {
                    int32_t pair[2] = {-1, -1};
                    std::memcpy(pair, pairs + index * 8, sizeof(pair));
                    float weight = 0.0f;
                    std::memcpy(&weight, weights_bytes + index * 4, sizeof(weight));
                    if (pair[0] < 0 || static_cast<int64_t>(pair[0]) >= position_count / 3 ||
                        pair[1] < 0 || static_cast<size_t>(pair[1]) >= nearest.size())
                        continue;
                    const int slot = nearest[static_cast<size_t>(pair[1])];
                    // Columns: left ankle, left toe, right ankle, right toe.
                    int column = -1;
                    if (slot == 7) column = 0;
                    else if (slot == 10) column = 1;
                    else if (slot == 8) column = 2;
                    else if (slot == 11) column = 3;
                    if (column < 0) continue;
                    per_vertex[base + static_cast<size_t>(pair[0])][static_cast<size_t>(column)] +=
                        weight;
                }
            }
    for (int side = 0; side < 2; ++side) {
        retarget_foot::Foot& foot = geometry.feet[static_cast<size_t>(side)];
        const size_t ankle_bone = static_cast<size_t>(bone_of_slot[static_cast<size_t>(7 + side)]);
        const std::array<double, 3>& ankle = rest[ankle_bone];
        const bool has_toe = bone_of_slot[static_cast<size_t>(10 + side)] >= 0;
        std::vector<int> ids;
        for (size_t index = 0; index < vertices.size(); ++index) {
            const double carried = per_vertex[index][static_cast<size_t>(side * 2)] +
                                   per_vertex[index][static_cast<size_t>(side * 2 + 1)];
            if (carried > 0.6) ids.push_back(static_cast<int>(index));
        }
        if (ids.empty()) continue;
        foot.vertices.reserve(ids.size());
        foot.weights.reserve(ids.size());
        std::map<int, int> local;
        for (const int id : ids) {
            local[id] = static_cast<int>(foot.vertices.size());
            foot.vertices.push_back(vertices[static_cast<size_t>(id)]);
            foot.weights.push_back({per_vertex[static_cast<size_t>(id)][static_cast<size_t>(side * 2)],
                                    per_vertex[static_cast<size_t>(id)][static_cast<size_t>(side * 2 + 1)]});
        }
        // The sole: the skin under the ankle, its lowest layer, split at the
        // middle of the ankle-to-toe direction (or of the sole's own longest
        // horizontal axis where the rig has no toe).
        std::vector<int> under;
        for (const int id : ids)
            if (foot.vertices[static_cast<size_t>(local[id])][1] < ankle[1] + 0.02)
                under.push_back(id);
        if (under.empty()) under = ids;
        std::vector<double> heights;
        for (const int id : under) heights.push_back(foot.vertices[static_cast<size_t>(local[id])][1]);
        std::sort(heights.begin(), heights.end());
        const double position = 0.01 * static_cast<double>(heights.size() - 1);
        const size_t low = static_cast<size_t>(std::floor(position));
        const double fraction = position - static_cast<double>(low);
        const double sole = heights[std::min(heights.size() - 1, low + 1)] * fraction +
                            heights[low] * (1.0 - fraction);
        std::vector<int> bottom;
        for (const int id : under)
            if (foot.vertices[static_cast<size_t>(local[id])][1] < sole + 0.006) bottom.push_back(id);
        if (bottom.empty()) bottom = under;
        std::array<double, 3> forward{0.0, 0.0, 1.0};
        if (has_toe) {
            const std::array<double, 3>& toe = rest[static_cast<size_t>(bone_of_slot[static_cast<size_t>(10 + side)])];
            forward = {toe[0] - ankle[0], 0.0, toe[2] - ankle[2]};
        } else {
            // The sole's longest horizontal axis, by the uncentred second moment.
            double xx = 0.0, xz = 0.0, zz = 0.0;
            std::array<double, 3> mean{0.0, 0.0, 0.0};
            for (const int id : bottom)
                for (int axis = 0; axis < 3; ++axis)
                    mean[static_cast<size_t>(axis)] += foot.vertices[static_cast<size_t>(local[id])][static_cast<size_t>(axis)] / static_cast<double>(bottom.size());
            for (const int id : bottom) {
                const std::array<double, 3>& v = foot.vertices[static_cast<size_t>(local[id])];
                xx += (v[0] - mean[0]) * (v[0] - mean[0]);
                xz += (v[0] - mean[0]) * (v[2] - mean[2]);
                zz += (v[2] - mean[2]) * (v[2] - mean[2]);
            }
            const double eigen = (xx + zz) / 2.0 + std::sqrt(std::max(0.0, (xx - zz) * (xx - zz) / 4.0 + xz * xz));
            forward = {eigen - zz, 0.0, xz};
        }
        const double size = std::sqrt(forward[0] * forward[0] + forward[2] * forward[2]);
        forward = size > 1e-9 ? std::array<double, 3>{forward[0] / size, 0.0, forward[2] / size}
                              : std::array<double, 3>{0.0, 0.0, 1.0};
        std::vector<double> along;
        for (const int id : bottom) {
            const std::array<double, 3>& v = foot.vertices[static_cast<size_t>(local[id])];
            along.push_back((v[0] - ankle[0]) * forward[0] + (v[2] - ankle[2]) * forward[2]);
        }
        std::vector<double> sorted = along;
        std::sort(sorted.begin(), sorted.end());
        const double middle = sorted.size() % 2 == 1
                                  ? sorted[sorted.size() / 2]
                                  : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);
        for (size_t index = 0; index < bottom.size(); ++index)
            (along[index] <= middle ? foot.heel : foot.toe).push_back(local[static_cast<size_t>(bottom[index])]);
        if (foot.heel.empty() || foot.toe.empty()) {
            // A sole with no length to split keeps one patch as both samples.
            foot.heel.clear();
            foot.toe.clear();
            for (size_t index = 0; index < ids.size(); ++index) {
                (index % 2 == 0 ? foot.heel : foot.toe).push_back(static_cast<int>(index));
            }
        }
        foot.valid = !foot.heel.empty() && !foot.toe.empty();
    }
    geometry.valid = geometry.feet[0].valid && geometry.feet[1].valid;
    if (!geometry.valid) error = "the character's feet carry no skin";
    return true;
}

// The clavicle calibration, constant per rig: upstream `mocap/retarget/calibration.py`
// (`clavicle_rest_lift` / `clavicle_rotations`, e4474fa, aligned with the SMPL receiver
// in 5a9726c). Transferring the source's *absolute* world rotation onto a target whose
// rest arms hang 45 degrees lower turns the collar — the shoulder twists and the upper
// arm rolls, which is exactly an A-pose rig like Anna. Upstream transfers the
// chest-relative rotation instead and lifts the clavicle's reference by the elevation
// the target's collar is missing, so a T-pose target keeps its own reference and an
// A-pose target gets the full correction. Only `delta` varies per frame.
struct ClavicleRest {
    bool active = false;
    Mat3 lift = kIdentity;            // rest lift for the target's arm elevation
    int chest_bone = -1;
    int source_chest = -1;
    int source_clavicle = -1;
};

}  // namespace

int main(int argc, char** argv) {
#ifdef _DEBUG
    // A checked-iterator or runtime-check failure in a debug build otherwise opens a modal
    // dialog, which blocks a headless run forever instead of failing it: one intermittent
    // access violation in the face path cost twenty minutes of a stuck process before this
    // was added. Report and abort, the way the release build does.
    // Opt-in, because a file-only report also stops the assertion from breaking into an
    // attached debugger: a script wants the text on stderr, a debugger session wants the
    // stack.
    if (std::getenv("RGBMOCAP_CRT_STDERR") != nullptr) {
        _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
        _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
        _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
        _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
    }
#endif
    const std::string source_path = option(argc, argv, "--source");
    const std::string rig_path = option(argc, argv, "--rig");
    const std::string map_path = option(argc, argv, "--map");
    const std::string out_path = option(argc, argv, "--out");
    const std::string fbx_path = option(argc, argv, "--out-fbx");
    bool debug_offsets = false;
    // The clavicle calibration is upstream behaviour, but it is worth being able to
    // switch off: it is the only rule that deliberately departs from "apply the source's
    // rotation to the target's rest frame", so an A/B on the same take is how its effect
    // is measured rather than argued about.
    bool clavicle_calibration = true;
    // Align the hand's and fingers' rest directions before transferring, as the reference's
    // baseline does for every bone. On by default, because without it a rig whose rest hand
    // differs from the source's transfers the source's world frame whole: Dedue's mapped
    // fingers came out 60.0-61.7 degrees off on every segment at every frame, while with the
    // alignment they track the source's own phalanx deltas exactly (0.0 degrees) and the palm
    // normal is closer too (24.8 degrees against 44.6). `--no-align-hands` keeps the old
    // behaviour for a rig whose hand already matches its source.
    bool align_hands = true;
    // How the root travels. `reference` is the shipped behaviour and the original's rule —
    // the source's path scaled by the leg-length ratio — which is what keeps a short character
    // from striding like a tall one, and also what makes its path differ from the source's.
    // `exact` copies the source's translation unchanged; `in-place` freezes the horizontal
    // travel and keeps the height.
    std::string root_motion = "reference";
    // The contact solve on the character's legs: the correction's stances as timing,
    // the character's own soles as geometry. `--contacts` is the npz the correction
    // wrote (`segments`: foot, start, end, anchor xyz), `--source-floor` the floor
    // those anchors' heights are measured from, `--prefix-frames` the rest frames in
    // front of the motion that must stay as they are.
    bool foot_lock = false;
    std::string contacts_path;
    double source_floor = 0.0;
    int prefix_frames = 0;
    // The face stage's head pose (face_gnm.npz) and the camera it was fitted in
    // (flow_camera.npz): the face fit's head elevation replaces the body tracker's, which
    // reads a level-gaze head pitched down by 8-15 degrees.
    std::string face_head_path;
    std::string camera_path;
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--debug-offsets") == 0) debug_offsets = true;
        else if (std::strcmp(argv[index], "--align-hands") == 0) align_hands = true;
        else if (std::strcmp(argv[index], "--no-align-hands") == 0) align_hands = false;
        else if (std::strcmp(argv[index], "--foot-lock") == 0) foot_lock = true;
        else if (std::strcmp(argv[index], "--contacts") == 0 && index + 1 < argc)
            contacts_path = argv[++index];
        else if (std::strcmp(argv[index], "--source-floor") == 0 && index + 1 < argc)
            source_floor = std::atof(argv[++index]);
        else if (std::strcmp(argv[index], "--prefix-frames") == 0 && index + 1 < argc)
            prefix_frames = std::atoi(argv[++index]);
        else if (std::strcmp(argv[index], "--root-motion") == 0 && index + 1 < argc)
            root_motion = argv[index + 1];
        else if (std::strcmp(argv[index], "--face-head") == 0 && index + 1 < argc)
            face_head_path = argv[++index];
        else if (std::strcmp(argv[index], "--camera") == 0 && index + 1 < argc)
            camera_path = argv[++index];
        if (std::strcmp(argv[index], "--no-clavicle-calibration") == 0)
            clavicle_calibration = false;
    }
    if (root_motion != "reference" && root_motion != "exact" && root_motion != "in-place") {
        std::fprintf(stderr, "error: --root-motion takes reference, exact or in-place%c", '\n');
        return 2;
    }
    // A frozen root keeps the body over its own feet, so a planted foot travels with
    // it by construction; there is nothing a world lock could hold it to.
    if (foot_lock && root_motion == "in-place") {
        std::fprintf(stderr, "error: --foot-lock needs a travelling root; --root-motion "
                             "in-place freezes the feet with the body%c",
                     '\n');
        return 2;
    }
    if (source_path.empty() || rig_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: retarget_rig --source <motion.bvh> --rig <characters/name> "
                             "[--map <map.json>] --out <motion.bvh>\n");
        return 2;
    }

    std::string error;
    SourceTake take;
    if (!read_bvh(source_path, take, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    rig_map::Rig rig;
    if (!rig_map::load(rig_path, rig, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::vector<std::string> mapped;
    std::vector<std::string> finger_map;
    if (!read_map(map_path, "body", rig_map::kBodyNames.data(), rig_map::kBodySlots, mapped,
                  error) ||
        !read_map(map_path, "fingers", rig_map::kFingerNames.data(), rig_map::kFingerSlots,
                  finger_map, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (map_path.empty()) {
        const rig_map::Map inferred = rig_map::infer(rig);
        for (int slot = 0; slot < rig_map::kBodySlots; ++slot)
            mapped[static_cast<size_t>(slot)] = inferred.body[static_cast<size_t>(slot)].bone;
        for (int slot = 0; slot < rig_map::kFingerSlots; ++slot)
            finger_map[static_cast<size_t>(slot)] =
                inferred.fingers[static_cast<size_t>(slot)].bone;
    }

    // Slot -> source joint, and slot -> target bone.
    int target_count = static_cast<int>(rig.bones.size());
    std::vector<int> source_of_target(static_cast<size_t>(target_count), -1);
    std::vector<int> bone_of_slot(rig_map::kBodySlots, -1);
    int mapped_slots = 0;
    for (int slot = 0; slot < rig_map::kBodySlots; ++slot) {
        if (mapped[static_cast<size_t>(slot)].empty()) continue;
        const auto source = take.by_name.find(rig_map::kBodyNames[static_cast<size_t>(slot)]);
        if (source == take.by_name.end()) continue;
        for (int bone = 0; bone < target_count; ++bone)
            if (rig.bones[static_cast<size_t>(bone)].name == mapped[static_cast<size_t>(slot)]) {
                source_of_target[static_cast<size_t>(bone)] = source->second;
                bone_of_slot[static_cast<size_t>(slot)] = bone;
                ++mapped_slots;
            }
    }
    if (mapped_slots == 0) {
        std::fprintf(stderr, "error: the map names no bone this take can drive\n");
        return 1;
    }

    // Finger chains. The source always has three phalanges; the target may have one, two
    // or three, so each target bone samples the source at its own count — first to first
    // and last to last. A two-bone finger therefore carries the source's first phalanx on
    // its proximal bone and phalanges two and three *composed* on its distal one, and a
    // one-bone finger carries the whole chain: the arc is distributed, nothing is
    // stretched, and the fingertip still ends in the source fingertip's frame. Slots the
    // map or the source does not name are counted and reported rather than skipped
    // silently, which is what the design asks for.
    int finger_bones = 0;
    int finger_unmapped = 0;
    std::vector<uint8_t> aligned_bone(static_cast<size_t>(target_count), 0);
    for (int side = 0; side < 2; ++side) {
        for (int chain = 0; chain < 5; ++chain) {
            const int base = side * 15 + chain * 3;
            int source_of_phalanx[3] = {-1, -1, -1};
            for (int phalanx = 0; phalanx < 3; ++phalanx) {
                const auto source =
                    take.by_name.find(rig_map::kFingerNames[static_cast<size_t>(base + phalanx)]);
                if (source != take.by_name.end()) source_of_phalanx[phalanx] = source->second;
            }
            std::vector<int> bones;
            for (int phalanx = 0; phalanx < 3; ++phalanx) {
                const std::string& wanted = finger_map[static_cast<size_t>(base + phalanx)];
                int bone = -1;
                if (!wanted.empty())
                    for (int index = 0; index < target_count; ++index)
                        if (rig.bones[static_cast<size_t>(index)].name == wanted) {
                            bone = index;
                            break;
                        }
                if (bone < 0) {
                    ++finger_unmapped;
                    continue;
                }
                bones.push_back(bone);
            }
            const int count = static_cast<int>(bones.size());
            for (int index = 0; index < count; ++index) {
                const int pick = count == 1
                                     ? 2
                                     : static_cast<int>(std::lround(2.0 * index / (count - 1)));
                // The source may itself be missing a phalanx; take the nearest one it has.
                int source = -1;
                for (int step = 0; step < 3 && source < 0; ++step) {
                    if (pick - step >= 0) source = source_of_phalanx[pick - step];
                    if (source < 0 && pick + step < 3) source = source_of_phalanx[pick + step];
                }
                if (source < 0) continue;
                source_of_target[static_cast<size_t>(bones[static_cast<size_t>(index)])] = source;
                aligned_bone[static_cast<size_t>(bones[static_cast<size_t>(index)])] = 1;
                ++finger_bones;
                if (debug_offsets)
                    std::printf("debug: finger %s <- %s\n",
                                rig.bones[static_cast<size_t>(bones[static_cast<size_t>(index)])]
                                    .name.c_str(),
                                rig_map::kFingerNames[static_cast<size_t>(base + pick)]);
            }
        }
    }
    if (finger_bones > 0)
        std::printf("retarget fingers: %d bones driven, %d slots unmapped\n", finger_bones,
                    finger_unmapped);
    for (int slot = 20; slot <= 21; ++slot)
        if (bone_of_slot[static_cast<size_t>(slot)] >= 0)
            aligned_bone[static_cast<size_t>(bone_of_slot[static_cast<size_t>(slot)])] = 1;

    // The descriptor records the character the way its importer stood it up, and imports
    // disagree about which way that is: PMX and FBX face the descriptor's -Y, a VRM's
    // normalized skeleton faces +Y. The transfer assumes the target's rest faces the
    // source's way — the basis change below maps a -Y rest onto the take's forward (+Z) —
    // so a +Y rest transfers the motion mirrored: the character walks the right path
    // facing backwards, its left where the source's right is. Measure the facing from the
    // mapped toes against the ankles and yaw the whole rest 180 degrees about the rig's
    // own centre when it opposes; everything downstream — the face bones appended on the
    // head, the basis change, the transfer, both writers — then sees one convention. The
    // same flip has to reach `load_foot_geometry` and `export_character_mesh`, which read
    // the descriptor's raw rest again.
    bool yawed = false;
    {
        std::array<double, 3> front{0.0, 0.0, 0.0};
        std::array<double, 3> back{0.0, 0.0, 0.0};
        int fronts = 0;
        int backs = 0;
        for (const int slot : {10, 11}) {
            const int bone = bone_of_slot[static_cast<size_t>(slot)];
            if (bone < 0) continue;
            for (int axis = 0; axis < 3; ++axis)
                front[static_cast<size_t>(axis)] += rig.bones[static_cast<size_t>(bone)].rest[axis];
            ++fronts;
        }
        for (const int slot : {7, 8}) {
            const int bone = bone_of_slot[static_cast<size_t>(slot)];
            if (bone < 0) continue;
            for (int axis = 0; axis < 3; ++axis)
                back[static_cast<size_t>(axis)] += rig.bones[static_cast<size_t>(bone)].rest[axis];
            ++backs;
        }
        if (fronts > 0 && backs > 0) {
            const std::array<double, 2> facing{front[0] / fronts - back[0] / backs,
                                               front[1] / fronts - back[1] / backs};
            const double reach =
                std::sqrt(facing[0] * facing[0] + facing[1] * facing[1]);
            // A stance is never perfectly straight, but a half turn is not a stance:
            // only a rest whose toes point meaningfully against the descriptor's -Y flips.
            if (reach > 1e-4 && facing[1] > 0.2 * reach) {
                yawed = true;
                std::array<double, 2> centre{0.0, 0.0};
                for (const rig_map::Bone& bone : rig.bones) {
                    centre[0] += bone.rest[0];
                    centre[1] += bone.rest[1];
                }
                const double count = static_cast<double>(rig.bones.size());
                centre[0] /= count;
                centre[1] /= count;
                const Mat3 flip{-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0};
                for (rig_map::Bone& bone : rig.bones) {
                    bone.rest = {2.0 * centre[0] - bone.rest[0],
                                 2.0 * centre[1] - bone.rest[1], bone.rest[2]};
                    Mat3 rotation{};
                    std::copy(bone.rest_rotation.begin(), bone.rest_rotation.end(),
                              rotation.begin());
                    const Mat3 turned = multiply(multiply(flip, rotation), transpose(flip));
                    std::copy(turned.begin(), turned.end(), bone.rest_rotation.begin());
                }
                std::printf("retarget: the rest faces the descriptor's +Y; yawed 180 degrees "
                            "to match the source\n");
            }
        }
    }

    // --- expression bones ---------------------------------------------------------
    //
    // The face take drives these directly, so they have no source joint: they are appended
    // under the head, ride the generic "keep your rest, inherit your parent" path, and are
    // overridden per frame below. Positions are in interocular distances, so the caller
    // supplies the character's own interocular distance — a rig property, not something a
    // take can record.
    struct FaceBone {
        int bone = -1;
        int index = 0;
        bool rotates = false;
        bool translates = false;
    };
    double face_scale = 0.063;   // the character's interocular distance, metres
    std::vector<FaceBone> face_rig;
    std::vector<double> face_rows;   // frames * face::names().size()
    std::vector<uint8_t> face_valid;
    const std::string face_path = option(argc, argv, "--face");
    if (!face_path.empty()) {
        artifacts::Archive face_artifact;
        if (!artifacts::load_any(face_path, face_artifact, error)) {
            std::fprintf(stderr, "error: face: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* rows = face_artifact.find("values");
        const artifacts::Array* mask = face_artifact.find("valid");
        if (rows == nullptr || mask == nullptr || rows->dtype != artifacts::Dtype::F32 ||
            static_cast<int>(rows->count()) % static_cast<int>(face::names().size()) != 0) {
            std::fprintf(stderr, "error: the face artifact has no usable values\n");
            return 1;
        }
        face_rows.assign(rows->f32(), rows->f32() + rows->count());
        face_valid.assign(static_cast<size_t>(mask->count()), 0);
        for (size_t index = 0; index < face_valid.size() && index < mask->count(); ++index)
            face_valid[index] = mask->dtype == artifacts::Dtype::U8
                                    ? mask->u8()[index]
                                    : static_cast<uint8_t>(mask->i64()[index]);
        const double interocular =
            option(argc, argv, "--interocular").empty()
                ? face_scale
                : std::stod(option(argc, argv, "--interocular"));
        face_scale = interocular;
        const int head = bone_of_slot[15];   // Head
        if (head < 0) {
            std::fprintf(stderr, "error: --face needs a mapped Head bone to hang the "
                                 "expression bones on\n");
            return 1;
        }
        const std::array<double, 3> head_rest = rig.bones[static_cast<size_t>(head)].rest;
        const std::vector<face_bones::Rest>& table = face_bones::rest();
        const std::vector<std::string>& names = face_bones::names();
        for (int index = 0; index < face_bones::kCount; ++index) {
            rig_map::Bone bone;
            bone.name = names[static_cast<size_t>(index)];
            bone.parent = head;
            // The face frame is (right, down, towards the camera); the descriptor is
            // Blender's (right, forward, up) and the take's basis change below turns that
            // into Y-up. `face_i` therefore enters as (x, z, -y): down becomes -up, and
            // towards the camera becomes forward. A yawed rest flipped the descriptor's
            // right and forward, so the offset flips with them.
            const std::array<double, 3>& at = table[static_cast<size_t>(index)].at;
            const double flip = yawed ? -1.0 : 1.0;
            bone.rest = {head_rest[0] + flip * at[0] * interocular,
                         head_rest[1] + flip * at[2] * interocular,
                         head_rest[2] - at[1] * interocular};
            for (int axis = 0; axis < 3; ++axis)
                bone.rest_rotation[static_cast<size_t>(axis * 3 + axis)] = 1.0;
            FaceBone entry;
            entry.bone = static_cast<int>(rig.bones.size());
            entry.index = index;
            entry.rotates = table[static_cast<size_t>(index)].rotates;
            entry.translates = table[static_cast<size_t>(index)].translates;
            rig.bones.push_back(bone);
            face_rig.push_back(entry);
            // Everything downstream — the world frames, the delta table, the writer's
            // arrays — is sized by this count, which the appended bones have just changed.
            // The per-bone source table was built before they existed, so it grows too.
            target_count = static_cast<int>(rig.bones.size());
            source_of_target.resize(rig.bones.size(), -1);
            // The child lists were built by `rig_map::load` and have to grow with the bones:
            // the leaf test below indexes them by every bone, and reading one past the end
            // of a `std::vector<std::vector<int>>` is what made this tool die with an access
            // violation in roughly one run in forty (0xC0000005 — the garbage it read as a
            // child list happened to be dereferenceable most of the time). The head already
            // has children, so its own leaf status does not change.
            rig.children.push_back({});
            rig.children[static_cast<size_t>(head)].push_back(
                static_cast<int>(rig.bones.size()) - 1);
        }
    }
    std::vector<int> face_of_bone(rig.bones.size(), -1);
    for (size_t index = 0; index < face_rig.size(); ++index)
        face_of_bone[static_cast<size_t>(face_rig[index].bone)] = static_cast<int>(index);

    // The descriptor is Blender space (Z up); the take and the FBX writer are Y up.
    // One change of basis converts the rest positions and conjugates every rest
    // rotation, and it has to happen *after* the inference, which reads Z as height
    // and X as the side.
    {
        const Mat3 to_yup{{1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0}};
        const Mat3 to_yup_t = transpose(to_yup);
        for (rig_map::Bone& bone : rig.bones) {
            const std::array<double, 3> up = bone.rest;
            bone.rest = {up[0], up[2], -up[1]};
            Mat3 rotation{};
            std::copy(bone.rest_rotation.begin(), bone.rest_rotation.end(), rotation.begin());
            const Mat3 converted = multiply(multiply(to_yup, rotation), to_yup_t);
            std::copy(converted.begin(), converted.end(), bone.rest_rotation.begin());
        }
    }

    // Target rest frames: parent-relative offsets and accumulated world rotations.
    std::vector<std::array<double, 3>> rest(static_cast<size_t>(target_count));
    std::vector<Mat3> rest_world(static_cast<size_t>(target_count), kIdentity);
    for (int bone = 0; bone < target_count; ++bone) {
        const rig_map::Bone& entry = rig.bones[static_cast<size_t>(bone)];
        rest[static_cast<size_t>(bone)] = entry.rest;
        Mat3 local{};
        std::copy(entry.rest_rotation.begin(), entry.rest_rotation.end(), local.begin());
        rest_world[static_cast<size_t>(bone)] =
            entry.parent < 0 ? local : multiply(rest_world[static_cast<size_t>(entry.parent)], local);
    }

    // The source's own rest positions, for the calibration's direction tests: a BVH's
    // channels are deltas from its rest pose, so the rest positions are just the summed
    // offsets and the rest *rotations* are all identity. That also makes the source's
    // neutral chest-relative frame the identity, which is why `delta` below has no
    // neutral term of its own.
    std::vector<std::array<double, 3>> source_rest(take.joints.size());
    for (size_t joint = 0; joint < take.joints.size(); ++joint) {
        source_rest[joint] = take.joints[joint].offset;
        const int parent = take.joints[joint].parent;
        if (parent >= 0)
            for (int axis = 0; axis < 3; ++axis)
                source_rest[joint][static_cast<size_t>(axis)] +=
                    source_rest[static_cast<size_t>(parent)][static_cast<size_t>(axis)];
    }

    std::vector<ClavicleRest> clavicle(static_cast<size_t>(target_count));
    {
        constexpr double kPi = 3.14159265358979323846;
        const int chest_slot = 9;                              // Spine2
        const int sides[2][3] = {{13, 16, 18}, {14, 17, 19}};   // shoulder, arm, forearm
        const std::array<double, 3> up{0.0, 1.0, 0.0};
        for (const auto& side : sides) {
            const int clavicle_bone = bone_of_slot[static_cast<size_t>(side[0])];
            const int arm_bone = bone_of_slot[static_cast<size_t>(side[1])];
            const int elbow_bone = bone_of_slot[static_cast<size_t>(side[2])];
            const int chest_bone = bone_of_slot[static_cast<size_t>(chest_slot)];
            if (clavicle_bone < 0 || arm_bone < 0 || elbow_bone < 0 || chest_bone < 0) continue;
            const int source_clavicle = source_of_target[static_cast<size_t>(clavicle_bone)];
            const int source_arm = source_of_target[static_cast<size_t>(arm_bone)];
            const int source_elbow = source_of_target[static_cast<size_t>(elbow_bone)];
            const int source_chest = source_of_target[static_cast<size_t>(chest_bone)];
            if (source_clavicle < 0 || source_arm < 0 || source_elbow < 0 || source_chest < 0)
                continue;

            const std::array<double, 3> source_collar =
                subtract(source_rest[static_cast<size_t>(source_arm)],
                         source_rest[static_cast<size_t>(source_clavicle)]);
            const std::array<double, 3> target_collar =
                subtract(rest[static_cast<size_t>(arm_bone)],
                         rest[static_cast<size_t>(clavicle_bone)]);
            const std::array<double, 3> source_upper =
                subtract(source_rest[static_cast<size_t>(source_elbow)],
                         source_rest[static_cast<size_t>(source_arm)]);
            const std::array<double, 3> target_upper =
                subtract(rest[static_cast<size_t>(elbow_bone)],
                         rest[static_cast<size_t>(arm_bone)]);

            // Upstream's blend, kept verbatim: a target within 10 degrees of the source's
            // own arm elevation keeps its reference, and 30 degrees of extra drop is where
            // the correction reaches full strength (smoothstepped in between).
            const double drop = -elevation(target_upper) -
                                std::max(10.0 * kPi / 180.0, -elevation(source_upper));
            const double blend = std::clamp(drop / (30.0 * kPi / 180.0), 0.0, 1.0);
            const double weight = blend * blend * (3.0 - 2.0 * blend);
            const double gap = std::max(0.0, elevation(source_collar) - elevation(target_collar));
            const std::array<double, 3> raw_axis = cross(target_collar, up);

            ClavicleRest entry;
            entry.active = clavicle_calibration;
            entry.chest_bone = chest_bone;
            entry.source_chest = source_chest;
            entry.source_clavicle = source_clavicle;
            // A degenerate segment or a collar parallel to up has no axis to lift about;
            // upstream's `valid` mask then zeroes the rotation and leaves the transfer.
            const double axis_length = length(raw_axis);
            if (length(source_collar) > 1e-6 && length(target_collar) > 1e-6 &&
                length(source_upper) > 1e-6 && length(target_upper) > 1e-6 &&
                axis_length > 1e-6) {
                entry.lift = rotation_from_axis_angle(
                    {raw_axis[0] / axis_length, raw_axis[1] / axis_length,
                     raw_axis[2] / axis_length},
                    weight * gap);
            }
            clavicle[static_cast<size_t>(clavicle_bone)] = entry;
            if (debug_offsets)
                std::printf("debug: clavicle %s lift %.1f deg (weight %.2f, gap %.1f, "
                            "target arm %.1f, source arm %.1f)\n",
                            rig.bones[static_cast<size_t>(clavicle_bone)].name.c_str(),
                            weight * gap * 180.0 / kPi, weight, gap * 180.0 / kPi,
                            elevation(target_upper) * 180.0 / kPi,
                            elevation(source_upper) * 180.0 / kPi);
        }
    }

    const double source_leg = leg_length(take.joints, take.by_name);
    const int hips = take.by_name.count("Hips") ? take.by_name.at("Hips") : 0;
    const std::array<double, 3> source_root_rest = rest_position(take.joints, hips);
    std::array<double, 3> root_rest{0.0, 0.0, 0.0};
    for (int bone = 0; bone < target_count; ++bone)
        if (rig.bones[static_cast<size_t>(bone)].parent < 0)
            root_rest = rig.bones[static_cast<size_t>(bone)].rest;
    double target_leg = 0.0;
    {
        // The same thigh + shin, averaged over both legs, from the descriptor's rest
        // positions: slots 1-2 hips-to-knee, 4-5 knee-to-ankle.
        const auto at = [&](int slot, std::array<double, 3>& into) {
            if (mapped[static_cast<size_t>(slot)].empty()) return false;
            for (const rig_map::Bone& bone : rig.bones)
                if (bone.name == mapped[static_cast<size_t>(slot)]) {
                    into = bone.rest;
                    return true;
                }
            return false;
        };
        double total = 0.0;
        int counted = 0;
        for (int side = 0; side < 2; ++side) {
            std::array<double, 3> hip{0.0, 0.0, 0.0};
            std::array<double, 3> knee{0.0, 0.0, 0.0};
            std::array<double, 3> ankle{0.0, 0.0, 0.0};
            if (!at(1 + side, hip) || !at(4 + side, knee) || !at(7 + side, ankle)) continue;
            total += length(subtract(knee, hip)) + length(subtract(ankle, knee));
            ++counted;
        }
        if (counted > 0) target_leg = total / static_cast<double>(counted);
    }
    const double scale = (source_leg > 1e-6 && target_leg > 1e-6) ? target_leg / source_leg : 1.0;
    const double root_scale = root_motion == "exact" ? 1.0 : scale;
    const bool root_freezes = root_motion == "in-place";

    // Source world rotation per joint, per frame, plus the source root path.
    const int source_count = static_cast<int>(take.joints.size());
    // With `--align-hands`, the hand chain's rest directions are moved onto the source's before
    // the transfer, which is what the reference's baseline does
    // (`offsets[j] = align(trest[k]-trest[j], srest[k]-srest[j])`). Scoped to the hand and its
    // fingers: the body's rest directions either already agree or are the clavicle
    // calibration's.
    //
    // The rotation belongs to the *parent* of the segment it fixes. A bone's own rotation moves
    // its children, not itself — forward kinematics adds `world[parent] * offset[bone]` — so
    // aligning the segment `parent -> bone` means turning the parent. Built the other way round,
    // one rotation per bone from that bone's own segment, every level of the chain gets its
    // neighbour's correction: measured, that made the fingertips better and the knuckles worse.
    // A palm has five children and no direction of its own, so several aligned children are
    // averaged.
    std::vector<Mat3> rest_align(static_cast<size_t>(target_count), kIdentity);
    int rest_aligned = 0;
    {
        const auto direction = [](const std::array<double, 3>& to, const std::array<double, 3>& from) {
            std::array<double, 3> out{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
            const double length = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
            if (length < 1e-9) return std::array<double, 3>{0.0, -1.0, 0.0};
            return std::array<double, 3>{out[0] / length, out[1] / length, out[2] / length};
        };
        for (int bone = 0; bone < target_count; ++bone) {
            std::array<std::array<double, 3>, kMostChildren> mine{};
            std::array<std::array<double, 3>, kMostChildren> theirs{};
            int counted = 0;
            // The segment is the one between a bone and its child, so both of its endpoints
            // have to be mapped: a partial finger chain maps its bones onto phalanges it does
            // not sit next to on the source, and the source segment to compare against is the
            // one between the two joints those bones stand for.
            const int source_here = source_of_target[static_cast<size_t>(bone)];
            if (source_here < 0) continue;
            // The hand chain's alignment is the `--align-hands` choice; the body's is not a
            // choice. Without it a bone is handed the source's world frame whole, and a rig
            // whose rest pose differs from the source's — Dedue's arms sit 60 degrees lower —
            // comes out with every arm segment 60 degrees off, at every frame.
            if (aligned_bone[static_cast<size_t>(bone)] && !align_hands) continue;
            // The shoe keeps the model's own rest pitch. Aligning the ankle to the source's
            // rest made a flat-footed frame render the MMD shoe nose-up by the difference
            // between the two rigs' foot rest directions (13 degrees on the models measured
            // here: SMPL's ankle-to-toe sits 22 degrees below horizontal, the PMX's 35), and
            // the mesh is modelled with its sole flat at its *own* rest. The toe goes with it.
            if (bone == bone_of_slot[7] || bone == bone_of_slot[8] ||
                bone == bone_of_slot[10] || bone == bone_of_slot[11])
                continue;
            // The trunk keeps the untouched transfer. Its rest segments are joint placement,
            // not a pose: aligning a spine bone to the source's rest spine bends the torso by
            // the difference of the two skeletons' rest curvature at every frame (VRoid's
            // chest 29 degrees forward and its neck 31, the MMD neck 41), while the source's
            // rest spine is a joint-layout curve the source's own mesh does not share.
            if (bone == bone_of_slot[3] || bone == bone_of_slot[6] || bone == bone_of_slot[9] ||
                bone == bone_of_slot[12])
                continue;
            // A palm is five children and no direction of its own, and one aligned finger is
            // not enough to place it: the palm stays rolled and the fingers come out splayed
            // wider than the source's (Dedue measured 35-47 degrees of spread and 23.6 of palm
            // normal against the source). The palm plane, wrist to index and wrist to pinky,
            // fixes the whole rotation, so the hand is aligned on both.
            if (bone == bone_of_slot[20] || bone == bone_of_slot[21]) {
                const int side = bone == bone_of_slot[20] ? 0 : 1;
                const auto index_joint = take.by_name.find(
                    rig_map::kFingerNames[static_cast<size_t>(side * 15 + 3)]);
                const auto pinky_joint = take.by_name.find(
                    rig_map::kFingerNames[static_cast<size_t>(side * 15 + 12)]);
                int mine_index = -1;
                int mine_pinky = -1;
                if (index_joint != take.by_name.end() && pinky_joint != take.by_name.end())
                    for (int other = 0; other < target_count; ++other) {
                        const int source = source_of_target[static_cast<size_t>(other)];
                        if (source == index_joint->second) mine_index = other;
                        if (source == pinky_joint->second) mine_pinky = other;
                    }
                if (mine_index >= 0 && mine_pinky >= 0) {
                    const auto frame = [](const std::array<double, 3>& to_index,
                                          const std::array<double, 3>& to_pinky) {
                        const std::array<double, 3> u = unit_of(to_index);
                        const double along = dot_of(u, to_pinky);
                        const std::array<double, 3> v =
                            unit_of(subtract(to_pinky, {u[0] * along, u[1] * along,
                                                        u[2] * along}));
                        const std::array<double, 3> w = cross(u, v);
                        return Mat3{u[0], v[0], w[0], u[1], v[1], w[1], u[2], v[2], w[2]};
                    };
                    const Mat3 mine = frame(
                        subtract(rest[static_cast<size_t>(mine_index)],
                                 rest[static_cast<size_t>(bone)]),
                        subtract(rest[static_cast<size_t>(mine_pinky)],
                                 rest[static_cast<size_t>(bone)]));
                    const Mat3 theirs = frame(
                        subtract(source_rest[static_cast<size_t>(index_joint->second)],
                                 source_rest[static_cast<size_t>(source_here)]),
                        subtract(source_rest[static_cast<size_t>(pinky_joint->second)],
                                 source_rest[static_cast<size_t>(source_here)]));
                    rest_align[static_cast<size_t>(bone)] = multiply(theirs, transpose(mine));
                    ++rest_aligned;
                    continue;
                }
            }
            // The segment to align runs to the next *mapped* joint below, not to a direct
            // child: a rig may put helper joints inside a limb (Dedue: clavicle -> helper ->
            // upper arm -> helper -> forearm), and passing them over is what left the upper
            // arm unaligned in the first place.
            std::vector<int> frontier;
            for (const int child : rig.children[static_cast<size_t>(bone)])
                frontier.push_back(child);
            int nearest = -1;
            int nearest_count = 0;
            while (!frontier.empty()) {
                const int next = frontier.front();
                frontier.erase(frontier.begin());
                if (source_of_target[static_cast<size_t>(next)] < 0) {
                    for (const int child : rig.children[static_cast<size_t>(next)])
                        frontier.push_back(child);
                    continue;
                }
                if (source_of_target[static_cast<size_t>(next)] == source_here) continue;
                if (nearest < 0) nearest = next;
                ++nearest_count;
            }
            // A joint with one mapped branch below it has a direction of its own and is
            // aligned on it. A pelvis or a chest has several — legs and a spine, a neck and
            // two arms — and picking one of them tilts the whole trunk by the difference
            // between the rigs' rest geometry (measured: 16 degrees of torso against 0.5 for
            // the untouched transfer, while the arms went from 60 to 0).
            const bool hand_chain = aligned_bone[static_cast<size_t>(bone)] != 0;
            if (!hand_chain && nearest_count > 1) continue;
            const int chosen = nearest;
            if (chosen >= 0) {
                const int source = source_of_target[static_cast<size_t>(chosen)];
                mine[static_cast<size_t>(counted)] =
                    direction(rest[static_cast<size_t>(chosen)], rest[static_cast<size_t>(bone)]);
                theirs[static_cast<size_t>(counted)] =
                    direction(source_rest[static_cast<size_t>(source)],
                              source_rest[static_cast<size_t>(source_here)]);
                ++counted;
            }
            if (counted == 0) continue;
            // One direction per bone: the first is the segment to the joint that *continues*
            // the chain, which the walk above finds by preferring the descendant mapped to the
            // source bone's own child. A pelvis has legs and a spine below it, and aligning it
            // on a leg twisted the torso.
            mixamo::align(mine[0], theirs[0],
                          rest_align[static_cast<size_t>(bone)].data());
            ++rest_aligned;
            if (debug_offsets)
                std::printf("debug: rest-aligned %s over %d child(ren)\n",
                            rig.bones[static_cast<size_t>(bone)].name.c_str(), counted);
        }
    }
    if (align_hands)
        std::printf("retarget hands: %d bones rest-aligned to the source\n", rest_aligned);

    // Face-tracked head pitch. The body tracker's head joint is biased down against the
    // face fit (measured -7.5 degrees on a single-camera clip, -15 on a course clip), so the
    // character's head looks down where the actor looks level. The face rotation is in the
    // camera frame; only its world elevation is taken (the camera yaw cut of a multi-camera
    // clip cannot move a pitch), and the body's own yaw and roll are kept.
    std::vector<double> face_head_pitch;
    if (!face_head_path.empty() && !camera_path.empty()) {
        artifacts::Archive face_head;
        artifacts::Archive camera_track;
        std::string head_error;
        if (!artifacts::load_any(face_head_path, face_head, head_error) ||
            !artifacts::load_any(camera_path, camera_track, head_error)) {
            std::fprintf(stderr, "error: head pose: %s%c", head_error.c_str(), '\n');
            return 1;
        }
        const artifacts::Array* rotations = face_head.find("rotations");
        const artifacts::Array* camera = camera_track.find("camera_RT_yup");
        const auto value_at = [](const artifacts::Array* array, int64_t index) -> double {
            if (array == nullptr || index < 0 || index >= array->count()) return 0.0;
            switch (array->dtype) {
                case artifacts::Dtype::F32: return array->f32()[index];
                case artifacts::Dtype::F64: return array->f64()[index];
                case artifacts::Dtype::I64: return static_cast<double>(array->i64()[index]);
                case artifacts::Dtype::I32: return static_cast<double>(array->i32()[index]);
                case artifacts::Dtype::U8: return static_cast<double>(array->u8()[index]);
                default: return 0.0;
            }
        };
        if (rotations != nullptr && camera != nullptr && rotations->count() % 12 == 0 &&
            camera->count() >= 16) {
            const int64_t total = rotations->count() / 12;
            const int64_t cameras = camera->count() / 16;
            const artifacts::Array* mask = face_head.find("valid");
            std::vector<uint8_t> usable(static_cast<size_t>(total), 1);
            face_head_pitch.assign(static_cast<size_t>(total), 0.0);
            const auto from_rotvec = [&](int64_t at) {
                const double v[3] = {value_at(rotations, at), value_at(rotations, at + 1),
                                     value_at(rotations, at + 2)};
                const double angle = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (!(angle > 1e-12)) return kIdentity;
                return rotation_from_axis_angle(
                    {v[0] / angle, v[1] / angle, v[2] / angle}, angle);
            };
            for (int64_t frame = 0; frame < total; ++frame) {
                if (mask != nullptr && frame < mask->count()) {
                    const double flag = value_at(mask, frame);
                    if (flag == 0.0) usable[static_cast<size_t>(frame)] = 0;
                }
                const Mat3 head = multiply(from_rotvec(frame * 12), from_rotvec(frame * 12 + 3));
                const std::array<double, 3> facing{head[2], head[5], head[8]};
                const int64_t camera_at = std::min(frame, cameras - 1) * 16;
                double rotation[9] = {0};
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        rotation[row * 3 + column] = value_at(camera, camera_at + row * 4 + column);
                // world = camera^T * facing (camera_RT_yup is world-to-camera)
                const std::array<double, 3> world{
                    rotation[0] * facing[0] + rotation[3] * facing[1] + rotation[6] * facing[2],
                    rotation[1] * facing[0] + rotation[4] * facing[1] + rotation[7] * facing[2],
                    rotation[2] * facing[0] + rotation[5] * facing[1] + rotation[8] * facing[2]};
                face_head_pitch[static_cast<size_t>(frame)] = elevation(world);
            }
            // Hold the nearest usable frame across gaps, then smooth the fit's noise.
            for (int64_t frame = 1; frame < total; ++frame)
                if (usable[static_cast<size_t>(frame)] == 0)
                    face_head_pitch[static_cast<size_t>(frame)] =
                        face_head_pitch[static_cast<size_t>(frame - 1)];
            std::vector<double> smoothed(face_head_pitch.size(), 0.0);
            for (size_t frame = 0; frame < face_head_pitch.size(); ++frame) {
                double sum = 0.0;
                int count = 0;
                for (int offset = -2; offset <= 2; ++offset) {
                    const int64_t at = static_cast<int64_t>(frame) + offset;
                    if (at < 0 || at >= static_cast<int64_t>(face_head_pitch.size())) continue;
                    sum += face_head_pitch[static_cast<size_t>(at)];
                    ++count;
                }
                smoothed[frame] = sum / std::max(1, count);
            }
            face_head_pitch = std::move(smoothed);
            std::printf("retarget: face head pose over %lld frames%c", static_cast<long long>(total),
                        '\n');
        }
    }

    std::vector<Mat3> source_world(static_cast<size_t>(source_count), kIdentity);
    std::vector<std::array<double, 3>> root_path(static_cast<size_t>(take.frames));
    std::vector<int> value_at(static_cast<size_t>(source_count), -1);
    {
        int cursor = 0;
        for (int joint = 0; joint < source_count; ++joint) {
            if (take.joints[static_cast<size_t>(joint)].end_site) continue;
            value_at[static_cast<size_t>(joint)] = cursor;
            cursor += take.joints[static_cast<size_t>(joint)].has_translation ? 6 : 3;
        }
    }

    bvh::Skeleton skeleton;
    skeleton.joints.resize(static_cast<size_t>(target_count));
    for (int bone = 0; bone < target_count; ++bone) {
        const rig_map::Bone& entry = rig.bones[static_cast<size_t>(bone)];
        bvh::Joint& joint = skeleton.joints[static_cast<size_t>(bone)];
        joint.name = entry.name;
        joint.parent = entry.parent;
        joint.root = entry.parent < 0;
        if (entry.parent < 0) {
            joint.offset[0] = rest[static_cast<size_t>(bone)][0];
            joint.offset[1] = rest[static_cast<size_t>(bone)][1];
            joint.offset[2] = rest[static_cast<size_t>(bone)][2];
        } else {
            for (int axis = 0; axis < 3; ++axis)
                joint.offset[axis] = rest[static_cast<size_t>(bone)][axis] -
                                     rest[static_cast<size_t>(entry.parent)][axis];
        }
        joint.rotation_channels = "Zrotation Xrotation Yrotation";
        const bool leaf = rig.children[static_cast<size_t>(bone)].empty();
        joint.has_end_site = leaf;
        // The end site is the display tail: continue the parent->bone direction so a chain's
        // last segment points where the chain points; the up nub stays the fallback for a
        // degenerate joint that sits on its parent.
        const double span = std::max(0.01, entry.length);
        joint.end_site_offset[1] = span;
        if (leaf && entry.parent >= 0) {
            std::array<double, 3> direction{};
            for (int axis = 0; axis < 3; ++axis)
                direction[static_cast<size_t>(axis)] =
                    rest[static_cast<size_t>(bone)][axis] -
                    rest[static_cast<size_t>(entry.parent)][axis];
            const double gap = std::sqrt(direction[0] * direction[0] +
                                         direction[1] * direction[1] +
                                         direction[2] * direction[2]);
            if (gap > 1e-9)
                for (int axis = 0; axis < 3; ++axis)
                    joint.end_site_offset[static_cast<size_t>(axis)] =
                        direction[static_cast<size_t>(axis)] / gap * span;
        }
    }

    // The FBX carries the same take on the character's own hierarchy: positions from
    // the character's offsets, rotations from the transferred frames.
    std::vector<double> fbx_values;
    if (!fbx_path.empty())
        fbx_values.assign(static_cast<size_t>(take.frames) * static_cast<size_t>(target_count) * 16,
                          0.0);

    // The FBX needs the bone display frames before the frames are filled: the writer
    // reads a stored rotation as `take_frame x display`, so what is stored here is the
    // real bone frame conjugated by the display basis.
    fbx_writer::Take take_fbx;
    std::vector<double> display;
    if (!fbx_path.empty()) {
        // Leaf ends continue the last segment, so the marker points along the bone.
        std::vector<std::array<double, 3>> ends(static_cast<size_t>(target_count),
                                                std::array<double, 3>{0.0, 0.0, 0.0});
        for (int bone = 0; bone < target_count; ++bone) {
            const rig_map::Bone& entry = rig.bones[static_cast<size_t>(bone)];
            if (!rig.children[static_cast<size_t>(bone)].empty()) continue;
            if (entry.parent < 0) {
                ends[static_cast<size_t>(bone)] = {0.0, 0.08, 0.0};
                continue;
            }
            std::array<double, 3> direction{};
            for (int axis = 0; axis < 3; ++axis)
                direction[static_cast<size_t>(axis)] =
                    rest[static_cast<size_t>(bone)][static_cast<size_t>(axis)] -
                    rest[static_cast<size_t>(entry.parent)][static_cast<size_t>(axis)];
            const double length = std::sqrt(direction[0] * direction[0] +
                                            direction[1] * direction[1] +
                                            direction[2] * direction[2]);
            if (!(length > 1e-9)) {
                ends[static_cast<size_t>(bone)] = {0.0, 0.08, 0.0};
                continue;
            }
            for (int axis = 0; axis < 3; ++axis)
                ends[static_cast<size_t>(bone)][static_cast<size_t>(axis)] =
                    direction[static_cast<size_t>(axis)] / length * 0.08;
        }
        // The expression bones that translate get their own translation track; the writer
        // relaxes its rigid-offset invariant for exactly those joints and for no others.
        take_fbx.translate.assign(static_cast<size_t>(target_count), 0);
        for (const FaceBone& entry : face_rig)
            take_fbx.translate[static_cast<size_t>(entry.bone)] = entry.translates ? 1 : 0;
        take_fbx.names.resize(static_cast<size_t>(target_count));
        take_fbx.parents.resize(static_cast<size_t>(target_count));
        for (int bone = 0; bone < target_count; ++bone) {
            take_fbx.names[static_cast<size_t>(bone)] = rig.bones[static_cast<size_t>(bone)].name;
            take_fbx.parents[static_cast<size_t>(bone)] =
                rig.bones[static_cast<size_t>(bone)].parent;
        }
        take_fbx.rest = rest;
        take_fbx.count = take.frames;
        take_fbx.fps = 1.0 / take.frame_time;
        take_fbx.rig_name = "CharacterRetarget";
        // Axis-aligned display frames, so `PreRotation` stays zero and the node
        // translations are plain rest offsets. The stored rotations are then the delta
        // from the rest pose — the BVH's own convention, so the two files of one take
        // place every bone in the same place.
        display.assign(static_cast<size_t>(target_count) * 9, 0.0);
        take_fbx.tip.assign(static_cast<size_t>(target_count), std::array<double, 3>{0, 0, 0});
        for (int bone = 0; bone < target_count; ++bone) {
            for (int axis = 0; axis < 3; ++axis)
                display[static_cast<size_t>(bone) * 9 + static_cast<size_t>(axis * 3 + axis)] = 1.0;
            take_fbx.tip[static_cast<size_t>(bone)] = ends[static_cast<size_t>(bone)];
        }
        take_fbx.display = display;
        take_fbx.rest_frames = display;
    }

    if (debug_offsets && target_count > 4)
        std::printf("debug: rest[4] = %.4f %.4f %.4f, root_rest = %.4f %.4f %.4f\n",
                    rest[4][0], rest[4][1], rest[4][2], root_rest[0], root_rest[1], root_rest[2]);
    bvh::Animation animation;
    animation.frames = take.frames;
    animation.frame_time = take.frame_time;
    size_t channels = 0;
    for (const bvh::Joint& joint : skeleton.joints)
        if (!joint.end_site) channels += joint.root ? 6 : 3;
    animation.values.assign(static_cast<size_t>(take.frames) * channels, 0.0);

    std::vector<Mat3> target_world(static_cast<size_t>(target_count), kIdentity);
    std::array<std::array<double, 3>, face_bones::kCount> face_shift{};
    // One frame's transfer: the source's world frames and root path, the target's
    // world frames and the expression bones' shifts. It runs once to collect the
    // slot chain for the contact solve, and again to write the file.
    const auto transfer_frame = [&](int frame) {
        const double* row = take.values.data() + static_cast<size_t>(frame) * take.channels;
        // Source frames first: a joint's rotation is applied in its parent's frame.
        for (int joint = 0; joint < source_count; ++joint) {
            const SourceJoint& entry = take.joints[static_cast<size_t>(joint)];
            if (entry.end_site) continue;
            const int at = value_at[static_cast<size_t>(joint)];
            const double* numbers = row + at;
            if (entry.has_translation) {
                numbers += 3;
                if (joint == hips)
                    for (int axis = 0; axis < 3; ++axis)
                        root_path[static_cast<size_t>(frame)][static_cast<size_t>(axis)] =
                            row[static_cast<size_t>(at + axis)];
            }
            const double angles[3] = {numbers[0], numbers[1], numbers[2]};
            const Mat3 local = matrix_from_order(entry.order, angles);
            source_world[static_cast<size_t>(joint)] =
                entry.parent < 0
                    ? local
                    : multiply(source_world[static_cast<size_t>(entry.parent)], local);
        }
        // Face-tracked head pitch: replace the body head's elevation with the face fit's,
        // keeping its yaw (and roll) so the head still faces where the body turns.
        if (!face_head_pitch.empty() && frame >= 0 &&
            frame < static_cast<int>(face_head_pitch.size())) {
            const int head_bone = bone_of_slot[15];
            const int head_source =
                head_bone >= 0 ? source_of_target[static_cast<size_t>(head_bone)] : -1;
            if (head_source >= 0) {
                Mat3& rotation = source_world[static_cast<size_t>(head_source)];
                const std::array<double, 3> facing{rotation[2], rotation[5], rotation[8]};
                const double body_pitch = elevation(facing);
                double delta = face_head_pitch[static_cast<size_t>(frame)] - body_pitch;
                const double limit = 45.0 * 3.14159265358979323846 / 180.0;
                if (delta > limit) delta = limit;
                if (delta < -limit) delta = -limit;
                if (std::fabs(delta) > 1e-5) {
                    const double yaw = std::atan2(facing[0], facing[2]);
                    const double pitch = body_pitch + delta;
                    const double flat = std::cos(pitch);
                    const std::array<double, 3> wanted{flat * std::sin(yaw), std::sin(pitch),
                                                       flat * std::cos(yaw)};
                    const std::array<double, 3> axis = cross(facing, wanted);
                    const double sine = length(axis);
                    const double cosine = dot_of(facing, wanted);
                    if (sine > 1e-9) {
                        const Mat3 turn = rotation_from_axis_angle(
                            {axis[0] / sine, axis[1] / sine, axis[2] / sine},
                            std::atan2(sine, cosine));
                        rotation = multiply(turn, rotation);
                    }
                }
            }
        }
        for (int bone = 0; bone < target_count; ++bone) {
            const rig_map::Bone& entry = rig.bones[static_cast<size_t>(bone)];
            const int source = source_of_target[static_cast<size_t>(bone)];
            if (source >= 0) {
                const ClavicleRest& carry = clavicle[static_cast<size_t>(bone)];
                if (carry.active) {
                    // Upstream (`pipeline.py`: `base['world'][:, [13, 14]] =
                    // clavicle_rotations(...)`) works in *deltas from the bind pose*,
                    // while `target_world` here is the absolute frame, so the chest's
                    // delta is recovered, the captured chest-relative rotation and the
                    // rest lift applied to it, and the clavicle's own bind frame put back
                    // outside. With a T-pose target the lift is the identity and this
                    // reduces exactly to the rule the other bones use; an A-pose target
                    // gets its collar raised by the elevation it is missing.
                    const Mat3 chest_delta =
                        multiply(target_world[static_cast<size_t>(carry.chest_bone)],
                                 transpose(rest_world[static_cast<size_t>(carry.chest_bone)]));
                    const Mat3 delta = multiply(
                        transpose(source_world[static_cast<size_t>(carry.source_chest)]),
                        source_world[static_cast<size_t>(carry.source_clavicle)]);
                    const Mat3 moved = multiply(multiply(chest_delta, delta), carry.lift);
                    target_world[static_cast<size_t>(bone)] =
                        multiply(moved, rest_world[static_cast<size_t>(bone)]);
                } else {
                    // The delta the source bone carries, applied to the target's rest frame —
                    // through the rest alignment when `--align-hands` asked for it.
                    target_world[static_cast<size_t>(bone)] =
                        multiply(multiply(source_world[static_cast<size_t>(source)],
                                          rest_align[static_cast<size_t>(bone)]),
                                 rest_world[static_cast<size_t>(bone)]);
                }
            } else if (entry.parent < 0) {
                target_world[static_cast<size_t>(bone)] = rest_world[static_cast<size_t>(bone)];
            } else {
                Mat3 local{};
                std::copy(entry.rest_rotation.begin(), entry.rest_rotation.end(), local.begin());
                target_world[static_cast<size_t>(bone)] = multiply(
                    target_world[static_cast<size_t>(entry.parent)], local);
            }
        }

        // The face take's own drives, applied over the generic pass: the rotating bones
        // (jaw, eyes) turn about the head's frame, and every bone that translates carries
        // its shift into the forward-kinematics pass below. The face frame is
        // (right, down, towards the camera) and the take is Y-up, so a shift reads
        // (x, -y, -z) here — the same mapping the rest positions took.
        face_shift = {};
        if (!face_rig.empty()) {
            const int64_t count = static_cast<int64_t>(face::names().size());
            const int64_t faces = count > 0
                                      ? static_cast<int64_t>(face_rows.size()) / count
                                      : 0;
            if (count > 0 && frame < faces) {
                face::Params parameters;
                face::from_values(face_rows.data() + static_cast<int64_t>(frame) * count,
                                  static_cast<int>(count), parameters);
                const face_bones::Pose pose = face_bones::pose(parameters);
                for (const FaceBone& entry : face_rig) {
                    const rig_map::Bone& definition = rig.bones[static_cast<size_t>(entry.bone)];
                    const std::array<double, 3>& shift =
                        pose.shift[static_cast<size_t>(entry.index)];
                    face_shift[static_cast<size_t>(entry.index)] = {
                        shift[0] * face_scale, -shift[1] * face_scale, -shift[2] * face_scale};
                    if (entry.rotates && definition.parent >= 0) {
                        const std::array<double, 3>& turn =
                            pose.rotate[static_cast<size_t>(entry.index)];
                        const double angle = std::sqrt(turn[0] * turn[0] + turn[1] * turn[1] +
                                                       turn[2] * turn[2]);
                        if (angle > 1e-9) {
                            const double radians = angle * 3.14159265358979323846 / 180.0;
                            const std::array<double, 3> axis{turn[0] / angle, turn[1] / angle,
                                                             turn[2] / angle};
                            target_world[static_cast<size_t>(entry.bone)] = multiply(
                                target_world[static_cast<size_t>(definition.parent)],
                                rotation_from_axis_angle(axis, radians));
                        }
                    }
                }
            }
        }

    };

    // The hips' position under the root rule, which the write pass applies and the
    // contact solve starts from. The solve's chain is rooted at the mapped Hips,
    // which may sit above the file's root bone through unmapped helpers: those
    // carry identity, so the hips are the root plus their rest difference.
    const int root_bone = [&] {
        for (int bone = 0; bone < target_count; ++bone)
            if (rig.bones[static_cast<size_t>(bone)].parent < 0) return bone;
        return -1;
    }();
    const int hips_bone = bone_of_slot[0];
    std::array<double, 3> hips_offset{0.0, 0.0, 0.0};
    if (root_bone >= 0 && hips_bone >= 0)
        for (int axis = 0; axis < 3; ++axis)
            hips_offset[static_cast<size_t>(axis)] =
                rest[static_cast<size_t>(hips_bone)][static_cast<size_t>(axis)] -
                rest[static_cast<size_t>(root_bone)][static_cast<size_t>(axis)];
    const auto root_at = [&](int frame, int axis) {
        const bool frozen = root_freezes && axis != 1;
        return root_rest[static_cast<size_t>(axis)] +
               (frozen ? 0.0
                       : (root_path[static_cast<size_t>(frame)][static_cast<size_t>(axis)] -
                          source_root_rest[static_cast<size_t>(axis)]) *
                             root_scale);
    };

    // --- foot lock -----------------------------------------------------------------
    //
    // The slot chain as the transfer produced it, then the reference's contact
    // solve on it. A slot's frame is `delta` of the bone that carries it — the
    // frame its rest offset is multiplied by — which is what the solve rotates.
    retarget_foot::Report foot_report;
    bool foot_solved = false;
    retarget_foot::Pose pose;
    if (foot_lock) {
        std::string foot_error;
        std::vector<retarget_foot::Contact> contacts;
        retarget_foot::Geometry geometry;
        bool legs_mapped = true;
        for (const int slot : {0, 1, 2, 4, 5, 7, 8})
            if (bone_of_slot[static_cast<size_t>(slot)] < 0) legs_mapped = false;
        std::vector<int> slot_of_bone(static_cast<size_t>(target_count), -1);
        for (int slot = 0; slot < rig_map::kBodySlots; ++slot)
            if (bone_of_slot[static_cast<size_t>(slot)] >= 0)
                slot_of_bone[static_cast<size_t>(bone_of_slot[static_cast<size_t>(slot)])] = slot;
        std::vector<std::array<double, 3>> slot_rest(static_cast<size_t>(22),
                                                     std::array<double, 3>{0.0, 0.0, 0.0});
        for (int slot = 0; slot < 22; ++slot)
            if (bone_of_slot[static_cast<size_t>(slot)] >= 0)
                slot_rest[static_cast<size_t>(slot)] =
                    rest[static_cast<size_t>(bone_of_slot[static_cast<size_t>(slot)])];
        if (!legs_mapped) {
            std::printf("retarget foot-lock: skipped, the map names no complete legs%c", '\n');
        } else if (contacts_path.empty()) {
            std::printf("retarget foot-lock: skipped, no --contacts file was given%c", '\n');
        } else if (!read_contacts(contacts_path, contacts, foot_error)) {
            std::printf("retarget foot-lock: skipped, %s%c", foot_error.c_str(), '\n');
        } else if (!load_foot_geometry(rig_path, rig, bone_of_slot, slot_of_bone, rest, yawed,
                                       geometry, foot_error)) {
            std::printf("retarget foot-lock: skipped, %s%c", foot_error.c_str(), '\n');
        } else {
            const double fps = take.frame_time > 0.0 ? 1.0 / take.frame_time : 30.0;
            pose.frames = take.frames;
            pose.root.assign(static_cast<size_t>(take.frames), std::array<double, 3>{0.0, 0.0, 0.0});
            pose.world.assign(static_cast<size_t>(take.frames) * 22, kIdentity);
            retarget_foot::Source source;
            source.floor = source_floor;
            source.world.assign(static_cast<size_t>(take.frames) * 22, kIdentity);
            source.points.assign(static_cast<size_t>(take.frames) * 22,
                                 std::array<double, 3>{0.0, 0.0, 0.0});
            // The take's own joint for every slot name, and the source's rest
            // positions for the forward kinematics below.
            std::vector<int> source_of_slot(static_cast<size_t>(22), -1);
            for (int slot = 0; slot < 22; ++slot) {
                const auto found = take.by_name.find(rig_map::kBodyNames[static_cast<size_t>(slot)]);
                if (found != take.by_name.end()) source_of_slot[static_cast<size_t>(slot)] = found->second;
            }
            for (int frame = 0; frame < take.frames; ++frame) {
                transfer_frame(frame);
                const size_t base = static_cast<size_t>(frame) * 22;
                for (int axis = 0; axis < 3; ++axis)
                    pose.root[static_cast<size_t>(frame)][static_cast<size_t>(axis)] =
                        root_at(frame, axis) + hips_offset[static_cast<size_t>(axis)];
                for (int slot = 0; slot < 22; ++slot) {
                    const int bone = bone_of_slot[static_cast<size_t>(slot)];
                    if (bone >= 0)
                        pose.world[base + static_cast<size_t>(slot)] =
                            multiply(target_world[static_cast<size_t>(bone)],
                                     transpose(rest_world[static_cast<size_t>(bone)]));
                    const int joint = source_of_slot[static_cast<size_t>(slot)];
                    if (joint < 0) continue;
                    source.world[base + static_cast<size_t>(slot)] =
                        source_world[static_cast<size_t>(joint)];
                    // Forward kinematics along the slot chain, which is the take's
                    // hierarchy for these names: a joint sits at its parent plus its
                    // rest offset carried by the parent's frame.
                    const int parent_slot = retarget_foot::kParents[static_cast<size_t>(slot)];
                    const int parent_joint =
                        parent_slot >= 0 ? source_of_slot[static_cast<size_t>(parent_slot)] : -1;
                    if (parent_joint < 0) {
                        source.points[base + static_cast<size_t>(slot)] =
                            root_path[static_cast<size_t>(frame)];
                        continue;
                    }
                    const std::array<double, 3> offset =
                        subtract(source_rest[static_cast<size_t>(joint)],
                                 source_rest[static_cast<size_t>(parent_joint)]);
                    const Mat3& carrier = source_world[static_cast<size_t>(parent_joint)];
                    const std::array<double, 3>& origin =
                        source.points[base + static_cast<size_t>(parent_slot)];
                    std::array<double, 3> at{0.0, 0.0, 0.0};
                    for (int row = 0; row < 3; ++row)
                        at[static_cast<size_t>(row)] =
                            origin[static_cast<size_t>(row)] +
                            carrier[static_cast<size_t>(row * 3)] * offset[0] +
                            carrier[static_cast<size_t>(row * 3 + 1)] * offset[1] +
                            carrier[static_cast<size_t>(row * 3 + 2)] * offset[2];
                    source.points[base + static_cast<size_t>(slot)] = at;
                }
            }
            retarget_foot::Settings settings;
            settings.fps = fps;
            settings.scale = scale;
            settings.debug = debug_offsets;
            settings.first_frame = std::max(0, std::min(prefix_frames, take.frames));
            retarget_foot::Pose solved;
            if (!retarget_foot::solve(pose, slot_rest, geometry, source, contacts, settings, solved,
                                      foot_report)) {
                std::printf("retarget foot-lock: skipped, %s%c", foot_report.reason.c_str(), '\n');
            } else if (!foot_report.solved) {
                std::printf("retarget foot-lock: skipped, %s%c", foot_report.reason.c_str(), '\n');
            } else {
                pose = solved;
                foot_solved = true;
            }
        }
    }

    for (int frame = 0; frame < take.frames; ++frame) {
        transfer_frame(frame);
        if (foot_solved) {
            // The solve turned the hips and the knees; the ankles keep the frames
            // the transfer gave them, and everything else follows. An unmapped bone
            // below a turned bone was placed by the transfer against the old frame,
            // so it is placed again against the new one, parents first.
            for (const int slot : {1, 2, 4, 5}) {
                const int bone = bone_of_slot[static_cast<size_t>(slot)];
                target_world[static_cast<size_t>(bone)] = multiply(
                    pose.world[static_cast<size_t>(frame) * 22 + static_cast<size_t>(slot)],
                    rest_world[static_cast<size_t>(bone)]);
            }
            for (int bone = 0; bone < target_count; ++bone) {
                if (source_of_target[static_cast<size_t>(bone)] >= 0) continue;
                const rig_map::Bone& entry = rig.bones[static_cast<size_t>(bone)];
                if (entry.parent < 0) continue;
                Mat3 local{};
                std::copy(entry.rest_rotation.begin(), entry.rest_rotation.end(), local.begin());
                target_world[static_cast<size_t>(bone)] =
                    multiply(target_world[static_cast<size_t>(entry.parent)], local);
            }
        }
        double* fbx_row = fbx_values.empty()
                              ? nullptr
                              : fbx_values.data() +
                                    static_cast<size_t>(frame) * static_cast<size_t>(target_count) * 16;
        // What the writer stores is a delta from the rest frame, not the absolute
        // bone frame: at rest the stored rotation is identity and the display basis
        // is folded in by the writer itself.
        std::vector<Mat3> delta(static_cast<size_t>(target_count), kIdentity);
        for (int bone = 0; bone < target_count; ++bone)
            delta[static_cast<size_t>(bone)] =
                multiply(target_world[static_cast<size_t>(bone)],
                         transpose(rest_world[static_cast<size_t>(bone)]));
        std::vector<std::array<double, 3>> placed(static_cast<size_t>(target_count));
        size_t cursor = static_cast<size_t>(frame) * channels;
        for (int bone = 0; bone < target_count; ++bone) {
            const rig_map::Bone& entry = rig.bones[static_cast<size_t>(bone)];
            // The channel is parent-relative *and* rest-relative. The OFFSET the file
            // carries is written in the global rest frame, so a reader multiplies it by
            // the accumulated channel rotation measured from the rest pose; feeding the
            // absolute bone frame here charged every bone its own rest rotation a second
            // time. That is invisible on a bone whose rest rotation maps its own axis
            // onto itself (the left thigh's is exactly 180 degrees about Y) and worth
            // 53 degrees on one that does not (the right thigh).
            const Mat3 local =
                entry.parent < 0
                    ? delta[static_cast<size_t>(bone)]
                    : multiply(transpose(delta[static_cast<size_t>(entry.parent)]),
                               delta[static_cast<size_t>(bone)]);
            double angles[3] = {0.0, 0.0, 0.0};
            // The BVH composes its three channels as `Rz * Rx * Ry`, which is what
            // `matrix_from_order("ZXY")` and every reader of "Zrotation Xrotation
            // Yrotation" do, so the decomposition has to invert exactly that.
            // `mixamo::euler_axes` does not: it put `jnt_002`'s frame 1.5 away from the
            // matrix the bone actually holds, while the FBX written from the same matrix
            // reproduced it to 5e-5. `angles_best` returns **degrees**, which is what the
            // channels want.
            angles_best(local, angles);
            if (zxy_residual(local, angles) > 1e-4) {
                double defect = 0.0;
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double value = 0.0;
                        for (int step = 0; step < 3; ++step)
                            value += local[static_cast<size_t>(step * 3 + row)] *
                                     local[static_cast<size_t>(step * 3 + column)];
                        defect = std::max(defect, std::fabs(value - (row == column ? 1.0 : 0.0)));
                    }
                std::fprintf(stderr, "warning: %s does not decompose cleanly (%.2e, "
                                     "orthonormality %.2e)\n",
                             entry.name.c_str(), zxy_residual(local, angles), defect);
            }
            if (entry.parent < 0) {
                for (int axis = 0; axis < 3; ++axis) {
                    // Anchored on the source's *rest* root, not on its first frame: the
                    // reference (`pipeline.py`: `root = points[:,0] * ratio;
                    // root[:,1] += rest[0,1] - source_rest[0,1] * ratio`) scales the
                    // height the take's hips sit at relative to the source's own bind.
                    // Anchoring on frame 0 threw that away, so a take whose hips start
                    // 0.10 m below its bind (bent knees) left the character's hips at
                    // their bind height and its feet 0.11 m off the floor.
                    // Axis 1 is up: `in-place` keeps the height and freezes the other two,
                    // so the character stays over its own feet and the floor still reads.
                    // With the contact solve on, the hips also carry its plan; the
                    // file's root is put where the hips it solved for sit at their
                    // rest difference above it.
                    const double value =
                        foot_solved ? pose.root[static_cast<size_t>(frame)][static_cast<size_t>(axis)] -
                                          hips_offset[static_cast<size_t>(axis)]
                                    : root_at(frame, axis);
                    placed[static_cast<size_t>(bone)][static_cast<size_t>(axis)] = value;
                    animation.values[cursor++] = value;
                }
            } else {
                // Forward kinematics on the character's own offsets, moved by the
                // parent's rotation *from rest* — the offset is a vector in the global
                // rest frame, so the absolute bone frame turns it once too far.
                const int parent = entry.parent;
                const double* parent_world = delta[static_cast<size_t>(parent)].data();
                for (int axis = 0; axis < 3; ++axis) {
                    double moved = 0.0;
                    for (int step = 0; step < 3; ++step) {
                        double offset =
                            rest[static_cast<size_t>(bone)][static_cast<size_t>(step)] -
                            rest[static_cast<size_t>(parent)][static_cast<size_t>(step)];
                        // An expression bone's drive is a shift of its own offset, in the
                        // head's frame, which is the parent's frame here.
                        const int face = face_of_bone[static_cast<size_t>(bone)];
                        if (face >= 0)
                            offset += face_shift[static_cast<size_t>(face)]
                                                 [static_cast<size_t>(step)];
                        moved += parent_world[axis * 3 + step] * offset;
                    }
                    placed[static_cast<size_t>(bone)][static_cast<size_t>(axis)] =
                        placed[static_cast<size_t>(parent)][static_cast<size_t>(axis)] + moved;
                }
            }
            if (frame == 0) {
                // Guard: the decomposition has to invert the composition, or
                // the take is silently written with the wrong bone angles.
                const Mat3 back = matrix_from_order("ZXY", angles);
                double residual = 0.0;
                for (int cell = 0; cell < 9; ++cell)
                    residual = std::max(residual, std::fabs(back[static_cast<size_t>(cell)] -
                                                            local[static_cast<size_t>(cell)]));
                double defect = 0.0;
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double value = 0.0;
                        for (int step = 0; step < 3; ++step)
                            value += local[static_cast<size_t>(step * 3 + row)] *
                                     local[static_cast<size_t>(step * 3 + column)];
                        defect = std::max(defect, std::fabs(value - (row == column ? 1.0 : 0.0)));
                    }
                if (residual > 1e-4)
                    std::printf("warning: euler round-trip residual %.4f (orthonormality %.2e) on %s\n",
                                residual, defect, entry.name.c_str());
            }
            for (double angle : angles) animation.values[cursor++] = angle;
            if (debug_offsets && frame == 0 && entry.parent >= 0 && !display.empty()) {
                // The writer's own invariant, recomputed here: it compares the child's
                // animated offset, read in the parent's animated frame, with the rest
                // offset read in the parent's display frame.
                const int parent = entry.parent;
                const double* parent_delta = delta[static_cast<size_t>(parent)].data();
                const double* parent_display = &display[static_cast<size_t>(parent) * 9];
                double animated[9];
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double value = 0.0;
                        for (int step = 0; step < 3; ++step)
                            value += parent_delta[row * 3 + step] * parent_display[step * 3 + column];
                        animated[row * 3 + column] = value;
                    }
                double worst = 0.0;
                double seen = 0.0;
                for (int axis = 0; axis < 3; ++axis) {
                    double moved = 0.0;
                    double rest_offset = 0.0;
                    for (int step = 0; step < 3; ++step) {
                        const double difference =
                            placed[static_cast<size_t>(bone)][static_cast<size_t>(step)] -
                            placed[static_cast<size_t>(parent)][static_cast<size_t>(step)];
                        moved += animated[axis * 3 + step] * difference;
                        rest_offset += parent_display[axis * 3 + step] *
                                       (rest[static_cast<size_t>(bone)][static_cast<size_t>(step)] -
                                        rest[static_cast<size_t>(parent)][static_cast<size_t>(step)]);
                    }
                    worst = std::max(worst, std::fabs(moved - rest_offset));
                    seen = std::max(seen, std::fabs(rest_offset));
                }
                double defect = 0.0;
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double value = 0.0;
                        for (int step = 0; step < 3; ++step)
                            value += parent_delta[step * 3 + row] * parent_delta[step * 3 + column];
                        defect = std::max(defect, std::fabs(value - (row == column ? 1.0 : 0.0)));
                    }
                if (worst > 1e-5)
                    std::printf("debug: bone %d %s parent %d %s residual %.6f (offset %.4f) delta-defect %.2e\n",
                                bone, entry.name.c_str(), parent,
                                rig.bones[static_cast<size_t>(parent)].name.c_str(), worst, seen,
                                defect);
            }
            if (fbx_row != nullptr) {
                double* cell = fbx_row + static_cast<size_t>(bone) * 16;
                // The rest-relative frame, the same one the BVH channels carry: the
                // writer's own offset invariant turns the *stored* frame's parent into
                // the basis the rest offset is measured in, so an absolute bone frame
                // here would demand positions rotated twice and reject the true ones.
                const double* frame = delta[static_cast<size_t>(bone)].data();
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column)
                        cell[row * 4 + column] = frame[row * 3 + column];
                for (int row = 0; row < 3; ++row) {
                    cell[row * 4 + 3] = placed[static_cast<size_t>(bone)][static_cast<size_t>(row)];
                }
                cell[15] = 1.0;
            }
        }
    }

    if (foot_lock) {
        if (!foot_solved) {
            std::printf("retarget foot-lock: %s; the take is the plain transfer%c",
                        foot_report.reason.c_str(), '\n');
        } else {
            std::printf(
                "retarget foot-lock: %d segments, planted L/R %d/%d frames, floor %.3f m; "
                "slide cm/frame while planted before L/R %.2f/%.2f, after %.2f/%.2f; "
                "worst ankle step before %.2f after %.2f cm; planted thigh/shin %.1f deg "
                "off the source; hips moved up to %.1f cm; unreachable L/R %d/%d; "
                "%d iterations, pins within %.2f mm; %.2f s%c",
                foot_report.segments, foot_report.planted[0], foot_report.planted[1],
                foot_report.floor, foot_report.slide_before_cm[0], foot_report.slide_before_cm[1],
                foot_report.slide_after_cm[0], foot_report.slide_after_cm[1],
                foot_report.worst_step_before_cm, foot_report.worst_step_after_cm,
                foot_report.planted_direction_deg, foot_report.root_shift_max_cm,
                foot_report.unreachable[0], foot_report.unreachable[1], foot_report.iterations,
                foot_report.contact_error_max_mm, foot_report.seconds, '\n');
        }
        // The numbers beside the take, for the receipt and the checks.
        jsonlite::Value record = jsonlite::Value::object();
        record.set("tool", jsonlite::Value(std::string("retarget_rig")));
        record.set("solved", jsonlite::Value(foot_solved));
        record.set("reason", jsonlite::Value(foot_report.reason));
        record.set("segments", jsonlite::Value(foot_report.segments));
        record.set("planted_left", jsonlite::Value(foot_report.planted[0]));
        record.set("planted_right", jsonlite::Value(foot_report.planted[1]));
        record.set("floor", jsonlite::Value(foot_report.floor));
        record.set("slide_before_cm", jsonlite::Value(foot_report.slide_before_cm[0]));
        record.set("slide_before_right_cm", jsonlite::Value(foot_report.slide_before_cm[1]));
        record.set("slide_after_cm", jsonlite::Value(foot_report.slide_after_cm[0]));
        record.set("slide_after_right_cm", jsonlite::Value(foot_report.slide_after_cm[1]));
        record.set("worst_step_before_cm", jsonlite::Value(foot_report.worst_step_before_cm));
        record.set("worst_step_after_cm", jsonlite::Value(foot_report.worst_step_after_cm));
        record.set("planted_direction_deg", jsonlite::Value(foot_report.planted_direction_deg));
        record.set("root_shift_max_cm", jsonlite::Value(foot_report.root_shift_max_cm));
        record.set("unreachable_left", jsonlite::Value(foot_report.unreachable[0]));
        record.set("unreachable_right", jsonlite::Value(foot_report.unreachable[1]));
        record.set("iterations", jsonlite::Value(foot_report.iterations));
        record.set("contact_error_max_mm", jsonlite::Value(foot_report.contact_error_max_mm));
        record.set("seconds", jsonlite::Value(foot_report.seconds));
        std::filesystem::path record_path = std::filesystem::path(out_path);
        record_path.replace_filename("foot_lock.json");
        if (std::ofstream stream(record_path, std::ios::binary); stream)
            stream << record.dump() << "\n";
    }

    // The BVH first: it is the take the viewport plays, and an export that fails afterwards
    // must not cost the operator the animation they asked to see.
    if (!bvh::write(out_path, skeleton, animation, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (!fbx_path.empty()) {
        take_fbx.frames = std::move(fbx_values);
        if (debug_offsets && target_count > 4)
            std::printf("debug: take.rest[4] = %.4f %.4f %.4f\n",
                        take_fbx.rest[4][0], take_fbx.rest[4][1], take_fbx.rest[4][2]);
        if (!fbx_writer::write(fbx_path, take_fbx, error)) {
            std::fprintf(stderr, "error: fbx: %s\n", error.c_str());
            return 1;
        }
        std::printf("fbx=%s joints=%d\n", fbx_path.c_str(), target_count);
    }
    std::printf("retarget: %d frames, %d joints, %d mapped slots, scale %.4f (%s)\n",
                take.frames, target_count, mapped_slots, scale, out_path.c_str());
    return 0;
}
