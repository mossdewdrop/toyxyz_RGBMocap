#include "export_bvh.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "bvh.h"

namespace export_bvh {
namespace {

using mixamo::add;
using mixamo::rotate;
using mixamo::rotate_transposed;
using mixamo::scaled;
using mixamo::length;
using mixamo::multiply;
using mixamo::subtract;
using mixamo::transpose;

constexpr int kJoints = 52;
constexpr double kPi = 3.14159265358979323846;
// numpy's rad2deg multiplies by the double quotient 180/pi, and so does this.
const double kRadiansToDegrees = 180.0 / kPi;

double clip(double value, double low, double high) {
    return std::min(high, std::max(low, value));
}

int index_of(const std::vector<std::string>& names, const std::string& wanted) {
    for (size_t index = 0; index < names.size(); ++index)
        if (names[index] == wanted) return static_cast<int>(index);
    return -1;
}

// Canonical rotation vector: the angle is in [0, pi], so a turn beyond half a
// revolution comes back along the opposite axis.
std::array<double, 3> rotation_vector(const double* matrix) {
    double q[4];
    mixamo::quaternion(matrix, q);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double transverse = std::sqrt(x * x + y * y + z * z);
    if (transverse < 1e-12) return {0.0, 0.0, 0.0};
    const double angle = 2.0 * std::atan2(transverse, w);
    return {x / transverse * angle, y / transverse * angle, z / transverse * angle};
}

// Intrinsic ZXY: R = Rz(first) * Rx(second) * Ry(third). The third angle is set
// to zero inside the gimbal band, where the other two are not separable.
void euler_zxy(const double* matrix, double* angles) {
    double canonical[9];
    mixamo::orthonormalize(matrix, canonical);
    const double second = std::asin(clip(canonical[7], -1.0, 1.0));
    angles[1] = second;
    if (std::hypot(canonical[6], canonical[8]) < 1e-7) {
        angles[0] = std::atan2(canonical[3], canonical[0]);
        angles[2] = 0.0;
        return;
    }
    angles[0] = std::atan2(-canonical[1], canonical[4]);
    angles[2] = std::atan2(-canonical[6], canonical[8]);
}

// Depth-first joint order; `parents[j] < j` guarantees a single pass.
void visit_order(const std::vector<int>& parents, int joint, std::vector<int>& order) {
    order.push_back(joint);
    for (size_t child = 0; child < parents.size(); ++child)
        if (parents[child] == joint) visit_order(parents, static_cast<int>(child), order);
}

}  // namespace

void reference_frame(const std::array<double, 3>& delta, double* matrix) {
    const double norm = length(delta);
    const double x = delta[0] / norm;
    const double y = delta[1] / norm;
    const double z = delta[2] / norm;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            matrix[row * 3 + column] = row == column ? 1.0 : 0.0;
    const double transverse = std::hypot(x, z);
    if (transverse <= 2.5e-4) {
        // A bone pointing down has no stable roll; flip both transverse axes so
        // the reference stays symmetric at the singularity.
        if (y < 0.0) {
            matrix[0] = -1.0;
            matrix[4] = -1.0;
        }
        if (transverse < 1e-12) return;
    }
    const std::array<double, 3> axis{z / transverse, 0.0, -x / transverse};
    const double angle = std::atan2(transverse, y);
    const double sine = std::sin(angle);
    const double cosine = std::cos(angle);
    const double skew[9] = {0.0, -axis[2], axis[1], axis[2], 0.0, -axis[0], -axis[1], axis[0], 0.0};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            matrix[row * 3 + column] =
                cosine * (row == column ? 1.0 : 0.0) +
                (1.0 - cosine) * axis[static_cast<size_t>(row)] *
                    axis[static_cast<size_t>(column)] +
                sine * skew[row * 3 + column];
}

bool bind_pose(const mixamo::Rig& rig, const std::vector<double>& alignment, Binding& out,
               std::string& error) {
    if (rig.joints() != kJoints) {
        error = "expected a complete 52-bone export skeleton";
        return false;
    }
    if (alignment.size() != 22 * 9) {
        error = "invalid source-neutral limb alignment";
        return false;
    }
    std::vector<std::string> names(static_cast<size_t>(kJoints));
    for (int joint = 0; joint < kJoints; ++joint) {
        const std::string& name = rig.names[static_cast<size_t>(joint)];
        const size_t colon = name.rfind(':');
        names[static_cast<size_t>(joint)] =
            colon == std::string::npos ? name : name.substr(colon + 1);
    }
    std::vector<double> basis(static_cast<size_t>(kJoints) * 9, 0.0);
    for (int joint = 0; joint < kJoints; ++joint)
        for (int axis = 0; axis < 3; ++axis) basis[joint * 9 + axis * 3 + axis] = 1.0;

    // The fitter works with straight limbs; undo that basis here so every
    // animated point is preserved while the offsets become source-neutral.
    for (int joint : {1, 2, 4, 5, 16, 17, 18, 19})
        transpose(alignment.data() + static_cast<size_t>(joint) * 9,
                  basis.data() + static_cast<size_t>(joint) * 9);

    static const char* kFingerNames[5] = {"Thumb", "Index", "Middle", "Ring", "Pinky"};
    for (int side = 0; side < 2; ++side) {
        const std::string prefix = side == 0 ? "Left" : "Right";
        const double sign = side == 0 ? 1.0 : -1.0;
        const int hand = 20 + side;
        const int middle = index_of(names, prefix + "HandMiddle1");
        if (middle < 0) {
            error = "the export skeleton is missing " + prefix + "HandMiddle1";
            return false;
        }
        const std::array<double, 3> palm = subtract(
            rig.rest[static_cast<size_t>(middle)], rig.rest[static_cast<size_t>(hand)]);
        if (length(palm) > 1e-8)
            mixamo::align({sign, 0.0, 0.0}, palm, basis.data() + static_cast<size_t>(hand) * 9);
        for (int finger = 0; finger < 5; ++finger) {
            int ids[3];
            for (int segment = 0; segment < 3; ++segment) {
                ids[segment] = index_of(names, prefix + "Hand" + kFingerNames[finger] +
                                                   std::to_string(segment + 1));
                if (ids[segment] < 0) {
                    error = "the export skeleton is missing a finger joint";
                    return false;
                }
            }
            const std::array<double, 3> direction =
                finger == 0 ? mixamo::unit({sign * 0.769, -0.447, 0.458})
                            : std::array<double, 3>{sign, 0.0, 0.0};
            for (int segment = 0; segment < 3; ++segment) {
                const int joint = ids[segment];
                const std::array<double, 3> outgoing =
                    segment < 2
                        ? subtract(rig.rest[static_cast<size_t>(ids[segment + 1])],
                                   rig.rest[static_cast<size_t>(joint)])
                        : rig.ends[static_cast<size_t>(joint)];
                if (length(outgoing) < 1e-8) {
                    error = "a finger reference segment has zero length";
                    return false;
                }
                mixamo::align(direction, outgoing, basis.data() + static_cast<size_t>(joint) * 9);
            }
        }
    }
    if (length(rig.ends[15]) > 1e-8)
        mixamo::align({0.0, 0.993, -0.121}, rig.ends[15], basis.data() + 15 * 9);

    struct Limb {
        int upper;
        int middle;
        int end;
        std::array<double, 3> direction;
    };
    static const Limb kLimbs[4] = {{1, 4, 7, {0.0, -1.0, 0.0}},
                                   {2, 5, 8, {0.0, -1.0, 0.0}},
                                   {16, 18, 20, {1.0, 0.0, 0.0}},
                                   {17, 19, 21, {-1.0, 0.0, 0.0}}};
    // Roll and curvature are transported through one constant per-segment basis,
    // so the imported bone matches the approved surface-aligned bind.
    for (const Limb& limb : kLimbs) {
        const int pairs[2][2] = {{limb.upper, limb.middle}, {limb.middle, limb.end}};
        for (const int* pair : pairs) {
            double* frame = basis.data() + static_cast<size_t>(pair[0]) * 9;
            const std::array<double, 3> neutral = rotate_transposed(
                frame, subtract(rig.rest[static_cast<size_t>(pair[1])],
                                rig.rest[static_cast<size_t>(pair[0])]));
            double neutral_frame[9], target_frame[9], target_transposed[9], conversion[9];
            reference_frame(neutral, neutral_frame);
            reference_frame(limb.direction, target_frame);
            transpose(target_frame, target_transposed);
            multiply(neutral_frame, target_transposed, conversion);
            double converted[9];
            multiply(frame, conversion, converted);
            std::memcpy(frame, converted, 9 * sizeof(double));
        }
    }

    std::vector<std::array<double, 3>> target = rig.rest;
    for (int joint = 1; joint < kJoints; ++joint) {
        const int parent = rig.parents[static_cast<size_t>(joint)];
        const std::array<double, 3> offset = rotate_transposed(
            basis.data() + static_cast<size_t>(parent) * 9,
            subtract(rig.rest[static_cast<size_t>(joint)], rig.rest[static_cast<size_t>(parent)]));
        target[static_cast<size_t>(joint)] = {target[static_cast<size_t>(parent)][0] + offset[0],
                                              target[static_cast<size_t>(parent)][1] + offset[1],
                                              target[static_cast<size_t>(parent)][2] + offset[2]};
    }
    std::vector<std::array<double, 3>> tips(static_cast<size_t>(kJoints));
    for (int joint = 0; joint < kJoints; ++joint)
        tips[static_cast<size_t>(joint)] = rotate_transposed(
            basis.data() + static_cast<size_t>(joint) * 9, rig.ends[static_cast<size_t>(joint)]);

    // Hips is the root. The reference feet stand at Y=0, centred between the
    // ankle pivots in X and Z; the offset moves rest only, never the root path.
    const std::array<double, 3> origin{
        (target[7][0] + target[8][0]) * 0.5,
        std::min(target[10][1], target[11][1]),
        (target[7][2] + target[8][2]) * 0.5};
    for (std::array<double, 3>& position : target)
        position = subtract(position, origin);

    out.rig.names = names;
    out.rig.parents = rig.parents;
    out.rig.rest = target;
    out.rig.ends = tips;
    out.basis = std::move(basis);
    out.origin = origin;
    return true;
}

void channel_angles(const Binding& binding, const std::vector<double>& local, int frames,
                    std::vector<double>& angles, std::vector<bool>& hinges) {
    std::vector<double> converted;
    mixamo::local_frames(local, binding.basis, binding.rig.parents, frames, converted);
    const size_t values = static_cast<size_t>(frames) * kJoints * 3;
    angles.assign(values, 0.0);
    hinges.assign(static_cast<size_t>(kJoints), false);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < kJoints; ++joint)
            euler_zxy(converted.data() + (static_cast<size_t>(frame) * kJoints + joint) * 9,
                      angles.data() + (static_cast<size_t>(frame) * kJoints + joint) * 3);

    // A joint that only ever turns about its hinge axis is written on one
    // channel: an equivalent Z/X/Y triple would interpolate a large twist between
    // samples even though the stored rotation is clean.
    std::vector<std::array<double, 3>> vectors(static_cast<size_t>(frames) * kJoints);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < kJoints; ++joint)
            vectors[static_cast<size_t>(frame) * kJoints + joint] = rotation_vector(
                converted.data() + (static_cast<size_t>(frame) * kJoints + joint) * 9);

    std::vector<int> hinge_channel(static_cast<size_t>(kJoints), 0);
    for (const bvh::Hinge& hinge : bvh::hinges()) {
        const std::array<double, 3> axis = mixamo::unit(hinge.axis);
        bool pure = true;
        for (int frame = 0; frame < frames && pure; ++frame) {
            const std::array<double, 3>& vector =
                vectors[static_cast<size_t>(frame) * kJoints + hinge.middle];
            const double along = vector[0] * axis[0] + vector[1] * axis[1] + vector[2] * axis[2];
            const std::array<double, 3> remainder{vector[0] - along * axis[0],
                                                  vector[1] - along * axis[1],
                                                  vector[2] - along * axis[2]};
            pure = length(remainder) < 1e-6;
        }
        if (!pure) continue;
        hinges[static_cast<size_t>(hinge.middle)] = true;
        // The channel is the one whose Euler slot carries this axis.
        const std::array<double, 3> absolute{std::fabs(axis[0]), std::fabs(axis[1]),
                                             std::fabs(axis[2])};
        int component = 0;
        if (absolute[1] > absolute[component]) component = 1;
        if (absolute[2] > absolute[component]) component = 2;
        hinge_channel[static_cast<size_t>(hinge.middle)] = component == 0 ? 2
                                                    : component == 1 ? 1
                                                                     : 0;
        for (int frame = 0; frame < frames; ++frame) {
            double* target =
                angles.data() +
                (static_cast<size_t>(frame) * kJoints + hinge.middle) * 3;
            const std::array<double, 3>& vector =
                vectors[static_cast<size_t>(frame) * kJoints + hinge.middle];
            target[0] = 0.0;
            target[1] = 0.0;
            target[2] = 0.0;
            target[hinge_channel[static_cast<size_t>(hinge.middle)]] = vector[component];
        }
    }

    // Equivalent ZXY charts differ by (pi, pi - second, pi). Pick whichever stays
    // closer to the previous frame and unwrap by whole turns, so a free wrist or
    // ankle does not jump between charts.
    std::vector<double> previous(static_cast<size_t>(kJoints) * 3, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        for (int joint = 0; joint < kJoints; ++joint) {
            double* angle = angles.data() + (static_cast<size_t>(frame) * kJoints + joint) * 3;
            double* last = previous.data() + static_cast<size_t>(joint) * 3;
            const double plain[3] = {angle[0], angle[1], angle[2]};
            double first[3] = {plain[0], plain[1], plain[2]};
            double second[3] = {plain[0] + kPi, kPi - plain[1], plain[2] + kPi};
            double first_distance = 0.0;
            double second_distance = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                const double turn_first = 2.0 * kPi * std::nearbyint((last[axis] - first[axis]) /
                                                                    (2.0 * kPi));
                const double turn_second = 2.0 * kPi * std::nearbyint((last[axis] - second[axis]) /
                                                                     (2.0 * kPi));
                first[axis] += turn_first;
                second[axis] += turn_second;
                first_distance += (first[axis] - last[axis]) * (first[axis] - last[axis]);
                second_distance += (second[axis] - last[axis]) * (second[axis] - last[axis]);
            }
            const bool use_second = second_distance < first_distance;
            const bool is_hinge = hinges[static_cast<size_t>(joint)];
            for (int axis = 0; axis < 3; ++axis) {
                angle[axis] = is_hinge ? plain[axis] : (use_second ? second[axis] : first[axis]);
                last[axis] = angle[axis];
            }
        }
    }
    for (double& value : angles) value *= kRadiansToDegrees;
}

bool write(const std::string& path, const mixamo::Rig& rig, const std::vector<double>& alignment,
           const std::vector<double>& roots, const std::vector<double>& local, int frames,
           double fps, std::string& error) {
    if (!std::isfinite(fps) || fps <= 0.0) {
        error = "invalid frame rate";
        return false;
    }
    if (frames <= 0 || static_cast<int>(roots.size()) != frames * 3 ||
        static_cast<int>(local.size()) != frames * kJoints * 9) {
        error = "invalid skeleton animation";
        return false;
    }
    Binding binding;
    if (!bind_pose(rig, alignment, binding, error)) return false;
    std::vector<double> angles;
    std::vector<bool> hinges;
    channel_angles(binding, local, frames, angles, hinges);

    std::vector<int> order;
    order.reserve(kJoints);
    int root_joint = -1;
    for (int joint = 0; joint < kJoints && root_joint < 0; ++joint)
        if (binding.rig.parents[static_cast<size_t>(joint)] < 0) root_joint = joint;
    if (root_joint < 0) {
        error = "the export skeleton has no root joint";
        return false;
    }
    visit_order(binding.rig.parents, root_joint, order);
    if (static_cast<int>(order.size()) != kJoints) {
        error = "the export hierarchy is not a single tree";
        return false;
    }

    bvh::Skeleton skeleton;
    std::vector<int> slot(static_cast<size_t>(kJoints), -1);
    std::vector<bool> has_child(static_cast<size_t>(kJoints), false);
    for (int joint : order) {
        const int parent = binding.rig.parents[static_cast<size_t>(joint)];
        if (parent >= 0) has_child[static_cast<size_t>(parent)] = true;
    }
    for (int joint : order) {
        const int parent = binding.rig.parents[static_cast<size_t>(joint)];
        bvh::Joint entry;
        entry.name = binding.rig.names[static_cast<size_t>(joint)];
        entry.parent = parent < 0 ? -1 : slot[static_cast<size_t>(parent)];
        entry.root = parent < 0;
        entry.rotation_channels = hinges[static_cast<size_t>(joint)]
                                      ? "Zrotation Yrotation Xrotation"
                                      : "Zrotation Xrotation Yrotation";
        const std::array<double, 3>& position = binding.rig.rest[static_cast<size_t>(joint)];
        const std::array<double, 3> offset =
            parent < 0 ? position
                       : subtract(position, binding.rig.rest[static_cast<size_t>(parent)]);
        entry.offset[0] = offset[0];
        entry.offset[1] = offset[1];
        entry.offset[2] = offset[2];
        if (!has_child[static_cast<size_t>(joint)]) {
            entry.has_end_site = true;
            const std::array<double, 3>& tip = binding.rig.ends[static_cast<size_t>(joint)];
            entry.end_site_offset[0] = tip[0];
            entry.end_site_offset[1] = tip[1];
            entry.end_site_offset[2] = tip[2];
        }
        slot[static_cast<size_t>(joint)] = static_cast<int>(skeleton.joints.size());
        skeleton.joints.push_back(std::move(entry));
    }

    size_t channels = 0;
    for (const bvh::Joint& joint : skeleton.joints) channels += joint.root ? 6 : 3;
    bvh::Animation animation;
    animation.frames = frames;
    animation.frame_time = 1.0 / fps;
    animation.values.assign(static_cast<size_t>(frames) * channels, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        size_t offset = static_cast<size_t>(frame) * channels;
        for (int joint : order) {
            const size_t index = static_cast<size_t>(frame) * kJoints + static_cast<size_t>(joint);
            if (binding.rig.parents[static_cast<size_t>(joint)] < 0) {
                for (int axis = 0; axis < 3; ++axis)
                    animation.values[offset + static_cast<size_t>(axis)] =
                        roots[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)];
                offset += 3;
            }
            for (int axis = 0; axis < 3; ++axis)
                animation.values[offset + static_cast<size_t>(axis)] = angles[index * 3 + axis];
            offset += 3;
        }
    }
    return bvh::write(path, skeleton, animation, error);
}

namespace {

// The six XYZ permutations, in the order the reference enumerates them.
const std::vector<std::string>& orders() {
    static const std::vector<std::string> entries{"XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"};
    return entries;
}

int axis_of(char letter) {
    if (letter == 'X' || letter == 'x') return 0;
    if (letter == 'Y' || letter == 'y') return 1;
    return 2;
}

void axis_rotation(int axis, double angle, double* matrix) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            matrix[row * 3 + column] = row == column ? 1.0 : 0.0;
    if (axis == 0) {
        matrix[4] = cosine;
        matrix[5] = -sine;
        matrix[7] = sine;
        matrix[8] = cosine;
    } else if (axis == 1) {
        matrix[0] = cosine;
        matrix[2] = sine;
        matrix[6] = -sine;
        matrix[8] = cosine;
    } else {
        matrix[0] = cosine;
        matrix[1] = -sine;
        matrix[3] = sine;
        matrix[4] = cosine;
    }
}

// Intrinsic `order` composes in reading order; the lowercase convention composes
// about fixed axes, which is the same product read backwards.
void matrix_from_euler(const std::string& order, bool extrinsic, const double* angles,
                       double* matrix) {
    double parts[3][9];
    for (int index = 0; index < 3; ++index)
        axis_rotation(axis_of(order[static_cast<size_t>(index)]), angles[index], parts[index]);
    double product[9];
    double combined[9];
    if (extrinsic) {
        multiply(parts[2], parts[1], product);
        multiply(product, parts[0], combined);
    } else {
        multiply(parts[0], parts[1], product);
        multiply(product, parts[2], combined);
    }
    std::memcpy(matrix, combined, 9 * sizeof(double));
}

// The rotation angle of a matrix in [0, pi], as `Rotation.magnitude`.
double magnitude(const double* matrix) {
    double rotation[4];
    mixamo::quaternion(matrix, rotation);
    const double transverse = std::sqrt(rotation[1] * rotation[1] +
                                        rotation[2] * rotation[2] +
                                        rotation[3] * rotation[3]);
    return 2.0 * std::atan2(transverse, rotation[0]);
}

// Equivalent Euler triples chosen without changing any keyed rotation: stay on
// the chart closest to the previous frame, unwrapping by whole turns.
void continuous_angles(std::vector<double>& angles, int frames) {
    std::array<double, 3> previous{0.0, 0.0, 0.0};
    for (int frame = 0; frame < frames; ++frame) {
        double* row = angles.data() + static_cast<size_t>(frame) * 3;
        std::array<double, 3> plain{row[0], row[1], row[2]};
        std::array<double, 3> alternate{row[0] + kPi, kPi - row[1], row[2] + kPi};
        for (int axis = 0; axis < 3; ++axis) {
            const size_t index = static_cast<size_t>(axis);
            plain[index] +=
                2.0 * kPi * std::nearbyint((previous[index] - plain[index]) / (2.0 * kPi));
            alternate[index] +=
                2.0 * kPi * std::nearbyint((previous[index] - alternate[index]) / (2.0 * kPi));
        }
        double plain_distance = 0.0;
        double alternate_distance = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            const size_t index = static_cast<size_t>(axis);
            plain_distance += (plain[index] - previous[index]) * (plain[index] - previous[index]);
            alternate_distance +=
                (alternate[index] - previous[index]) * (alternate[index] - previous[index]);
        }
        const bool use_alternate = alternate_distance < plain_distance;
        for (int axis = 0; axis < 3; ++axis) {
            const size_t index = static_cast<size_t>(axis);
            row[index] = use_alternate ? alternate[index] : plain[index];
            previous[index] = row[index];
        }
    }
}

// Scores fixed wrist orders by how well linear Euler interpolation follows a
// slerp; this only picks the encoding, never the keyed rotation.
std::string wrist_order(const std::vector<double>& pose, int frames) {
    if (frames < 2) return {};
    const int steps = frames - 1;
    std::vector<double> references(static_cast<size_t>(3) * steps * 9, 0.0);
    for (int frame = 0; frame < steps; ++frame) {
        double transposed[9];
        double relative[9];
        transpose(pose.data() + static_cast<size_t>(frame) * 9, transposed);
        multiply(transposed, pose.data() + static_cast<size_t>(frame + 1) * 9, relative);
        const std::array<double, 3> rotvec = rotation_vector(relative);
        for (int weight = 0; weight < 3; ++weight) {
            const double amount = 0.25 * (weight + 1);
            double step[9];
            mixamo::from_rotation_vector(scaled(rotvec, amount), step);
            multiply(pose.data() + static_cast<size_t>(frame) * 9, step,
                     references.data() + (static_cast<size_t>(weight) * steps + frame) * 9);
        }
    }
    struct Option {
        double margin;
        double score;
        std::string order;
    };
    std::vector<Option> options;
    std::vector<double> angles(static_cast<size_t>(frames) * 3, 0.0);
    for (const std::string& order : orders()) {
        for (int frame = 0; frame < frames; ++frame)
            mixamo::euler_axes(pose.data() + static_cast<size_t>(frame) * 9, axis_of(order[0]),
                               axis_of(order[1]), axis_of(order[2]), true,
                               angles.data() + static_cast<size_t>(frame) * 3);
        continuous_angles(angles, frames);
        double margin = 1e9;
        for (int frame = 0; frame < frames; ++frame)
            margin = std::min(
                margin, std::fabs(std::cos(angles[static_cast<size_t>(frame) * 3 + 1])));
        double worst = 0.0;
        double total = 0.0;
        for (int weight = 0; weight < 3; ++weight) {
            const double amount = 0.25 * (weight + 1);
            for (int frame = 0; frame < steps; ++frame) {
                double blended[3];
                for (int axis = 0; axis < 3; ++axis)
                    blended[static_cast<size_t>(axis)] =
                        (1.0 - amount) *
                            angles[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] +
                        amount * angles[static_cast<size_t>(frame + 1) * 3 +
                                        static_cast<size_t>(axis)];
                double interpolated[9];
                double back[9];
                double error[9];
                matrix_from_euler(order, true, blended, interpolated);
                transpose(references.data() + (static_cast<size_t>(weight) * steps + frame) * 9,
                          back);
                multiply(interpolated, back, error);
                const double value = magnitude(error);
                worst = std::max(worst, value);
                total += value;
            }
        }
        options.push_back({margin, worst + 0.05 * (total / (3.0 * steps)), order});
    }
    std::vector<const Option*> admissible;
    for (const Option& option : options)
        if (option.margin > 0.02) admissible.push_back(&option);
    if (admissible.empty())
        for (const Option& option : options) admissible.push_back(&option);
    const Option* best = admissible[0];
    for (const Option* option : admissible)
        if (option->score < best->score) best = option;
    return best->order;
}

}  // namespace

bool write_per_joint(const std::string& path, const mixamo::Rig& rig,
                     const std::vector<double>& alignment, const std::vector<double>& roots,
                     const std::vector<double>& local, int frames, double fps,
                     std::string& error) {
    if (!std::isfinite(fps) || fps <= 0.0) {
        error = "invalid BVH animation dimensions or frame rate";
        return false;
    }
    if (frames <= 0 || static_cast<int>(roots.size()) != frames * 3 ||
        static_cast<int>(local.size()) != frames * kJoints * 9) {
        error = "invalid BVH animation dimensions or frame rate";
        return false;
    }
    Binding binding;
    if (!bind_pose(rig, alignment, binding, error)) return false;
    std::vector<double> rotations;
    mixamo::local_frames(local, binding.basis, binding.rig.parents, frames, rotations);

    std::vector<double> angles(static_cast<size_t>(frames) * kJoints * 3, 0.0);
    std::vector<std::string> chosen(static_cast<size_t>(kJoints));
    std::vector<double> pose(static_cast<size_t>(frames) * 9);
    std::vector<double> series(static_cast<size_t>(frames) * 3);
    std::vector<double> alternative(static_cast<size_t>(frames) * 3);
    for (int joint = 0; joint < kJoints; ++joint) {
        // The outgoing direction of the bone: the mean child offset, or its tip.
        std::array<double, 3> delta{0.0, 0.0, 0.0};
        int children = 0;
        for (int child = 0; child < kJoints; ++child)
            if (binding.rig.parents[static_cast<size_t>(child)] == joint) {
                delta = add(delta, binding.rig.rest[static_cast<size_t>(child)]);
                ++children;
            }
        if (children > 0)
            delta = subtract(scaled(delta, 1.0 / children),
                             binding.rig.rest[static_cast<size_t>(joint)]);
        else
            delta = binding.rig.ends[static_cast<size_t>(joint)];
        if (length(delta) < 0.001) delta = add(delta, {0.0, 0.1, 0.0});
        double frame_basis[9];
        reference_frame(delta, frame_basis);
        for (int frame = 0; frame < frames; ++frame) {
            double transposed[9];
            double rotated[9];
            transpose(frame_basis, transposed);
            multiply(transposed,
                     rotations.data() + (static_cast<size_t>(frame) * kJoints + joint) * 9,
                     rotated);
            multiply(rotated, frame_basis, pose.data() + static_cast<size_t>(frame) * 9);
        }
        struct Option {
            double margin;
            std::string order;
        };
        std::vector<Option> options;
        for (const std::string& order : orders()) {
            double margin = 1e9;
            for (int frame = 0; frame < frames; ++frame) {
                const size_t frame_index = static_cast<size_t>(frame);
                mixamo::euler_axes(
                    rotations.data() + (frame_index * kJoints + joint) * 9, axis_of(order[0]),
                    axis_of(order[1]), axis_of(order[2]), false, series.data() + frame_index * 3);
                mixamo::euler_axes(pose.data() + frame_index * 9, axis_of(order[0]),
                                   axis_of(order[1]), axis_of(order[2]), true,
                                   alternative.data() + frame_index * 3);
                margin = std::min(margin, std::fabs(std::cos(series[frame_index * 3 + 1])));
                margin =
                    std::min(margin, std::fabs(std::cos(alternative[frame_index * 3 + 1])));
            }
            options.push_back({margin, order});
        }
        const std::string override_order =
            (joint == 20 || joint == 21) ? wrist_order(pose, frames) : std::string();
        if (!override_order.empty()) {
            chosen[static_cast<size_t>(joint)] = override_order;
        } else {
            const Option* best = &options[0];
            for (const Option& option : options)
                if (option.margin > best->margin) best = &option;
            chosen[static_cast<size_t>(joint)] = best->order;
        }
        const std::string& order = chosen[static_cast<size_t>(joint)];
        for (int frame = 0; frame < frames; ++frame)
            mixamo::euler_axes(
                rotations.data() + (static_cast<size_t>(frame) * kJoints + joint) * 9,
                axis_of(order[0]), axis_of(order[1]), axis_of(order[2]), false,
                series.data() + static_cast<size_t>(frame) * 3);
        continuous_angles(series, frames);
        for (int frame = 0; frame < frames; ++frame)
            for (int axis = 0; axis < 3; ++axis)
                angles[(static_cast<size_t>(frame) * kJoints + joint) * 3 +
                       static_cast<size_t>(axis)] =
                    series[static_cast<size_t>(frame) * 3 + axis] * kRadiansToDegrees;
    }

    std::vector<int> order;
    order.reserve(static_cast<size_t>(kJoints));
    visit_order(binding.rig.parents, 0, order);
    if (static_cast<int>(order.size()) != kJoints) {
        error = "the export hierarchy is not a single tree";
        return false;
    }
    bvh::Skeleton skeleton;
    std::vector<int> slot(static_cast<size_t>(kJoints), -1);
    std::vector<bool> has_child(static_cast<size_t>(kJoints), false);
    for (int joint : order) {
        const int parent = binding.rig.parents[static_cast<size_t>(joint)];
        if (parent >= 0) has_child[static_cast<size_t>(parent)] = true;
    }
    for (int joint : order) {
        const int parent = binding.rig.parents[static_cast<size_t>(joint)];
        bvh::Joint entry;
        entry.name = binding.rig.names[static_cast<size_t>(joint)];
        entry.parent = parent < 0 ? -1 : slot[static_cast<size_t>(parent)];
        entry.root = parent < 0;
        const std::array<double, 3>& position = binding.rig.rest[static_cast<size_t>(joint)];
        const std::array<double, 3> offset =
            parent < 0 ? position
                       : subtract(position, binding.rig.rest[static_cast<size_t>(parent)]);
        entry.offset[0] = offset[0];
        entry.offset[1] = offset[1];
        entry.offset[2] = offset[2];
        const std::string& label = chosen[static_cast<size_t>(joint)];
        entry.rotation_channels = std::string(1, label[0]) + "rotation " +
                                  std::string(1, label[1]) + "rotation " +
                                  std::string(1, label[2]) + "rotation";
        if (!has_child[static_cast<size_t>(joint)]) {
            entry.has_end_site = true;
            const std::array<double, 3>& tip = binding.rig.ends[static_cast<size_t>(joint)];
            entry.end_site_offset[0] = tip[0];
            entry.end_site_offset[1] = tip[1];
            entry.end_site_offset[2] = tip[2];
        }
        slot[static_cast<size_t>(joint)] = static_cast<int>(skeleton.joints.size());
        skeleton.joints.push_back(std::move(entry));
    }
    size_t channels = 0;
    for (const bvh::Joint& joint : skeleton.joints) channels += joint.root ? 6 : 3;
    bvh::Animation animation;
    animation.frames = frames;
    animation.frame_time = 1.0 / fps;
    animation.values.assign(static_cast<size_t>(frames) * channels, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        size_t offset = static_cast<size_t>(frame) * channels;
        for (int joint : order) {
            if (binding.rig.parents[static_cast<size_t>(joint)] < 0) {
                for (int axis = 0; axis < 3; ++axis)
                    animation.values[offset + static_cast<size_t>(axis)] =
                        roots[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)];
                offset += 3;
            }
            for (int axis = 0; axis < 3; ++axis)
                animation.values[offset + static_cast<size_t>(axis)] =
                    angles[(static_cast<size_t>(frame) * kJoints + joint) * 3 +
                           static_cast<size_t>(axis)];
            offset += 3;
        }
    }
    return bvh::write(path, skeleton, animation, error);
}

}  // namespace export_bvh
