#include "mixamo.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace mixamo {

std::array<double, 3> rotate(const double* matrix, const std::array<double, 3>& vector) {
    return {matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
            matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2],
            matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2]};
}

std::array<double, 3> rotate_transposed(const double* matrix,
                                         const std::array<double, 3>& vector) {
    return {matrix[0] * vector[0] + matrix[3] * vector[1] + matrix[6] * vector[2],
            matrix[1] * vector[0] + matrix[4] * vector[1] + matrix[7] * vector[2],
            matrix[2] * vector[0] + matrix[5] * vector[1] + matrix[8] * vector[2]};
}

void multiply(const double* first, const double* second, double* out) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int index = 0; index < 3; ++index)
                sum += first[row * 3 + index] * second[index * 3 + column];
            out[row * 3 + column] = sum;
        }
}

void transpose(const double* input, double* output) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            output[row * 3 + column] = input[column * 3 + row];
}

double dot(const std::array<double, 3>& first, const std::array<double, 3>& second) {
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

std::array<double, 3> cross(const std::array<double, 3>& first,
                            const std::array<double, 3>& second) {
    return {first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0]};
}

std::array<double, 3> add(const std::array<double, 3>& first,
                          const std::array<double, 3>& second) {
    return {first[0] + second[0], first[1] + second[1], first[2] + second[2]};
}

std::array<double, 3> subtract(const std::array<double, 3>& first,
                               const std::array<double, 3>& second) {
    return {first[0] - second[0], first[1] - second[1], first[2] - second[2]};
}

std::array<double, 3> scaled(const std::array<double, 3>& vector, double factor) {
    return {vector[0] * factor, vector[1] * factor, vector[2] * factor};
}

double length(const std::array<double, 3>& vector) {
    return std::sqrt(dot(vector, vector));
}

std::array<double, 3> unit(const std::array<double, 3>& vector,
                           const std::array<double, 3>& fallback) {
    const double size = length(vector);
    if (size <= 1e-10) return fallback;
    return {vector[0] / size, vector[1] / size, vector[2] / size};
}

std::array<double, 3> perpendicular(const std::array<double, 3>& vector,
                                    const std::array<double, 3>& direction,
                                    const std::array<double, 3>& fallback) {
    const double along = dot(vector, direction);
    std::array<double, 3> projected{vector[0] - direction[0] * along,
                                    vector[1] - direction[1] * along,
                                    vector[2] - direction[2] * along};
    if (length(projected) < 1e-8) {
        const double other = dot(fallback, direction);
        projected = {fallback[0] - direction[0] * other, fallback[1] - direction[1] * other,
                     fallback[2] - direction[2] * other};
    }
    if (length(projected) < 1e-8) {
        // Pick the axis least aligned with `direction`, as the reference does.
        const std::array<double, 3> absolute{std::fabs(direction[0]), std::fabs(direction[1]),
                                             std::fabs(direction[2])};
        int axis = 0;
        if (absolute[1] < absolute[axis]) axis = 1;
        if (absolute[2] < absolute[axis]) axis = 2;
        std::array<double, 3> basis{0.0, 0.0, 0.0};
        basis[axis] = 1.0;
        const double projection = dot(basis, direction);
        projected = {basis[0] - direction[0] * projection, basis[1] - direction[1] * projection,
                     basis[2] - direction[2] * projection};
    }
    return unit(projected);
}

void align(const std::array<double, 3>& from, const std::array<double, 3>& to, double* matrix) {
    const std::array<double, 3> first = unit(from);
    const std::array<double, 3> second = unit(to);
    const std::array<double, 3> axis = cross(first, second);
    const double cosine = std::min(1.0, std::max(-1.0, dot(first, second)));
    if (cosine < -1.0 + 1e-8) {
        // Antiparallel: half a turn about any perpendicular is a valid answer, so
        // pick the axis from a fixed basis to stay deterministic.
        const std::array<double, 3> absolute{std::fabs(first[0]), std::fabs(first[1]),
                                             std::fabs(first[2])};
        int index = 0;
        if (absolute[1] < absolute[index]) index = 1;
        if (absolute[2] < absolute[index]) index = 2;
        std::array<double, 3> basis{0.0, 0.0, 0.0};
        basis[index] = 1.0;
        const std::array<double, 3> turn = unit(cross(first, basis));
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                matrix[row * 3 + column] =
                    2.0 * turn[row] * turn[column] - (row == column ? 1.0 : 0.0);
        return;
    }
    const double skew[9] = {0.0, -axis[2], axis[1], axis[2], 0.0, -axis[0], -axis[1], axis[0], 0.0};
    const double scale = 1.0 / std::max(1.0 + cosine, 1e-10);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double squared = 0.0;
            for (int index = 0; index < 3; ++index) squared += skew[row * 3 + index] * skew[index * 3 + column];
            matrix[row * 3 + column] = (row == column ? 1.0 : 0.0) + skew[row * 3 + column] +
                                       squared * scale;
        }
}

void quaternion(const double* matrix, double* out) {
    const double trace = matrix[0] + matrix[4] + matrix[8];
    double w, x, y, z;
    if (trace > 0.0) {
        const double scale = std::sqrt(trace + 1.0) * 2.0;
        w = 0.25 * scale;
        x = (matrix[7] - matrix[5]) / scale;
        y = (matrix[2] - matrix[6]) / scale;
        z = (matrix[3] - matrix[1]) / scale;
    } else if (matrix[0] > matrix[4] && matrix[0] > matrix[8]) {
        const double scale = std::sqrt(1.0 + matrix[0] - matrix[4] - matrix[8]) * 2.0;
        w = (matrix[7] - matrix[5]) / scale;
        x = 0.25 * scale;
        y = (matrix[1] + matrix[3]) / scale;
        z = (matrix[2] + matrix[6]) / scale;
    } else if (matrix[4] > matrix[8]) {
        const double scale = std::sqrt(1.0 + matrix[4] - matrix[0] - matrix[8]) * 2.0;
        w = (matrix[2] - matrix[6]) / scale;
        x = (matrix[1] + matrix[3]) / scale;
        y = 0.25 * scale;
        z = (matrix[5] + matrix[7]) / scale;
    } else {
        const double scale = std::sqrt(1.0 + matrix[8] - matrix[0] - matrix[4]) * 2.0;
        w = (matrix[3] - matrix[1]) / scale;
        x = (matrix[2] + matrix[6]) / scale;
        y = (matrix[5] + matrix[7]) / scale;
        z = 0.25 * scale;
    }
    const double norm = std::sqrt(w * w + x * x + y * y + z * z);
    // The same rotation with a non-negative real part keeps angles in [0, pi].
    const double sign = w < 0.0 ? -norm : norm;
    out[0] = w / sign;
    out[1] = x / sign;
    out[2] = y / sign;
    out[3] = z / sign;
}

namespace {

void quaternion_matrix(const double* quaternion, double* matrix) {
    const double w = quaternion[0], x = quaternion[1], y = quaternion[2], z = quaternion[3];
    matrix[0] = 1.0 - 2.0 * (y * y + z * z);
    matrix[1] = 2.0 * (x * y - z * w);
    matrix[2] = 2.0 * (x * z + y * w);
    matrix[3] = 2.0 * (x * y + z * w);
    matrix[4] = 1.0 - 2.0 * (x * x + z * z);
    matrix[5] = 2.0 * (y * z - x * w);
    matrix[6] = 2.0 * (x * z - y * w);
    matrix[7] = 2.0 * (y * z + x * w);
    matrix[8] = 1.0 - 2.0 * (x * x + y * y);
}

}  // namespace

void orthonormalize(const double* matrix, double* out) {
    double rotation[4];
    quaternion(matrix, rotation);
    quaternion_matrix(rotation, out);
}

void euler_axes(const double* matrix, int first, int middle, int last, bool extrinsic,
                double* angles) {
    // An extrinsic sequence is the intrinsic one read backwards.
    if (extrinsic) std::swap(first, last);
    double frame[9];
    orthonormalize(matrix, frame);
    const int i = first, j = middle, k = last;
    const bool cyclic = (i == 0 && j == 1 && k == 2) || (i == 1 && j == 2 && k == 0) ||
                        (i == 2 && j == 0 && k == 1);
    const double sign = cyclic ? 1.0 : -1.0;
    const auto at = [&frame](int row, int column) {
        return frame[static_cast<size_t>(row) * 3 + static_cast<size_t>(column)];
    };
    const double middle_angle = std::asin(std::min(1.0, std::max(-1.0, sign * at(i, k))));
    double first_angle, last_angle;
    if (std::hypot(at(i, i), at(k, k)) < 1e-7) {
        first_angle = std::atan2(sign * at(k, j), at(j, j));
        last_angle = 0.0;
    } else {
        first_angle = std::atan2(-sign * at(j, k), at(k, k));
        last_angle = std::atan2(-sign * at(i, j), at(i, i));
    }
    // Reading the sequence backwards swaps the outer angles as well.
    if (extrinsic) std::swap(first_angle, last_angle);
    angles[0] = first_angle;
    angles[1] = middle_angle;
    angles[2] = last_angle;
}

void from_rotation_vector(const std::array<double, 3>& vector, double* matrix) {
    const double angle = length(vector);
    const double half = 0.5 * angle;
    const double scale = angle > 0.0 ? std::sin(half) / angle : 0.5;
    const double rotation[4] = {std::cos(half), scale * vector[0], scale * vector[1],
                                scale * vector[2]};
    quaternion_matrix(rotation, matrix);
}

const std::vector<std::string>& body_names() {
    static const std::vector<std::string> names{
        "Hips",       "LeftUpLeg",     "RightUpLeg",    "Spine",       "LeftLeg",
        "RightLeg",   "Spine1",        "LeftFoot",      "RightFoot",   "Spine2",
        "LeftToeBase", "RightToeBase", "Neck",          "LeftShoulder", "RightShoulder",
        "Head",       "LeftArm",       "RightArm",      "LeftForeArm", "RightForeArm",
        "LeftHand",   "RightHand"};
    return names;
}

const std::vector<int>& body_parents() {
    static const std::vector<int> parents{-1, 0, 0, 0, 1, 2, 3, 4, 5, 6,
                                          7,  8, 9, 9, 9, 12, 13, 14, 16, 17,
                                          18, 19};
    return parents;
}

void forward(const Rig& rig, const double* root_translation, const double* local,
             std::vector<double>& positions, std::vector<double>& world) {
    const int joints = rig.joints();
    positions.assign(static_cast<size_t>(joints) * 3, 0.0);
    world.assign(static_cast<size_t>(joints) * 9, 0.0);
    std::memcpy(world.data(), local, static_cast<size_t>(joints) * 9 * sizeof(double));
    positions[0] = root_translation[0];
    positions[1] = root_translation[1];
    positions[2] = root_translation[2];
    for (int joint = 0; joint < joints; ++joint) {
        const int parent = rig.parents[static_cast<size_t>(joint)];
        if (parent < 0) continue;
        std::array<double, 3> offset;
        for (int axis = 0; axis < 3; ++axis)
            offset[axis] = rig.rest[static_cast<size_t>(joint)][axis] -
                           rig.rest[static_cast<size_t>(parent)][axis];
        const std::array<double, 3> shifted =
            rotate(world.data() + static_cast<size_t>(parent) * 9, offset);
        for (int axis = 0; axis < 3; ++axis)
            positions[static_cast<size_t>(joint) * 3 + axis] =
                positions[static_cast<size_t>(parent) * 3 + axis] + shifted[axis];
        multiply(world.data() + static_cast<size_t>(parent) * 9,
                 local + static_cast<size_t>(joint) * 9,
                 world.data() + static_cast<size_t>(joint) * 9);
    }
}

void local_frames(const std::vector<double>& local, const std::vector<double>& basis,
                  const std::vector<int>& parents, int frames, std::vector<double>& out) {
    const int joints = static_cast<int>(parents.size());
    out.assign(local.size(), 0.0);
    std::vector<double> transposed(basis.size(), 0.0);
    for (int joint = 0; joint < joints; ++joint)
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                transposed[static_cast<size_t>(joint) * 9 + row * 3 + column] =
                    basis[static_cast<size_t>(joint) * 9 + column * 3 + row];
    std::vector<double> product(9);
    for (int frame = 0; frame < frames; ++frame) {
        for (int joint = 0; joint < joints; ++joint) {
            const double* rotation =
                local.data() + (static_cast<size_t>(frame) * joints + joint) * 9;
            multiply(rotation, basis.data() + static_cast<size_t>(joint) * 9, product.data());
            double* target = out.data() + (static_cast<size_t>(frame) * joints + joint) * 9;
            const int parent = parents[static_cast<size_t>(joint)];
            if (parent < 0) {
                std::memcpy(target, product.data(), 9 * sizeof(double));
            } else {
                multiply(transposed.data() + static_cast<size_t>(parent) * 9, product.data(),
                         target);
            }
        }
    }
}

void points_from_world(const Rig& rig, const std::vector<std::array<double, 3>>& roots,
                       const std::vector<double>& world,
                       std::vector<std::array<double, 3>>& positions) {
    const int frames = static_cast<int>(roots.size());
    const int joints = rig.joints();
    positions.assign(static_cast<size_t>(frames) * joints, std::array<double, 3>{0.0, 0.0, 0.0});
    for (int frame = 0; frame < frames; ++frame) {
        positions[static_cast<size_t>(frame) * joints] = roots[static_cast<size_t>(frame)];
        for (int joint = 0; joint < joints; ++joint) {
            const int parent = rig.parents[static_cast<size_t>(joint)];
            if (parent < 0) continue;
            std::array<double, 3> offset;
            for (int axis = 0; axis < 3; ++axis)
                offset[axis] = rig.rest[static_cast<size_t>(joint)][axis] -
                               rig.rest[static_cast<size_t>(parent)][axis];
            const double* matrix =
                world.data() + (static_cast<size_t>(frame) * joints + parent) * 9;
            const std::array<double, 3> shifted = rotate(matrix, offset);
            std::array<double, 3>& target =
                positions[static_cast<size_t>(frame) * joints + joint];
            for (int axis = 0; axis < 3; ++axis)
                target[axis] =
                    positions[static_cast<size_t>(frame) * joints + parent][axis] + shifted[axis];
        }
    }
}

namespace {

// The rounded sagittal spine, as parent, child and the Y/Z slope it is aimed at.
struct SpineSegment {
    int parent;
    int child;
    double slope;
};
const SpineSegment kSpineProfile[] = {{0, 3, 0.013},
                                      {3, 6, -0.149},
                                      {6, 9, -0.149},
                                      {9, 12, -0.122},
                                      {12, 15, 0.175}};
const int kSpinePairs[4][2] = {{0, 3}, {3, 6}, {6, 9}, {9, 12}};

// Knee and elbow hinges, with the canonical signed flexion axis.
struct Hinge {
    int upper;
    int middle;
    int end;
    std::array<double, 3> axis;
};
const Hinge kHinges[4] = {{1, 4, 7, {1.0, 0.0, 0.0}},
                          {2, 5, 8, {1.0, 0.0, 0.0}},
                          {16, 18, 20, {0.0, -1.0, 0.0}},
                          {17, 19, 21, {0.0, 1.0, 0.0}}};

// Three animated phalanges plus a tip, with the reference proportions rounded
// from the Taunt bind pose. `source_index` is the SMPL-X Thumb1/Index1/... index.
struct Finger {
    const char* name;
    double z;
    double x;
    double y;
    double lengths[3];
    int source_index;
    double tip_ratio;
};
const Finger kFingers[5] = {
    {"Thumb", 0.027, 0.025, 0.026, {0.042, 0.034, 0.026}, 37, 0.76},
    {"Index", 0.023, 0.091, -0.005, {0.037, 0.029, 0.028}, 25, 0.97},
    {"Middle", 0.0, 0.095, 0.0, {0.037, 0.030, 0.030}, 28, 1.0},
    {"Ring", -0.019, 0.091, 0.0, {0.032, 0.030, 0.026}, 34, 0.89},
    {"Pinky", -0.038, 0.081, -0.005, {0.036, 0.021, 0.021}, 31, 1.01}};

std::array<double, 3> point_at(const double* positions, int index) {
    return {positions[static_cast<size_t>(index) * 3],
            positions[static_cast<size_t>(index) * 3 + 1],
            positions[static_cast<size_t>(index) * 3 + 2]};
}

// The reference stores rest/ends as float32, so downstream code only ever sees
// these rounded values.
double narrow(double value) { return static_cast<double>(static_cast<float>(value)); }

}  // namespace

bool skeleton(const double* source_rest, const double* source_joints, int source_count,
              bool source_anchors, Skeleton& out) {
    if (source_rest == nullptr) return false;
    std::array<std::array<double, 3>, 22> rest;
    for (int joint = 0; joint < 22; ++joint) {
        for (int axis = 0; axis < 3; ++axis) {
            const double value = source_rest[static_cast<size_t>(joint) * 3 + axis];
            if (!std::isfinite(value)) return false;
            rest[static_cast<size_t>(joint)][axis] = value;
        }
    }
    std::array<std::array<double, 3>, 22> target = rest;
    std::vector<double> alignment(22 * 9, 0.0);
    for (int joint = 0; joint < 22; ++joint)
        for (int axis = 0; axis < 3; ++axis) alignment[joint * 9 + axis * 3 + axis] = 1.0;

    // The spine follows a rounded profile instead of the actor's curvature; each
    // segment keeps its source length.
    for (const SpineSegment& segment : kSpineProfile) {
        const std::array<double, 3> original =
            subtract(rest[static_cast<size_t>(segment.child)],
                     rest[static_cast<size_t>(segment.parent)]);
        const std::array<double, 3> direction =
            unit({0.0, 1.0, segment.slope});
        const double extent = length(original);
        for (int axis = 0; axis < 3; ++axis)
            target[static_cast<size_t>(segment.child)][axis] =
                target[static_cast<size_t>(segment.parent)][axis] + direction[axis] * extent;
    }
    // A crooked source spine must not roll otherwise neutral hips or collars, so
    // the collar and arm branches translate with their canonical anchor.
    for (int collar : {13, 14})
        for (int axis = 0; axis < 3; ++axis)
            target[static_cast<size_t>(collar)][axis] =
                target[9][axis] + rest[static_cast<size_t>(collar)][axis] - rest[9][axis];
    const int arm_pairs[2][2] = {{13, 16}, {14, 17}};
    for (const int* pair : arm_pairs)
        for (int axis = 0; axis < 3; ++axis)
            target[static_cast<size_t>(pair[1])][axis] =
                target[static_cast<size_t>(pair[0])][axis] +
                rest[static_cast<size_t>(pair[1])][axis] - rest[static_cast<size_t>(pair[0])][axis];
    if (source_anchors)
        for (int joint : {13, 14, 16, 17})
            target[static_cast<size_t>(joint)] = rest[static_cast<size_t>(joint)];

    // A true target T-pose: straight limbs along one explicit axis, still with
    // the actor's own segment lengths.
    for (const Hinge& hinge : kHinges) {
        const bool leg = hinge.upper < 3;
        const std::array<double, 3> direction =
            leg ? std::array<double, 3>{0.0, -1.0, 0.0}
                : std::array<double, 3>{hinge.upper == 16 ? 1.0 : -1.0, 0.0, 0.0};
        const int pairs[2][2] = {{hinge.upper, hinge.middle}, {hinge.middle, hinge.end}};
        for (const int* pair : pairs) {
            const std::array<double, 3> original =
                subtract(rest[static_cast<size_t>(pair[1])],
                         rest[static_cast<size_t>(pair[0])]);
            const double extent = length(original);
            for (int axis = 0; axis < 3; ++axis)
                target[static_cast<size_t>(pair[1])][axis] =
                    target[static_cast<size_t>(pair[0])][axis] + direction[axis] * extent;
            align(direction, original, alignment.data() + static_cast<size_t>(pair[0]) * 9);
        }
        if (leg) {
            const size_t toe = hinge.end == 7 ? 10 : 11;
            const size_t ankle = static_cast<size_t>(hinge.end);
            for (int axis = 0; axis < 3; ++axis)
                target[toe][axis] = target[ankle][axis] + rest[toe][axis] - rest[ankle][axis];
        }
    }

    double height = 0.0;
    for (const int* pair : kSpinePairs)
        height += length(subtract(rest[static_cast<size_t>(pair[1])],
                                  rest[static_cast<size_t>(pair[0])]));
    const double scale = std::max(0.4, height / 0.49);

    out.rig.names = body_names();
    out.rig.parents = body_parents();
    std::vector<std::array<double, 3>> positions(target.begin(), target.end());
    std::array<std::array<double, 3>, 52> ends{};
    for (int side = 0; side < 2; ++side) {
        const char* side_name = side == 0 ? "Left" : "Right";
        const int hand = 20 + side;
        const double sign = side == 0 ? 1.0 : -1.0;
        for (int finger = 0; finger < 5; ++finger) {
            const Finger& profile = kFingers[finger];
            const bool thumb = finger == 0;
            std::array<double, 3> direction = thumb
                ? unit({sign * 0.77, -0.45, 0.46})
                : std::array<double, 3>{sign, 0.0, 0.0};
            std::array<double, 3> first =
                add(target[static_cast<size_t>(hand)],
                    scaled({sign * profile.x, profile.y, profile.z}, scale));
            double lengths[3] = {profile.lengths[0] * scale, profile.lengths[1] * scale,
                                 profile.lengths[2] * scale};
            std::array<std::array<double, 3>, 3> chain{};
            bool has_chain = false;
            if (source_joints != nullptr) {
                const int source_index = profile.source_index + (hand == 21 ? 15 : 0);
                if (source_index + 2 >= source_count) return false;
                const std::array<double, 3> palm = point_at(source_joints, hand);
                const std::array<double, 3> joints[3] = {point_at(source_joints, source_index),
                                                         point_at(source_joints, source_index + 1),
                                                         point_at(source_joints, source_index + 2)};
                for (int axis = 0; axis < 3; ++axis)
                    first[axis] = target[static_cast<size_t>(hand)][axis] + joints[0][axis] -
                                  palm[axis];
                lengths[0] = length(subtract(joints[1], joints[0]));
                lengths[1] = length(subtract(joints[2], joints[1]));
                lengths[2] = lengths[1] * profile.tip_ratio;
                for (int segment = 0; segment < 3; ++segment)
                    for (int axis = 0; axis < 3; ++axis)
                        chain[static_cast<size_t>(segment)][axis] =
                            target[static_cast<size_t>(hand)][axis] +
                            joints[segment][axis] - palm[axis];
                direction = unit(subtract(chain[2], chain[1]));
                has_chain = true;
            }
            int parent = hand;
            std::array<double, 3> point = first;
            for (int segment = 0; segment < 3; ++segment) {
                const int index = static_cast<int>(out.rig.names.size());
                out.rig.names.push_back(std::string(side_name) + "Hand" + profile.name +
                                        std::to_string(segment + 1));
                out.rig.parents.push_back(parent);
                if (has_chain) point = chain[static_cast<size_t>(segment)];
                positions.push_back(point);
                if (has_chain && segment < 2)
                    ends[static_cast<size_t>(index)] =
                        subtract(chain[static_cast<size_t>(segment + 1)], point);
                else
                    ends[static_cast<size_t>(index)] = scaled(direction, lengths[segment]);
                if (has_chain && segment == 2 && source_count > 75) {
                    const int tip = 66 + finger + (hand == 21 ? 5 : 0);
                    for (int axis = 0; axis < 3; ++axis)
                        ends[static_cast<size_t>(index)][axis] =
                            point_at(source_joints, tip)[axis] -
                            point_at(source_joints, hand)[axis] +
                            target[static_cast<size_t>(hand)][axis] - point[axis];
                }
                parent = index;
                point = add(point, scaled(direction, lengths[segment]));
            }
        }
    }
    ends[15] = {0.0, 0.14 * scale, 0.0};
    const std::array<double, 3> toe_end{0.0, 0.0, 0.075 * scale};
    ends[10] = toe_end;
    ends[11] = toe_end;

    out.rig.rest.assign(52, {0.0, 0.0, 0.0});
    out.rig.ends.assign(52, {0.0, 0.0, 0.0});
    for (size_t joint = 0; joint < 52; ++joint)
        for (int axis = 0; axis < 3; ++axis) {
            out.rig.rest[joint][axis] = narrow(positions[joint][axis]);
            out.rig.ends[joint][axis] = narrow(ends[joint][axis]);
        }
    out.alignment = std::move(alignment);
    out.scale = scale;
    return true;
}

bool target_rig(const double* source_rest, const double* joints, const double* vertices,
                const double* skin, int vertex_count, Skeleton& out,
                std::vector<int>& mapping) {
    if (source_rest == nullptr || joints == nullptr) return false;
    // The fitted skeleton reads its hand lengths from SMPL-X anatomy ordering, so
    // the model's own joints are laid into that 55-slot view first.
    std::vector<double> anatomy(55 * 3, 0.0);
    for (size_t index = 0; index < 22 * 3; ++index) anatomy[index] = source_rest[index];
    for (size_t index = 0; index < 30 * 3; ++index) anatomy[25 * 3 + index] = joints[22 * 3 + index];
    Skeleton fitted;
    if (!skeleton(source_rest, anatomy.data(), 55, true, fitted)) return false;

    // Target finger order is Thumb/Index/Middle/Ring/Pinky; SMPL-H stores
    // Index/Middle/Pinky/Ring/Thumb, so both the pivots and the frames are mapped.
    mapping.assign(52, 0);
    for (int joint = 0; joint < 22; ++joint) mapping[static_cast<size_t>(joint)] = joint;
    static const int kOrder[5] = {34, 22, 25, 31, 28};
    for (int side = 0; side < 2; ++side)
        for (int finger = 0; finger < 5; ++finger)
            for (int segment = 0; segment < 3; ++segment)
                mapping[static_cast<size_t>(22 + side * 15 + finger * 3 + segment)] =
                    side * 15 + kOrder[finger] + segment;
    Rig& rig = fitted.rig;
    const std::array<double, 3>* rest = reinterpret_cast<const std::array<double, 3>*>(joints);
    for (int joint = 22; joint < 52; ++joint) {
        const int parent = rig.parents[static_cast<size_t>(joint)];
        const int source = mapping[static_cast<size_t>(joint)];
        const int source_parent = mapping[static_cast<size_t>(parent)];
        // The reference subtracts and adds float32 values, so the intermediate
        // rounds to float32 as well; doing it in double lands a ulp away.
        for (int axis = 0; axis < 3; ++axis) {
            // float32 evaluates `parent + source - source_parent` left to right.
            const float shifted = static_cast<float>(rig.rest[static_cast<size_t>(parent)]
                                                            [static_cast<size_t>(axis)]) +
                                  static_cast<float>(rest[static_cast<size_t>(source)]
                                                          [static_cast<size_t>(axis)]);
            rig.rest[static_cast<size_t>(joint)][static_cast<size_t>(axis)] =
                static_cast<double>(shifted -
                                    static_cast<float>(rest[static_cast<size_t>(source_parent)]
                                                            [static_cast<size_t>(axis)]));
        }
    }
    if (vertices != nullptr) {
        // Registered fingertips, toes and the head envelope replace the generic
        // leaf offsets; nothing else about the surface is used here.
        static const int kTips[2][5] = {{2746, 2319, 2445, 2556, 2673},
                                        {6191, 5782, 5905, 6016, 6133}};
        for (int side = 0; side < 2; ++side)
            for (int finger = 0; finger < 5; ++finger) {
                const int joint = 22 + side * 15 + finger * 3 + 2;
                const int vertex = kTips[side][finger];
                const std::array<double, 3> point = {
                    static_cast<double>(vertices[static_cast<size_t>(vertex) * 3]),
                    static_cast<double>(vertices[static_cast<size_t>(vertex) * 3 + 1]),
                    static_cast<double>(vertices[static_cast<size_t>(vertex) * 3 + 2])};
                for (int axis = 0; axis < 3; ++axis)
                    rig.ends[static_cast<size_t>(joint)][static_cast<size_t>(axis)] =
                        static_cast<double>(static_cast<float>(
                            vertices[static_cast<size_t>(vertex) * 3 +
                                     static_cast<size_t>(axis)]) -
                                            static_cast<float>(
                                                rest[static_cast<size_t>(
                                                    mapping[static_cast<size_t>(joint)])]
                                                    [static_cast<size_t>(axis)]));
            }
        for (int axis = 0; axis < 3; ++axis) {
            for (const int pair : {0, 1}) {
                const int first_vertex = pair == 0 ? 3216 : 6617;
                const int second_vertex = pair == 0 ? 3226 : 6624;
                const int joint = pair == 0 ? 10 : 11;
                const float mean = static_cast<float>(
                    static_cast<double>(static_cast<float>(
                        vertices[static_cast<size_t>(first_vertex) * 3 +
                                 static_cast<size_t>(axis)])) * 0.5 +
                    static_cast<double>(static_cast<float>(
                        vertices[static_cast<size_t>(second_vertex) * 3 +
                                 static_cast<size_t>(axis)])) * 0.5);
                rig.ends[static_cast<size_t>(joint)][static_cast<size_t>(axis)] =
                    static_cast<double>(mean -
                                        static_cast<float>(rest[static_cast<size_t>(joint)]
                                                                [static_cast<size_t>(axis)]));
            }
        }
        int head = -1;
        double highest = 0.0;
        for (int vertex = 0; vertex < vertex_count; ++vertex) {
            const double* row = skin + static_cast<size_t>(vertex) * 52;
            int dominant = 0;
            for (int joint = 1; joint < 52; ++joint)
                if (row[joint] > row[dominant]) dominant = joint;
            if (dominant != 15) continue;
            const double height = vertices[static_cast<size_t>(vertex) * 3 + 1];
            if (head < 0 || height > highest) {
                head = vertex;
                highest = height;
            }
        }
        if (head < 0) return false;
        for (int axis = 0; axis < 3; ++axis)
            rig.ends[15][static_cast<size_t>(axis)] = static_cast<double>(
                static_cast<float>(vertices[static_cast<size_t>(head) * 3 +
                                            static_cast<size_t>(axis)]) -
                static_cast<float>(rest[15][static_cast<size_t>(axis)]));
    }
    return source_rig(fitted, source_rest, out);
}

bool source_rig(const Skeleton& fitted, const double* source_rest, Skeleton& out) {
    if (fitted.rig.joints() != 52 || source_rest == nullptr) return false;
    std::array<std::array<double, 3>, 22> source_pose;
    for (int joint = 0; joint < 22; ++joint)
        for (int axis = 0; axis < 3; ++axis) {
            const double value = source_rest[static_cast<size_t>(joint) * 3 + axis];
            if (!std::isfinite(value)) return false;
            source_pose[static_cast<size_t>(joint)][axis] = value;
        }
    std::vector<std::array<double, 3>> rest = fitted.rig.rest;
    const std::vector<std::array<double, 3>> original = fitted.rig.rest;
    // The torso and every pivot take the registered pose, relative to the hips.
    // The reference widens its source joints to float64 before subtracting.
    for (int joint = 0; joint < 22; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            rest[static_cast<size_t>(joint)][axis] =
                source_pose[static_cast<size_t>(joint)][axis] - source_pose[0][axis];
    for (int side = 0; side < 2; ++side) {
        const size_t hand = static_cast<size_t>(20 + side);
        const size_t first = static_cast<size_t>(22 + side * 15);
        for (size_t joint = first; joint < first + 15; ++joint)
            for (int axis = 0; axis < 3; ++axis)
                rest[joint][axis] += rest[hand][axis] - original[hand][axis];
    }
    const std::vector<std::array<double, 3>> source = rest;
    std::vector<double> alignment(22 * 9, 0.0);
    for (int joint = 0; joint < 22; ++joint)
        for (int axis = 0; axis < 3; ++axis) alignment[joint * 9 + axis * 3 + axis] = 1.0;
    for (const Hinge& hinge : kHinges) {
        const bool leg = hinge.upper < 3;
        const std::array<double, 3> direction =
            leg ? std::array<double, 3>{0.0, -1.0, 0.0}
                : std::array<double, 3>{hinge.upper == 16 ? 1.0 : -1.0, 0.0, 0.0};
        const int pairs[2][2] = {{hinge.upper, hinge.middle}, {hinge.middle, hinge.end}};
        for (const int* pair : pairs) {
            const size_t parent = static_cast<size_t>(pair[0]);
            const size_t child = static_cast<size_t>(pair[1]);
            const std::array<double, 3> delta = subtract(source[child], source[parent]);
            const double extent = length(delta);
            if (extent < 1e-6) return false;  // a registered limb has no length
            for (int axis = 0; axis < 3; ++axis)
                rest[child][axis] = rest[parent][axis] + direction[axis] * extent;
            align(direction, delta, alignment.data() + parent * 9);
        }
        // Whatever the straightened limb moved by carries its descendants along.
        const std::array<double, 3> shift = subtract(rest[static_cast<size_t>(hinge.end)],
                                                     source[static_cast<size_t>(hinge.end)]);
        if (leg) {
            const size_t toe = static_cast<size_t>(hinge.end + 3);
            for (int axis = 0; axis < 3; ++axis) rest[toe][axis] += shift[axis];
        } else {
            const size_t first = static_cast<size_t>(hinge.end == 20 ? 22 : 37);
            for (size_t joint = first; joint < first + 15; ++joint)
                for (int axis = 0; axis < 3; ++axis) rest[joint][axis] += shift[axis];
        }
    }
    out = fitted;
    out.rig.rest = std::move(rest);
    out.alignment = std::move(alignment);
    return true;
}

namespace {

constexpr double kDegrees = 3.14159265358979323846 / 180.0;
double clip(double value, double low, double high) {
    return std::min(high, std::max(low, value));
}

// first^T * second, row-major.
void transpose_multiply(const double* first, const double* second, double* out) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int index = 0; index < 3; ++index)
                sum += first[index * 3 + row] * second[index * 3 + column];
            out[row * 3 + column] = sum;
        }
}

std::array<double, 3> at(const double* values, int index) {
    return {values[static_cast<size_t>(index) * 3], values[static_cast<size_t>(index) * 3 + 1],
            values[static_cast<size_t>(index) * 3 + 2]};
}

// The pole carried from one frame to the next for each solved hinge.
struct HingeState {
    bool valid = false;
    std::array<double, 3> normal{};
    double frame[9] = {};
    std::array<double, 3> axis{};
};

std::vector<std::array<double, 3>> root_points(const std::vector<double>& roots, int frames) {
    std::vector<std::array<double, 3>> out(static_cast<size_t>(frames));
    for (int frame = 0; frame < frames; ++frame)
        out[static_cast<size_t>(frame)] = at(roots.data(), frame);
    return out;
}

// local = absolute[parent]^T * absolute[joint], except at the root.
void local_from_absolute(const Rig& rig, int frames, const std::vector<double>& absolute,
                         std::vector<double>& local) {
    const int joints = rig.joints();
    local = absolute;
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * joints * 9;
        for (int joint = 0; joint < joints; ++joint) {
            const int parent = rig.parents[static_cast<size_t>(joint)];
            if (parent < 0) continue;
            transpose_multiply(absolute.data() + base + static_cast<size_t>(parent) * 9,
                               absolute.data() + base + static_cast<size_t>(joint) * 9,
                               local.data() + base + static_cast<size_t>(joint) * 9);
        }
    }
}

}  // namespace

bool from_source(const Rig& rig, const std::vector<double>& alignment,
                 const std::vector<double>& roots, const std::vector<double>& world, int frames,
                 bool constrain, Pose& out, const double* landmarks, bool anatomical_legs,
                 bool anatomical_arms) {
    const int joints = rig.joints();
    if (frames <= 0 || joints != 52) return false;
    if (static_cast<int>(alignment.size()) != 22 * 9) return false;
    if (static_cast<int>(roots.size()) != frames * 3) return false;
    // The source skeleton is the 22-joint body; the fingers inherit later.
    if (static_cast<int>(world.size()) != frames * 22 * 9) return false;

    // The hinge frames live at the limb roots; the torso keeps the source pose
    // relative to neutral instead of aiming back at the staggered rest joints.
    out.absolute.assign(static_cast<size_t>(frames) * joints * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * joints * 9;
        const double* source = world.data() + static_cast<size_t>(frame) * 22 * 9;
        for (int joint = 0; joint < 22; ++joint)
            multiply(source + static_cast<size_t>(joint) * 9,
                     alignment.data() + static_cast<size_t>(joint) * 9,
                     out.absolute.data() + base + static_cast<size_t>(joint) * 9);
        for (int joint : {0, 3, 6, 9, 12, 13, 14, 15})
            std::memcpy(out.absolute.data() + base + static_cast<size_t>(joint) * 9,
                        source + static_cast<size_t>(joint) * 9, 9 * sizeof(double));
        for (int joint = 22; joint < joints; ++joint)
            std::memcpy(out.absolute.data() + base + static_cast<size_t>(joint) * 9,
                        out.absolute.data() + base +
                            static_cast<size_t>(rig.parents[static_cast<size_t>(joint)]) * 9,
                        9 * sizeof(double));
    }
    points_from_world(rig, root_points(roots, frames), out.absolute, out.points);
    local_from_absolute(rig, frames, out.absolute, out.local);
    if (!constrain) return true;
    // The anatomical poles are the pre-correction limb frames themselves: the
    // thighs' world X axis and the arms' signed world Y axis.
    std::vector<double> leg_pole_values, arm_pole_values;
    if (anatomical_legs) {
        leg_pole_values.assign(static_cast<size_t>(frames) * 6, 0.0);
        for (int frame = 0; frame < frames; ++frame)
            for (int leg = 0; leg < 2; ++leg) {
                const double* matrix =
                    out.absolute.data() +
                    (static_cast<size_t>(frame) * joints + static_cast<size_t>(1 + leg)) * 9;
                double* pole = leg_pole_values.data() + (static_cast<size_t>(frame) * 2 + leg) * 3;
                for (int axis = 0; axis < 3; ++axis) pole[axis] = matrix[axis * 3];
            }
    }
    if (anatomical_arms) {
        arm_pole_values.assign(static_cast<size_t>(frames) * 6, 0.0);
        for (int frame = 0; frame < frames; ++frame) {
            const double* left =
                out.absolute.data() + (static_cast<size_t>(frame) * joints + 16) * 9;
            const double* right =
                out.absolute.data() + (static_cast<size_t>(frame) * joints + 17) * 9;
            double* poles = arm_pole_values.data() + static_cast<size_t>(frame) * 6;
            for (int axis = 0; axis < 3; ++axis) {
                poles[axis] = -left[axis * 3 + 1];
                poles[3 + axis] = right[axis * 3 + 1];
            }
        }
    }
    constrain_hinges(rig, roots, frames, landmarks,
                     anatomical_legs ? leg_pole_values.data() : nullptr,
                     anatomical_arms ? arm_pole_values.data() : nullptr, false, out);
    return true;
}

void constrain_hinges(const Rig& rig, const std::vector<double>& roots, int frames,
                      const double* landmarks, const double* leg_poles, const double* arm_poles,
                      bool preserve_arms, Pose& pose) {
    const int joints = rig.joints();
    std::vector<double>& rotations = pose.absolute;
    std::array<HingeState, 22> state{};
    for (const Hinge& hinge : kHinges) {
        // Contact correction does not solve arms: re-estimating an elbow plane
        // from rounded endpoints can add a second, spurious roll.
        if (preserve_arms && (hinge.upper == 16 || hinge.upper == 17)) continue;
        const int upper = hinge.upper, middle = hinge.middle, end = hinge.end;
        const std::array<double, 3> upper_rest =
            subtract(rig.rest[static_cast<size_t>(middle)], rig.rest[static_cast<size_t>(upper)]);
        const std::array<double, 3> lower_rest =
            subtract(rig.rest[static_cast<size_t>(end)], rig.rest[static_cast<size_t>(middle)]);
        const std::array<double, 3> u0 = unit(upper_rest);
        const std::array<double, 3> l0 = unit(lower_rest);
        const double a = length(upper_rest);
        const double b = length(lower_rest);
        // Never infer an anatomical axis from tiny rest curvature: the limb is
        // straight in the target pose, so one explicit signed axis serves both.
        const std::array<double, 3> normal0 = hinge.axis;
        for (int frame = 0; frame < frames; ++frame) {
            double* rotation = rotations.data() + (static_cast<size_t>(frame) * joints) * 9;
            const std::array<double, 3>* points =
                pose.points.data() + static_cast<size_t>(frame) * joints;
            std::array<std::array<double, 3>, 22> observed_storage;
            const std::array<double, 3>* observed = points;
            if (landmarks != nullptr) {
                for (int joint = 0; joint < 22; ++joint)
                    observed_storage[static_cast<size_t>(joint)] =
                        at(landmarks + (static_cast<size_t>(frame) * 22) * 3, joint);
                observed = observed_storage.data();
            }
            const std::array<double, 3> u =
                unit(subtract(observed[middle], points[upper]));
            const std::array<double, 3> v =
                unit(subtract(observed[end], observed[middle]));
            const std::array<double, 3> measured = cross(u, v);
            const std::array<double, 3> delta = subtract(observed[end], points[upper]);
            const std::array<double, 3> direction = unit(delta);
            const double observed_height =
                length(cross(subtract(observed[middle], points[upper]), direction));
            const std::array<double, 3> raised =
                rotate(rotation + static_cast<size_t>(upper) * 9, normal0);
            const std::array<double, 3> hint_fallback =
                rotate(rotation + static_cast<size_t>(upper) * 9, cross(u0, normal0));
            std::array<double, 3> hint = perpendicular(raised, u, hint_fallback);
            // Plane estimates become ill-conditioned well before the bend is
            // exactly zero, so the previous pole rides along with the thigh.
            HingeState& previous = state[static_cast<size_t>(upper)];
            std::array<double, 3> transported{};
            if (previous.valid) {
                double frame_transposed[9];
                transpose(previous.frame, frame_transposed);
                const std::array<double, 3> held = rotate(frame_transposed, previous.normal);
                transported = rotate(rotation + static_cast<size_t>(upper) * 9, held);
                transported = perpendicular(transported, u, hint);
                hint = unit(add(scaled(transported, 0.8), scaled(hint, 0.2)));
            }
            const std::array<double, 3> candidate = unit(measured);
            // Confidence is a positional quantity, not a bend-angle threshold.
            const double low = (a + b) * 0.01;
            const double high = (a + b) * 0.03;
            double weight = clip((observed_height - low) / (high - low), 0.0, 1.0);
            weight = weight * weight * (3.0 - 2.0 * weight);
            if (dot(candidate, hint) < 0.0 && observed_height < high) weight = 0.0;
            std::array<double, 3> normal = perpendicular(
                add(scaled(hint, 1.0 - weight), scaled(candidate, weight)), u, hint);
            if (previous.valid) {
                const double theta = std::acos(clip(dot(normal, transported), -1.0, 1.0));
                const double axis_step = std::acos(clip(dot(u, previous.axis), -1.0, 1.0));
                if (theta > 25.0 * kDegrees && axis_step < 30.0 * kDegrees &&
                    observed_height < high) {
                    const double along = dot(normal, transported);
                    const std::array<double, 3> residual =
                        unit(subtract(normal, scaled(transported, along)));
                    normal = unit(add(transported, scaled(residual, std::tan(25.0 * kDegrees))));
                }
            }
            if (leg_poles != nullptr && (upper == 1 || upper == 2)) {
                // Keep the anatomical femur frame and only swing it with the foot.
                normal = perpendicular(
                    at(leg_poles + static_cast<size_t>(frame) * 6, upper - 1), direction, hint);
            }
            if (arm_poles != nullptr && (upper == 16 || upper == 17)) {
                // Preserve the calibrated proximal pole, transported by the
                // shortest shoulder-to-goal swing.
                const std::array<double, 3> aimed =
                    rotate(rotation + static_cast<size_t>(upper) * 9, u0);
                double swing[9];
                align(aimed, direction, swing);
                normal = rotate(swing, at(arm_poles + static_cast<size_t>(frame) * 6,
                                         upper - 16));
            }
            // Reconstruct the lower axis inside the one allowed bend plane, so
            // the wrist or ankle endpoint stays put.
            const double distance =
                clip(length(delta), std::fabs(a - b) + 1e-7, a + b - 1e-7);
            normal = perpendicular(normal, direction, hint);
            const double cosine =
                clip((a * a + distance * distance - b * b) / (2.0 * a * distance), -1.0, 1.0);
            const std::array<double, 3> bend = subtract(
                scaled(direction, cosine),
                scaled(cross(normal, direction), std::sqrt(std::max(0.0, 1.0 - cosine * cosine))));
            const double angle = std::acos(
                clip((distance * distance - a * a - b * b) / (2.0 * a * b), -1.0, 1.0));
            const std::array<double, 3> lower = add(scaled(bend, std::cos(angle)),
                                                    scaled(cross(normal, bend), std::sin(angle)));
            previous.valid = true;
            previous.normal = normal;
            std::memcpy(previous.frame, rotation + static_cast<size_t>(upper) * 9,
                        9 * sizeof(double));
            previous.axis = bend;
            const int solved[2] = {upper, middle};
            const std::array<double, 3> axes[2] = {bend, lower};
            const std::array<double, 3> references[2] = {u0, l0};
            for (int index = 0; index < 2; ++index) {
                const std::array<double, 3>& axis = axes[index];
                const std::array<double, 3>& reference = references[index];
                const std::array<double, 3> axis_normal =
                    unit(subtract(normal, scaled(axis, dot(normal, axis))));
                const std::array<double, 3> rest_normal =
                    unit(subtract(normal0, scaled(reference, dot(normal0, reference))));
                const std::array<double, 3> now_third = cross(axis, axis_normal);
                const std::array<double, 3> before_third = cross(reference, rest_normal);
                double now[9], before[9], back[9], product[9];
                for (int row = 0; row < 3; ++row) {
                    now[row * 3 + 0] = axis[row];
                    now[row * 3 + 1] = axis_normal[row];
                    now[row * 3 + 2] = now_third[row];
                    before[row * 3 + 0] = reference[row];
                    before[row * 3 + 1] = rest_normal[row];
                    before[row * 3 + 2] = before_third[row];
                }
                transpose(before, back);
                multiply(now, back, product);
                std::memcpy(rotation + static_cast<size_t>(solved[index]) * 9, product,
                            9 * sizeof(double));
            }
        }
    }
    local_from_absolute(rig, frames, rotations, pose.local);
    std::vector<double> positions, world;
    for (int frame = 0; frame < frames; ++frame) {
        forward(rig, roots.data() + static_cast<size_t>(frame) * 3,
                pose.local.data() + static_cast<size_t>(frame) * joints * 9, positions, world);
        std::memcpy(pose.absolute.data() + static_cast<size_t>(frame) * joints * 9, world.data(),
                    world.size() * sizeof(double));
        for (int joint = 0; joint < joints; ++joint)
            pose.points[static_cast<size_t>(frame) * joints + joint] =
                at(positions.data(), joint);
    }
}

void transport_leg_poles(const std::vector<double>& reference,
                         const std::vector<std::array<double, 3>>& points, int frames,
                         std::vector<double>& out) {
    out.assign(static_cast<size_t>(frames) * 2 * 3, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        for (int foot = 0; foot < 2; ++foot) {
            const std::array<double, 3> direction =
                unit(subtract(points[static_cast<size_t>(frame) * 52 + 7 + foot],
                              points[static_cast<size_t>(frame) * 52 + 1 + foot]));
            const double* entry = reference.data() + (static_cast<size_t>(frame) * 2 + foot) * 6;
            double swing[9];
            align({entry[0], entry[1], entry[2]}, direction, swing);
            const std::array<double, 3> result = rotate(swing, {entry[3], entry[4], entry[5]});
            double* target = out.data() + (static_cast<size_t>(frame) * 2 + foot) * 3;
            target[0] = result[0];
            target[1] = result[1];
            target[2] = result[2];
        }
    }
}

}  // namespace mixamo



