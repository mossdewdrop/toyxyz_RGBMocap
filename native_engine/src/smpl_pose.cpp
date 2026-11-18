#include "smpl_pose.h"

#include <cmath>

namespace smpl_pose {

const int kParents[kJoints] = {-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                               9,  9, 12, 13, 14, 16, 17, 18, 19};

void rotation_of(double x, double y, double z, double w, double* matrix) {
    const double norm = std::sqrt(x * x + y * y + z * z + w * w);
    if (norm > 0.0) {
        x /= norm;
        y /= norm;
        z /= norm;
        w /= norm;
    }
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

void forward(const std::vector<std::array<double, 3>>& rest, const float* roots,
             const float* quats, int frames, std::vector<std::array<double, 3>>& positions,
             std::vector<double>& world) {
    world.assign(static_cast<size_t>(frames) * kJoints * 9, 0.0);
    positions.assign(static_cast<size_t>(frames) * kJoints, std::array<double, 3>{});
    if (frames <= 0 || static_cast<int>(rest.size()) < kJoints) return;
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * kJoints;
        double* rotations = world.data() + base * 9;
        for (int joint = 0; joint < kJoints; ++joint) {
            const size_t slot = (base + static_cast<size_t>(joint)) * 4;
            rotation_of(quats[slot + 1], quats[slot + 2], quats[slot + 3], quats[slot],
                        rotations + static_cast<size_t>(joint) * 9);
        }
        positions[base] = {roots[frame * 3], roots[frame * 3 + 1], roots[frame * 3 + 2]};
        for (int joint = 1; joint < kJoints; ++joint) {
            const int parent = kParents[joint];
            const size_t parent_index = base + static_cast<size_t>(parent);
            const double* parent_rotation = rotations + static_cast<size_t>(parent) * 9;
            const double offset[3] = {
                rest[static_cast<size_t>(joint)][0] - rest[static_cast<size_t>(parent)][0],
                rest[static_cast<size_t>(joint)][1] - rest[static_cast<size_t>(parent)][1],
                rest[static_cast<size_t>(joint)][2] - rest[static_cast<size_t>(parent)][2]};
            double moved[3];
            for (int row = 0; row < 3; ++row)
                moved[row] = parent_rotation[row * 3] * offset[0] +
                             parent_rotation[row * 3 + 1] * offset[1] +
                             parent_rotation[row * 3 + 2] * offset[2];
            std::array<double, 3>& point = positions[base + static_cast<size_t>(joint)];
            point = {positions[parent_index][0] + moved[0], positions[parent_index][1] + moved[1],
                     positions[parent_index][2] + moved[2]};
            // world = parent_world @ local (`rotations` is already frame-local)
            double* target = rotations + static_cast<size_t>(joint) * 9;
            const double* local = rotations + static_cast<size_t>(joint) * 9;
            double product[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    double sum = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        sum += parent_rotation[row * 3 + inner] * local[inner * 3 + column];
                    product[row * 3 + column] = sum;
                }
            for (int index = 0; index < 9; ++index) target[index] = product[index];
        }
    }
}

}  // namespace smpl_pose
