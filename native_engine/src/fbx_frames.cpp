#include "fbx_frames.h"

#include <cmath>

namespace fbx_frames {

void reference_frame(const std::array<double, 3>& delta, double* out) {
    for (int index = 0; index < 9; ++index) out[index] = 0.0;
    out[0] = out[4] = out[8] = 1.0;
    const double length =
        std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
    if (!(length > 1e-12)) return;
    const double x = delta[0] / length;
    const double y = delta[1] / length;
    const double z = delta[2] / length;
    const double transverse = std::hypot(x, z);
    // The stable, symmetric reference used at the -Y singularity.
    if (transverse <= 2.5e-4 && y < 0.0) {
        out[0] = -1.0;
        out[4] = -1.0;
        return;
    }
    if (transverse < 1e-12) return;
    const double axis[3] = {z / transverse, 0.0, -x / transverse};
    const double angle = std::atan2(transverse, y);
    const double sine = std::sin(angle);
    const double cosine = std::cos(angle);
    const double cross[3][3] = {{0.0, -axis[2], axis[1]},
                                {axis[2], 0.0, -axis[0]},
                                {-axis[1], axis[0], 0.0}};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            out[row * 3 + column] = (row == column ? cosine : 0.0) +
                                    (1.0 - cosine) * axis[row] * axis[column] +
                                    sine * cross[row][column];
}

void bone_frames(const std::vector<int>& parents,
                 const std::vector<std::array<double, 3>>& rest,
                 const std::vector<std::array<double, 3>>& ends,
                 std::vector<double>& display,
                 std::vector<std::array<double, 3>>& tips) {
    const size_t count = parents.size();
    display.assign(count * 9, 0.0);
    tips.assign(count, std::array<double, 3>{0.0, 0.0, 0.0});
    std::vector<int> children(count, 0);
    std::vector<std::array<double, 3>> child_sum(count, std::array<double, 3>{0.0, 0.0, 0.0});
    for (size_t joint = 1; joint < count; ++joint) {
        const int parent = parents[joint];
        if (parent < 0) continue;
        ++children[static_cast<size_t>(parent)];
        for (int axis = 0; axis < 3; ++axis)
            child_sum[static_cast<size_t>(parent)][static_cast<size_t>(axis)] +=
                rest[joint][static_cast<size_t>(axis)];
    }
    for (size_t joint = 0; joint < count; ++joint) {
        std::array<double, 3> delta = ends[joint];
        const int sibling = children[joint];
        if (sibling > 0) {
            for (int axis = 0; axis < 3; ++axis)
                delta[static_cast<size_t>(axis)] =
                    child_sum[joint][static_cast<size_t>(axis)] / static_cast<double>(sibling) -
                    rest[joint][static_cast<size_t>(axis)];
        }
        const double length =
            std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
        if (length < 0.001) delta[1] += 0.1;   // the reference's degenerate fallback
        double* frame = &display[joint * 9];
        reference_frame(delta, frame);
        // The leaf marker carries the bone's end in the bone's own frame.
        std::array<double, 3> tip;
        for (int column = 0; column < 3; ++column)
            tip[static_cast<size_t>(column)] =
                frame[0 * 3 + column] * ends[joint][0] +
                frame[1 * 3 + column] * ends[joint][1] +
                frame[2 * 3 + column] * ends[joint][2];
        tips[joint] = tip;
    }
}

}  // namespace fbx_frames
