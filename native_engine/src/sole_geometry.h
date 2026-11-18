// Sole probe sampling from the SMPL-X surface.
//
// Mirrors `mocap.correction.SoleGeometry`: the shaped template builds the 55 rest
// joints and the four sole vertex groups (heel and toe side of each foot), then
// every frame poses the selected vertices with full LBS and reports one probe per
// group. Height is the group's lowest surface point, XZ the mean of its 24 lowest
// neutral vertices.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace sole {

class Geometry {
public:
    // Loads the SMPL-X npz fields the contact stage needs.
    bool load(const std::string& path, std::string& error);
    // Shapes the template with `betas` (may be empty for the neutral body) and
    // builds the sole groups and palm offsets. `pose_blend` follows the body
    // model: SMPL-X uses it, the FlowHMR SMPL-H surface does not.
    bool prepare(const float* betas, int count, std::string& error, bool pose_blend = true);

    int joints() const { return joints_; }
    int groups() const { return static_cast<int>(groups_.size()); }

    // Two palm material offsets (wrist 20 and 21), in rest space.
    void palm_offsets(std::vector<std::array<double, 3>>& out) const;

    // `roots` is frames * 3, `quats` frames * joints * 4 with w first. `probes`
    // receives frames * 4 * 3 samples: (frame, foot, patch).
    void sample(const float* roots, const float* quats, int frames,
                std::vector<std::array<double, 3>>& probes) const;

    const std::vector<std::array<double, 3>>& rest() const { return rest_; }
    const std::vector<int>& parents() const { return parents_; }
    // Group membership, for parity work: ascending surface ids per group.
    void group_ids(std::vector<std::vector<int>>& out) const;

private:
    int joints_ = 0;
    int vertices_ = 0;
    int shapes_ = 0;
    int coefficients_ = 0;  // pose blend coefficients (486 for SMPL-X)
    bool pose_blend_ = true;
    std::vector<double> v_template_;  // V * 3
    std::vector<double> shapedirs_;   // (V * 3) * S
    std::vector<double> posedirs_;    // (V * 3) * C, coefficient-major
    std::vector<double> regressor_;   // J * V
    std::vector<double> weights_;     // V * J
    std::vector<int> parents_;
    std::vector<std::array<double, 3>> mean_pose_;  // joints, rodrigues

    std::vector<double> shaped_;       // V * 3
    std::vector<std::array<double, 3>> rest_;  // J
    std::vector<std::array<double, 3>> palm_;  // 2

    struct Group {
        std::vector<int> ids;        // surface vertices, ascending
        std::vector<int> lowest;     // positions within `ids` of the 24 lowest
    };
    std::vector<Group> groups_;
    std::vector<int> selected_;            // all group vertices
    std::vector<double> selected_shaped_;  // n * 3
    std::vector<double> selected_weights_; // n * J
    std::vector<double> selected_posedirs_;  // C * (n * 3)
};

}  // namespace sole
