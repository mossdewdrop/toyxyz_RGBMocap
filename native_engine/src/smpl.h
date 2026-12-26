// SMPL-H body model in C++: rest joints, forward kinematics and skinning.
//
// The export and placement stages only need the model's linear maths, and the
// Python side already defines the exact operation order (all math in double, the
// published tensors float32). This mirrors `mocap/smpl_numpy.py` so results can be
// compared element-wise.
#pragma once

#include <string>
#include <vector>

namespace artifacts {
struct Archive;
}

namespace smpl {

// Rotation helpers, exposed because the pipeline reads 6D rotations from artifacts.
void rodrigues(const double* axis_angle, int count, std::vector<double>& out);
void rot6d_to_matrix(const float* rot6d, int count, std::vector<double>& out);
void matrix_to_rot6d(const double* matrices, int count, std::vector<float>& out);

class Model {
public:
    bool load(const std::string& path, std::string& error);
    // The same load from an archive the caller already read, so a superset model
    // (FLAME) parses its file once and reads the extra arrays itself.
    bool load(const artifacts::Archive& archive, std::string& error);

    int joints() const { return joints_; }
    int vertex_count() const { return vertices_; }
    int shape_count() const { return shapes_; }
    // Row-major vertex_count x joints skinning weights.
    const std::vector<double>& weights() const { return weights_; }
    const std::vector<int>& parents() const { return parents_; }

    // (frames, joints, 3) float32 rest joints for one shape vector of
    // `shape_count()` coefficients.
    void j_shaped(const float* shapes, int batch, std::vector<float>& out) const;
    // (frames, joints, 3) posed joints from (frames * joints * 9) rotation matrices.
    void keypoints(const double* rotmats, const float* shapes, const float* trans, int frames,
                   std::vector<float>& out) const;
    // (frames, vertices, 3) skinned surface from (frames * joints * 9) rotations.
    void vertices(const double* rotmats, const float* shapes, const float* trans, int frames,
                  bool pose_blending, std::vector<float>& out) const;

private:
    int joints_ = 0, vertices_ = 0, shapes_ = 0, pose_basis_ = 0;
    std::vector<double> v_template_;   // V x 3
    std::vector<double> shapedirs_;    // V x 3 x S
    std::vector<double> posedirs_;     // P x (V*3)
    std::vector<double> weights_;      // V x J
    std::vector<double> j_template_;   // J x 3
    std::vector<double> j_shapedirs_;  // J x 3 x S
    std::vector<int> parents_;         // J
};

}  // namespace smpl
