// GNM Head v4 in C++: the linear head model, pose correctives and linear blend
// skinning, mirroring `gnm/shape/gnm_common.py` and `gnm_xnp.GNM.__call__` so
// results compare element by element against the Python reference.
//
// The model data is the published `.npz` (`gnm_head.npz` for the 383-dimension
// expression basis and the 253-dimension identity basis, `gnm_openxr_head.npz`
// for the 68 semantic OpenXR expression channels); both share the same schema
// and one loader reads either. Skeleton: neck -> head -> {left_eye, right_eye}.
// Rotations are axis-angle in the model's world-aligned frame.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace artifacts {
struct Archive;
}

namespace gnm {

class Model {
public:
    bool load(const std::string& path, std::string& error);
    bool load(const artifacts::Archive& archive, std::string& error);

    int vertices() const { return vertices_; }
    int joints() const { return joints_; }
    int identity_dim() const { return identities_; }
    int expression_dim() const { return expressions_; }
    int face_count() const { return faces_; }

    const std::vector<std::string>& joint_names() const { return joint_names_; }
    const std::vector<std::string>& expression_names() const { return expression_names_; }
    const std::vector<std::string>& identity_names() const { return identity_names_; }
    // Row-major face triangle list, face_count() * 3 indices into the vertices.
    const std::vector<int32_t>& triangles() const { return triangles_; }
    // Template vertex positions, vertices() * 3, metres.
    const std::vector<float>& template_vertices() const { return template_f32_; }
    // Vertex group weights, `group` of the named groups, vertices() floats.
    const std::vector<float>* vertex_group(const std::string& name) const;

    // Bind-pose vertices: template + identity basis + expression basis, no posing.
    // Either coefficient vector may be null (zeros). Output is vertices() * 3.
    void bind_pose(const float* identity, const float* expression,
                   std::vector<double>& out) const;
    // Bind-pose joint positions, joints() * 3; identity may be null.
    void joints_bind(const float* identity, std::vector<double>& out) const;

    // One posed frame: identity (identity_dim, or null), expression
    // (expression_dim, or null), rotations (joints * 3 axis-angle radians, or
    // null for rest) and translation (3 world metres, or null). Writes
    // vertices() * 3 floats.
    bool forward(const float* identity, const float* expression, const float* rotations,
                 const float* translation, std::vector<float>& out, std::string& error) const;

    // The world-aligned rotation matrices for one frame's axis-angle rotations,
    // joints() * 9 row-major doubles.
    void rotation_matrices(const float* rotations, std::vector<double>& out) const;

    // Read-only accessors for the fitting code: 3 doubles each, first index
    // vertex / joint / feature as named.
    const double* template_vertex(int vertex) const;
    const double* template_joint(int joint) const;
    const double* identity_delta(int identity, int vertex) const;
    const double* joint_identity_delta(int identity, int joint) const;
    const double* expression_delta(int expression, int vertex) const;
    double skin_weight(int joint, int vertex) const;
    const double* pose_corrective(int feature, int vertex) const;
    int joint_parent(int joint) const;
    bool has_pose_correctives() const { return !pose_regressor_.empty(); }

private:
    int vertices_ = 0, joints_ = 0, identities_ = 0, expressions_ = 0, faces_ = 0;
    std::vector<int> parents_;                 // joints_
    std::vector<std::string> joint_names_, expression_names_, identity_names_;
    std::vector<std::string> group_names_;
    std::vector<float> template_f32_;          // vertices_ * 3
    std::vector<double> template_;             // vertices_ * 3
    std::vector<double> template_joints_;      // joints_ * 3
    std::vector<double> identity_basis_;       // identities_ * vertices_ * 3
    std::vector<double> joint_identity_basis_; // identities_ * joints_ * 3
    std::vector<double> expression_basis_;     // expressions_ * vertices_ * 3
    std::vector<double> weights_;              // joints_ * vertices_
    std::vector<double> pose_regressor_;       // (joints_*9) * (vertices_*3), or empty
    std::vector<int32_t> triangles_;           // faces_ * 3
    std::vector<std::vector<float>> groups_;   // group_names_.size() * vertices_
};

}  // namespace gnm
