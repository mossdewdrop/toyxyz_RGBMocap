// FLAME head model in C++: the linear model, the eyelid correction and the
// MediaPipe landmark sampling, mirroring SMIRK's src/FLAME (FLAME.forward and
// lbs.py) so results can be compared element-wise.
//
// The skinning maths is the body model's: a `.npz` written by
// `tools/flame_to_npz.py` holds v_template, shapedirs, posedirs, weights,
// J_regressor and kintree_table in exactly the layout `smpl::Model` reads, so the
// base surface is skinned there. This class adds the FLAME-only pieces — the
// eyelid blend directions, the triangle list and the barycentric landmark
// embedding — and takes the coefficients from the caller. Keeping the model data
// and the coefficients outside means the FLAME version becomes a swappable asset
// instead of something baked into an exported graph.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "smpl.h"

namespace flame {

class Model {
public:
    bool load(const std::string& path, std::string& error);

    int vertex_count() const { return vertices_; }
    int joint_count() const { return joints_; }      // 5 for FLAME
    int shape_count() const { return shapes_; }      // 300 shape + N expression
    int landmark_count() const { return landmarks_; }
    int face_count() const { return faces_; }
    // Row-major face triangle list, face_count() * 3 vertex indices.
    const std::vector<int64_t>& face_indices() const { return faces_flat_; }

    // All arrays are frame-major float32, the form the coefficient `.npz` holds.
    //   betas    frames * shape_count()   (300 shape + N expression coefficients)
    //   pose     frames * joints * 3      axis-angle radians, [global, neck, jaw, eye, eye]
    //   trans    frames * 3 or null
    //   eyelid   frames * 2 or null       [left, right] in 0..1
    // Writes vertices (frames * vertex_count * 3) and landmarks
    // (frames * landmark_count * 3). Returns false only on a bad argument.
    bool forward(const float* betas, const float* pose, const float* trans, const float* eyelid,
                 int frames, std::vector<float>& vertices, std::vector<float>& landmarks,
                 std::string& error) const;

private:
    smpl::Model body_;
    int vertices_ = 0, joints_ = 0, shapes_ = 0, landmarks_ = 0, faces_ = 0;
    std::vector<double> l_eyelid_;    // V * 3, added for the left lid amount
    std::vector<double> r_eyelid_;    // V * 3, added for the right lid amount
    std::vector<int64_t> faces_flat_; // F * 3
    std::vector<int64_t> lmk_face_;   // L, one triangle per landmark
    std::vector<double> lmk_bary_;    // L * 3, barycentric weights in that triangle
};

}  // namespace flame
