// Sticky-lips anatomical term, mirroring gnm/prediction/fitter/losses/
// sticky_lips.py: penalises small unnatural gaps between the upper and lower
// lip grids (5 x 19 vertices each) using closest-point correspondences and
// point-to-plane distances to angle-weighted vertex normals.
//
// The correspondences (and the vertex normals) are treated as constants for
// the gradient, as the reference stops the gradient through the correspondence
// search; the vertex-normal derivative is dropped here (the term's weight is
// 1e-3, so the bias is small).
#pragma once

#include <cstdint>
#include <vector>

namespace gnm {

class Model;

class StickyLips {
public:
    static constexpr int kGridHeight = 5;
    static constexpr int kGridWidth = 19;
    static constexpr int kGridPoints = kGridHeight * kGridWidth;

    bool load(const Model& model);
    bool ready() const { return ready_; }

    // Subset vertices (global model indices, sorted) and the incident triangles
    // in subset-local indices (3 per triangle).
    const std::vector<int32_t>& subset() const { return subset_; }
    const std::vector<int32_t>& triangle_indices() const { return triangles_; }

    // `positions` is subset().size() * 3 posed world positions (row-major).
    // Returns the weighted loss (weight * mean of the 38 penalties); when
    // `grad` is given, adds dLoss/d(position) into it (subset().size() * 3,
    // pre-zeroed by the caller).
    double evaluate(const std::vector<double>& positions, double weight, double gap_size,
                    std::vector<double>* grad) const;

    // Global model vertex of grid entry `index` (row-major 5 x 19).
    int32_t upper_vertex(int index) const { return upper_global_[index]; }
    int32_t lower_vertex(int index) const { return lower_global_[index]; }

private:
    bool ready_ = false;
    std::vector<int32_t> upper_global_, lower_global_;   // kGridPoints each
    std::vector<int32_t> subset_;                         // sorted global indices
    std::vector<int32_t> triangles_;                      // local indices, 3 * T
    std::vector<int32_t> upper_local_, lower_local_;      // local index per grid point
};

}  // namespace gnm
