// Teeth / tongue convex-hull intersection terms, mirroring
// gnm/prediction/fitter/losses/convex_hull.py with the configuration from
// face_losses.build_face_loss: the upper and lower teeth-and-gums hulls tested
// against 192 furthest-point-sampled mouth-region vertices (weight 1e8), and
// the tongue tip / middle / back hulls tested against 400 sampled vertices
// (weight 1e5). Padding 2 mm (skin thickness). Signed distance to a deformed
// hull is the max over its triangle planes of n·q - max_u(n·h_u); the loss is
// weight * mean(min(sd - padding, 0)^2) per test, summed over the tests.
//
// Gradients (lit with the reference's stop-gradient selection): analytic for
// the query vertices, the winning hull support vertex and the triangle
// vertices that build the plane normal.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gnm {

class Model;

class ConvexHullIntersection {
public:
    bool load(const Model& model, const std::string& vertex_groups_dir);
    bool ready() const { return ready_; }
    const std::vector<int32_t>& subset() const { return subset_; }

    // Adds the gradient into `grad` (subset().size() * 3, pre-zeroed).
    // Returns the weighted total loss.
    double evaluate(const std::vector<double>& positions, std::vector<double>* grad) const;

private:
    struct Test {
        std::vector<int> triangles;  // T * 3, subset-local
        std::vector<int> hull;       // U, subset-local
        std::vector<int> query;      // Q, subset-local
        double weight = 0.0;
        double padding = 0.002;
    };
    std::vector<Test> tests_;
    std::vector<int32_t> subset_;
    bool ready_ = false;
};

}  // namespace gnm
