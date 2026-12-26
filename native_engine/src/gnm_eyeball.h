// Eyeball-eyelid contact / intersection anatomical terms, mirroring
// gnm/prediction/fitter/losses/eyeball_collision.py. Both terms use the same
// eyeball surface model built from four marker vertices per eye (a sclera
// diameter pair, the corneal apex and a limbus point); the eyelid check
// vertices come from the fitter vertex groups eyelid_shrinkwrap (contact,
// offset -0.2 mm) and eyelid_keepabove (intersection, offset +1 mm), each
// restricted to its side ('left' / 'right' groups). Loss = weight *
// mean(squared error), weights 1e5 as in build_face_loss.
//
// Gradients: analytic for the lid (check) vertices; the 8 marker vertices are
// differentiated numerically over the small scalar surface model.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gnm {

class Model;

class EyeballCollision {
public:
    bool load(const Model& model, const std::string& vertex_groups_dir,
              double contact_weight = 1e5, double intersection_weight = 1e5);
    bool ready() const { return ready_; }
    const std::vector<int32_t>& subset() const { return subset_; }

    // Adds the gradient into `grad` (subset().size() * 3, pre-zeroed).
    // Returns the weighted contact + intersection loss.
    double evaluate(const std::vector<double>& positions, std::vector<double>* grad) const;

private:
    struct Eye {
        int sclera0 = -1, sclera1 = -1, apex = -1, limbus = -1;  // subset-local
        std::vector<int> contact;        // subset-local check indices
        std::vector<int> intersection;
    };
    Eye eyes_[2];
    std::vector<int32_t> subset_;
    double contact_weight_ = 1e5;
    double intersection_weight_ = 1e5;
    bool ready_ = false;
};

}  // namespace gnm
