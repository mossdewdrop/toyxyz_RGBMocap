#include "motion_correction.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "AnimProcessing/RGBMoCapAnatomical.h"
#include "AnimProcessing/Utility.h"
#include "Math/Quaternion.h"
#include "Math/Transform.h"
#include "Math/Vector.h"

namespace motion_correction {
namespace {

// `RGBMoCap::SolveLegs` is written against pybind's array accessors; this view
// gives it the same at()/mutable_at() façade over plain float storage.
class Flat {
public:
    explicit Flat(float* data) : data_(data) {}
    float at(size_t index) const { return data_[index]; }
    float& mutable_at(size_t index) { return data_[index]; }

private:
    float* data_;
};

void set_transforms(std::vector<std::vector<Math::Transform>>& poses,
                    const std::vector<Math::Transform>& base, const float* roots,
                    const float* rotations, int frames, int joints) {
    for (int frame = 0; frame < frames; ++frame) {
        poses[static_cast<size_t>(frame)] = base;
        poses[static_cast<size_t>(frame)][0].SetTranslation(
            Math::Vector(roots[frame * 3], roots[frame * 3 + 1], roots[frame * 3 + 2]));
        for (int joint = 0; joint < joints; ++joint) {
            const size_t slot = (static_cast<size_t>(frame) * static_cast<size_t>(joints) +
                                 static_cast<size_t>(joint)) *
                                4;
            // Public rotation storage is w, x, y, z; Math::Quaternion takes x, y, z, w.
            Math::Quaternion rotation(rotations[slot + 1], rotations[slot + 2], rotations[slot + 3],
                                      rotations[slot]);
            rotation.Normalize();
            poses[static_cast<size_t>(frame)][static_cast<size_t>(joint)].SetRotation(rotation);
        }
    }
}

}  // namespace

bool solve(Request& request, Result& result, std::string& error) {
    error.clear();
    result = Result{};
    const int frames = request.frames;
    const int joints = static_cast<int>(request.parents.size());
    if (frames < 2 || joints <= 0 || static_cast<int>(request.reference.size()) != joints ||
        static_cast<int>(request.rotations.size()) != frames * joints * 4 ||
        static_cast<int>(request.roots.size()) != frames * 3 ||
        static_cast<int>(request.targets.size()) != frames * 6 ||
        static_cast<int>(request.contacts.size()) != frames * 4) {
        error = "motion correction: inconsistent input sizes";
        return false;
    }
    try {
        std::vector<Math::Transform> default_pose(static_cast<size_t>(joints));
        std::vector<RGBMoCap::V> offsets;
        offsets.reserve(static_cast<size_t>(joints));
        for (int joint = 0; joint < joints; ++joint) {
            const std::array<double, 3>& offset = request.reference[static_cast<size_t>(joint)];
            default_pose[static_cast<size_t>(joint)].SetTranslation(
                Math::Vector(static_cast<float>(offset[0]), static_cast<float>(offset[1]),
                             static_cast<float>(offset[2])));
            default_pose[static_cast<size_t>(joint)].SetRotation(
                Math::Quaternion(0.0f, 0.0f, 0.0f, 1.0f));
            offsets.emplace_back(offset[0], offset[1], offset[2]);
        }
        std::vector<std::vector<Math::Transform>> poses(static_cast<size_t>(frames), default_pose);
        set_transforms(poses, default_pose, request.roots.data(), request.rotations.data(), frames,
                       joints);
        // The target pose is the source itself: this stage moves the pose, it does
        // not blend towards a second animation.
        std::vector<std::vector<Math::Transform>> wanted(poses);
        const std::vector<float> mask(static_cast<size_t>(frames), 0.0f);
        // Hand and foot pins exist in the upstream glue but carry no contact here,
        // so the trajectory pass only smooths the root.
        std::vector<Animation::ContactInfo> pins(4);
        pins[0].jointIndex = request.left_hand;
        pins[0].hintOffset = Math::Vector(0.0f, 0.0f, -0.1f);
        pins[1].jointIndex = request.right_hand;
        pins[1].hintOffset = Math::Vector(0.0f, 0.0f, -0.1f);
        pins[2].jointIndex = request.left_foot;
        pins[2].hintOffset = Math::Vector(0.0f, 0.0f, 0.1f);
        pins[3].jointIndex = request.right_foot;
        pins[3].hintOffset = Math::Vector(0.0f, 0.0f, 0.1f);
        for (Animation::ContactInfo& pin : pins)
            pin.contactMask.assign(static_cast<size_t>(frames), 0.0f);
        Animation::CorrectMotion(poses, wanted, mask, mask, std::vector<Animation::ContactInfo>{},
                                 pins, request.parents, default_pose,
                                 static_cast<float>(request.contact_threshold),
                                 static_cast<float>(request.root_margin), false);
        for (int frame = 0; frame < frames; ++frame) {
            const Math::Vector& translation = poses[static_cast<size_t>(frame)][0].GetTranslation();
            request.roots[static_cast<size_t>(frame) * 3 + 0] = translation.GetX();
            request.roots[static_cast<size_t>(frame) * 3 + 1] = translation.GetY();
            request.roots[static_cast<size_t>(frame) * 3 + 2] = translation.GetZ();
        }
        // The anatomical solve reads the untouched source rotations and rewrites
        // only the hip, knee and ankle of each corrected leg.
        const std::vector<float> source = request.rotations;
        const std::array<RGBMoCap::V, 2> axes{
            RGBMoCap::V(request.axes[0], request.axes[1], request.axes[2]),
            RGBMoCap::V(request.axes[3], request.axes[4], request.axes[5])};
        Flat bones(request.rotations.data());
        Flat roots(request.roots.data());
        Flat targets(request.targets.data());
        Flat contacts(request.contacts.data());
        const RGBMoCap::Metrics metrics =
            RGBMoCap::SolveLegs(bones, roots, source, targets, contacts, request.parents, offsets,
                                axes, request.left_foot, request.right_foot,
                                static_cast<size_t>(frames), request.contact_threshold);
        result.max_delta = metrics.max_delta;
        result.max_flex = metrics.max_flex;
    } catch (const std::exception& failure) {
        error = std::string("motion correction: ") + failure.what();
        return false;
    }
    return true;
}

}  // namespace motion_correction
