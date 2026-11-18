// BVH writing.
//
// The format is plain text: a joint hierarchy with fixed offsets, then one row of
// channel values per frame. The rig and retarget stages decide what those values
// are; this only lays them out.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace bvh {

// Channel order the exporter writes for every joint.
enum Channels {
    kTranslationFirst = 0,  // "Xposition Yposition Zposition Zrotation Xrotation Yrotation"
};

// Knee and elbow hinges: upper, middle and end joints plus the axis they turn on.
struct Hinge {
    int upper = 0;
    int middle = 0;
    int end = 0;
    std::array<double, 3> axis{0.0, 1.0, 0.0};
};

const std::vector<Hinge>& hinges();

struct Joint {
    std::string name;
    int parent = -1;
    double offset[3] = {0.0, 0.0, 0.0};
    bool root = false;      // only the root carries translation channels
    bool end_site = false;  // leaf marker, no channels of its own
    // Rotation channels in BVH text order; importers read them left to right.
    std::string rotation_channels = "Zrotation Xrotation Yrotation";
    // A joint with channels may still terminate with an End Site marker, which is
    // how the Mixamo exporter closes every leaf.
    bool has_end_site = false;
    double end_site_offset[3] = {0.0, 0.0, 0.0};
};

struct Skeleton {
    std::vector<Joint> joints;  // depth first: every parent precedes its children
};

struct Animation {
    int frames = 0;
    double frame_time = 1.0 / 30.0;
    // Per frame, for each animated joint in skeleton order: the root carries
    // translation and rotation (six values), every other joint rotation only
    // (three). Rotations are degrees in the order the joint's channels declare.
    std::vector<double> values;
};

// Writes the hierarchy and the animation. `values` holds
// frames * (6 for the root + 3 for every other animated joint).
bool write(const std::string& path, const Skeleton& skeleton, const Animation& animation,
           std::string& error);

}  // namespace bvh
