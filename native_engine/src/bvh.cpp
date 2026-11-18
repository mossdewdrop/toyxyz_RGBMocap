#include "bvh.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

namespace bvh {
namespace {

void write_joint(std::string& out, const Skeleton& skeleton, int index, int depth) {
    const Joint& joint = skeleton.joints[static_cast<size_t>(index)];
    const std::string indent(static_cast<size_t>(depth * 2), ' ');
    char numbers[256];
    std::snprintf(numbers, sizeof(numbers), "%.9f %.9f %.9f", joint.offset[0], joint.offset[1],
                  joint.offset[2]);
    if (joint.end_site) {
        out += indent + "End Site\n";
    } else {
        out += indent + (joint.root ? "ROOT " : "JOINT ") + joint.name + "\n";
    }
    out += indent + "{\n";
    if (joint.end_site) {
        out += indent + "  OFFSET " + numbers + "\n";
        out += indent + "}\n";
        return;
    }
    out += indent + "  OFFSET " + numbers + "\n";
    const std::string& order = joint.rotation_channels;
    if (joint.root) {
        out += indent + "  CHANNELS 6 Xposition Yposition Zposition " + order + "\n";
    } else {
        out += indent + "  CHANNELS 3 " + order + "\n";
    }
    for (size_t child = 0; child < skeleton.joints.size(); ++child)
        if (skeleton.joints[child].parent == index)
            write_joint(out, skeleton, static_cast<int>(child), depth + 1);
    if (joint.has_end_site) {
        std::snprintf(numbers, sizeof(numbers), "%.9f %.9f %.9f", joint.end_site_offset[0],
                      joint.end_site_offset[1], joint.end_site_offset[2]);
        out += indent + "  End Site\n";
        out += indent + "  {\n";
        out += indent + "    OFFSET " + numbers + "\n";
        out += indent + "  }\n";
    }
    out += indent + "}\n";
}

}  // namespace

const std::vector<Hinge>& hinges() {
    static const std::vector<Hinge> entries{{{1, 4, 7, {1.0, 0.0, 0.0}},
                                             {2, 5, 8, {1.0, 0.0, 0.0}},
                                             {16, 18, 20, {0.0, -1.0, 0.0}},
                                             {17, 19, 21, {0.0, 1.0, 0.0}}}};
    return entries;
}

bool write(const std::string& path, const Skeleton& skeleton, const Animation& animation,
           std::string& error) {
    if (skeleton.joints.empty()) {
        error = "the skeleton has no joints";
        return false;
    }
    // End sites are markers with no channels; every other joint carries six for
    // the root and three elsewhere.
    size_t channels = 0;
    for (const Joint& joint : skeleton.joints) {
        if (joint.end_site) continue;
        channels += joint.root ? 6 : 3;
    }
    if (animation.values.size() != static_cast<size_t>(animation.frames) * channels) {
        error = "animation values do not match frames and declared channels";
        return false;
    }
    std::string out = "HIERARCHY\n";
    int roots = 0;
    for (size_t index = 0; index < skeleton.joints.size(); ++index) {
        if (skeleton.joints[index].parent < 0) {
            write_joint(out, skeleton, static_cast<int>(index), 0);
            ++roots;
        }
    }
    if (roots != 1) {
        error = "a BVH file needs exactly one root joint";
        return false;
    }
    char header[160];
    std::snprintf(header, sizeof(header), "MOTION\nFrames: %d\nFrame Time: %.10f\n", animation.frames,
                  animation.frame_time);
    out += header;
    char value[64];
    for (int frame = 0; frame < animation.frames; ++frame) {
        for (size_t channel = 0; channel < channels; ++channel) {
            const double number =
                animation.values[static_cast<size_t>(frame) * channels + channel];
            std::snprintf(value, sizeof(value), channel == 0 ? "%.9f" : " %.9f", number);
            out += value;
        }
        out += "\n";
    }
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot write " + path;
        return false;
    }
    stream << out;
    if (!stream.good()) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

}  // namespace bvh
