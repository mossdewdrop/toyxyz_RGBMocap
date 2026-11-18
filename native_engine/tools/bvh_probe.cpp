// Writes a small deterministic BVH so the writer can be checked from outside.
//
// usage: bvh_probe <out.bvh>
//
// The skeleton and the motion follow a fixed formula the checker reproduces:
// joint j on frame f rotates (3j + f, 5j + 2f, 7j + 3f) degrees and the root
// translates (f, 2f, 3f).
#include <cstdio>
#include <string>

#include "../src/bvh.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: bvh_probe <out.bvh>\n");
        return 2;
    }
    bvh::Skeleton skeleton;
    bvh::Joint hips;
    hips.name = "Hips";
    hips.root = true;
    skeleton.joints.push_back(hips);
    bvh::Joint spine;
    spine.name = "Spine";
    spine.parent = 0;
    spine.offset[1] = 10.0;
    skeleton.joints.push_back(spine);
    bvh::Joint leg;
    leg.name = "LeftUpLeg";
    leg.parent = 0;
    leg.offset[0] = 5.0;
    leg.offset[1] = -2.0;
    skeleton.joints.push_back(leg);
    // A hinge joint writes its X channel last so importers do not hit the
    // singularity at 90 degrees.
    bvh::Joint knee;
    knee.name = "LeftLeg";
    knee.parent = 2;
    knee.offset[1] = -20.0;
    knee.rotation_channels = "Zrotation Yrotation Xrotation";
    skeleton.joints.push_back(knee);
    bvh::Joint toe;
    toe.name = "LeftFootEnd";
    toe.parent = 3;  // the knee that was just added
    toe.offset[1] = -8.0;
    toe.end_site = true;
    toe.root = false;
    skeleton.joints.push_back(toe);

    bvh::Animation animation;
    animation.frames = 3;
    animation.frame_time = 1.0 / 30.0;
    size_t channels = 0;
    for (const bvh::Joint& joint : skeleton.joints) {
        if (joint.end_site) continue;
        channels += joint.root ? 6 : 3;
    }
    animation.values.assign(static_cast<size_t>(animation.frames) * channels, 0.0);
    for (int frame = 0; frame < animation.frames; ++frame) {
        size_t offset = static_cast<size_t>(frame) * channels;
        for (size_t joint = 0; joint < skeleton.joints.size(); ++joint) {
            const bvh::Joint& entry = skeleton.joints[joint];
            if (entry.end_site) continue;
            double* row = animation.values.data() + offset;
            if (entry.root) {
                row[0] = frame;
                row[1] = 2.0 * frame;
                row[2] = 3.0 * frame;
                row += 3;
            }
            row[0] = 3.0 * static_cast<double>(joint) + frame;
            row[1] = 5.0 * static_cast<double>(joint) + 2.0 * frame;
            row[2] = 7.0 * static_cast<double>(joint) + 3.0 * frame;
            offset += entry.root ? 6 : 3;
        }
    }
    std::string error;
    if (!bvh::write(argv[1], skeleton, animation, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("joints=%d frames=%d\n", static_cast<int>(skeleton.joints.size()),
                animation.frames);
    return 0;
}
