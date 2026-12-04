// VRM Animation (.vrma): the humanoid bone set of VRM 1.0, animated from the take's joints.
//
// A VRMA is a glTF whose nodes are the humanoid bones, with the `VRMC_vrm_animation` extension
// saying which node is which bone. A consumer retargets those node rotations onto an avatar, so
// what the file has to get right is the *set* of bones, their tree, and that every rotation is
// the take's own local rotation for that joint.
//
// The table below is the bridge between two fixed orders: SMPL-H's 52 joints (the body's 22 in
// kinematic order, then the left hand's 15, then the right hand's) and VRM 1.0's humanoid tree.
// Names come from `rig_map::kBodyNames` + `kFingerNames`; the VRM spellings follow
// `io_scene_vrm`'s `human_bone_mapper`.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "glb.h"

namespace vrma {

struct Input {
    int frames = 0;
    double fps = 30.0;
    // Frames x 52, local rotations as unit quaternions (x, y, z, w), SMPL-H joint order.
    const std::vector<float>* rotations = nullptr;
    // Frames x 3, the pelvis translation.
    const std::vector<float>* hips = nullptr;
    // 52 x 3, the rest joint positions (one frame of the take's rest pose); optional. The node
    // translations are the parent-to-child offsets from it, so the file stands up in a viewer
    // that does not retarget. Without it every node sits at the origin.
    const std::vector<float>* rest = nullptr;
};

// Builds the document: one node per VRM humanoid bone, a rotation channel for each and a
// translation channel for the hips, plus the extension. Refuses a take with no frames or no
// rotations.
bool document(const Input& input, glb::Document& out, std::string& error);

}  // namespace vrma
