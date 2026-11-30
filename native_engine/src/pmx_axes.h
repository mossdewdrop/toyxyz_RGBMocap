// MMD's bone rest frames, derived from the PMX itself.
//
// A VMD key is a rotation in the bone's own rest frame, so an exporter that writes world-frame
// deltas collapses any model whose bones do not all point along one axis. MMD derives a bone's
// frame from the file: Y runs along the bone (its fixed axis when it has one, otherwise towards
// its tail), Z is "up", and the local-axis flags override X and Z. `mmd_tools` builds the same
// frames in Blender, and the checks compare this derivation against them bone by bone.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "pmx.h"

namespace pmx {

// One rotation per bone, in model (armature) space, row-major like the rest of the tree.
std::vector<std::array<double, 9>> rest_frames(const Model& model, std::string& error);

}  // namespace pmx
