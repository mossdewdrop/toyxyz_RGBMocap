// BVH export: pose-preserving reference frames plus the channel values.
//
// The retarget stage works in the fitted rig's own frames. Before writing, every
// bone is moved into a constant reference frame with zero roll, so an importer
// rebuilds the standard Mixamo bind skeleton while the animated pose is unchanged.
// Nothing here re-solves the motion; it is a constant change of basis followed by
// an Euler decomposition.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "mixamo.h"

namespace export_bvh {

// Zero-roll +Y bone frame in the BVH's own coordinate system. Blender creates BVH
// edit bones before applying the import axis conversion, so a shortest-arc
// rotation from +Y reproduces that reference frame; building a frame from the
// animated direction instead would discard the committed bone roll.
// `delta` must be non-zero.
void reference_frame(const std::array<double, 3>& delta, double* matrix);

// The export skeleton: `rig` holds the changed rest offsets and leaf tips,
// `basis` the per-joint change of basis (52 * 9, row-major) and `origin` the
// amount every rest position was shifted by.
struct Binding {
    mixamo::Rig rig;
    std::vector<double> basis;
    std::array<double, 3> origin{0.0, 0.0, 0.0};
};

// Builds the binding for a source-animation rig (version 17): the fitter's
// straight-limb alignment is undone and roll is transported through one constant
// per-segment basis. `alignment` holds the 22 limb frames the fit produced.
bool bind_pose(const mixamo::Rig& rig, const std::vector<double>& alignment, Binding& out,
               std::string& error);

// Euler angles (Z, X, Y) in degrees for every frame and joint, after the change of
// basis. `hinges` reports the joints the importer must drive on a single channel.
void channel_angles(const Binding& binding, const std::vector<double>& local, int frames,
                    std::vector<double>& angles, std::vector<bool>& hinges);

// Writes the per-joint Euler-order variant the live export stage uses. Every
// joint gets the XYZ permutation with the best singularity margin, scored on both
// the local rotation and the bone-basis pose; wrists (joints 20 and 21) are
// scored by interpolation quality instead. Keyed matrices stay exact.
bool write_per_joint(const std::string& path, const mixamo::Rig& rig,
                     const std::vector<double>& alignment, const std::vector<double>& roots,
                     const std::vector<double>& local, int frames, double fps,
                     std::string& error);

// Writes the whole file: binding, change of basis, angles and channel values.
bool write(const std::string& path, const mixamo::Rig& rig, const std::vector<double>& alignment,
           const std::vector<double>& roots, const std::vector<double>& local, int frames,
           double fps, std::string& error);

}  // namespace export_bvh
