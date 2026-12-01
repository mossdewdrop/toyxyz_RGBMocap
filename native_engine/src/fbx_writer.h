// Binary FBX 7.4 writer for one retargeted take.
//
// No SDK is involved: the file is the node record format, written by hand, with
// the two array kinds (key times, key values) deflated. The skeleton carries the
// registered rest pose in its node defaults and a bind-pose table; only the hips
// animate translation, the other bones rotate.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace fbx_writer {

// Everything the file needs, in the shapes the reference writer takes them.
//
// `frames` holds one 4x4 world transform per frame and joint, row-major: the
// rotation part is the joint's world frame, the translation is its position.
// An optional camera written beside the skeleton: the view the motion was filmed with, so an
// importer gets the shot rather than an empty viewport. `frames` holds one camera-to-world 4x4
// per frame, row-major, already in the file's scene space (Y-up, and the camera's own -Z
// forward with +Y up, which is FBX's convention).
struct Camera {
    bool present = false;
    bool animated = false;
    int count = 0;
    std::vector<double> frames;                 // count * 16
    double focal_mm = 35.0;                     // horizontal focal length
    double film_mm = 36.0;                      // horizontal film width
};

struct Take {
    std::vector<std::string> names;             // 52 bone names, names[0] == "Hips"
    std::vector<int> parents;                   // 52, parents[0] == -1
    std::vector<std::array<double, 3>> rest;    // 52 world bind positions
    std::vector<double> rest_frames;            // 52 * 9, parent-space rest basis, row-major
    std::vector<double> display;                // 52 * 9, display basis, row-major
    std::vector<std::array<double, 3>> tip;     // 52 leaf tips in the display frames
    std::vector<double> frames;                 // count * 52 * 16
    // Joints whose translation *animates* rather than holding a rigid offset — the face's
    // expression bones, which are points rather than joints. Empty keeps the old contract
    // (only the root translates); a 1 marks a joint that gets its own `Lcl Translation`
    // curve, and whose offset invariant is therefore not enforced.
    std::vector<uint8_t> translate;
    int count = 0;
    double fps = 30.0;
    std::array<double, 16> transform{{1.0, 0.0, 0.0, 0.0,
                                      0.0, 1.0, 0.0, 0.0,
                                      0.0, 0.0, 1.0, 0.0,
                                      0.0, 0.0, 0.0, 1.0}};
    bool prepend_tpose = false;
    std::string rig_name = "SourceAnimation";
    Camera camera;
};

// Writes `path`; returns false with the reason when the take is inconsistent
// (wrong shapes, non-finite motion, or a bone that does not hold its offset).
bool write(const std::string& path, const Take& take, std::string& error);
// Euler angles (X, Y, Z, degrees) of a 3x3 rotation, matching the reference's
// `Rotation.from_matrix(m).as_euler('xyz', degrees=True)`.
void euler_degrees(const double* matrix, double* angles);

// Picks the equivalent Euler triple nearest to the previous frame, unwrapping
// by whole turns. Works in radians, like the reference helper it mirrors.
void continuous_angles(std::vector<std::array<double, 3>>& angles);

}  // namespace fbx_writer
