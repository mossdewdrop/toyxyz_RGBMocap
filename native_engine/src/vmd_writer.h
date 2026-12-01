// VMD ("Vocaloid Motion Data") bone animation writer.
//
// The container only: a fixed 30-byte signature, a 20-byte model name, a bone-frame
// block, a morph block, two empty blocks (camera, light), an empty self-shadow block,
// and the IK on/off block. Every name in the file is CP932 (Shift-JIS), not the UTF-16
// a PMX model stores; a name the codec cannot represent, or one longer than its
// fixed field, is refused rather than truncated or '?'-substituted.
//
// What this writer does *not* decide is whether the motion is right for MMD: grants
// and the root-cancellation bone are the exporter's responsibility, because they
// change which bones may be keyed at all.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vmd {

struct BoneFrame {
    std::string name;              // PMX local bone name, encoded to CP932 on write
    uint32_t frame = 0;            // 30 Hz frame number
    double position[3] = {0.0, 0.0, 0.0};   // offset from the rest position, MMD units
    double rotation[4] = {0.0, 0.0, 0.0, 1.0};  // (x, y, z, w), unit
};

// One expression key. The name is a PMX *morph* name — a bone name here would be
// silently ignored by MMD, which is why the caller maps channels to morphs the model
// actually has rather than inventing names.
struct MorphFrame {
    std::string name;              // PMX local morph name, CP932 on write (15-byte field)
    uint32_t frame = 0;
    double weight = 0.0;           // 0..1
};

struct IkState {
    std::string name;              // IK bone name, CP932 on write (20-byte field)
    bool enabled = false;
};

struct IkFrame {
    uint32_t frame = 0;
    bool visible = true;
    std::vector<IkState> states;
};

// One camera key: where the operator's viewpoint is at that frame. MMD reads these as a
// left-handed, Y-up camera looking along +Z, with the rotation in radians and the field of
// view in degrees; `distance` is how far the viewpoint sits from the pivot it orbits.
struct CameraFrame {
    uint32_t frame = 0;
    double distance = 20.0;        // eye-to-target distance, MMD units
    double eye[3] = {0.0, 0.0, 0.0};        // viewpoint position, MMD units
    double rotation[3] = {0.0, 0.0, 0.0};   // euler, radians, MMD's own order
    double fov = 30.0;             // vertical field of view, degrees
    bool perspective = true;
};

struct File {
    std::string model_name;        // CP932, at most 20 bytes (the header field)
    std::vector<BoneFrame> bone_frames;
    std::vector<MorphFrame> morph_frames;
    std::vector<CameraFrame> camera_frames;
    std::vector<IkFrame> ik_frames;
};

// Writes `path`. Returns false with a reason for a name that CP932 cannot encode,
// a bone name over 15 bytes, an IK name over 20 bytes, or a non-finite / non-unit
// value; nothing is written half-way.
bool write(const std::string& path, const File& file, std::string& error);

// The 64-byte interpolation block this writer uses: the constant "linear" default
// every VMD author writes (control points 20/20/20/107 repeated for X, Y, Z, R).
extern const unsigned char kLinearInterpolation[64];

}  // namespace vmd
