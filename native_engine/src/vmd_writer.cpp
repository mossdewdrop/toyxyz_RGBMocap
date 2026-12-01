#include "vmd_writer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "sjis.h"

namespace vmd {

const unsigned char kLinearInterpolation[64] = {
    20, 20, 20, 20, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107,
    20, 20, 20, 20, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107,
    20, 20, 20, 20, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107,
    20, 20, 20, 20, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107,
};

namespace {

// Camera keys interpolate six parameters — X, Y, Z, rotation, distance and field of view —
// four control-point bytes each. These are the linear values MMD writes for an unshaped key.
const unsigned char kLinearCameraInterpolation[24] = {
    20, 20, 107, 107, 20, 20, 107, 107, 20, 20, 107, 107,
    20, 20, 107, 107, 20, 20, 107, 107, 20, 20, 107, 107,
};

constexpr size_t kBoneNameBytes = 15;
constexpr size_t kIkNameBytes = 20;
constexpr size_t kModelNameBytes = 20;

class Bytes {
public:
    void u8(unsigned value) { data_.push_back(static_cast<char>(value & 0xFF)); }
    void u32(uint32_t value) {
        for (int byte = 0; byte < 4; ++byte)
            u8(static_cast<unsigned>((value >> (8 * byte)) & 0xFF));
    }
    void f32(float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        u32(bits);
    }
    void raw(const std::string& text) { data_.append(text); }
    void zeros(size_t count) { data_.append(count, '\0'); }
    const std::string& data() const { return data_; }

private:
    std::string data_;
};

bool finite3(const double value[3]) {
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

}  // namespace

bool write(const std::string& path, const File& file, std::string& error) {
    Bytes out;
    // Signature: 25 characters padded with NUL to the fixed 30-byte field.
    const std::string signature = "Vocaloid Motion Data 0002";
    out.raw(signature);
    out.zeros(30 - signature.size());

    std::string model;
    if (!cp932::encode(file.model_name, model, error)) {
        error = "model name: " + error;
        return false;
    }
    if (model.size() > kModelNameBytes) model = cp932::truncate(model, kModelNameBytes);
    out.raw(model);
    out.zeros(kModelNameBytes - model.size());

    // Bone frames: header count, then name[15] | frame | position | quaternion |
    // 64 bytes of interpolation.
    out.u32(static_cast<uint32_t>(file.bone_frames.size()));
    for (const BoneFrame& frame : file.bone_frames) {
        std::string name;
        if (!cp932::encode(frame.name, name, error)) {
            error = "bone '" + frame.name + "': " + error;
            return false;
        }
        if (name.size() > kBoneNameBytes) {
            error = "bone '" + frame.name + "' encodes to " + std::to_string(name.size()) +
                    " CP932 bytes; the VMD field holds " + std::to_string(kBoneNameBytes);
            return false;
        }
        if (!finite3(frame.position) || !std::isfinite(frame.rotation[0]) ||
            !std::isfinite(frame.rotation[1]) || !std::isfinite(frame.rotation[2]) ||
            !std::isfinite(frame.rotation[3])) {
            error = "bone '" + frame.name + "' has a non-finite value at frame " +
                    std::to_string(frame.frame);
            return false;
        }
        const double norm = std::sqrt(frame.rotation[0] * frame.rotation[0] +
                                      frame.rotation[1] * frame.rotation[1] +
                                      frame.rotation[2] * frame.rotation[2] +
                                      frame.rotation[3] * frame.rotation[3]);
        if (std::fabs(norm - 1.0) > 1e-4) {
            error = "bone '" + frame.name + "' has a non-unit quaternion (" +
                    std::to_string(norm) + ") at frame " + std::to_string(frame.frame);
            return false;
        }
        out.raw(name);
        out.zeros(kBoneNameBytes - name.size());
        out.u32(frame.frame);
        out.f32(static_cast<float>(frame.position[0]));
        out.f32(static_cast<float>(frame.position[1]));
        out.f32(static_cast<float>(frame.position[2]));
        out.f32(static_cast<float>(frame.rotation[0]));
        out.f32(static_cast<float>(frame.rotation[1]));
        out.f32(static_cast<float>(frame.rotation[2]));
        out.f32(static_cast<float>(frame.rotation[3]));
        out.raw(std::string(reinterpret_cast<const char*>(kLinearInterpolation), 64));
    }

    // Morph keys: name[15] | frame | weight. Weights outside 0..1 are refused rather than
    // clamped: a channel that went wrong should stop the export, not animate oddly.
    out.u32(static_cast<uint32_t>(file.morph_frames.size()));
    for (const MorphFrame& key : file.morph_frames) {
        std::string name;
        if (!cp932::encode(key.name, name, error)) {
            error = "morph '" + key.name + "': " + error;
            return false;
        }
        if (name.size() > kBoneNameBytes) {
            error = "morph '" + key.name + "' encodes to " + std::to_string(name.size()) +
                    " CP932 bytes; the VMD field holds " + std::to_string(kBoneNameBytes);
            return false;
        }
        if (!(key.weight >= 0.0 && key.weight <= 1.0)) {
            error = "morph '" + key.name + "' has a weight of " + std::to_string(key.weight) +
                    " at frame " + std::to_string(key.frame) + ", outside 0..1";
            return false;
        }
        out.raw(name);
        out.zeros(kBoneNameBytes - name.size());
        out.u32(key.frame);
        out.f32(static_cast<float>(key.weight));
    }

    // Camera keys: frame | distance | position[3] | rotation[3] | 24-byte interpolation | fov |
    // perspective. `position` is the point the camera looks at — MMD puts the eye at
    // position + distance * forward — and the field of view is whole degrees.
    out.u32(static_cast<uint32_t>(file.camera_frames.size()));
    for (const CameraFrame& key : file.camera_frames) {
        for (const double value : {key.distance, key.eye[0], key.eye[1], key.eye[2],
                                   key.rotation[0], key.rotation[1], key.rotation[2], key.fov}) {
            if (!std::isfinite(value)) {
                error = "camera key at frame " + std::to_string(key.frame) + " is not finite";
                return false;
            }
        }
        out.u32(key.frame);
        out.f32(static_cast<float>(key.distance));
        for (const double value : key.eye) out.f32(static_cast<float>(value));
        for (const double value : key.rotation) out.f32(static_cast<float>(value));
        out.raw(std::string(reinterpret_cast<const char*>(kLinearCameraInterpolation), 24));
        out.u32(static_cast<uint32_t>(std::lround(key.fov)));
        out.u8(key.perspective ? 1 : 0);
    }

    // Light and self-shadow: none.
    out.u32(0);
    out.u32(0);

    // IK on/off keys.
    out.u32(static_cast<uint32_t>(file.ik_frames.size()));
    for (const IkFrame& frame : file.ik_frames) {
        out.u32(frame.frame);
        out.u8(frame.visible ? 1 : 0);
        out.u32(static_cast<uint32_t>(frame.states.size()));
        for (const IkState& state : frame.states) {
            std::string name;
            if (!cp932::encode(state.name, name, error)) {
                error = "IK bone '" + state.name + "': " + error;
                return false;
            }
            if (name.size() > kIkNameBytes) {
                error = "IK bone '" + state.name + "' encodes to " + std::to_string(name.size()) +
                        " CP932 bytes; the VMD field holds " + std::to_string(kIkNameBytes);
                return false;
            }
            out.raw(name);
            out.zeros(kIkNameBytes - name.size());
            out.u8(state.enabled ? 1 : 0);
        }
    }

    std::FILE* stream = std::fopen(path.c_str(), "wb");
    if (stream == nullptr) {
        error = "cannot write " + path;
        return false;
    }
    const size_t written = std::fwrite(out.data().data(), 1, out.data().size(), stream);
    const bool closed = std::fclose(stream) == 0;
    if (written != out.data().size() || !closed) {
        error = "short write to " + path;
        std::remove(path.c_str());
        return false;
    }
    return true;
}

}  // namespace vmd
