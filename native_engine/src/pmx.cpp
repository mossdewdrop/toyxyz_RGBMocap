#include "pmx.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>

namespace pmx {
namespace {

// Little-endian byte reader that refuses to walk past the buffer or before it.
class Reader {
public:
    Reader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    bool ok() const { return ok_; }
    size_t at() const { return at_; }
    bool at_end() const { return at_ == size_; }

    uint8_t u8() {
        if (!need(1)) return 0;
        return data_[at_++];
    }
    int8_t i8() { return static_cast<int8_t>(u8()); }
    uint16_t u16() { return static_cast<uint16_t>(read(2)); }
    int16_t i16() { return static_cast<int16_t>(read(2)); }
    int32_t i32() { return static_cast<int32_t>(read(4)); }
    uint32_t u32() { return static_cast<uint32_t>(read(4)); }
    float f32() {
        uint32_t bits = u32();
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    std::array<double, 3> vec3() {
        return {static_cast<double>(f32()), static_cast<double>(f32()),
                static_cast<double>(f32())};
    }

    // A PMX index is signed; vertex and face indices are read unsigned by the caller.
    int index(int size) {
        if (size == 1) return i8();
        if (size == 2) return i16();
        if (size == 4) return i32();
        ok_ = false;
        return -1;
    }
    int uindex(int size) {
        if (size == 1) return u8();
        if (size == 2) return u16();
        if (size == 4) return static_cast<int>(u32());
        ok_ = false;
        return -1;
    }

    std::string bytes(size_t count) {
        if (!need(count)) return {};
        std::string out(reinterpret_cast<const char*>(data_ + at_), count);
        at_ += count;
        return out;
    }

private:
    bool need(size_t count) {
        if (!ok_) return false;
        if (at_ + count > size_) {
            ok_ = false;
            return false;
        }
        return true;
    }
    uint64_t read(int count) {
        if (!need(static_cast<size_t>(count))) return 0;
        uint64_t value = 0;
        for (int byte = 0; byte < count; ++byte)
            value |= static_cast<uint64_t>(data_[at_ + static_cast<size_t>(byte)])
                     << (8 * byte);
        at_ += static_cast<size_t>(count);
        return value;
    }

    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t at_ = 0;
    bool ok_ = true;
};

void append_utf8(std::string& out, uint32_t code) {
    if (code < 0x80) {
        out.push_back(static_cast<char>(code));
    } else if (code < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (code >> 12)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (code >> 18)));
        out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
}

// UTF-16LE bytes to UTF-8. An unpaired surrogate becomes U+FFFD; it must not be
// silently dropped, or a corrupted name would look shorter than it is.
std::string utf16le_to_utf8(const std::string& raw) {
    std::string out;
    const auto* data = reinterpret_cast<const uint8_t*>(raw.data());
    const size_t count = raw.size() / 2;
    for (size_t word = 0; word < count; ++word) {
        uint32_t code = static_cast<uint32_t>(data[word * 2]) |
                        (static_cast<uint32_t>(data[word * 2 + 1]) << 8);
        if (code >= 0xD800 && code <= 0xDBFF) {
            if (word + 1 < count) {
                uint32_t low = static_cast<uint32_t>(data[(word + 1) * 2]) |
                               (static_cast<uint32_t>(data[(word + 1) * 2 + 1]) << 8);
                if (low >= 0xDC00 && low <= 0xDFFF) {
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    ++word;
                } else {
                    code = 0xFFFD;
                }
            } else {
                code = 0xFFFD;
            }
        } else if (code >= 0xDC00 && code <= 0xDFFF) {
            code = 0xFFFD;
        }
        append_utf8(out, code);
    }
    return out;
}

bool read_all(const std::string& path, std::vector<uint8_t>& data, std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot open " + path;
        return false;
    }
    data.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    if (data.empty()) {
        error = path + " is empty";
        return false;
    }
    return true;
}

}  // namespace

bool read(const std::string& path, Model& model, std::string& error) {
    std::vector<uint8_t> data;
    if (!read_all(path, data, error)) return false;
    model = Model{};
    model.path = path;
    model.file_size = static_cast<int64_t>(data.size());

    Reader reader(data.data(), data.size());
    const std::string magic = reader.bytes(4);
    if (magic != "PMX ") {
        error = "not a PMX file (magic '" + magic + "')";
        return false;
    }
    model.version = reader.f32();
    const int globals = reader.u8();
    if (globals < 8 || globals > 17) {
        error = "PMX global count " + std::to_string(globals) + " is outside 8..17";
        return false;
    }
    for (int index = 0; index < globals; ++index) {
        const int value = reader.u8();
        if (index < 8) model.globals[static_cast<size_t>(index)] = value;
    }
    const int text_encoding = model.globals[0];
    if (text_encoding != 0 && text_encoding != 1) {
        error = "PMX text encoding byte " + std::to_string(text_encoding) + " is not 0 or 1";
        return false;
    }
    model.utf16 = text_encoding == 0;
    const int additional_uv = model.globals[1];
    const int vertex_index_size = model.globals[2];
    const int texture_index_size = model.globals[3];
    const int material_index_size = model.globals[4];
    const int bone_index_size = model.globals[5];
    const int morph_index_size = model.globals[6];
    const int rigid_index_size = model.globals[7];
    const auto index_size_ok = [](int size) {
        return size == 1 || size == 2 || size == 4;
    };
    if (!index_size_ok(vertex_index_size) || !index_size_ok(texture_index_size) ||
        !index_size_ok(material_index_size) || !index_size_ok(bone_index_size) ||
        !index_size_ok(morph_index_size) || !index_size_ok(rigid_index_size)) {
        error = "a PMX index size is not 1, 2 or 4";
        return false;
    }

    const auto text = [&]() -> std::string {
        const int32_t bytes = reader.i32();
        if (!reader.ok() || bytes < 0 || bytes > 64 * 1024 * 1024) {
            error = "a PMX text length is out of range";
            return {};
        }
        const std::string raw = reader.bytes(static_cast<size_t>(bytes));
        if (!reader.ok()) return {};
        return model.utf16 ? utf16le_to_utf8(raw) : raw;
    };

    model.name = text();
    model.name_en = text();
    model.comment = text();
    model.comment_en = text();
    if (!error.empty()) return false;

    // --- vertices -----------------------------------------------------------
    model.vertices = reader.i32();
    if (model.vertices < 0) {
        error = "negative vertex count";
        return false;
    }
    for (int vertex = 0; vertex < model.vertices && reader.ok(); ++vertex) {
        // position (3), normal (3), uv (2)
        reader.bytes(32);
        reader.bytes(static_cast<size_t>(16 * additional_uv));
        const int weight_type = reader.u8();
        switch (weight_type) {
            case 0:  // BDEF1
                reader.bytes(static_cast<size_t>(bone_index_size));
                break;
            case 1:  // BDEF2: two indices + one weight
                reader.bytes(static_cast<size_t>(bone_index_size * 2 + 4));
                break;
            case 2:  // BDEF4: four indices + four weights
                reader.bytes(static_cast<size_t>(bone_index_size * 4 + 16));
                break;
            case 3:  // SDEF: two indices + weight + C, R0, R1
                reader.bytes(static_cast<size_t>(bone_index_size * 2 + 40));
                break;
            case 4:  // QDEF, a PMX 2.1 addition
                reader.bytes(static_cast<size_t>(bone_index_size * 4 + 16));
                break;
            default:
                error = "vertex " + std::to_string(vertex) + " has unknown weight type " +
                        std::to_string(weight_type);
                return false;
        }
        reader.f32();  // edge scale
    }
    if (!reader.ok()) {
        error = "the vertex block runs past the end of the file";
        return false;
    }

    // --- faces --------------------------------------------------------------
    model.face_indices = reader.i32();
    if (model.face_indices < 0) {
        error = "negative face index count";
        return false;
    }
    model.triangles = model.face_indices / 3;
    reader.bytes(static_cast<size_t>(model.face_indices) *
                 static_cast<size_t>(vertex_index_size));
    if (!reader.ok()) {
        error = "the face block runs past the end of the file";
        return false;
    }

    // --- textures -----------------------------------------------------------
    const int texture_count = reader.i32();
    if (texture_count < 0) {
        error = "negative texture count";
        return false;
    }
    for (int index = 0; index < texture_count; ++index) model.textures.push_back(text());
    if (!error.empty() || !reader.ok()) return false;

    // --- materials ----------------------------------------------------------
    const int material_count = reader.i32();
    if (material_count < 0) {
        error = "negative material count";
        return false;
    }
    for (int index = 0; index < material_count && reader.ok(); ++index) {
        Material material;
        material.name = text();
        material.name_en = text();
        reader.bytes(16 + 12 + 4 + 12);  // diffuse, specular, specular power, ambient
        reader.u8();                     // draw flag
        reader.bytes(16 + 4);            // edge colour, edge size
        reader.bytes(static_cast<size_t>(texture_index_size * 2));
        reader.u8();                     // sphere mode
        const int toon_shared = reader.u8();
        reader.bytes(static_cast<size_t>(toon_shared == 0 ? texture_index_size : 1));
        material.surface_count = 0;
        text();                          // memo
        material.surface_count = reader.i32();
        model.materials.push_back(std::move(material));
    }
    if (!error.empty() || !reader.ok()) {
        if (error.empty()) error = "the material block runs past the end of the file";
        return false;
    }

    // --- bones --------------------------------------------------------------
    const int bone_count = reader.i32();
    if (bone_count < 0) {
        error = "negative bone count";
        return false;
    }
    for (int index = 0; index < bone_count && reader.ok(); ++index) {
        Bone bone;
        bone.name = text();
        bone.name_en = text();
        bone.position = reader.vec3();
        bone.parent = reader.index(bone_index_size);
        bone.layer = reader.i32();
        bone.flags = reader.u16();
        bone.tail_is_bone = (bone.flags & 0x0001) != 0;
        if (bone.tail_is_bone)
            bone.tail_bone = reader.index(bone_index_size);
        else
            bone.tail_offset = reader.vec3();
        if ((bone.flags & 0x0100) != 0 || (bone.flags & 0x0080) != 0) {
            bone.has_grant = true;
            bone.grant_local = (bone.flags & 0x0080) != 0;
            bone.grant_parent = reader.index(bone_index_size);
            bone.grant_rate = static_cast<double>(reader.f32());
        }
        if ((bone.flags & 0x0400) != 0) {
            bone.has_fixed_axis = true;
            bone.fixed_axis = reader.vec3();
        }
        if ((bone.flags & 0x0800) != 0) {
            bone.has_local_axis = true;
            bone.local_x = reader.vec3();
            bone.local_z = reader.vec3();
        }
        if ((bone.flags & 0x2000) != 0) {
            bone.has_external_key = true;
            bone.external_key = reader.i32();
        }
        if ((bone.flags & 0x0020) != 0) {
            bone.is_ik = true;
            bone.ik_target = reader.index(bone_index_size);
            bone.ik_loops = reader.i32();
            bone.ik_limit = static_cast<double>(reader.f32());
            const int link_count = reader.i32();
            if (link_count < 0) {
                error = "bone " + bone.name + " has a negative IK link count";
                return false;
            }
            for (int link = 0; link < link_count && reader.ok(); ++link) {
                IkLink entry;
                entry.bone = reader.index(bone_index_size);
                entry.has_limit = reader.u8() != 0;
                if (entry.has_limit) {
                    entry.minimum = reader.vec3();
                    entry.maximum = reader.vec3();
                }
                bone.ik_links.push_back(entry);
            }
        }
        model.bones.push_back(std::move(bone));
    }
    if (!error.empty() || !reader.ok()) {
        if (error.empty()) error = "the bone block runs past the end of the file";
        return false;
    }

    // --- morphs -------------------------------------------------------------
    const int morph_count = reader.i32();
    if (morph_count < 0) {
        error = "negative morph count";
        return false;
    }
    for (int index = 0; index < morph_count && reader.ok(); ++index) {
        Morph morph;
        morph.name = text();
        morph.name_en = text();
        morph.panel = reader.u8();
        morph.type = reader.u8();
        const int offsets = reader.i32();
        if (offsets < 0) {
            error = "morph " + morph.name + " has a negative offset count";
            return false;
        }
        for (int entry = 0; entry < offsets && reader.ok(); ++entry) {
            switch (morph.type) {
                case 0:  // group
                    reader.bytes(static_cast<size_t>(morph_index_size + 4));
                    break;
                case 1:  // vertex
                    reader.bytes(static_cast<size_t>(vertex_index_size + 12));
                    break;
                case 2:  // bone
                    reader.bytes(static_cast<size_t>(bone_index_size + 28));
                    break;
                case 3: case 4: case 5: case 6: case 7:  // UV .. UV4
                    reader.bytes(static_cast<size_t>(vertex_index_size + 16));
                    break;
                case 8:  // material
                    reader.bytes(static_cast<size_t>(material_index_size + 113));
                    break;
                case 9:  // flip (2.1)
                    reader.bytes(static_cast<size_t>(morph_index_size + 4));
                    break;
                case 10:  // impulse (2.1)
                    reader.bytes(static_cast<size_t>(rigid_index_size + 25));
                    break;
                default:
                    error = "morph " + morph.name + " has unknown type " +
                            std::to_string(morph.type);
                    return false;
            }
        }
        model.morphs.push_back(std::move(morph));
    }
    if (!error.empty() || !reader.ok()) {
        if (error.empty()) error = "the morph block runs past the end of the file";
        return false;
    }

    // --- display frames -----------------------------------------------------
    model.display_frames = reader.i32();
    if (model.display_frames < 0) {
        error = "negative display-frame count";
        return false;
    }
    for (int frame = 0; frame < model.display_frames && reader.ok(); ++frame) {
        text();  // name
        text();  // name_en
        reader.u8();  // special flag
        const int entries = reader.i32();
        if (entries < 0) {
            error = "a display frame has a negative entry count";
            return false;
        }
        for (int entry = 0; entry < entries && reader.ok(); ++entry) {
            const int type = reader.u8();
            reader.bytes(static_cast<size_t>(type == 0 ? bone_index_size : morph_index_size));
        }
    }
    if (!error.empty() || !reader.ok()) {
        if (error.empty()) error = "the display-frame block runs past the end of the file";
        return false;
    }

    // --- rigid bodies -------------------------------------------------------
    model.rigid_bodies = reader.i32();
    if (model.rigid_bodies < 0) {
        error = "negative rigid-body count";
        return false;
    }
    for (int body = 0; body < model.rigid_bodies && reader.ok(); ++body) {
        text();
        text();
        reader.bytes(static_cast<size_t>(bone_index_size));   // bone
        reader.bytes(1 + 2 + 1 + 12 + 12 + 12 + 20 + 1);      // group..mode
    }
    if (!error.empty() || !reader.ok()) {
        if (error.empty()) error = "the rigid-body block runs past the end of the file";
        return false;
    }

    // --- joints -------------------------------------------------------------
    model.joints = reader.i32();
    if (model.joints < 0) {
        error = "negative joint count";
        return false;
    }
    for (int joint = 0; joint < model.joints && reader.ok(); ++joint) {
        text();
        text();
        reader.bytes(1);
        reader.bytes(static_cast<size_t>(rigid_index_size * 2));
        reader.bytes(12 * 8);
    }
    if (!error.empty() || !reader.ok()) {
        if (error.empty()) error = "the joint block runs past the end of the file";
        return false;
    }

    model.bytes_consumed = static_cast<int64_t>(reader.at());
    if (model.bytes_consumed != model.file_size) {
        error = "PMX parse stopped at byte " + std::to_string(model.bytes_consumed) +
                " of " + std::to_string(model.file_size) + "; the tail is unaccounted";
        return false;
    }

    // Cross-checks that make the counts meaningful rather than merely plausible.
    for (size_t index = 0; index < model.bones.size(); ++index) {
        const Bone& bone = model.bones[index];
        if (bone.parent >= static_cast<int>(model.bones.size())) {
            error = "bone " + bone.name + " names parent " + std::to_string(bone.parent) +
                    " outside the bone list";
            return false;
        }
        if (bone.has_grant &&
            (bone.grant_parent < -1 || bone.grant_parent >= static_cast<int>(model.bones.size()))) {
            error = "bone " + bone.name + " grants from an index outside the bone list";
            return false;
        }
        if (bone.is_ik && (bone.ik_target < 0 ||
                           bone.ik_target >= static_cast<int>(model.bones.size()))) {
            error = "IK bone " + bone.name + " targets an index outside the bone list";
            return false;
        }
    }
    int64_t surfaces = 0;
    for (const Material& material : model.materials) surfaces += material.surface_count;
    if (surfaces != model.face_indices) {
        error = "the material surface counts sum to " + std::to_string(surfaces) +
                " but the face block has " + std::to_string(model.face_indices);
        return false;
    }
    return true;
}

int find_bone(const Model& model, const std::string& name) {
    for (size_t index = 0; index < model.bones.size(); ++index)
        if (model.bones[index].name == name) return static_cast<int>(index);
    return -1;
}

}  // namespace pmx
