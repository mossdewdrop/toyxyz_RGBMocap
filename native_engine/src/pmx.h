// PMX (MikuMikuDance model) reader.
//
// PMX 2.0/2.1 only; PMD is a different format and is not read. The model's text is
// stored in one of two encodings, selected by the header's text-encoding byte:
// 0 = UTF-16LE, 1 = UTF-8. (This is a PMX fact, not a VMD one: VMD bone names are
// Shift-JIS/CP932, so the two formats use different encodings and this reader only
// ever sees the former.)
//
// Everything the exporter needs is kept: bone names, parent indices, rest positions,
// the additional-transform ("grant"/付与) fields, IK definitions, the deform layer and
// the after-physics flag. Vertices and faces are counted and walked so the file is
// consumed exactly, but not retained.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pmx {

struct IkLink {
    int bone = -1;
    bool has_limit = false;
    std::array<double, 3> minimum{{0.0, 0.0, 0.0}};
    std::array<double, 3> maximum{{0.0, 0.0, 0.0}};
};

struct Bone {
    std::string name;     // local (Japanese) name
    std::string name_en;  // universal name
    std::array<double, 3> position{{0.0, 0.0, 0.0}};
    int parent = -1;
    int layer = 0;        // 変形階層: transforms are evaluated layer by layer
    int flags = 0;
    bool tail_is_bone = false;
    int tail_bone = -1;
    std::array<double, 3> tail_offset{{0.0, 0.0, 0.0}};
    // Additional transform (付与/付与親). `grant_local` is the 0x0080 flavour
    // (ローカル付与); the ordinary 0x0100 flavour is a grant in model space.
    bool has_grant = false;
    bool grant_local = false;
    int grant_parent = -1;
    double grant_rate = 0.0;
    bool has_fixed_axis = false;
    std::array<double, 3> fixed_axis{{1.0, 0.0, 0.0}};
    bool has_local_axis = false;
    std::array<double, 3> local_x{{1.0, 0.0, 0.0}};
    std::array<double, 3> local_z{{0.0, 0.0, 1.0}};
    bool has_external_key = false;
    int external_key = 0;
    bool is_ik = false;
    int ik_target = -1;
    int ik_loops = 0;
    double ik_limit = 0.0;
    std::vector<IkLink> ik_links;

    bool rotatable() const { return (flags & 0x0002) != 0; }
    bool movable() const { return (flags & 0x0004) != 0; }
    bool visible() const { return (flags & 0x0008) != 0; }
    bool operable() const { return (flags & 0x0010) != 0; }
    bool after_physics() const { return (flags & 0x1000) != 0; }
};

struct Material {
    std::string name;
    std::string name_en;
    int surface_count = 0;  // indices, not triangles
};

struct Morph {
    std::string name;
    std::string name_en;
    int panel = 0;
    int type = 0;
};

struct Model {
    std::string path;
    float version = 0.0f;
    std::array<int, 8> globals{{0, 0, 0, 0, 0, 0, 0, 0}};
    bool utf16 = true;
    std::string name;
    std::string name_en;
    std::string comment;
    std::string comment_en;
    int vertices = 0;
    int face_indices = 0;
    int triangles = 0;
    std::vector<std::string> textures;
    std::vector<Material> materials;
    std::vector<Bone> bones;
    std::vector<Morph> morphs;
    int display_frames = 0;
    int rigid_bodies = 0;
    int joints = 0;
    int64_t bytes_consumed = 0;
    int64_t file_size = 0;
};

// Reads and fully walks `path`. Returns false with a reason when the header, the
// encoding, an index or the byte accounting does not hold together; a file that is
// not consumed to its last byte is reported as an error rather than accepted.
bool read(const std::string& path, Model& model, std::string& error);

// Index of a bone by its local name, or -1.
int find_bone(const Model& model, const std::string& name);

}  // namespace pmx
