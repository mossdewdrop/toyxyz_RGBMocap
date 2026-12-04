// glTF 2.0 binary writer: nodes, animations and the container itself.
//
// The scope is what the animation deliverables need — a node per bone with its rest TRS, and
// per-channel keyframes (rotation as quaternions, translation as vectors) — not meshes or
// materials. The container is the part that must be exact: a 12-byte header, a JSON chunk
// padded with spaces and a BIN chunk padded with zeros, both to a four-byte boundary.
//
// The reader that proves this is `tools/glb_probe` and the Python check beside it, so a change
// to the layout is caught by something that parses the bytes rather than by the writer agreeing
// with itself.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace glb {

struct Node {
    std::string name;
    int parent = -1;                                          // index into Document::nodes
    std::array<double, 3> translation{{0.0, 0.0, 0.0}};
    std::array<double, 4> rotation{{0.0, 0.0, 0.0, 1.0}};     // x, y, z, w
};

// One animated property of one node. A channel owns its own time axis so a sparse track (the
// hips translate on the take's clock) and a dense one (every bone, every sample) can coexist.
struct Channel {
    std::string path;                // "rotation" or "translation"
    int node = -1;
    std::vector<float> times;        // seconds
    std::vector<float> values;       // four per time for rotation, three for translation
};

// An image embedded in the binary chunk: the bytes and their mime type.
struct Image {
    std::string name;
    std::string bytes;
    std::string mime;          // "image/png" or "image/jpeg"
};

// A material: a base-colour texture when it has one, and glTF's default metal/rough values.
struct Material {
    std::string name;
    int base_color_texture = -1;   // index into Document::images, -1 for none
};

// A skinned mesh: one primitive, four influences per vertex.
struct Mesh {
    std::string name;
    int node = -1;                       // the Document::nodes entry that carries it
    int skin = -1;                       // index into Document::skins, -1 for a static mesh
    std::vector<float> positions;        // 3 per vertex
    std::vector<float> uvs;              // 2 per vertex, empty when the mesh has none
    std::vector<int32_t> joints;         // 4 per vertex, unused slots pointing at joint 0
    std::vector<float> weights;          // 4 per vertex, summing to one
    std::vector<int32_t> indices;        // triangle list
    int material = -1;                   // index into Document::materials
    // Several meshes on one node become several primitives of one glTF mesh. When they come
    // from the same vertex buffer (a mesh split by material), the later ones reuse the first
    // one's attribute accessors instead of writing a second copy of 39,144 vertices.
    int share_attributes = -1;
};

// The skin: the joints it is bound to and their inverse bind matrices, column-major as glTF
// wants them (the same layout a 4x4 matrix has in memory when stored per column).
struct Skin {
    std::string name;
    std::vector<int> joints;             // Document::nodes indices
    std::vector<double> inverse_bind;    // 16 per joint
};

struct Document {
    std::string generator = "RGB MoCap";
    std::string animation = "take";
    std::vector<Node> nodes;
    std::vector<Channel> channels;
    std::vector<Mesh> meshes;
    std::vector<Skin> skins;
    std::vector<Image> images;
    std::vector<Material> materials;
    // An `extensions` object to add at the top level, as JSON text, for a format that needs one
    // (VRMC_vrm_animation). Empty writes no extension.
    std::string extension_json;
    std::vector<std::string> extensions_used;
};

// Writes the document as a .glb/.vrma. Refuses a channel that names no node, whose values do
// not match its repeats and component size, or a document with no nodes.
bool write(const std::string& path, const Document& document, std::string& error);

}  // namespace glb
