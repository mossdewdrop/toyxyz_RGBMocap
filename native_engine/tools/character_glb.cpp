// Writes a skinned glTF of a character rig: the mesh the importer baked, bound to the rig's
// bones, in Y-up.
//
// usage: character_glb --rig <characters/<id>> --out <character.glb>
//
// Inputs are the two files the rig import leaves behind — `rig.json` (bones, meshes, a buffer
// table) and `rig.bin` (the buffers). What the importer states and this relies on:
//
//   * each bone's `rest_local` is a **row-major 4x4** whose translation is in the parent's
//     space (checked against a real PMX: センター's (0, 0.77, 0) lands on the world's
//     (0, 0, 0.77) through its parent's rotation);
//   * the world is Blender's Z-up, and the mesh positions are already world;
//   * the mesh buffers are `positions`, `indices`, `uv`, `pairs` (vertex, bone index) and
//     `weights`, all named from the mesh's `buffers` record.
//
// The document is built in Z-up and hangs under one wrapper node carrying the Z-up → Y-up
// rotation, so the bone chain, the mesh and the inverse-bind matrices all share one space and
// the wrapper cancels out of the skinning maths. Inverse binds are recomputed from the rig's
// own chain rather than read from the importer's precomputed table, so the file cannot disagree
// with itself about where a bone's rest pose is.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "../src/glb.h"
#include "../src/json.h"

namespace {

using Mat4 = std::array<double, 16>;   // row-major

Mat4 identity() {
    Mat4 out{};
    out[0] = out[5] = out[10] = out[15] = 1.0;
    return out;
}

Mat4 multiply(const Mat4& first, const Mat4& second) {
    Mat4 out{};
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column) {
            double sum = 0.0;
            for (int inner = 0; inner < 4; ++inner)
                sum += first[static_cast<size_t>(row * 4 + inner)] *
                       second[static_cast<size_t>(inner * 4 + column)];
            out[static_cast<size_t>(row * 4 + column)] = sum;
        }
    return out;
}

// The inverse of a rigid transform: Rᵀ and -Rᵀt.
Mat4 rigid_inverse(const Mat4& matrix) {
    Mat4 out = identity();
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            out[static_cast<size_t>(row * 4 + column)] =
                matrix[static_cast<size_t>(column * 4 + row)];
    for (int row = 0; row < 3; ++row) {
        double sum = 0.0;
        for (int column = 0; column < 3; ++column)
            sum += out[static_cast<size_t>(row * 4 + column)] *
                   matrix[static_cast<size_t>(column * 4 + 3)];
        out[static_cast<size_t>(row * 4 + 3)] = -sum;
    }
    return out;
}

std::array<double, 4> quaternion_of(const Mat4& matrix) {
    const double trace = matrix[0] + matrix[5] + matrix[10];
    double x, y, z, w;
    if (trace > 0.0) {
        const double scale = 0.5 / std::sqrt(trace + 1.0);
        w = 0.25 / scale;
        x = (matrix[9] - matrix[6]) * scale;
        y = (matrix[2] - matrix[8]) * scale;
        z = (matrix[4] - matrix[1]) * scale;
    } else if (matrix[0] > matrix[5] && matrix[0] > matrix[10]) {
        const double scale = 2.0 * std::sqrt(1.0 + matrix[0] - matrix[5] - matrix[10]);
        w = (matrix[9] - matrix[6]) / scale;
        x = 0.25 * scale;
        y = (matrix[1] + matrix[4]) / scale;
        z = (matrix[2] + matrix[8]) / scale;
    } else if (matrix[5] > matrix[10]) {
        const double scale = 2.0 * std::sqrt(1.0 + matrix[5] - matrix[0] - matrix[10]);
        w = (matrix[2] - matrix[8]) / scale;
        x = (matrix[1] + matrix[4]) / scale;
        y = 0.25 * scale;
        z = (matrix[6] + matrix[9]) / scale;
    } else {
        const double scale = 2.0 * std::sqrt(1.0 + matrix[10] - matrix[0] - matrix[5]);
        w = (matrix[4] - matrix[1]) / scale;
        x = (matrix[2] + matrix[8]) / scale;
        y = (matrix[6] + matrix[9]) / scale;
        z = 0.25 * scale;
    }
    const double norm = std::sqrt(x * x + y * y + z * z + w * w);
    const double scale = norm > 1e-12 ? 1.0 / norm : 1.0;
    return {x * scale, y * scale, z * scale, w * scale};
}

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

struct Buffer {
    size_t offset = 0;
    size_t count = 0;
    std::string dtype;
};

bool read_file(const std::string& path, std::vector<char>& out) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return false;
    out.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    return true;
}

const Buffer* find_buffer(const jsonlite::Value& table, const std::string& name) {
    static Buffer found;
    if (const jsonlite::Value* buffers = table.find("buffers")) {
        for (const jsonlite::Value& entry : buffers->items()) {
            const jsonlite::Value* value = entry.find("name");
            if (value == nullptr || value->text() != name) continue;
            found.offset = static_cast<size_t>(entry.find("offset")->integer64());
            found.count = static_cast<size_t>(entry.find("count")->integer64());
            found.dtype = entry.find("dtype")->text();
            return &found;
        }
    }
    return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string rig_path = option(argc, argv, "--rig");
    const std::string out_path = option(argc, argv, "--out");
    if (rig_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: character_glb --rig <characters/<id>> --out <character.glb>\n");
        return 2;
    }

    std::vector<char> json_text;
    if (!read_file(rig_path + "/rig.json", json_text)) {
        std::fprintf(stderr, "character_glb: cannot read %s/rig.json\n", rig_path.c_str());
        return 1;
    }
    jsonlite::Value document;
    std::string error;
    if (!jsonlite::Value::parse(std::string(json_text.begin(), json_text.end()), document,
                                error)) {
        std::fprintf(stderr, "character_glb: rig.json: %s\n", error.c_str());
        return 1;
    }
    std::vector<char> blob;
    if (!read_file(rig_path + "/rig.bin", blob)) {
        std::fprintf(stderr, "character_glb: cannot read %s/rig.bin\n", rig_path.c_str());
        return 1;
    }
    const jsonlite::Value* armatures = document.find("armatures");
    const jsonlite::Value* bones_value =
        armatures && !armatures->items().empty() ? armatures->items().front().find("bones")
                                                 : nullptr;
    if (bones_value == nullptr || bones_value->items().empty()) {
        std::fprintf(stderr, "character_glb: rig.json holds no armature bones\n");
        return 1;
    }
    const auto& bones = bones_value->items();
    const size_t bone_count = bones.size();

    // The wrapper carries the Z-up → Y-up turn; everything under it stays in Blender's space.
    // (x, y, z) Z-up -> (x, z, -y) Y-up.
    const std::array<double, 4> to_y_up = quaternion_of(Mat4{1, 0, 0, 0,
                                                             0, 0, 1, 0,
                                                             0, -1, 0, 0,
                                                             0, 0, 0, 1});
    glb::Document out;
    out.generator = "RGB MoCap character_glb";
    out.nodes.resize(bone_count + 2);
    out.nodes[0].name = "character";
    out.nodes[0].rotation = to_y_up;

    std::vector<Mat4> local(bone_count, identity());
    std::vector<Mat4> world(bone_count, identity());
    for (size_t index = 0; index < bone_count; ++index) {
        const jsonlite::Value& bone = bones[index];
        glb::Node& node = out.nodes[index + 1];
        const jsonlite::Value* name = bone.find("name");
        node.name = name && name->is_string() ? name->text() : ("bone_" + std::to_string(index));
        const jsonlite::Value* parent = bone.find("parent");
        const int parent_index = parent ? static_cast<int>(parent->integer64()) : -1;
        node.parent = parent_index < 0 ? 0 : parent_index + 1;
        const jsonlite::Value* rest = bone.find("rest_local");
        if (rest != nullptr && rest->items().size() == 16) {
            for (size_t cell = 0; cell < 16; ++cell)
                local[index][cell] = rest->items()[cell].number();
        }
        node.translation = {local[index][3], local[index][7], local[index][11]};
        node.rotation = quaternion_of(local[index]);
        world[index] = (parent_index < 0 ? identity() : world[static_cast<size_t>(parent_index)]);
        world[index] = multiply(world[index], local[index]);
    }

    const jsonlite::Value* meshes = document.find("meshes");
    if (meshes == nullptr || meshes->items().empty()) {
        std::fprintf(stderr, "character_glb: rig.json holds no meshes\n");
        return 1;
    }
    const jsonlite::Value& mesh = meshes->items().front();
    const jsonlite::Value* names = mesh.find("buffers");
    if (names == nullptr) {
        std::fprintf(stderr, "character_glb: the mesh names no buffers\n");
        return 1;
    }
    const auto data_of = [&](const char* key) -> const void* {
        const jsonlite::Value* name = names->find(key);
        if (name == nullptr || !name->is_string()) return nullptr;
        const Buffer* buffer = find_buffer(document, name->text());
        if (buffer == nullptr) return nullptr;
        return blob.data() + buffer->offset;
    };
    const auto count_of = [&](const char* key) -> size_t {
        const jsonlite::Value* name = names->find(key);
        if (name == nullptr || !name->is_string()) return 0;
        const Buffer* buffer = find_buffer(document, name->text());
        return buffer == nullptr ? 0 : buffer->count;
    };
    const auto* positions = static_cast<const float*>(data_of("positions"));
    const auto* indices = static_cast<const int32_t*>(data_of("indices"));
    const auto* uv = static_cast<const float*>(data_of("uv"));
    const auto* pairs = static_cast<const int32_t*>(data_of("pairs"));
    const auto* influences = static_cast<const float*>(data_of("weights"));
    const size_t vertices = count_of("positions") / 3;
    if (positions == nullptr || indices == nullptr || pairs == nullptr || influences == nullptr ||
        vertices == 0) {
        std::fprintf(stderr, "character_glb: the mesh buffers are incomplete\n");
        return 1;
    }

    // Materials and their textures. The importer lists each slot with the image it uses
    // (`mmd_base_tex` is the base colour in MMD Tools' vocabulary); the bytes are looked for
    // beside the rig first, then at the recorded source, and a missing file just leaves the
    // material untextured rather than failing the export.
    std::map<std::string, int> image_index;
    std::vector<glb::Material> materials;
    if (const jsonlite::Value* listed = mesh.find("materials")) {
        for (const jsonlite::Value& entry : listed->items()) {
            glb::Material material;
            const jsonlite::Value* name = entry.find("name");
            material.name = name && name->is_string() ? name->text()
                                                      : ("material_" + std::to_string(materials.size()));
            if (const jsonlite::Value* textures = entry.find("textures")) {
                for (const jsonlite::Value& texture : textures->items()) {
                    const jsonlite::Value* file = texture.find("file");
                    if (file == nullptr || !file->is_string() || file->text().empty()) continue;
                    const std::string leaf = file->text();
                    auto known = image_index.find(leaf);
                    if (known == image_index.end()) {
                        std::vector<char> bytes;
                        bool loaded = read_file(rig_path + "/textures/" + leaf, bytes);
                        if (!loaded) {
                            const jsonlite::Value* source = texture.find("source");
                            if (source != nullptr && source->is_string())
                                loaded = read_file(source->text(), bytes);
                        }
                        if (!loaded || bytes.empty()) continue;
                        glb::Image image;
                        image.name = leaf;
                        image.bytes.assign(bytes.begin(), bytes.end());
                        const std::string lower = [&leaf] {
                            std::string out = leaf;
                            for (char& letter : out) letter = static_cast<char>(std::tolower(letter));
                            return out;
                        }();
                        if (lower.size() > 4 && lower.compare(lower.size() - 4, 4, ".png") == 0)
                            image.mime = "image/png";
                        else if (lower.size() > 4 &&
                                 (lower.compare(lower.size() - 4, 4, ".jpg") == 0 ||
                                  lower.size() > 5 &&
                                  lower.compare(lower.size() - 5, 5, ".jpeg") == 0))
                            image.mime = "image/jpeg";
                        else
                            continue;
                        known = image_index.insert({leaf, static_cast<int>(out.images.size())}).first;
                        out.images.push_back(std::move(image));
                    }
                    material.base_color_texture = known->second;
                    break;
                }
            }
            materials.push_back(std::move(material));
        }
    }
    if (materials.empty()) {
        glb::Material fallback;
        fallback.name = "character";
        materials.push_back(std::move(fallback));
    }
    out.materials = std::move(materials);

    // The triangles, grouped by the material the importer recorded for each. Without that
    // buffer (a rig from before it existed) the whole mesh goes into one primitive.
    const auto* triangle_materials = static_cast<const int32_t*>(data_of("materials"));
    const size_t triangles = count_of("indices") / 3;
    std::vector<std::vector<int32_t>> by_material(out.materials.size());
    for (size_t triangle = 0; triangle < triangles; ++triangle) {
        size_t slot = 0;
        if (triangle_materials != nullptr && triangle < count_of("materials"))
            slot = static_cast<size_t>((std::max)(0, triangle_materials[triangle]));
        if (slot >= by_material.size()) slot = 0;
        for (int corner = 0; corner < 3; ++corner)
            by_material[slot].push_back(indices[triangle * 3 + static_cast<size_t>(corner)]);
    }

    std::vector<std::vector<std::pair<int, float>>> per_vertex(vertices);
    for (size_t index = 0; index < count_of("pairs") / 2; ++index) {
        const int vertex = pairs[index * 2];
        const int bone = pairs[index * 2 + 1];
        if (vertex < 0 || static_cast<size_t>(vertex) >= vertices) continue;
        per_vertex[static_cast<size_t>(vertex)].push_back({bone, influences[index]});
    }
    std::vector<float> joint_slots(vertices * 4, 0.0f);
    std::vector<float> weight_slots(vertices * 4, 0.0f);
    for (size_t vertex = 0; vertex < vertices; ++vertex) {
        auto& here = per_vertex[vertex];
        std::sort(here.begin(), here.end(),
                  [](const std::pair<int, float>& first, const std::pair<int, float>& second) {
                      return first.second > second.second;
                  });
        const size_t used = (std::min)(here.size(), size_t{4});
        double total = 0.0;
        for (size_t slot = 0; slot < used; ++slot) total += here[slot].second;
        if (total <= 1e-12) total = 1.0;
        for (size_t slot = 0; slot < used; ++slot) {
            joint_slots[vertex * 4 + slot] = static_cast<float>(here[slot].first);
            weight_slots[vertex * 4 + slot] = static_cast<float>(here[slot].second / total);
        }
    }

    const jsonlite::Value* mesh_name = mesh.find("name");
    const std::string stem = mesh_name && mesh_name->is_string() ? mesh_name->text() : "character";
    const int mesh_node = static_cast<int>(bone_count + 1);
    out.nodes[mesh_node].name = stem;
    out.nodes[mesh_node].parent = 0;
    size_t written_group = 0;
    for (size_t slot = 0; slot < by_material.size(); ++slot) {
        if (by_material[slot].empty()) continue;
        glb::Mesh group;
        group.name = written_group == 0 ? stem : stem + " " + out.materials[slot].name;
        group.node = mesh_node;
        group.skin = 0;
        group.material = static_cast<int>(slot);
        group.share_attributes = written_group == 0 ? -1 : 0;
        group.positions.assign(positions, positions + vertices * 3);
        if (uv != nullptr) group.uvs.assign(uv, uv + vertices * 2);
        group.joints.assign(vertices * 4, 0);
        group.weights.assign(vertices * 4, 0.0f);
        for (size_t index = 0; index < vertices * 4; ++index) {
            group.joints[index] = static_cast<int32_t>(joint_slots[index]);
            group.weights[index] = weight_slots[index];
        }
        group.indices = std::move(by_material[slot]);
        out.meshes.push_back(std::move(group));
        ++written_group;
    }

    glb::Skin skin;
    skin.name = "character";
    skin.joints.resize(bone_count);
    skin.inverse_bind.resize(bone_count * 16);
    for (size_t index = 0; index < bone_count; ++index) {
        skin.joints[index] = static_cast<int>(index + 1);
        const Mat4 inverse = rigid_inverse(world[index]);
        // glTF stores matrices column-major; the inverse is computed row-major.
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 4; ++column)
                skin.inverse_bind[index * 16 + static_cast<size_t>(column * 4 + row)] =
                    inverse[static_cast<size_t>(row * 4 + column)];
    }
    out.skins.push_back(std::move(skin));

    if (!glb::write(out_path, out, error)) {
        std::fprintf(stderr, "character_glb: %s\n", error.c_str());
        return 1;
    }
    std::printf("glb: %d bones, %zu vertices, %zu triangles, %zu materials, %zu images -> %s\n",
                static_cast<int>(bone_count), vertices, count_of("indices") / 3,
                out.materials.size(), out.images.size(), out_path.c_str());
    return 0;
}
