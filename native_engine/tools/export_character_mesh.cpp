// Bake a character's retargeted take into the vertex stream the preview draws.
//
// usage: export_character_mesh --rig <character folder> [--take <take.bvh>] [--out <folder>]
//
// Writes `char_vertices.f32` (frames × vertices × 3), `char_faces.u32` and
// `char_mesh.json` beside the take, exactly the shape `export_mesh` gives the body.
// The preview then streams vertices like it does for the standard person instead of
// skinning thirty thousand triangles in the browser on every frame.
//
// The skinning rule is the take's own convention, not the inverse bind's: a bone's
// matrix is `q = pose + R · C · (p − rest)`, where `pose` and `R` are the take's world
// position and rotation for that bone, `rest` is the bone's bind position from the
// descriptor, and `C` maps the descriptor's Z-up into the BVH's Y-up — (x, y, z) → (x, z,
// -y). `retarget_rig` stores its channels as deltas from the rest pose, so an inverse
// bind built from the descriptor's own world matrices is the wrong input; applied this
// way, a bone's child lands exactly where the take puts it.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../src/json.h"
#include "../src/project.h"

namespace {

using Mat3 = std::array<double, 9>;
const Mat3 kIdentity{1, 0, 0, 0, 1, 0, 0, 0, 1};

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

Mat3 multiply(const Mat3& first, const Mat3& second) {
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int step = 0; step < 3; ++step)
                sum += first[static_cast<size_t>(row * 3 + step)] *
                       second[static_cast<size_t>(step * 3 + column)];
            out[static_cast<size_t>(row * 3 + column)] = sum;
        }
    return out;
}

Mat3 axis_rotation(int axis, double degrees) {
    const double angle = degrees * 3.14159265358979323846 / 180.0;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    if (axis == 0) return {1, 0, 0, 0, c, -s, 0, s, c};
    if (axis == 1) return {c, 0, s, 0, 1, 0, -s, 0, c};
    return {c, -s, 0, s, c, 0, 0, 0, 1};
}

std::array<double, 3> turn(const Mat3& m, const std::array<double, 3>& v) {
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}

// --- the take ---------------------------------------------------------------
struct TakeJoint {
    std::string name;
    int parent = -1;
    std::array<double, 3> offset{0, 0, 0};
    std::string order = "ZXY";
    bool translation = false;
    bool end_site = false;
    int value_at = 0;
};

struct Take {
    std::vector<TakeJoint> joints;
    std::map<std::string, int> by_name;
    int frames = 0;
    int channels = 0;
    std::vector<double> values;
};

bool read_text(const std::string& path, std::string& text) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return false;
    text.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    return !text.empty();
}

bool parse_take(const std::string& path, Take& take, std::string& error) {
    std::string text;
    if (!read_text(path, text)) {
        error = "cannot read " + path;
        return false;
    }
    std::istringstream stream(text);
    std::vector<int> stack;
    bool inside_end = false;
    std::string token;
    while (stream >> token) {
        if (token == "MOTION") break;
        if (token == "ROOT" || token == "JOINT") {
            std::string name;
            stream >> name;
            TakeJoint joint;
            joint.name = name;
            joint.parent = stack.empty() ? -1 : stack.back();
            take.by_name[name] = static_cast<int>(take.joints.size());
            take.joints.push_back(joint);
            stack.push_back(static_cast<int>(take.joints.size()) - 1);
        } else if (token == "End") {
            std::string site;
            stream >> site;
            inside_end = true;
            TakeJoint joint;
            joint.end_site = true;
            joint.name = "End_Site_" + std::to_string(take.joints.size());
            joint.parent = stack.empty() ? -1 : stack.back();
            take.joints.push_back(joint);
        } else if (token == "OFFSET") {
            double x = 0, y = 0, z = 0;
            stream >> x >> y >> z;
            if (!take.joints.empty()) take.joints.back().offset = {x, y, z};
        } else if (token == "CHANNELS") {
            int count = 0;
            stream >> count;
            std::string order;
            bool translation = false;
            for (int index = 0; index < count; ++index) {
                std::string channel;
                stream >> channel;
                if (channel.find("position") != std::string::npos) translation = true;
                else if (channel.size() > 8) order += channel[0];
            }
            if (!take.joints.empty()) {
                take.joints.back().translation = translation;
                if (order.size() == 3) take.joints.back().order = order;
            }
        } else if (token == "}") {
            if (inside_end) inside_end = false;
            else if (!stack.empty()) stack.pop_back();
        }
    }
    std::string label;
    if (!(stream >> label) || label != "Frames:" || !(stream >> take.frames)) {
        error = "the take has no MOTION section";
        return false;
    }
    std::string word;
    double frame_time = 0.0;
    if (!(stream >> word) || word != "Frame" || !(stream >> word) || !(stream >> frame_time)) {
        error = "the take has no frame time";
        return false;
    }
    int per_frame = 0;
    for (TakeJoint& joint : take.joints) {
        if (joint.end_site) continue;
        joint.value_at = per_frame;
        per_frame += joint.translation ? 6 : 3;
    }
    take.channels = per_frame;
    take.values.assign(static_cast<size_t>(take.frames) * static_cast<size_t>(per_frame), 0.0);
    for (double& value : take.values)
        if (!(stream >> value)) {
            error = "the take's rows are short";
            return false;
        }
    return true;
}

// --- the descriptor ----------------------------------------------------------
struct Mesh {
    std::vector<float> positions;
    std::vector<int32_t> indices;
    std::vector<float> weights;
    std::vector<int32_t> pairs;
    // Optional: the importer records a uv layer and one material index per triangle, and the
    // preview textures what it draws instead of shading it flat.
    std::vector<float> uvs;
    std::vector<int32_t> materials;
};

struct Descriptor {
    std::vector<std::array<double, 3>> rest;   // bind position per bone, Z-up
    std::vector<Mesh> meshes;
};

bool load_descriptor(const std::string& folder, Descriptor& out, std::string& error) {
    std::string header;
    if (!read_text(folder + "/rig.json", header)) {
        error = "cannot read " + folder + "/rig.json";
        return false;
    }
    jsonlite::Value document;
    if (!jsonlite::Value::parse(header, document, error)) {
        error = "rig.json: " + error;
        return false;
    }
    std::string blob;
    if (!read_text(folder + "/rig.bin", blob)) {
        error = "cannot read " + folder + "/rig.bin";
        return false;
    }
    std::map<std::string, const jsonlite::Value*> table;
    if (const jsonlite::Value* buffers = document.find("buffers"))
        if (buffers->is_array())
            for (const jsonlite::Value& entry : buffers->items()) {
                const jsonlite::Value* name = entry.find("name");
                if (name != nullptr) table[name->text()] = &entry;
            }
    const auto slice_of = [&](const std::string& name) -> const char* {
        const auto found = table.find(name);
        if (found == table.end()) return nullptr;
        const jsonlite::Value& entry = *found->second;
        const int64_t offset = entry.find("offset") ? entry.find("offset")->integer64() : -1;
        const int64_t count = entry.find("count") ? entry.find("count")->integer64() : -1;
        const std::string dtype = entry.find("dtype") ? entry.find("dtype")->text() : "";
        const int64_t width = dtype == "u16" ? 2 : dtype == "u8" ? 1 : 4;
        if (offset < 0 || count < 0) return nullptr;
        if (offset + count * width > static_cast<int64_t>(blob.size())) return nullptr;
        return blob.data() + offset;
    };
    const auto rest_found = table.find("armature_0_rest");
    if (rest_found == table.end()) {
        error = "the descriptor has no rest buffer";
        return false;
    }
    const jsonlite::Value* rest_entry = rest_found->second;
    const int64_t rest_count = rest_entry->find("count")->integer64() / 3;
    const char* rest_bytes = slice_of("armature_0_rest");
    out.rest.resize(static_cast<size_t>(rest_count));
    for (int64_t index = 0; index < rest_count; ++index) {
        float values[3] = {0, 0, 0};
        std::memcpy(values, rest_bytes + index * 12, sizeof(values));
        out.rest[static_cast<size_t>(index)] = {values[0], values[1], values[2]};
    }
    const jsonlite::Value* meshes = document.find("meshes");
    if (meshes == nullptr || !meshes->is_array()) return true;
    for (const jsonlite::Value& entry : meshes->items()) {
        const jsonlite::Value* buffers = entry.find("buffers");
        if (buffers == nullptr) continue;
        const auto buffer_name = [&](const char* key) {
            const jsonlite::Value* value = buffers->find(key);
            return value == nullptr ? std::string() : value->text();
        };
        const std::string positions_name = buffer_name("positions");
        const std::string indices_name = buffer_name("indices");
        const std::string weights_name = buffer_name("weights");
        const std::string pairs_name = buffer_name("pairs");
        const std::string uv_name = buffer_name("uv");
        const std::string materials_name = buffer_name("materials");
        const char* positions = slice_of(positions_name);
        const char* indices = slice_of(indices_name);
        const char* weights = slice_of(weights_name);
        const char* pairs = slice_of(pairs_name);
        if (positions == nullptr || indices == nullptr || weights == nullptr ||
            pairs == nullptr)
            continue;
        const auto count_of = [&](const std::string& name) {
            return static_cast<size_t>(table[name]->find("count")->integer64());
        };
        Mesh mesh;
        const size_t position_count = count_of(positions_name);
        const size_t index_count = count_of(indices_name);
        const size_t weight_count = count_of(weights_name);
        const size_t pair_count = count_of(pairs_name);
        if (weight_count == 0) continue;
        mesh.positions.assign(reinterpret_cast<const float*>(positions),
                              reinterpret_cast<const float*>(positions) + position_count);
        mesh.indices.assign(reinterpret_cast<const int32_t*>(indices),
                            reinterpret_cast<const int32_t*>(indices) + index_count);
        mesh.weights.assign(reinterpret_cast<const float*>(weights),
                            reinterpret_cast<const float*>(weights) + weight_count);
        mesh.pairs.assign(reinterpret_cast<const int32_t*>(pairs),
                          reinterpret_cast<const int32_t*>(pairs) + pair_count);
        if (!uv_name.empty() && table.count(uv_name) != 0) {
            if (const char* uv = slice_of(uv_name)) {
                const size_t uv_count = count_of(uv_name);
                mesh.uvs.assign(reinterpret_cast<const float*>(uv),
                                reinterpret_cast<const float*>(uv) + uv_count);
            }
        }
        if (!materials_name.empty() && table.count(materials_name) != 0) {
            if (const char* material = slice_of(materials_name)) {
                const size_t material_count = count_of(materials_name);
                mesh.materials.assign(reinterpret_cast<const int32_t*>(material),
                                      reinterpret_cast<const int32_t*>(material) +
                                          material_count);
            }
        }
        out.meshes.push_back(std::move(mesh));
    }
    return true;
}

bool write_bytes(const std::string& path, const void* data, size_t size, std::string& error) {
    const std::string temporary = path + ".tmp";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream || !stream.write(static_cast<const char*>(data),
                                     static_cast<std::streamsize>(size))) {
            error = "cannot write " + temporary;
            return false;
        }
    }
    std::error_code code;
    std::filesystem::remove(path, code);
    std::filesystem::rename(temporary, path, code);
    if (code) {
        error = "cannot replace " + path;
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string folder = option(argc, argv, "--rig");
    const std::string take_path_override = option(argc, argv, "--take");
    const std::string out_override = option(argc, argv, "--out");
    if (folder.empty()) {
        std::fprintf(stderr, "usage: export_character_mesh --rig <folder> [--take <file>]\n");
        return 2;
    }
    const std::string take_path =
        take_path_override.empty() ? folder + "/take.bvh" : take_path_override;
    const std::filesystem::path out = out_override.empty() ? folder : out_override;

    std::string error;
    Take take;
    if (!parse_take(take_path, take, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    Descriptor descriptor;
    if (!load_descriptor(folder, descriptor, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    // The take closes every leaf with an `End Site`, so its joint count is larger than the
    // rig's; the joints that carry channels are the bones, in the descriptor's order.
    std::vector<int> bone_of(take.joints.size(), -1);
    int bone_total = 0;
    for (size_t index = 0; index < take.joints.size(); ++index)
        if (!take.joints[index].end_site) bone_of[index] = bone_total++;
    if (static_cast<size_t>(bone_total) != descriptor.rest.size()) {
        std::fprintf(stderr, "error: the take has %d bones and the descriptor %zu\n",
                     bone_total, descriptor.rest.size());
        return 1;
    }
    if (descriptor.meshes.empty()) {
        std::fprintf(stderr, "error: the descriptor has no skinned mesh\n");
        return 1;
    }

    size_t vertex_total = 0;
    size_t triangle_total = 0;
    std::vector<uint32_t> faces;
    std::vector<size_t> vertex_base;
    for (const Mesh& mesh : descriptor.meshes) {
        vertex_base.push_back(vertex_total);
        for (const int32_t index : mesh.indices)
            faces.push_back(static_cast<uint32_t>(index) +
                            static_cast<uint32_t>(vertex_total));
        vertex_total += mesh.positions.size() / 3;
        triangle_total += mesh.indices.size() / 3;
    }

    std::vector<float> output(static_cast<size_t>(take.frames) * vertex_total * 3, 0.0f);
    std::vector<Mat3> world(static_cast<size_t>(bone_total), kIdentity);
    std::vector<std::array<double, 3>> placed(static_cast<size_t>(bone_total));
    for (int frame = 0; frame < take.frames; ++frame) {
        const double* row = take.values.data() + static_cast<size_t>(frame) * take.channels;
        for (size_t index = 0; index < take.joints.size(); ++index) {
            const TakeJoint& joint = take.joints[index];
            if (joint.end_site) continue;
            Mat3 local = kIdentity;
            std::array<double, 3> position{0, 0, 0};
            const double* numbers = row + joint.value_at;
            for (int step = 0; step < 3; ++step) {
                const char channel = joint.order[static_cast<size_t>(step)];
                const double value = numbers[step + (joint.translation ? 3 : 0)];
                if (channel == 'X') local = multiply(local, axis_rotation(0, value));
                else if (channel == 'Y') local = multiply(local, axis_rotation(1, value));
                else local = multiply(local, axis_rotation(2, value));
            }
            if (joint.translation) position = {numbers[0], numbers[1], numbers[2]};
            const size_t bone = static_cast<size_t>(bone_of[index]);
            if (joint.parent < 0) {
                world[bone] = local;
                placed[bone] = position;
            } else {
                const size_t parent_bone =
                    static_cast<size_t>(bone_of[static_cast<size_t>(joint.parent)]);
                world[bone] = multiply(world[parent_bone], local);
                // The take's OFFSET is the joint's own placement in the rest frame, so a
                // reader moves it by the parent's rotation — the composition a stock BVH
                // reader applies, and the one the browser's `poseAt` reproduces.
                const std::array<double, 3> moved = turn(world[parent_bone], joint.offset);
                placed[bone] = {placed[parent_bone][0] + moved[0],
                                placed[parent_bone][1] + moved[1],
                                placed[parent_bone][2] + moved[2]};
            }
        }
        // Per-bone skin: q = pose + R · C · (p − rest), with C(x, y, z) = (x, z, -y).
        std::vector<std::array<double, 9>> skin(static_cast<size_t>(bone_total));
        std::vector<std::array<double, 3>> offset(static_cast<size_t>(bone_total));
        for (size_t index = 0; index < static_cast<size_t>(bone_total); ++index) {
            const Mat3& r = world[index];
            std::array<double, 9> m{{r[0], -r[2], r[1],
                                     r[3], -r[5], r[4],
                                     r[6], -r[8], r[7]}};
            const std::array<double, 3>& rest = descriptor.rest[index];
            const std::array<double, 3> moved = turn(m, rest);
            skin[index] = m;
            offset[index] = {placed[index][0] - moved[0], placed[index][1] - moved[1],
                             placed[index][2] - moved[2]};
        }
        float* slice = output.data() + static_cast<size_t>(frame) * vertex_total * 3;
        for (size_t mesh_index = 0; mesh_index < descriptor.meshes.size(); ++mesh_index) {
            const Mesh& mesh = descriptor.meshes[mesh_index];
            float* target = slice + vertex_base[mesh_index] * 3;
            const size_t vertices = mesh.positions.size() / 3;
            for (size_t entry = 0; entry < mesh.weights.size(); ++entry) {
                const double weight = mesh.weights[entry];
                if (!(weight > 0.0)) continue;
                const int32_t vertex = mesh.pairs[entry * 2];
                const int32_t bone = mesh.pairs[entry * 2 + 1];
                if (vertex < 0 || static_cast<size_t>(vertex) >= vertices) continue;
                if (bone < 0 || static_cast<size_t>(bone) >= static_cast<size_t>(bone_total))
                    continue;
                const std::array<double, 3> point{
                    mesh.positions[static_cast<size_t>(vertex) * 3],
                    mesh.positions[static_cast<size_t>(vertex) * 3 + 1],
                    mesh.positions[static_cast<size_t>(vertex) * 3 + 2]};
                const std::array<double, 3> moved = turn(skin[static_cast<size_t>(bone)], point);
                float* out_vertex = target + static_cast<size_t>(vertex) * 3;
                out_vertex[0] += static_cast<float>(
                    weight * (moved[0] + offset[static_cast<size_t>(bone)][0]));
                out_vertex[1] += static_cast<float>(
                    weight * (moved[1] + offset[static_cast<size_t>(bone)][1]));
                out_vertex[2] += static_cast<float>(
                    weight * (moved[2] + offset[static_cast<size_t>(bone)][2]));
            }
        }
    }

    // The uv layer and the material each triangle uses, in the same order as the two streams
    // above. A mesh that does not contribute one leaves zeros, so the offsets stay aligned.
    std::vector<float> uvs;
    std::vector<uint32_t> triangle_materials;
    size_t uv_total = 0;
    size_t material_total = 0;
    for (const Mesh& mesh : descriptor.meshes) {
        const size_t vertices_here = mesh.positions.size() / 3;
        const size_t triangles_here = mesh.indices.size() / 3;
        if (mesh.uvs.size() == vertices_here * 2) {
            uvs.insert(uvs.end(), mesh.uvs.begin(), mesh.uvs.end());
            uv_total += vertices_here;
        } else {
            uvs.insert(uvs.end(), vertices_here * 2, 0.0f);
        }
        if (mesh.materials.size() == triangles_here) {
            for (int32_t material : mesh.materials)
                triangle_materials.push_back(static_cast<uint32_t>((std::max)(0, material)));
            material_total += triangles_here;
        } else {
            triangle_materials.insert(triangle_materials.end(), triangles_here, 0u);
        }
    }
    const std::string uv_name = "char_uv.f32";
    const std::string material_name = "char_material.u32";

    const std::string vertices_name = "char_vertices.f32";
    const std::string faces_name = "char_faces.u32";
    if (!write_bytes((out / vertices_name).string(), output.data(),
                     output.size() * sizeof(float), error) ||
        !write_bytes((out / faces_name).string(), faces.data(),
                     faces.size() * sizeof(uint32_t), error) ||
        !write_bytes((out / uv_name).string(), uvs.data(), uvs.size() * sizeof(float), error) ||
        !write_bytes((out / material_name).string(), triangle_materials.data(),
                     triangle_materials.size() * sizeof(uint32_t), error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    jsonlite::Value record = jsonlite::Value::object();
    record.set("version", jsonlite::Value(int64_t{1}));
    record.set("frames", jsonlite::Value(static_cast<int64_t>(take.frames)));
    record.set("vertex_count", jsonlite::Value(static_cast<int64_t>(vertex_total)));
    record.set("triangle_count", jsonlite::Value(static_cast<int64_t>(triangle_total)));
    record.set("vertices", jsonlite::Value(vertices_name));
    record.set("triangles", jsonlite::Value(faces_name));
    // Only when every mesh contributed: a partial stream would misalign the triangle order.
    if (uv_total == vertex_total) record.set("uv", jsonlite::Value(uv_name));
    if (material_total == triangle_total)
        record.set("material", jsonlite::Value(material_name));
    record.set("geometry", jsonlite::Value(
        "character LBS: q = pose + R * C * (p - rest), the take's own rest-relative "
        "convention; no normals or smoothing"));
    if (!project::atomic_json((out / "char_mesh.json").string(), record, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("character mesh frames=%d vertices=%zu triangles=%zu\n", take.frames,
                vertex_total, triangle_total);
    return 0;
}
