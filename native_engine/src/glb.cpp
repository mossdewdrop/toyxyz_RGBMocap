#include "glb.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>

#include "json.h"

namespace glb {

namespace {

constexpr uint32_t kMagic = 0x46546C67;     // "glTF"
constexpr uint32_t kVersion = 2;
constexpr uint32_t kJsonChunk = 0x4E4F534A;  // "JSON"
constexpr uint32_t kBinChunk = 0x004E4942;   // "BIN\0"

void put32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFF));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFF));
}

void append(std::vector<uint8_t>& out, const void* data, size_t size) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    out.insert(out.end(), bytes, bytes + size);
}

void align_to_four(std::vector<uint8_t>& out, uint8_t filler) {
    while (out.size() % 4 != 0) out.push_back(filler);
}

}  // namespace

bool write(const std::string& path, const Document& document, std::string& error) {
    error.clear();
    if (document.nodes.empty()) {
        error = "a glTF document needs at least one node";
        return false;
    }
    std::vector<uint8_t> bin;
    jsonlite::Value accessors = jsonlite::Value::array();
    jsonlite::Value views = jsonlite::Value::array();

    // Two accessors per channel: the time axis (SCALAR, with the min/max a sampler requires)
    // and the values (VEC4 for rotation, VEC3 for translation).
    const auto add_accessor = [&](const float* values, size_t count, const char* type,
                                  bool timed, size_t components) {
        const size_t offset = bin.size();
        append(bin, values, count * sizeof(float));
        align_to_four(bin, 0);
        jsonlite::Value view = jsonlite::Value::object();
        view.set("buffer", jsonlite::Value(int64_t{0}));
        view.set("byteOffset", jsonlite::Value(static_cast<int64_t>(offset)));
        view.set("byteLength", jsonlite::Value(static_cast<int64_t>(count * sizeof(float))));
        views.push(std::move(view));
        jsonlite::Value accessor = jsonlite::Value::object();
        accessor.set("bufferView", jsonlite::Value(static_cast<int64_t>(views.items().size() - 1)));
        accessor.set("componentType", jsonlite::Value(int64_t{5126}));
        accessor.set("count", jsonlite::Value(static_cast<int64_t>(count / components)));
        accessor.set("type", jsonlite::Value(std::string(type)));
        if (timed) {
            float low = std::numeric_limits<float>::infinity();
            float high = -std::numeric_limits<float>::infinity();
            for (size_t index = 0; index < count; ++index) {
                low = std::min(low, values[index]);
                high = std::max(high, values[index]);
            }
            jsonlite::Value minimum = jsonlite::Value::array();
            minimum.push(jsonlite::Value(static_cast<double>(low)));
            jsonlite::Value maximum = jsonlite::Value::array();
            maximum.push(jsonlite::Value(static_cast<double>(high)));
            accessor.set("min", std::move(minimum));
            accessor.set("max", std::move(maximum));
        }
        accessors.push(std::move(accessor));
        return static_cast<int64_t>(accessors.items().size() - 1);
    };

    jsonlite::Value samplers = jsonlite::Value::array();
    jsonlite::Value channels = jsonlite::Value::array();
    for (const Channel& channel : document.channels) {
        if (channel.node < 0 || channel.node >= static_cast<int>(document.nodes.size())) {
            error = "channel '" + channel.path + "' names no node";
            return false;
        }
        size_t components = 0;
        if (channel.path == "rotation") components = 4;
        else if (channel.path == "translation") components = 3;
        else {
            error = "channel path '" + channel.path + "' is neither rotation nor translation";
            return false;
        }
        if (channel.times.empty() || channel.values.size() != channel.times.size() * components) {
            error = "channel '" + channel.path + "' has " + std::to_string(channel.values.size()) +
                    " values for " + std::to_string(channel.times.size()) + " times";
            return false;
        }
        const int64_t input = add_accessor(channel.times.data(), channel.times.size(), "SCALAR",
                                           true, 1);
        const int64_t output = add_accessor(channel.values.data(), channel.values.size(),
                                            components == 4 ? "VEC4" : "VEC3", false, components);
        jsonlite::Value sampler = jsonlite::Value::object();
        sampler.set("input", jsonlite::Value(input));
        sampler.set("output", jsonlite::Value(output));
        sampler.set("interpolation", jsonlite::Value(std::string("LINEAR")));
        samplers.push(std::move(sampler));
        jsonlite::Value target = jsonlite::Value::object();
        target.set("node", jsonlite::Value(static_cast<int64_t>(channel.node)));
        target.set("path", jsonlite::Value(std::string(channel.path)));
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("sampler", jsonlite::Value(static_cast<int64_t>(samplers.items().size() - 1)));
        entry.set("target", std::move(target));
        channels.push(std::move(entry));
    }

    // Meshes and skins: raw accessors, one primitive per mesh, four influences per vertex.
    // `add_raw` is the same plumbing the channels use, with the component type spelled out so
    // indices are UNSIGNED_INT and joint ids UNSIGNED_SHORT.
    const auto add_raw = [&](const void* data, size_t bytes, size_t count, size_t components,
                             uint32_t component_type, const char* type,
                             const float* bounds, size_t bounds_count) -> int64_t {
        const size_t offset = bin.size();
        append(bin, data, bytes);
        align_to_four(bin, 0);
        jsonlite::Value view = jsonlite::Value::object();
        view.set("buffer", jsonlite::Value(int64_t{0}));
        view.set("byteOffset", jsonlite::Value(static_cast<int64_t>(offset)));
        view.set("byteLength", jsonlite::Value(static_cast<int64_t>(bytes)));
        views.push(std::move(view));
        jsonlite::Value accessor = jsonlite::Value::object();
        accessor.set("bufferView", jsonlite::Value(static_cast<int64_t>(views.items().size() - 1)));
        accessor.set("componentType", jsonlite::Value(static_cast<int64_t>(component_type)));
        accessor.set("count", jsonlite::Value(static_cast<int64_t>(count)));
        accessor.set("type", jsonlite::Value(std::string(type)));
        if (bounds != nullptr) {
            jsonlite::Value minimum = jsonlite::Value::array();
            jsonlite::Value maximum = jsonlite::Value::array();
            for (size_t component = 0; component < bounds_count; ++component) {
                minimum.push(jsonlite::Value(static_cast<double>(bounds[component * 2])));
                maximum.push(jsonlite::Value(static_cast<double>(bounds[component * 2 + 1])));
            }
            accessor.set("min", std::move(minimum));
            accessor.set("max", std::move(maximum));
        }
        accessors.push(std::move(accessor));
        return static_cast<int64_t>(accessors.items().size() - 1);
    };

    jsonlite::Value images = jsonlite::Value::array();
    for (const Image& image : document.images) {
        if (image.bytes.empty() || image.mime.empty()) {
            error = "image '" + image.name + "' has no bytes or no mime type";
            return false;
        }
        // An image is a bufferView with no accessor and no target.
        const size_t offset = bin.size();
        append(bin, image.bytes.data(), image.bytes.size());
        align_to_four(bin, 0);
        jsonlite::Value view = jsonlite::Value::object();
        view.set("buffer", jsonlite::Value(int64_t{0}));
        view.set("byteOffset", jsonlite::Value(static_cast<int64_t>(offset)));
        view.set("byteLength", jsonlite::Value(static_cast<int64_t>(image.bytes.size())));
        views.push(std::move(view));
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("name", jsonlite::Value(image.name));
        entry.set("bufferView", jsonlite::Value(static_cast<int64_t>(views.items().size() - 1)));
        entry.set("mimeType", jsonlite::Value(image.mime));
        images.push(std::move(entry));
    }
    jsonlite::Value textures = jsonlite::Value::array();
    for (size_t index = 0; index < document.images.size(); ++index) {
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("source", jsonlite::Value(static_cast<int64_t>(index)));
        textures.push(std::move(entry));
    }
    jsonlite::Value materials = jsonlite::Value::array();
    for (const Material& material : document.materials) {
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("name", jsonlite::Value(material.name));
        jsonlite::Value pbr = jsonlite::Value::object();
        pbr.set("metallicFactor", jsonlite::Value(0.0));
        pbr.set("roughnessFactor", jsonlite::Value(1.0));
        if (material.base_color_texture >= 0) {
            if (material.base_color_texture >= static_cast<int>(document.images.size())) {
                error = "material '" + material.name + "' names no image";
                return false;
            }
            jsonlite::Value texture = jsonlite::Value::object();
            texture.set("index", jsonlite::Value(static_cast<int64_t>(material.base_color_texture)));
            pbr.set("baseColorTexture", std::move(texture));
        }
        entry.set("pbrMetallicRoughness", std::move(pbr));
        materials.push(std::move(entry));
    }

    // One glTF mesh per node, one primitive per Mesh entry on that node. Attribute accessors
    // are built once per group and shared by the later entries that name the same vertex data.
    jsonlite::Value meshes = jsonlite::Value::array();
    struct Group {
        int node = -1;
        size_t mesh = 0;                 // index into document.meshes
        jsonlite::Value primitives = jsonlite::Value::array();
    };
    std::vector<Group> groups;
    std::vector<jsonlite::Value> attribute_cache(document.meshes.size());
    std::vector<bool> cached(document.meshes.size(), false);
    for (size_t mesh_index = 0; mesh_index < document.meshes.size(); ++mesh_index) {
        const Mesh& mesh = document.meshes[mesh_index];
        const size_t vertices = mesh.positions.size() / 3;
        if (mesh.positions.empty() || mesh.positions.size() % 3 != 0) {
            error = "mesh '" + mesh.name + "' has no positions";
            return false;
        }
        if (mesh.node < 0 || mesh.node >= static_cast<int>(document.nodes.size())) {
            error = "mesh '" + mesh.name + "' names no node";
            return false;
        }
        if (mesh.indices.empty() || mesh.indices.size() % 3 != 0) {
            error = "mesh '" + mesh.name + "' is not a triangle list";
            return false;
        }
        for (int32_t index : mesh.indices) {
            if (index < 0 || static_cast<size_t>(index) >= vertices) {
                error = "mesh '" + mesh.name + "' indexes past its vertices";
                return false;
            }
        }
        if (mesh.joints.size() != vertices * 4 || mesh.weights.size() != vertices * 4) {
            error = "mesh '" + mesh.name + "' has " + std::to_string(mesh.joints.size()) +
                    " joint ids for " + std::to_string(vertices) + " vertices";
            return false;
        }
        if (!mesh.uvs.empty() && mesh.uvs.size() != vertices * 2) {
            error = "mesh '" + mesh.name + "' has " + std::to_string(mesh.uvs.size()) +
                    " uv values for " + std::to_string(vertices) + " vertices";
            return false;
        }
        jsonlite::Value attributes = jsonlite::Value::object();
        if (mesh.share_attributes >= 0) {
            if (mesh.share_attributes >= static_cast<int>(mesh_index) ||
                !cached[static_cast<size_t>(mesh.share_attributes)]) {
                error = "mesh '" + mesh.name + "' shares attributes with a mesh that has none";
                return false;
            }
            attributes = attribute_cache[static_cast<size_t>(mesh.share_attributes)];
        } else {
            float position_bounds[6] = {mesh.positions[0], mesh.positions[0],
                                        mesh.positions[1], mesh.positions[1],
                                        mesh.positions[2], mesh.positions[2]};
            for (size_t vertex = 1; vertex < vertices; ++vertex) {
                for (int axis = 0; axis < 3; ++axis) {
                    const float value = mesh.positions[vertex * 3 + static_cast<size_t>(axis)];
                    position_bounds[axis * 2] = (std::min)(position_bounds[axis * 2], value);
                    position_bounds[axis * 2 + 1] =
                        (std::max)(position_bounds[axis * 2 + 1], value);
                }
            }
            attributes.set("POSITION", jsonlite::Value(add_raw(mesh.positions.data(),
                                                              mesh.positions.size() * sizeof(float),
                                                              vertices, 3, 5126, "VEC3",
                                                              position_bounds, 3)));
            if (!mesh.uvs.empty())
                attributes.set("TEXCOORD_0",
                               jsonlite::Value(add_raw(mesh.uvs.data(),
                                                      mesh.uvs.size() * sizeof(float),
                                                      vertices, 2, 5126, "VEC2", nullptr, 0)));
            std::vector<uint16_t> short_joints(mesh.joints.size());
            for (size_t index = 0; index < mesh.joints.size(); ++index) {
                if (mesh.joints[index] < 0 || mesh.joints[index] > 65535) {
                    error = "mesh '" + mesh.name + "' has a joint id outside 16 bits";
                    return false;
                }
                short_joints[index] = static_cast<uint16_t>(mesh.joints[index]);
            }
            attributes.set("JOINTS_0", jsonlite::Value(add_raw(short_joints.data(),
                                                               short_joints.size() * sizeof(uint16_t),
                                                               vertices, 4, 5123, "VEC4",
                                                               nullptr, 0)));
            attributes.set("WEIGHTS_0", jsonlite::Value(add_raw(mesh.weights.data(),
                                                                mesh.weights.size() * sizeof(float),
                                                                vertices, 4, 5126, "VEC4",
                                                                nullptr, 0)));
            attribute_cache[mesh_index] = attributes;
            cached[mesh_index] = true;
        }
        // An index accessor counts indices, not triangles; the mode says triangle list.
        const int64_t indices = add_raw(mesh.indices.data(),
                                        mesh.indices.size() * sizeof(int32_t),
                                        mesh.indices.size(), 0, 5125, "SCALAR", nullptr, 0);
        jsonlite::Value primitive = jsonlite::Value::object();
        primitive.set("attributes", std::move(attributes));
        primitive.set("indices", jsonlite::Value(indices));
        primitive.set("mode", jsonlite::Value(int64_t{4}));
        if (mesh.material >= 0) {
            if (mesh.material >= static_cast<int>(document.materials.size())) {
                error = "mesh '" + mesh.name + "' names no material";
                return false;
            }
            primitive.set("material", jsonlite::Value(static_cast<int64_t>(mesh.material)));
        }
        bool placed = false;
        for (Group& group : groups) {
            if (group.node != mesh.node) continue;
            group.primitives.push(std::move(primitive));
            placed = true;
            break;
        }
        if (!placed) {
            Group group;
            group.node = mesh.node;
            group.mesh = mesh_index;
            group.primitives.push(std::move(primitive));
            groups.push_back(std::move(group));
        }
    }
    for (Group& group : groups) {
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("name", jsonlite::Value(document.meshes[group.mesh].name));
        entry.set("primitives", std::move(group.primitives));
        meshes.push(std::move(entry));
    }

    jsonlite::Value skins = jsonlite::Value::array();
    for (const Skin& skin : document.skins) {
        if (skin.joints.empty() || skin.inverse_bind.size() != skin.joints.size() * 16) {
            error = "skin '" + skin.name + "' has " + std::to_string(skin.joints.size()) +
                    " joints and " + std::to_string(skin.inverse_bind.size()) +
                    " inverse-bind values";
            return false;
        }
        for (int joint : skin.joints) {
            if (joint < 0 || joint >= static_cast<int>(document.nodes.size())) {
                error = "skin '" + skin.name + "' names no joint node";
                return false;
            }
        }
        std::vector<float> inverse(static_cast<size_t>(skin.joints.size()) * 16);
        for (size_t index = 0; index < inverse.size(); ++index)
            inverse[index] = static_cast<float>(skin.inverse_bind[index]);
        jsonlite::Value joints = jsonlite::Value::array();
        for (int joint : skin.joints) joints.push(jsonlite::Value(static_cast<int64_t>(joint)));
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("name", jsonlite::Value(skin.name));
        entry.set("joints", std::move(joints));
        entry.set("inverseBindMatrices",
                  jsonlite::Value(add_raw(inverse.data(), inverse.size() * sizeof(float),
                                          skin.joints.size(), 16, 5126, "MAT4", nullptr, 0)));
        skins.push(std::move(entry));
    }

    // The node tree: the parents are stated once, as children arrays.
    jsonlite::Value nodes = jsonlite::Value::array();
    std::vector<jsonlite::Value> children(document.nodes.size());
    for (size_t index = 0; index < document.nodes.size(); ++index)
        children[index] = jsonlite::Value::array();
    jsonlite::Value roots = jsonlite::Value::array();
    for (size_t index = 0; index < document.nodes.size(); ++index) {
        const Node& node = document.nodes[index];
        if (node.parent < 0) roots.push(jsonlite::Value(static_cast<int64_t>(index)));
        else if (node.parent < static_cast<int>(document.nodes.size()))
            children[static_cast<size_t>(node.parent)].push(
                jsonlite::Value(static_cast<int64_t>(index)));
    }
    for (size_t index = 0; index < document.nodes.size(); ++index) {
        const Node& node = document.nodes[index];
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("name", jsonlite::Value(node.name));
        jsonlite::Value translation = jsonlite::Value::array();
        for (double value : node.translation) translation.push(jsonlite::Value(value));
        entry.set("translation", std::move(translation));
        jsonlite::Value rotation = jsonlite::Value::array();
        for (double value : node.rotation) rotation.push(jsonlite::Value(value));
        entry.set("rotation", std::move(rotation));
        if (children[index].size() != 0) entry.set("children", children[index]);
        for (size_t group_index = 0; group_index < groups.size(); ++group_index)
            if (groups[group_index].node == static_cast<int>(index))
                entry.set("mesh", jsonlite::Value(static_cast<int64_t>(group_index)));
        for (size_t skin_index = 0; skin_index < document.skins.size(); ++skin_index)
            for (const Mesh& mesh : document.meshes)
                if (mesh.node == static_cast<int>(index) &&
                    mesh.skin == static_cast<int>(skin_index))
                    entry.set("skin", jsonlite::Value(static_cast<int64_t>(skin_index)));
        nodes.push(std::move(entry));
    }

    jsonlite::Value root = jsonlite::Value::object();
    jsonlite::Value asset = jsonlite::Value::object();
    asset.set("version", jsonlite::Value(std::string("2.0")));
    asset.set("generator", jsonlite::Value(document.generator));
    root.set("asset", std::move(asset));
    jsonlite::Value scene = jsonlite::Value::object();
    scene.set("nodes", roots);
    jsonlite::Value scenes = jsonlite::Value::array();
    scenes.push(std::move(scene));
    root.set("scenes", std::move(scenes));
    root.set("scene", jsonlite::Value(int64_t{0}));
    root.set("nodes", std::move(nodes));
    if (!images.items().empty()) root.set("images", std::move(images));
    if (!textures.items().empty()) root.set("textures", std::move(textures));
    if (!materials.items().empty()) root.set("materials", std::move(materials));
    if (!meshes.items().empty()) root.set("meshes", std::move(meshes));
    if (!skins.items().empty()) root.set("skins", std::move(skins));
    root.set("accessors", std::move(accessors));
    root.set("bufferViews", std::move(views));
    jsonlite::Value buffer = jsonlite::Value::object();
    buffer.set("byteLength", jsonlite::Value(static_cast<int64_t>(bin.size())));
    jsonlite::Value buffers = jsonlite::Value::array();
    buffers.push(std::move(buffer));
    root.set("buffers", std::move(buffers));
    if (!channels.items().empty()) {
        jsonlite::Value animation = jsonlite::Value::object();
        animation.set("name", jsonlite::Value(document.animation));
        animation.set("samplers", std::move(samplers));
        animation.set("channels", std::move(channels));
        jsonlite::Value animations = jsonlite::Value::array();
        animations.push(std::move(animation));
        root.set("animations", std::move(animations));
    }
    if (!document.extensions_used.empty()) {
        jsonlite::Value used = jsonlite::Value::array();
        for (const std::string& name : document.extensions_used)
            used.push(jsonlite::Value(name));
        root.set("extensionsUsed", std::move(used));
    }
    if (!document.extension_json.empty()) {
        jsonlite::Value extension;
        std::string why;
        if (!jsonlite::Value::parse(document.extension_json, extension, why)) {
            error = "extension: " + why;
            return false;
        }
        root.set("extensions", std::move(extension));
    }

    const std::string json_text = root.dump();
    std::vector<uint8_t> json(json_text.begin(), json_text.end());
    align_to_four(json, 0x20);

    std::vector<uint8_t> file;
    put32(file, kMagic);
    put32(file, kVersion);
    put32(file, static_cast<uint32_t>(12 + 8 + json.size() + 8 + bin.size()));
    put32(file, static_cast<uint32_t>(json.size()));
    put32(file, kJsonChunk);
    append(file, json.data(), json.size());
    put32(file, static_cast<uint32_t>(bin.size()));
    put32(file, kBinChunk);
    append(file, bin.data(), bin.size());

    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot write " + path;
        return false;
    }
    stream.write(reinterpret_cast<const char*>(file.data()),
                 static_cast<std::streamsize>(file.size()));
    if (!stream) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

}  // namespace glb
