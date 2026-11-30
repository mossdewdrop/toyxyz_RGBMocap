// The face stage's channels as ARKit blendshape weights, for a blendshape head.
//
// usage: face_arkit_export --face face_params.npz [--glb head.glb] [--out face_arkit.json]
//
// The head is only read for its blendshape names (`mesh.extras.targetNames`), so a weight the model
// cannot show is reported instead of written as if it existed. Head yaw, pitch and roll are a pose,
// not a weight, and are reported separately.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/face_arkit.h"
#include "../src/face_params.h"
#include "../src/json.h"

using jsonlite::Value;

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::string read_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

// The names of a glTF/GLB head's blendshapes, in file order, de-duplicated.
std::vector<std::string> blendshape_names(const std::string& path) {
    const std::string bytes = read_text(path);
    std::string json;
    if (bytes.size() > 12 && bytes.compare(0, 4, "glTF") == 0) {
        size_t offset = 12;
        while (offset + 8 <= bytes.size()) {
            uint32_t length = 0, kind = 0;
            std::memcpy(&length, bytes.data() + offset, 4);
            std::memcpy(&kind, bytes.data() + offset + 4, 4);
            const size_t start = offset + 8;
            if (start + length > bytes.size()) break;
            if (kind == 0x4E4F534A) {  // "JSON"
                json = bytes.substr(start, length);
                break;
            }
            offset = start + length;
        }
    } else {
        json = bytes;
    }
    std::vector<std::string> names;
    Value document;
    std::string error;
    if (json.empty() || !Value::parse(json, document, error)) return names;
    const Value* meshes = document.find("meshes");
    if (meshes == nullptr) return names;
    std::set<std::string> seen;
    for (const Value& mesh : meshes->items()) {
        const Value* extras = mesh.find("extras");
        if (extras == nullptr) continue;
        const Value* targets = extras->find("targetNames");
        if (targets == nullptr) continue;
        for (const Value& name : targets->items()) {
            if (!name.is_string()) continue;
            if (seen.insert(name.text()).second) names.push_back(name.text());
        }
    }
    return names;
}

double number_at(const artifacts::Array* array, size_t index) {
    switch (array->dtype) {
        case artifacts::Dtype::F64:
            return array->f64()[index];
        case artifacts::Dtype::I64:
            return static_cast<double>(array->i64()[index]);
        default:
            return array->f32()[index];
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string face_path = option(argc, argv, "--face");
    const std::string glb_path = option(argc, argv, "--glb");
    const std::string out_path = option(argc, argv, "--out");
    if (face_path.empty()) {
        std::fprintf(stderr,
                     "usage: face_arkit_export --face <face_params.npz> [--glb <head.glb>] "
                     "[--out <face_arkit.json>]\n");
        return 2;
    }
    std::string error;
    artifacts::Archive face;
    if (!artifacts::load_any(face_path, face, error)) {
        std::fprintf(stderr, "face_arkit_export: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* values = face.find("values");
    if (values == nullptr || values->shape.size() != 2 ||
        values->shape[1] != static_cast<int64_t>(face::names().size())) {
        std::fprintf(stderr, "face_arkit_export: values must be frames x %zu\n",
                     face::names().size());
        return 1;
    }
    const int64_t frames = values->shape[0];
    std::vector<float> channels(static_cast<size_t>(frames) * face::names().size(), 0.0f);
    for (size_t index = 0; index < channels.size(); ++index)
        channels[index] = static_cast<float>(number_at(values, index));

    double fps = 30.0;
    if (const artifacts::Array* rate = face.find("fps"))
        if (rate->count() > 0) fps = number_at(rate, 0);

    std::vector<std::string> model_names;
    if (!glb_path.empty()) model_names = blendshape_names(glb_path);
    std::vector<std::string> absent;
    if (!model_names.empty()) {
        absent = face_arkit::missing(model_names);
        std::printf("head: %zu blendshapes, %zu weights in the mapping, %zu it cannot show\n",
                    model_names.size(), face_arkit::weights().size(), absent.size());
        for (const std::string& name : absent) std::printf("  not in the head: %s\n", name.c_str());
    }

    const std::vector<float> weights = face_arkit::compute(channels, frames);
    std::printf("frames=%lld fps=%.3f weights=%zu pose_channels=%zu\n",
                static_cast<long long>(frames), fps, face_arkit::weights().size(),
                face_arkit::pose_channels().size());
    if (out_path.empty()) return 0;

    Value document = Value::object();
    document.set("version", Value(int64_t{1}));
    document.set("fps", Value(fps));
    document.set("frames", Value(frames));
    Value names = Value::array();
    for (const face_arkit::Weight& weight : face_arkit::weights())
        names.push(Value(std::string(weight.name)));
    document.set("names", std::move(names));
    Value pose = Value::array();
    for (const std::string& name : face_arkit::pose_channels()) pose.push(Value(name));
    document.set("pose", std::move(pose));
    Value rows = Value::array();
    for (int64_t frame = 0; frame < frames; ++frame) {
        Value row = Value::array();
        for (size_t index = 0; index < face_arkit::weights().size(); ++index)
            row.push(Value(static_cast<double>(
                weights[static_cast<size_t>(frame) * face_arkit::weights().size() + index])));
        rows.push(std::move(row));
    }
    document.set("weights", std::move(rows));
    std::ofstream file(out_path, std::ios::binary);
    file << document.dump();
    std::printf("wrote %s\n", out_path.c_str());
    return 0;
}
