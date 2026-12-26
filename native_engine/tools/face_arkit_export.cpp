// The face stage's channels as ARKit blendshape weights, for a blendshape head.
//
// usage: face_arkit_export (--face face_params.npz | --gnm face_gnm.npz)
//                          [--glb head.glb|head.vrm] [--names list.json]
//                          [--mmd-morphs] [--out face_arkit.json]
// With `--gnm`, the 52 ARKit weights come straight from the GNM backend's
// face_gnm.npz `arkit` track (GNM expression -> OpenXR mapper -> ARKit-52)
// instead of the 24-channel -> ARKit table.
//
// The document names the whole ARKit vocabulary (a `.vrm` works as the head: it is a GLB), and
// `--names` replaces it with a target rig's own list — any count, either spelling of a side — so a
// rig that ships 52, 57 or a hundred weights is driven by the keys it actually has. The head is
// read for its blendshape names (`mesh.extras.targetNames`), so a weight the model cannot show is
// reported instead of written as if it existed. Head yaw, pitch and roll are a pose, not a
// weight, and are reported separately. A PMX rig speaks MMD's Japanese morph names, which no
// ARKit weight matches: `--mmd-morphs` fills such a name from the aliases in face_arkit — the
// ARKit weights that drive the morph, a side pair as the larger of the two.
#include <algorithm>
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

// A target rig's own weight names: a JSON array of strings, or one name per line.
std::vector<std::string> vocabulary(const std::string& path) {
    const std::string text = read_text(path);
    std::vector<std::string> names;
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && text[first] == '[') {
        Value document;
        std::string error;
        if (!Value::parse(text, document, error)) return names;
        for (const Value& name : document.items())
            if (name.is_string() && !name.text().empty()) names.push_back(name.text());
        return names;
    }
    size_t at = 0;
    while (at < text.size()) {
        const size_t end = text.find('\n', at);
        std::string line = text.substr(at, end == std::string::npos ? std::string::npos : end - at);
        at = end == std::string::npos ? text.size() : end + 1;
        const size_t from = line.find_first_not_of(" \t\r,");
        const size_t to = line.find_last_not_of(" \t\r,");
        if (from == std::string::npos) continue;
        line = line.substr(from, to - from + 1);
        if (line.front() == '"' && line.back() == '"' && line.size() > 1)
            line = line.substr(1, line.size() - 2);
        if (!line.empty()) names.push_back(line);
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
    const std::string gnm_path = option(argc, argv, "--gnm");
    const std::string glb_path = option(argc, argv, "--glb");
    const std::string names_path = option(argc, argv, "--names");
    const std::string coverage_path = option(argc, argv, "--coverage");
    const std::string out_path = option(argc, argv, "--out");
    bool mmd_morphs = false;
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], "--mmd-morphs") == 0) mmd_morphs = true;
    if (face_path.empty() && gnm_path.empty()) {
        std::fprintf(stderr,
                     "usage: face_arkit_export (--face <face_params.npz> | --gnm <face_gnm.npz>) "
                     "[--glb <head.glb|head.vrm>] [--names <list.json|list.txt>] [--mmd-morphs] "
                     "[--coverage <coverage.json>] [--out <face_arkit.json>]\n");
        return 2;
    }
    std::string error;
    const bool use_gnm = !gnm_path.empty();
    int64_t frames = 0;
    double fps = 30.0;
    size_t table_columns = 0;
    std::vector<std::string> table_names;
    std::vector<float> weights;
    if (use_gnm) {
        artifacts::Archive gnm;
        if (!artifacts::load_any(gnm_path, gnm, error)) {
            std::fprintf(stderr, "face_arkit_export: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* arkit = gnm.find("arkit");
        const size_t canonical_count = face_arkit::canonical().size();
        if (arkit == nullptr || canonical_count == 0 ||
            arkit->count() % static_cast<int64_t>(canonical_count) != 0) {
            std::fprintf(stderr,
                         "face_arkit_export: --gnm needs an arkit track (frames x %zu)\n",
                         canonical_count);
            return 1;
        }
        frames = arkit->count() / static_cast<int64_t>(canonical_count);
        table_columns = canonical_count;
        table_names = face_arkit::canonical();
        weights.resize(static_cast<size_t>(frames) * canonical_count);
        for (size_t index = 0; index < weights.size(); ++index) {
            const double value = number_at(arkit, index);
            weights[index] = static_cast<float>(std::min(1.0, std::max(0.0, value)));
        }
        if (const artifacts::Array* rate = gnm.find("fps"))
            if (rate->count() > 0) fps = number_at(rate, 0);
    } else {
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
        frames = values->shape[0];
        std::vector<float> channels(static_cast<size_t>(frames) * face::names().size(), 0.0f);
        for (size_t index = 0; index < channels.size(); ++index)
            channels[index] = static_cast<float>(number_at(values, index));
        if (const artifacts::Array* rate = face.find("fps"))
            if (rate->count() > 0) fps = number_at(rate, 0);
        table_columns = face_arkit::weights().size();
        table_names.reserve(table_columns);
        for (const face_arkit::Weight& weight : face_arkit::weights())
            table_names.push_back(weight.name);
        weights = face_arkit::compute(channels, frames);
    }

    // The document speaks the whole ARKit set, not just the 28 names this stage drives: a consumer
    // reads a fixed vocabulary and finds a zero where the mapping has nothing to say. `--names`
    // replaces that vocabulary with the target rig's own — any list, any spelling of a side — and a
    // supplied head narrows whatever the vocabulary is to the names it can actually show.
    std::vector<std::string> model_names;
    if (!glb_path.empty()) model_names = blendshape_names(glb_path);
    std::vector<std::string> output_names =
        names_path.empty() ? face_arkit::canonical() : vocabulary(names_path);
    if (output_names.empty()) {
        std::fprintf(stderr, "face_arkit_export: --names %s holds no names\n",
                     names_path.c_str());
        return 1;
    }
    std::vector<std::string> absent;
    const std::vector<std::string> asked_names = output_names;
    const size_t asked = output_names.size();
    if (!glb_path.empty()) {
        // A head with no shapes at all narrows the list to nothing, which is the honest answer:
        // the caller asked for a vocabulary this file cannot show.
        std::set<std::string> shown;
        for (const std::string& name : model_names) shown.insert(face_arkit::key(name));
        std::vector<std::string> kept;
        for (const std::string& name : output_names)
            if (shown.count(face_arkit::key(name)) != 0) kept.push_back(name);
        output_names.swap(kept);
        if (use_gnm) {
            std::set<std::string> shown_keys;
            for (const std::string& name : model_names) shown_keys.insert(face_arkit::key(name));
            for (const std::string& name : face_arkit::canonical())
                if (shown_keys.count(face_arkit::key(name)) == 0) absent.push_back(name);
        } else {
            absent = face_arkit::missing(model_names);
        }
        std::printf("head: %zu blendshapes, %zu names asked for, %zu the head cannot show; "
                    "%zu written\n",
                    model_names.size(), asked, absent.size(), output_names.size());
        for (const std::string& name : absent) std::printf("  not in the head: %s\n", name.c_str());
    }
    // What a caller needs to decide whether the head is suitable, in one file: the vocabulary it
    // was asked for, what it can show, and what it cannot. A page offering "export a face blend"
    // reads this rather than scraping the log.
    if (!coverage_path.empty()) {
        Value coverage = Value::object();
        coverage.set("head", Value(static_cast<int64_t>(model_names.size())));
        coverage.set("asked", Value(static_cast<int64_t>(asked)));
        Value written_names = Value::array();
        for (const std::string& name : output_names) written_names.push(Value(name));
        coverage.set("written", std::move(written_names));
        // Every name the caller asked for that the head cannot show — the vocabulary, not only the
        // 28 the mapping drives: a consumer of the file is told which keys it will not get.
        std::set<std::string> shown_keys;
        for (const std::string& name : output_names) shown_keys.insert(face_arkit::key(name));
        Value missing_names = Value::array();
        for (const std::string& name : asked_names)
            if (shown_keys.count(face_arkit::key(name)) == 0) missing_names.push(Value(name));
        coverage.set("missing", std::move(missing_names));
        std::ofstream file(coverage_path, std::ios::binary);
        file << coverage.dump();
    }

    // Which driven weight fills each output name; -1 is a name this stage leaves at zero.
    std::vector<int> source(output_names.size(), -1);
    for (size_t slot = 0; slot < output_names.size(); ++slot)
        for (size_t index = 0; index < table_names.size(); ++index)
            if (face_arkit::key(output_names[slot]) == face_arkit::key(table_names[index])) {
                source[slot] = static_cast<int>(index);
                break;
            }

    // An MMD alias fills a name the ARKit mapping cannot: the sources resolve to the driven
    // weights to take the larger of, and a name no alias matches stays at zero.
    std::vector<int> mmd_first(output_names.size(), -1);
    std::vector<int> mmd_second(output_names.size(), -1);
    if (mmd_morphs) {
        for (size_t slot = 0; slot < output_names.size(); ++slot) {
            if (source[slot] >= 0) continue;
            const std::string wanted = face_arkit::key(output_names[slot]);
            for (const face_arkit::MmdMorph& morph : face_arkit::mmd_morphs()) {
                if (face_arkit::key(morph.morph) != wanted) continue;
                for (size_t index = 0; index < table_names.size(); ++index) {
                    const char* name = table_names[index].c_str();
                    if (std::strcmp(name, morph.first) == 0 && mmd_first[slot] < 0)
                        mmd_first[slot] = static_cast<int>(index);
                    if (morph.second != nullptr && std::strcmp(name, morph.second) == 0 &&
                        mmd_second[slot] < 0)
                        mmd_second[slot] = static_cast<int>(index);
                }
                break;
            }
        }
    }

    const size_t driven = static_cast<size_t>(std::count_if(
        source.begin(), source.end(), [](int index) { return index >= 0; }));
    const size_t aliased = static_cast<size_t>(std::count_if(
        mmd_first.begin(), mmd_first.end(), [](int index) { return index >= 0; }));
    std::printf("frames=%lld fps=%.3f weights=%zu driven=%zu mmd=%zu pose_channels=%zu\n",
                static_cast<long long>(frames), fps, output_names.size(), driven + aliased,
                aliased, face_arkit::pose_channels().size());
    if (out_path.empty()) return 0;

    Value document = Value::object();
    document.set("version", Value(int64_t{1}));
    document.set("fps", Value(fps));
    document.set("frames", Value(frames));
    Value names = Value::array();
    for (const std::string& name : output_names) names.push(Value(name));
    document.set("names", std::move(names));
    Value pose = Value::array();
    for (const std::string& name : face_arkit::pose_channels()) pose.push(Value(name));
    document.set("pose", std::move(pose));
    Value rows = Value::array();
    const size_t table = table_columns;
    for (int64_t frame = 0; frame < frames; ++frame) {
        Value row = Value::array();
        for (size_t slot = 0; slot < output_names.size(); ++slot) {
            double value = 0.0;
            if (mmd_first[slot] >= 0) {
                value = weights[static_cast<size_t>(frame) * table +
                                static_cast<size_t>(mmd_first[slot])];
                if (mmd_second[slot] >= 0)
                    value = std::max(value, static_cast<double>(
                                                weights[static_cast<size_t>(frame) * table +
                                                        static_cast<size_t>(mmd_second[slot])]));
            } else if (source[slot] >= 0) {
                value = weights[static_cast<size_t>(frame) * table +
                                static_cast<size_t>(source[slot])];
            }
            row.push(Value(value));
        }
        rows.push(std::move(row));
    }
    document.set("weights", std::move(rows));
    std::ofstream file(out_path, std::ios::binary);
    file << document.dump();
    std::printf("wrote %s\n", out_path.c_str());
    return 0;
}
