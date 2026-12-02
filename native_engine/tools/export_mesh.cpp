// Skinned surface for the browser preview, without Python in the loop.
//
// usage: export_mesh --model SMPLH.npz --prediction motion.npz --out <project dir>
//
// Writes `motion_vertices.f32` (frames x vertices x 3), `motion_faces.u32`
// (triangles x 3) and `motion_mesh.json`, which records the layout and the
// receipts the two inputs came from. The viewer streams the raw arrays and draws
// them directly; nothing here retargets or smooths the surface.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/json.h"
#include "../src/project.h"
#include "../src/smpl.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool flag(int argc, char** argv, const char* name) {
    for (int index = 1; index < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return true;
    return false;
}

double value_at(const artifacts::Array* array, size_t index) {
    switch (array->dtype) {
        case artifacts::Dtype::F64:
            return array->f64()[index];
        case artifacts::Dtype::I64:
            return static_cast<double>(array->i64()[index]);
        case artifacts::Dtype::I32: {
            int32_t value = 0;
            std::memcpy(&value, array->bytes.data() + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
        default:
            return array->f32()[index];
    }
}

bool write_bytes(const std::string& path, const void* data, size_t size, std::string& error) {
    const std::string temporary = path + ".tmp";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream || !stream.write(static_cast<const char*>(data),
                                     static_cast<std::streamsize>(size))) {
            error = "mesh: cannot write " + temporary;
            return false;
        }
    }
    std::error_code code;
    std::filesystem::remove(path, code);
    std::filesystem::rename(temporary, path, code);
    if (code) {
        error = "mesh: cannot replace " + path;
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model_text = option(argc, argv, "--model");
    const std::string prediction_text = option(argc, argv, "--prediction");
    const std::string out_text = option(argc, argv, "--out");
    if (model_text.empty() || prediction_text.empty() || out_text.empty()) {
        std::fprintf(stderr, "usage: export_mesh --model <model.npz> --prediction <motion.npz> "
                             "--out <project dir>\n");
        return 2;
    }
    std::string error;
    smpl::Model model;
    if (!model.load(model_text, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    artifacts::Archive input;
    if (!artifacts::load_any(prediction_text, input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* rot6d = input.find("rot6d");
    const artifacts::Array* shapes = input.find("shapes");
    const artifacts::Array* trans = input.find("trans");
    if (rot6d == nullptr || shapes == nullptr || trans == nullptr) {
        std::fprintf(stderr, "error: expected rot6d, shapes and trans\n");
        return 1;
    }
    const int frames = static_cast<int>(trans->count() / 3);
    if (frames <= 0 || static_cast<int>(rot6d->count()) % (frames * 6) != 0 ||
        shapes->count() % model.shape_count() != 0) {
        std::fprintf(stderr, "error: inconsistent motion sizes\n");
        return 1;
    }
    const int joints = static_cast<int>(rot6d->count() / (frames * 6));
    if (joints < model.joints()) {
        std::fprintf(stderr, "error: the motion has fewer joints than the model\n");
        return 1;
    }
    std::vector<double> matrices(static_cast<size_t>(frames) * joints * 9, 0.0);
    smpl::rot6d_to_matrix(rot6d->f32(), frames * joints, matrices);
    std::vector<float> betas(static_cast<size_t>(model.shape_count()));
    for (size_t index = 0; index < betas.size(); ++index) betas[index] = static_cast<float>(
        value_at(shapes, index % static_cast<size_t>(shapes->count())));
    std::vector<float> translations(static_cast<size_t>(frames) * 3, 0.0f);
    for (size_t index = 0; index < translations.size(); ++index)
        translations[index] = static_cast<float>(value_at(trans, index));

    if (flag(argc, argv, "--origin")) {
        // The delivered BVH puts its first frame at x = z = 0; the surface has to follow it, or
        // the viewport draws the body a scene away from its own skeleton. The origin is read
        // before the loop: shifting frame 0 first would leave every later frame subtracting its
        // own already-zeroed value.
        const float origin_x = translations[0];
        const float origin_z = translations[2];
        for (int frame = 0; frame < frames; ++frame) {
            translations[static_cast<size_t>(frame) * 3] -= origin_x;
            translations[static_cast<size_t>(frame) * 3 + 2] -= origin_z;
        }
    }

    // The FlowHMR chain skins without pose correctives, so the preview matches it.
    std::vector<float> surface;
    model.vertices(matrices.data(), betas.data(), translations.data(), frames,
                   /*pose_blending=*/false, surface);

    // Faces come from the model file itself.
    artifacts::Archive model_input;
    if (!artifacts::load_any(model_text, model_input, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* faces = model_input.find("f");
    if (faces == nullptr) {
        std::string names;
        for (const artifacts::Array& array : model_input.arrays)
            names += (names.empty() ? "" : ", ") + array.name;
        std::fprintf(stderr, "error: the model has no faces (members: %s, skipped %d)\n",
                     names.c_str(), model_input.skipped);
        return 1;
    }
    std::vector<uint32_t> triangles(static_cast<size_t>(faces->count()));
    if (faces->dtype == artifacts::Dtype::U32) {
        std::memcpy(triangles.data(), faces->u32(), triangles.size() * sizeof(uint32_t));
    } else {
        for (size_t index = 0; index < triangles.size(); ++index)
            triangles[index] = static_cast<uint32_t>(value_at(faces, index));
    }

    const std::filesystem::path root(out_text);
    std::error_code code;
    std::filesystem::create_directories(root, code);
    const std::string vertices_name = "motion_vertices.f32";
    const std::string faces_name = "motion_faces.u32";
    if (!write_bytes((root / vertices_name).string(), surface.data(),
                     surface.size() * sizeof(float), error) ||
        !write_bytes((root / faces_name).string(), triangles.data(),
                     triangles.size() * sizeof(uint32_t), error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    jsonlite::Value record = jsonlite::Value::object();
    record.set("version", jsonlite::Value(int64_t{1}));
    record.set("frames", jsonlite::Value(frames));
    record.set("vertex_count", jsonlite::Value(model.vertex_count()));
    record.set("triangle_count", jsonlite::Value(static_cast<int64_t>(triangles.size() / 3)));
    record.set("vertices", jsonlite::Value(vertices_name));
    record.set("triangles", jsonlite::Value(faces_name));
    record.set("geometry",
               jsonlite::Value("SMPL-H LBS with shape correctives; no pose blend, retarget or "
                               "smoothing"));
    project::Stat source_receipt;
    if (project::file_stat(prediction_text, source_receipt)) {
        jsonlite::Value stamp = jsonlite::Value::array();
        stamp.push(jsonlite::Value(source_receipt.size));
        stamp.push(jsonlite::Value(source_receipt.modified));
        record.set("source", std::move(stamp));
    }
    project::Stat model_receipt;
    if (project::file_stat(model_text, model_receipt)) {
        jsonlite::Value stamp = jsonlite::Value::array();
        stamp.push(jsonlite::Value(model_receipt.size));
        stamp.push(jsonlite::Value(model_receipt.modified));
        record.set("model", std::move(stamp));
    }
    if (!project::atomic_json((root / "motion_mesh.json").string(), record, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("mesh frames=%d vertices=%d triangles=%zu\n", frames, model.vertex_count(),
                triangles.size() / 3);
    return 0;
}
