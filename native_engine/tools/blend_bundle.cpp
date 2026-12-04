// Portable Blender project for one take, or for a whole cast of takes.
//
// usage: blend_bundle --project <dir> --out <bundle dir> --model <npz> --engine <dir>
//                     (--prediction <npz> | --cast <cast.json>) [--scene-camera <json>]
//                     [--stem <name>] [--mesh] [--animate-camera 0|1]
//                     [--camera-scale <f>] [--prepend-tpose 1] [--profile <name>]
//                     [--blender <exe>]
//
// The bundle is a folder holding the source clip, the retargeted animation and the
// reconstructed camera; Blender itself turns that into the `.blend`. Mirrors
// `mocap/blend_export.py`, `mocap/blend_support.py` and the scene layout of
// `mocap/blend_multicam_export.py` from the reference: everything is built in a
// sibling `.partial` folder and renamed into place only once Blender has saved the
// project.
//
// `--cast` names several people (one prediction each) and puts them in one shared
// world, with the shared scene camera instead of one take's tracked camera. `--mesh`
// adds each person's body: the model's surface bound to the body's own rig, so the
// project carries a skinned character instead of bones alone.
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/blender.h"
#include "../src/json.h"
#include "../src/platform.h"
#include "../src/progress.h"
#include "../src/project.h"
#include "../src/smpl.h"

namespace fs = std::filesystem;
using jsonlite::Value;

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

// The scene builder reports through stdout markers; the server lifts the last
// `progress` line it sees, so they are re-emitted in that form.
void forward_marker(const std::string& line) {
    const std::string prefix = "@@BLEND@@";
    if (line.rfind(prefix, 0) != 0) return;
    Value event;
    std::string error;
    if (!Value::parse(line.substr(prefix.size()), event, error)) return;
    const Value* current = event.find("current");
    const Value* total = event.find("total");
    const Value* message = event.find("message");
    progress::report(current != nullptr ? current->integer64() : 0,
                     total != nullptr ? total->integer64() : 0,
                     message != nullptr ? message->text().c_str() : "blender");
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
}

// Runs one command to completion, tee-ing its output into `log_path`.
bool run_child(const std::string& executable, const std::vector<std::string>& arguments,
               const std::string& log_path, int& status, std::string& error) {
    platform::Pipe child;
    if (!platform::spawn_piped(executable, arguments, "", "", child, error)) {
        if (error.empty()) error = "cannot start the process";
        return false;
    }
    std::ofstream log;
    if (!log_path.empty()) log.open(log_path, std::ios::binary | std::ios::trunc);
    std::string carry;
    char buffer[4096];
    for (;;) {
        const int got = platform::read_some(child, buffer, sizeof(buffer));
        if (got <= 0) break;
        if (log) log.write(buffer, got);
        carry.append(buffer, static_cast<size_t>(got));
        size_t start = 0;
        for (size_t at = carry.find('\n', start); at != std::string::npos;
             at = carry.find('\n', start)) {
            forward_marker(carry.substr(start, at - start));
            start = at + 1;
        }
        carry.erase(0, start);
    }
    if (!carry.empty()) forward_marker(carry);
    platform::close_pipe(child);
    platform::wait(child.process, -1);
    status = platform::exit_code(child.process);
    platform::close_handle(child.process);
    return true;
}

std::string tail_of(const std::string& path, size_t limit) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    const std::streamoff from = size > static_cast<std::streamoff>(limit)
                                    ? size - static_cast<std::streamoff>(limit)
                                    : 0;
    stream.seekg(from);
    std::string text(static_cast<size_t>(size - from), '\0');
    stream.read(text.data(), static_cast<std::streamsize>(text.size()));
    return text;
}

bool copy_file_bytes(const fs::path& source, const fs::path& target, std::string& error) {
    std::ifstream input(source, std::ios::binary);
    if (!input) {
        error = "cannot read " + source.generic_string();
        return false;
    }
    std::ofstream output(target, std::ios::binary | std::ios::trunc);
    if (!output) {
        error = "cannot write " + target.generic_string();
        return false;
    }
    std::vector<char> buffer(4 * 1024 * 1024);
    size_t done = 0;
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = input.gcount();
        if (got <= 0) break;
        output.write(buffer.data(), got);
        done += static_cast<size_t>(got);
    }
    std::printf("bundle: copied %.1f MiB of source video\n",
                static_cast<double>(done) / (1024.0 * 1024.0));
    return output.good();
}

Value matrix_value(const double* values, int rows, int columns) {
    Value out = Value::array();
    for (int row = 0; row < rows; ++row) {
        Value line = Value::array();
        for (int column = 0; column < columns; ++column)
            line.push(Value(values[static_cast<size_t>(row) * static_cast<size_t>(columns) +
                                   static_cast<size_t>(column)]));
        out.push(std::move(line));
    }
    return out;
}

// One person in the bundle: who they are, which motion they carry and what the
// scene builder has to import for them.
struct Actor {
    std::string name;
    std::array<double, 3> color{0.85, 0.85, 0.88};
    std::string prediction;
    int frames = 0;
    std::string fbx;       // relative to the bundle folder
    std::string body;      // the body's own rig, bound by the skinned surface
    std::string geometry;  // skinned surface, relative
    std::string bind;      // bone names beside the animation, relative
    // An imported character stands in for the recorded body: its model file (PMX/VRM/GLB/FBX)
    // and the retargeted take that drives it, both relative to the bundle folder.
    std::string character_file;
    std::string character_kind;
    std::string character_take;
};

bool parse_color(const std::string& text, std::array<double, 3>& out) {
    if (text.size() != 7 || text[0] != '#') return false;
    for (int index = 0; index < 3; ++index) {
        const std::string pair = text.substr(static_cast<size_t>(1 + index * 2), 2);
        if (!std::isxdigit(static_cast<unsigned char>(pair[0])) ||
            !std::isxdigit(static_cast<unsigned char>(pair[1])))
            return false;
        out[static_cast<size_t>(index)] =
            static_cast<double>(std::stoi(pair, nullptr, 16)) / 255.0;
    }
    return true;
}

// The cast the server wrote for this export: one prediction per checked person.
bool read_cast(const std::string& path, std::vector<Actor>& actors, std::string& error) {
    Value document;
    std::string parse_error;
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot read the cast: " + path;
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    if (!Value::parse(text, document, parse_error) || !document.is_object()) {
        error = "the cast is not valid JSON";
        return false;
    }
    const Value* list = document.find("actors");
    if (list == nullptr || !list->is_array() || list->items().empty()) {
        error = "the cast names no people";
        return false;
    }
    for (const Value& entry : list->items()) {
        Actor actor;
        const Value* name = entry.find("name");
        const Value* color = entry.find("color");
        const Value* prediction = entry.find("prediction");
        if (name != nullptr && name->is_string()) actor.name = name->text();
        if (actor.name.empty()) actor.name = "Person " + std::to_string(actors.size() + 1);
        if (color != nullptr && color->is_string()) parse_color(color->text(), actor.color);
        if (prediction == nullptr || !prediction->is_string() || prediction->text().empty()) {
            error = "a cast entry has no motion";
            return false;
        }
        actor.prediction = prediction->text();
        actors.push_back(std::move(actor));
    }
    return true;
}

// A static camera published by the scene stages: `people_scene.json` holds the
// shared world-to-camera matrix and the intrinsics every actor was placed against.
bool read_scene_camera(const std::string& path, double view[16], double k[9],
                       std::string& error) {
    Value document;
    std::string parse_error;
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "no shared scene camera";
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    if (!Value::parse(text, document, parse_error) || !document.is_object()) {
        error = "the shared scene camera is not valid JSON";
        return false;
    }
    const Value* camera = document.find("world_to_camera");
    if (camera == nullptr || !camera->is_array() || camera->items().size() < 3 ||
        camera->items().size() > 4) {
        error = "the shared scene camera has no transform";
        return false;
    }
    for (int index = 0; index < 16; ++index) view[index] = 0.0;
    view[15] = 1.0;
    for (size_t row = 0; row < camera->items().size(); ++row) {
        const Value& line = camera->items()[row];
        if (!line.is_array() || line.items().size() != 4) {
            error = "the shared scene camera transform is malformed";
            return false;
        }
        for (int column = 0; column < 4; ++column)
            view[row * 4 + static_cast<size_t>(column)] = line.items()[column].number();
    }
    const Value* intrinsic = document.find("K");
    if (intrinsic == nullptr || !intrinsic->is_array() || intrinsic->items().size() != 3) {
        error = "the shared scene camera has no intrinsics";
        return false;
    }
    for (int row = 0; row < 3; ++row) {
        const Value& line = intrinsic->items()[static_cast<size_t>(row)];
        if (!line.is_array() || line.items().size() != 3) {
            error = "the shared scene camera intrinsics are malformed";
            return false;
        }
        for (int column = 0; column < 3; ++column)
            k[row * 3 + column] = line.items()[static_cast<size_t>(column)].number();
    }
    return true;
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
        case artifacts::Dtype::U32:
            return static_cast<double>(array->u32()[index]);
        default:
            return array->f32()[index];
    }
}

// The bind data `export_flow` publishes for a skinned surface: the body's own bone
// names, in the model's joint order, so the mesh's weights line up with the rig.
struct Bind {
    std::vector<std::string> names;
};

bool read_bind(const std::string& path, int joints, Bind& bind, std::string& error) {
    artifacts::Archive archive;
    if (!artifacts::load_any(path, archive, error)) {
        error = "bind: " + error;
        return false;
    }
    const artifacts::Array* names = archive.find("names");
    if (names == nullptr) {
        error = "bind: expected the bone names";
        return false;
    }
    const std::string joined = names->text();
    bind.names.clear();
    size_t start = 0;
    for (size_t at = joined.find('\n', start); at != std::string::npos;
         at = joined.find('\n', start)) {
        bind.names.push_back(joined.substr(start, at - start));
        start = at + 1;
    }
    if (start < joined.size()) bind.names.push_back(joined.substr(start));
    if (static_cast<int>(bind.names.size()) != joints) {
        error = "bind: the bone names do not match the rig";
        return false;
    }
    return true;
}

// The person's surface with the model's own skin weights, bound to the body rig
// `export_flow` writes next to the animation. Blender deforms it with an Armature
// modifier, so the project holds a real skinned character rather than a per-frame
// point cache, and the body follows the same linear blend skinning as the viewer.
bool bake_surface(smpl::Model& model, const std::vector<uint32_t>& triangles,
                  const Bind& bind, const Actor& actor, const fs::path& folder,
                  std::string& error) {
    artifacts::Archive input;
    if (!artifacts::load_any(actor.prediction, input, error)) {
        error = "surface: " + error;
        return false;
    }
    const artifacts::Array* shapes = input.find("shapes");
    const artifacts::Array* trans = input.find("trans");
    if (shapes == nullptr || trans == nullptr || shapes->dtype != artifacts::Dtype::F32 ||
        trans->count() % 3 != 0) {
        error = "surface: expected shapes and trans";
        return false;
    }
    const int frames = static_cast<int>(trans->count() / 3);
    const int joints = model.joints();
    if (frames != actor.frames || shapes->count() < model.shape_count()) {
        error = "surface: the motion does not match the model";
        return false;
    }
    if (static_cast<int>(bind.names.size()) != joints) {
        error = "surface: the bind data does not match the model";
        return false;
    }
    std::vector<float> betas(static_cast<size_t>(model.shape_count()), 0.0f);
    for (size_t index = 0; index < betas.size(); ++index)
        betas[index] = shapes->f32()[index];

    std::vector<double> identity(static_cast<size_t>(joints) * 9, 0.0);
    for (int joint = 0; joint < joints; ++joint)
        for (int axis = 0; axis < 3; ++axis)
            identity[static_cast<size_t>(joint) * 9 + axis * 3 + axis] = 1.0;
    const float origin[3] = {0.0f, 0.0f, 0.0f};
    std::vector<float> rest_surface;
    model.vertices(identity.data(), betas.data(), origin, 1, /*pose_blending=*/false,
                   rest_surface);

    const int count = model.vertex_count();
    artifacts::Archive geometry;
    artifacts::Array points = artifacts::Array::make_f32(
        "vertices", {static_cast<int64_t>(count), int64_t{3}});
    std::memcpy(points.bytes.data(), rest_surface.data(), rest_surface.size() * sizeof(float));
    geometry.add(std::move(points));
    artifacts::Array faces;
    faces.name = "faces";
    faces.dtype = artifacts::Dtype::U32;
    faces.shape = {static_cast<int64_t>(triangles.size() / 3), int64_t{3}};
    faces.itemsize = 4;
    faces.bytes.resize(triangles.size() * sizeof(uint32_t));
    std::memcpy(faces.bytes.data(), triangles.data(), faces.bytes.size());
    geometry.add(std::move(faces));
    artifacts::Array weights = artifacts::Array::make_f32(
        "weights", {static_cast<int64_t>(count), static_cast<int64_t>(joints)});
    for (size_t index = 0; index < static_cast<size_t>(count) * static_cast<size_t>(joints);
         ++index)
        weights.f32()[index] = static_cast<float>(model.weights()[index]);
    geometry.add(std::move(weights));
    std::string names;
    for (const std::string& name : bind.names) {
        if (!names.empty()) names += '\n';
        names += name;
    }
    geometry.add(artifacts::Array::make_text("names", names));

    std::error_code code;
    if (!artifacts::save_npz((folder / actor.geometry).generic_string(), geometry, error)) {
        error = "surface: " + error;
        return false;
    }
    std::printf("surface: %s frames=%d vertices=%d triangles=%zu bones=%d\n",
                actor.name.c_str(), frames, count, triangles.size() / 3, joints);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string project_text = option(argc, argv, "--project");
    const std::string out_text = option(argc, argv, "--out");
    const std::string prediction_text = option(argc, argv, "--prediction");
    const std::string cast_text = option(argc, argv, "--cast");
    const std::string model_text = option(argc, argv, "--model");
    const std::string engine_text = option(argc, argv, "--engine");
    if (project_text.empty() || out_text.empty() || model_text.empty() || engine_text.empty() ||
        (prediction_text.empty() && cast_text.empty())) {
        std::fprintf(stderr,
                     "usage: blend_bundle --project <dir> --out <bundle dir> --model <npz> "
                     "--engine <dir> (--prediction <npz> | --cast <cast.json>) "
                     "[--scene-camera <json>] [--stem <name>] [--mesh] [--origin] "
                     "[--animate-camera 0|1] [--camera-scale <f>] [--prepend-tpose 1] "
                     "[--profile <name>] [--blender <exe>]\n");
        std::fprintf(stderr, "received:");
        for (int index = 1; index < argc; ++index) std::fprintf(stderr, " [%s]", argv[index]);
        std::fprintf(stderr, "\n");
        return 2;
    }
    const fs::path project(project_text);
    const fs::path out(out_text);
    const fs::path staging(out_text + ".partial");
    std::string stem = option(argc, argv, "--stem");
    const std::string animate_text = option(argc, argv, "--animate-camera");
    const bool animate = animate_text.empty() || animate_text != "0";
    const bool with_mesh = flag(argc, argv, "--mesh");
    double scale = 1.0;
    if (const std::string text = option(argc, argv, "--camera-scale"); !text.empty())
        scale = std::stod(text);
    if (!std::isfinite(scale) || scale < 0.0 || scale > 100.0) {
        std::fprintf(stderr, "error: invalid camera movement scale\n");
        return 2;
    }
    const bool prepend_tpose = flag(argc, argv, "--prepend-tpose");
    const std::string profile = option(argc, argv, "--profile");
    // The character the project should carry instead of the recorded surface: the model file
    // (PMX/VRM/GLB/FBX) and the assembled character's rig and slot map, which the take is solved from.
    const std::string character_model = option(argc, argv, "--character");
    const std::string character_dir = option(argc, argv, "--character-dir");
    const std::string character_name = option(argc, argv, "--character-name");
    // The body and the camera must stand in one world. The take's own placed camera travels
    // beside the delivered BVH, which follows the export's origin setting, so the body is moved
    // with it; a shared scene camera is the cast's own world and the actors stay unshifted in it.
    const bool origin = flag(argc, argv, "--origin");
    const std::string scene_camera_text = option(argc, argv, "--scene-camera");
    std::error_code camera_code;
    bool placed_camera =
        scene_camera_text.empty() &&
        (fs::is_regular_file(project / "flow_camera.npz", camera_code) ||
         fs::is_regular_file(project / "motion_camera.npz", camera_code));
    std::string error;

    Value manifest;
    bool found = false;
    if (!project::read_json((project / "project.json").generic_string(), found, manifest, error) ||
        !found) {
        std::fprintf(stderr, "error: project.json: %s\n", error.c_str());
        return 1;
    }
    const double fps = manifest.find("fps") ? manifest.find("fps")->number() : 30.0;
    const int width =
        manifest.find("width") ? static_cast<int>(manifest.find("width")->integer64()) : 0;
    const int height =
        manifest.find("height") ? static_cast<int>(manifest.find("height")->integer64()) : 0;
    // The bundle covers the take, not the whole clip; the video keeps the clip it
    // came from and the scene builder starts it at the take's first frame.
    int take_begin = 0;
    if (const Value* window = manifest.find("person_frames"))
        if (window->is_array() && window->items().size() == 2)
            take_begin = static_cast<int>(window->items()[0].integer64());
    if (stem.empty()) stem = "RGB MoCap motion";

    // Character Foot lock: this tool solves the character take for the bundle, so the
    // project's correction setting has to be honoured here the way the take route honours
    // it — resolved up front, because a missing plan should stop the export before the
    // minutes-long animation pass, not after it.
    bool foot_lock = false;
    fs::path foot_contacts;
    double foot_source_floor = 0.0;
    bool foot_has_source_floor = false;
    bool foot_prefix_frame = false;
    if (const Value* correction = manifest.find("correction"))
        if (const Value* value = correction->find("character_foot_lock"))
            foot_lock = value->boolean();
    if (foot_lock) {
        std::error_code contact_code;
        const fs::path own = project / "corrected_initial.npz";
        const fs::path legacy = project / "corrected_initial_contacts.npz";
        if (fs::is_regular_file(own, contact_code))
            foot_contacts = own;
        else if (fs::is_regular_file(legacy, contact_code))
            foot_contacts = legacy;
        if (foot_contacts.empty()) {
            std::fprintf(stderr,
                         "error: character foot lock needs the correction's stances: "
                         "apply the correction first\n");
            return 1;
        }
        Value report;
        bool reported = false;
        if (project::read_json((project / "corrected_initial_correction.json").generic_string(),
                               reported, report, error) &&
            reported) {
            if (const Value* value = report.find("floor"))
                if (value->is_number()) {
                    foot_source_floor = value->number();
                    foot_has_source_floor = true;
                }
        }
        if (const Value* exported = manifest.find("export"))
            if (const Value* tpose = exported->find("tpose"))
                foot_prefix_frame = tpose->boolean();
    }

    // Who goes into the project: the cast the server wrote, or the one take this
    // command was given.
    std::vector<Actor> actors;
    if (!cast_text.empty()) {
        if (!read_cast(cast_text, actors, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 1;
        }
    } else {
        Actor actor;
        actor.name = stem;
        actor.prediction = prediction_text;
        actors.push_back(std::move(actor));
    }
    const bool whole_scene = actors.size() > 1 || !cast_text.empty();

    // Every take has to cover the same frames: they were reconstructed together and
    // the project's timeline is shared.
    for (size_t index = 0; index < actors.size(); ++index) {
        artifacts::Archive motion;
        if (!artifacts::load_any(actors[index].prediction, motion, error)) {
            std::fprintf(stderr, "error: prediction: %s\n", error.c_str());
            return 1;
        }
        const artifacts::Array* translation = motion.find("trans");
        if (translation == nullptr || translation->shape.size() != 3) {
            std::fprintf(stderr, "error: %s is not a FlowHMR motion\n",
                         actors[index].prediction.c_str());
            return 1;
        }
        actors[index].frames = static_cast<int>(translation->shape[1]);
        if (actors[index].frames <= 0 ||
            (!actors.empty() && actors[index].frames != actors[0].frames)) {
            std::fprintf(stderr, "error: the takes do not cover the same frames\n");
            return 1;
        }
        const std::string number = [&] {
            const std::string text = std::to_string(index + 1);
            return text.size() < 3 ? std::string(3 - text.size(), '0') + text : text;
        }();
        actors[index].fbx = whole_scene ? "animation_" + number + ".fbx" : "animation.fbx";
        actors[index].body = whole_scene ? "body_" + number + ".fbx" : "body.fbx";
        actors[index].geometry = "actor_" + number + ".npz";
        actors[index].bind = actors[index].fbx + ".bind.npz";
    }
    const int frames = actors.front().frames;
    if (frames <= 0 || width <= 0 || height <= 0 || !(fps > 0.0) || take_begin < 0) {
        std::fprintf(stderr, "error: the project manifest has no timing\n");
        return 1;
    }

    std::error_code code;
    fs::remove_all(staging, code);
    fs::create_directories(staging, code);
    if (code) {
        std::fprintf(stderr, "error: cannot create the bundle folder\n");
        return 1;
    }
    const auto fail = [&](const std::string& message) {
        std::fprintf(stderr, "error: %s\n", message.c_str());
        std::error_code cleanup;
        fs::remove_all(staging, cleanup);
        return 1;
    };

    if (!copy_file_bytes(project / "input.mp4", staging / "video.mp4", error))
        return fail(error);

    // -- one animation per person, exactly as the export stage writes it --------
    for (size_t index = 0; index < actors.size(); ++index) {
        const Actor& actor = actors[index];
        std::vector<std::string> arguments{"--model", model_text, "--prediction",
                                           actor.prediction, "--out",
                                           (staging / "motion.bvh").generic_string(),
                                           "--project", project_text};
        if (!profile.empty()) {
            arguments.push_back("--profile");
            arguments.push_back(profile);
        }
        if (origin && placed_camera) arguments.push_back("--origin");
        if (prepend_tpose) {
            arguments.push_back("--tpose");
            arguments.push_back("1");
        }
        arguments.push_back("--fbx");
        arguments.push_back((staging / actor.fbx).generic_string());
        // With a surface the project needs the body's own rig, because only that one
        // deforms the skin the way the model does; without one the retargeted
        // skeleton is the deliverable and is what the project shows.
        if (with_mesh) {
            arguments.push_back("--body");
            arguments.push_back((staging / actor.body).generic_string());
            arguments.push_back("--bind");
            arguments.push_back((staging / actor.bind).generic_string());
        } else {
            arguments.push_back("--fbx");
            arguments.push_back((staging / actor.fbx).generic_string());
        }
        progress::report(0, actors.size(), actors.size() > 1 ? "exporting animation" : nullptr);
        int status = 1;
        const std::string exporter =
            (fs::path(engine_text) / platform::exe("export_flow")).generic_string();
        if (!run_child(exporter, arguments, {}, status, error)) return fail(error);
        if (status != 0) return fail("the animation export failed");
        if (!character_model.empty()) {
            // The character is retargeted from the same BVH the deliverable is cut from, in the
            // character's own folder, so the project carries the take the page would play.
            const fs::path one(character_dir);
            if (character_dir.empty() || !fs::is_regular_file(one / "rig.json", code) ||
                !fs::is_regular_file(one / "map.json", code))
                return fail("the character has no rig or slot map");
            std::string ext = fs::path(character_model).extension().generic_string();
            for (char& letter : ext)
                letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
            if (ext.empty()) ext = ".pmx";
            const std::string bundled_model = "character" + ext;
            if (!copy_file_bytes(character_model, staging / bundled_model, error))
                return fail(error);
            std::string kind = (ext == ".pmx" || ext == ".pmd") ? "pmx" : ext.substr(1);
            // `--rig` is the character folder: the descriptor is read from rig.json and
            // rig.bin inside it.
            std::vector<std::string> retarget{"--source",
                                              (staging / "motion.bvh").generic_string(),
                                              "--rig",
                                              one.generic_string(),
                                              "--map",
                                              (one / "map.json").generic_string(),
                                              "--out",
                                              (staging / "character_take.bvh").generic_string(),
                                              "--out-fbx",
                                              (staging / "character_take.fbx").generic_string()};
            if (foot_lock) {
                retarget.push_back("--foot-lock");
                retarget.push_back("--contacts");
                retarget.push_back(foot_contacts.generic_string());
                if (foot_has_source_floor) {
                    retarget.push_back("--source-floor");
                    retarget.push_back(std::to_string(foot_source_floor));
                }
                if (foot_prefix_frame) {
                    retarget.push_back("--prefix-frames");
                    retarget.push_back("1");
                }
            }
            if (!run_child((fs::path(engine_text) / platform::exe("retarget_rig")).generic_string(),
                           retarget, {}, status, error))
                return fail(error);
            if (status != 0) return fail("the character retarget failed");
            Actor& named = actors[index];
            named.character_file = bundled_model;
            named.character_kind = kind;
            named.character_take = "character_take.fbx";
            named.fbx = named.character_take;
        }
        fs::remove(staging / "motion.bvh", code);
        const std::string rig = (staging / (with_mesh ? actor.body : actor.fbx)).generic_string();
        if (!fs::is_regular_file(rig, code)) return fail("the animation export wrote no rig");
        if (with_mesh && !fs::is_regular_file(staging / actor.bind, code))
            return fail("the animation export wrote no bind data");
    }

    // -- the camera the motion was reconstructed against ----------------------
    // A cast shares one static view; a single take carries its own tracked camera.
    std::vector<double> track(static_cast<size_t>(frames) * 16, 0.0);
    double k[9] = {0};
    bool bake_camera = false;
    // `motion_camera.npz` is the take's camera already placed in the motion's own world, beside
    // the delivered BVH; `flow_camera.npz` is the raw reconstruction track, whose world has the
    // camera at its origin and the actor another scene away, so it only stands in when the
    // export stage wrote no placed camera.
    if (!scene_camera_text.empty()) {
        if (!read_scene_camera(scene_camera_text, track.data(), k, error)) return fail(error);
        if (std::abs(k[1]) > 1e-6) return fail("the camera intrinsics carry skew");
    } else {
        artifacts::Archive camera_file;
        fs::path camera_source;
        if (fs::is_regular_file(staging / "motion_camera.npz", camera_code)) {
            camera_source = staging / "motion_camera.npz";
            placed_camera = true;
        } else if (fs::is_regular_file(project / "motion_camera.npz", camera_code)) {
            camera_source = project / "motion_camera.npz";
            placed_camera = true;
        } else {
            camera_source = project / "flow_camera.npz";
            placed_camera = false;
        }
        if (!artifacts::load_any(camera_source.generic_string(), camera_file, error))
            return fail("no camera track: " + error);
        const artifacts::Array* camera_track = camera_file.find("camera_RT_yup");
        if (camera_track == nullptr || camera_track->dtype != artifacts::Dtype::F32 ||
            camera_track->shape.size() != 3 || camera_track->shape[0] != frames ||
            camera_track->shape[1] != 4 || camera_track->shape[2] != 4)
            return fail("the camera track does not match the motion");
        const artifacts::Array* intrinsic = camera_file.find("K");
        if (intrinsic == nullptr || intrinsic->dtype != artifacts::Dtype::F32 ||
            intrinsic->count() < 9)
            return fail("the camera track has no intrinsics");
        for (int frame = 0; frame < frames; ++frame) {
            for (int cell = 0; cell < 16; ++cell)
                track[static_cast<size_t>(frame) * 16 + static_cast<size_t>(cell)] =
                    static_cast<double>(
                        camera_track->f32()[static_cast<size_t>(frame) * 16 +
                                            static_cast<size_t>(cell)]);
            // The raw reconstruction's translation is approximate display geometry; the scale
            // only shortens or stretches how far the camera appears to travel. A placed track
            // is already metric in the take's world and is carried as it stands.
            if (animate && !placed_camera) {
                for (int axis = 0; axis < 3; ++axis)
                    track[static_cast<size_t>(frame) * 16 + static_cast<size_t>(axis) * 4 + 3] *=
                        scale;
            } else if (!animate) {
                for (int cell = 0; cell < 16; ++cell)
                    track[static_cast<size_t>(frame) * 16 + static_cast<size_t>(cell)] =
                        track[static_cast<size_t>(cell)];
            }
        }
        bool moving = false;
        for (int frame = 1; frame < frames && !moving; ++frame)
            for (int cell = 0; cell < 16; ++cell)
                if (std::abs(track[static_cast<size_t>(frame) * 16 + static_cast<size_t>(cell)] -
                             track[static_cast<size_t>(cell)]) > 1e-9) {
                    moving = true;
                    break;
                }
        bake_camera = animate && moving;
        for (int cell = 0; cell < 9; ++cell)
            k[cell] = static_cast<double>(intrinsic->f32()[cell]);
        if (std::abs(k[1]) > 1e-6) return fail("the camera intrinsics carry skew");
    }
    if (bake_camera) {
        artifacts::Array baked = artifacts::Array::make_f32("camera", {frames, 4, 4});
        for (size_t cell = 0; cell < track.size(); ++cell)
            baked.f32()[cell] = static_cast<float>(track[cell]);
        if (!artifacts::save_npy((staging / "camera.npy").generic_string(), baked, error))
            return fail("cannot write the camera track: " + error);
    }

    // -- the body surface, when the bundle carries one -------------------------
    if (with_mesh) {
        smpl::Model model;
        if (!model.load(model_text, error)) return fail("surface: " + error);
        artifacts::Archive model_input;
        if (!artifacts::load_any(model_text, model_input, error))
            return fail("surface: " + error);
        const artifacts::Array* faces = model_input.find("f");
        if (faces == nullptr || faces->count() % 3 != 0)
            return fail("surface: the model has no faces");
        std::vector<uint32_t> triangles(static_cast<size_t>(faces->count()));
        for (size_t index = 0; index < triangles.size(); ++index)
            triangles[index] = static_cast<uint32_t>(value_at(faces, index));
        for (const Actor& actor : actors) {
            Bind bind;
            if (!read_bind((staging / actor.bind).generic_string(), model.joints(), bind, error))
                return fail(error);
            if (!bake_surface(model, triangles, bind, actor, staging, error)) return fail(error);
        }
    }

    // -- facial expression track, when the face stage ran ---------------------
    std::string face_arkit_file;
    {
        std::error_code face_code;
        const fs::path face_params = project / "face_params.npz";
        const fs::path existing_arkit = project / "face_arkit.json";
        const fs::path staged_arkit = staging / "face_arkit.json";
        const fs::path arkit_tool = fs::path(engine_text) / platform::exe("face_arkit_export");
        if (fs::is_regular_file(face_params, face_code) &&
            fs::is_regular_file(arkit_tool, face_code)) {
            int face_status = 1;
            std::string face_error;
            std::vector<std::string> face_args{"--input", face_params.generic_string(),
                                               "--out", staged_arkit.generic_string()};
            if (run_child(arkit_tool.generic_string(), face_args, {}, face_status, face_error) &&
                face_status == 0 && fs::is_regular_file(staged_arkit, face_code)) {
                face_arkit_file = "face_arkit.json";
            }
        } else if (fs::is_regular_file(existing_arkit, face_code)) {
            std::string copy_err;
            if (copy_file_bytes(existing_arkit, staged_arkit, copy_err))
                face_arkit_file = "face_arkit.json";
        }
    }

    // -- what the scene builder reads ----------------------------------------
    {
        Value job = Value::object();
        job.set("target", Value(stem + ".blend"));
        job.set("frames", Value(int64_t{frames}));
        job.set("fps", Value(fps));
        job.set("width", Value(int64_t{width}));
        job.set("height", Value(int64_t{height}));
        job.set("world_to_camera", matrix_value(track.data(), 4, 4));
        job.set("K", matrix_value(k, 3, 3));
        job.set("prepend_tpose", Value(prepend_tpose));
        job.set("video_offset", Value(int64_t{take_begin}));
        job.set("camera_track", bake_camera ? Value("camera.npy") : Value());
        if (!face_arkit_file.empty()) job.set("face_arkit", Value(face_arkit_file));
        job.set("camera_mode",
                Value(!scene_camera_text.empty()
                          ? "Stored FlowHMR camera; shared scene placement"
                          : (placed_camera ? "Camera placed in the take's world"
                                           : "Stored FlowHMR camera")));
        job.set("scene", Value(actors.size() > 1));
        job.set("mesh", Value(with_mesh));
        Value list = Value::array();
        for (const Actor& actor : actors) {
            Value entry = Value::object();
            entry.set("name", Value(actor.name));
            Value color = Value::array();
            for (const double channel : actor.color) color.push(Value(channel));
            entry.set("color", std::move(color));
            // The skeleton the scene imports: the body's rig when the surface is
            // skinned, otherwise the retargeted deliverable.
            entry.set("fbx", Value(with_mesh ? actor.body : actor.fbx));
            entry.set("first", Value(int64_t{0}));
            entry.set("end", Value(int64_t{frames}));
            if (!actor.character_take.empty()) {
                Value character = Value::object();
                character.set("file", Value(actor.character_file));
                character.set("kind", Value(actor.character_kind));
                if (actor.character_kind == "pmx")
                    character.set("pmx", Value(actor.character_file));
                character.set("take", Value(actor.character_take));
                if (!character_name.empty()) character.set("name", Value(character_name));
                entry.set("character", std::move(character));
            }
            if (with_mesh && actor.character_take.empty())
                entry.set("geometry", Value(actor.geometry));
            list.push(std::move(entry));
        }
        job.set("actors", std::move(list));
        if (!project::atomic_json((staging / "blend-job.json").generic_string(), job, error))
            return fail("cannot write the Blender job: " + error);

        Value report = Value::object();
        report.set("frames", Value(int64_t{frames}));
        report.set("fps", Value(fps));
        report.set("video_start_frame", Value(int64_t{prepend_tpose ? 1 : 0}));
        report.set("camera_mode",
                   Value(!scene_camera_text.empty()
                             ? "Stored FlowHMR camera; shared scene placement"
                             : (placed_camera ? "Camera placed in the take's world"
                                              : "Stored FlowHMR camera")));
        report.set("animate_camera", Value(!scene_camera_text.empty() ? false : animate));
        report.set("camera_movement_baked", Value(bake_camera));
        report.set("camera_movement_scale", Value(scale));
        report.set("camera_translation",
                   Value(placed_camera && scene_camera_text.empty()
                             ? "Camera placed in the motion's world; travel follows the export setting"
                             : "Approximate display estimate, not measured metric camera motion"));
        report.set("actors", Value(int64_t{static_cast<int64_t>(actors.size())}));
        report.set("surface", Value(with_mesh ? "SMPL-H surface skinned to the export rig"
                                              : "Skeleton only"));
        if (!project::atomic_json((staging / "camera_report.json").generic_string(), report,
                                  error))
            return fail("cannot write the camera report: " + error);

        std::ofstream readme(staging / "README.txt", std::ios::binary);
        readme << "Open " << stem << ".blend in Blender 4.5 or newer.\n"
               << "Keep video.mp4 beside the .blend file when moving this folder.\n"
               << "Numpad 0: camera view. Space: playback. The video is a viewport "
                  "background, not a render background.\n"
               << "The source armature"
               << (actors.size() > 1 ? "es are" : " is")
               << " editable. An optional T-pose is one extra animation frame; the video "
                  "starts after it.\n";
        if (with_mesh)
            readme << "Each body is skinned to its skeleton (Armature modifier, one "
                      "vertex group per bone), so bones move the surface.\n";
        readme << "Camera movement may include reconstruction error and arbitrary scale; "
                  "it is not measured calibration.\n"
               << "See camera_report.json. Source motion and original camera files were "
                  "not changed.\n";
        if (!readme.good()) return fail("cannot write README.txt");
    }

    // -- Blender saves the project itself ------------------------------------
    // The deployment owns this path: a `--blender` override for development, then
    // whatever the operator provisioned (see `src/blender.h`).
    std::string blender_path = option(argc, argv, "--blender");
    std::error_code blender_code;
    if (blender_path.empty() || !fs::is_regular_file(blender_path, blender_code))
        blender_path = blender::locate(fs::path(engine_text).parent_path().generic_string());
    if (blender_path.empty())
        return fail("Blender is not provisioned. Unpack a portable Blender 4.5+ in "
                    "tools/blender/ beside the application, or set RGB_MOCAP_BLENDER to "
                    "its Blender executable.");
    const std::string& blender = blender_path;
    const std::string script = (fs::path(engine_text) / "blend_export_scene.py").generic_string();
    if (!fs::is_regular_file(script, code))
        return fail("the Blender scene builder is missing from the engine folder");
    // Factory settings and no auto-exec: the builder only touches this folder.
    const std::vector<std::string> arguments{
        "-b", "--factory-startup", "--disable-autoexec", "--threads", "3",
        "--python-exit-code", "1", "--python", script, "--", staging.generic_string()};
    progress::report(0, 0, "building the Blender project");
    int status = 1;
    if (!run_child(blender, arguments, (staging / "blender.log").generic_string(), status, error))
        return fail(error);
    if (status != 0) {
        const std::string detail = tail_of((staging / "blender.log").generic_string(), 2000);
        return fail("Blender could not build the project: " + detail);
    }
    if (!fs::is_regular_file(staging / (stem + ".blend"), code))
        return fail("Blender did not save the project");
    for (const char* name : {"blend-job.json", "blender.log", "camera.npy",
                             "motion_camera.npz", "face_arkit.json"})
        fs::remove(staging / name, code);
    for (const Actor& actor : actors) {
        if (actor.character_take.empty()) fs::remove(staging / actor.fbx, code);
        fs::remove(staging / actor.bind, code);
        if (with_mesh) fs::remove(staging / actor.body, code);
    }
    if (with_mesh)
        for (const Actor& actor : actors) fs::remove(staging / actor.geometry, code);

    fs::remove_all(out, code);
    fs::rename(staging, out, code);
    if (code) return fail("cannot publish the bundle: " + code.message());
    std::printf("blend: %s frames=%d fps=%.3f actors=%zu mesh=%d blender=%s\n",
                (out / (stem + ".blend")).generic_string().c_str(), frames, fps, actors.size(),
                with_mesh ? 1 : 0, blender.c_str());
    return 0;
}
