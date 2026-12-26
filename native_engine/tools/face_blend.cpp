// Build the face Blender project: a head with the project's expression animation keyed on it.
//
// usage: face_blend --source <head.vrm|.glb|.fbx> --arkit <face_arkit.json>
//                   [--points <face_points.json>] [--rig <face_rig.json>] [--scale 0.063]
//                   --out <project.blend> [--stem <name>] [--engine <folder>] [--blender <exe>]
//
// The scene is assembled inside Blender by `face_blend_scene.py`, which runs the same importers a
// user runs by hand. This stage owns what must not be trusted to the scene script: finding
// Blender, staging the file so a failed run leaves nothing behind, and checking that what came
// back is a `.blend` the importer can open.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/blender.h"
#include "../src/platform.h"

namespace fs = std::filesystem;

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string tail_of(const fs::path& path, size_t limit) {
    const std::string text = read_text(path);
    if (text.size() <= limit) return text;
    return "..." + text.substr(text.size() - limit);
}

bool run_child(const std::string& executable, const std::vector<std::string>& arguments,
               const std::string& log_path, int& status, std::string& error) {
    platform::Pipe child;
    if (!platform::spawn_piped(executable, arguments, "", "", child, error)) {
        if (error.empty()) error = "cannot start the process";
        return false;
    }
    std::ofstream log;
    if (!log_path.empty()) log.open(log_path, std::ios::binary | std::ios::trunc);
    char buffer[4096];
    for (;;) {
        const int got = platform::read_some(child, buffer, sizeof(buffer));
        if (got <= 0) break;
        if (log) log.write(buffer, got);
        std::fwrite(buffer, 1, static_cast<size_t>(got), stdout);
    }
    platform::close_pipe(child);
    platform::wait(child.process, -1);
    status = platform::exit_code(child.process);
    platform::close_handle(child.process);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string source_text = option(argc, argv, "--source");
    const std::string flame_text = option(argc, argv, "--flame-mesh");
    const std::string out_text = option(argc, argv, "--out");
    // A submitted blendshape head or the native FLAME head: the scene builder accepts one.
    if (out_text.empty() || (source_text.empty() && flame_text.empty())) {
        std::fprintf(stderr,
                     "usage: face_blend (--source <head.vrm> | --flame-mesh <flame.npz>) "
                     "--out <project.blend>\n"
                     "         [--arkit <json>] [--points <json>] [--rig <json>] [--scale 0.063]\n");
        return 2;
    }
    std::error_code code;
    for (const std::string& input : {source_text, flame_text}) {
        if (!input.empty() && !fs::is_regular_file(input, code)) {
            std::fprintf(stderr, "error: no such file: %s\n", input.c_str());
            return 1;
        }
    }

    std::string engine_folder = option(argc, argv, "--engine");
    if (engine_folder.empty()) engine_folder = fs::path(argv[0]).parent_path().generic_string();
    std::string script = option(argc, argv, "--script");
    if (script.empty()) script = (fs::path(engine_folder) / "face_blend_scene.py").generic_string();
    if (!fs::is_regular_file(script, code)) {
        std::fprintf(stderr, "error: face_blend_scene.py is missing (%s). It installs beside the "
                             "engine executables.\n", script.c_str());
        return 1;
    }

    std::string blender_path = option(argc, argv, "--blender");
    if (blender_path.empty() || !fs::is_regular_file(blender_path, code))
        blender_path = blender::locate(engine_folder);
    if (blender_path.empty()) {
        std::fprintf(stderr, "error: Blender is not provisioned. Unpack a portable Blender 4.5+ "
                             "beside the application, or set RGB_MOCAP_BLENDER.\n");
        return 1;
    }

    // A partial `.blend` must never look like a deliverable: build beside the target, then move.
    const fs::path out(out_text);
    const fs::path staging = out.string() + ".partial";
    fs::remove(staging, code);
    fs::create_directories(out.parent_path(), code);

    std::vector<std::string> arguments{
        "-b", "--factory-startup", "--disable-autoexec", "--threads", "4",
        "--python-exit-code", "1", "--python", script, "--",
        "--source", source_text, "--out", staging.generic_string()};
    for (const char* name : {"--arkit", "--points", "--rig", "--scale", "--stem", "--flame-mesh"}) {
        const std::string value = option(argc, argv, name);
        if (!value.empty()) {
            arguments.push_back(name);
            arguments.push_back(value);
        }
    }

    const std::string log_path = out.string() + ".log";
    int status = 1;
    std::string error;
    if (!run_child(blender_path, arguments, log_path, status, error)) {
        fs::remove(staging, code);
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (status != 0 || !fs::is_regular_file(staging, code)) {
        std::fprintf(stderr, "error: Blender could not build the face project: %s\n",
                     tail_of(log_path, 1200).c_str());
        fs::remove(staging, code);
        return 1;
    }
    fs::remove(out, code);
    fs::rename(staging, out, code);
    if (code) {
        std::fprintf(stderr, "error: cannot publish %s: %s\n", out.string().c_str(),
                     code.message().c_str());
        return 1;
    }
    std::printf("wrote %s (%lld bytes)\n", out.generic_string().c_str(),
                static_cast<long long>(fs::file_size(out, code)));
    return 0;
}
