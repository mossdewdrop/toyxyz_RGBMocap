// Import a character rig into a project folder, as a stage.
//
// usage: rig_import --source <character.fbx|character.pmx> --out <folder>
//                   [--copy-textures] [--kind fbx|pmx] [--blender <exe>]
//                   [--script <rig_import.py>]
//
// The descriptor itself is produced inside Blender by `rig_import.py`, the same way
// the portable project is produced by `blend_export_scene.py`. This stage owns the
// parts that must not be trusted to the script: the staging folder, the atomic
// rename, and the validation of what came back — a character the mapper cannot
// load must fail here, not halfway through a retarget.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/blender.h"
#include "../src/json.h"
#include "../src/platform.h"
#include "../src/rig_map.h"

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

// Runs a child and forwards its stdout so progress reaches the caller.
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
        // The importer is quiet apart from its @@RIG@@ lines, which are worth showing.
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
    const std::string out_text = option(argc, argv, "--out");
    if (source_text.empty() || out_text.empty()) {
        std::fprintf(stderr, "usage: rig_import --source <character.fbx> --out <folder> "
                             "[--copy-textures] [--kind fbx] [--blender <exe>]\n");
        return 2;
    }
    // Both paths are made absolute before anything else: the publish step re-bases
    // the texture files with fs::relative against the staging folder, and a relative
    // argument turns every re-based name empty — the copies vanished with it,
    // silently, whenever the caller (a server started with `--root .`) passed a
    // relative path. The folder layouts themselves are unaffected.
    const fs::path source = fs::absolute(fs::path(source_text));
    const fs::path out = fs::absolute(fs::path(out_text));
    std::error_code code;
    if (!fs::is_regular_file(source, code)) {
        std::fprintf(stderr, "error: no such file: %s\n", source_text.c_str());
        return 1;
    }
    // The kind follows the file name; the script sniffs the header too, which is what
    // covers a PMX that was uploaded under some other extension.
    std::string kind = option(argc, argv, "--kind");
    if (kind.empty()) {
        std::string extension = source.extension().generic_string();
        for (char& letter : extension)
            letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
        kind = extension == ".pmx" ? "pmx" : "fbx";
    }

    // The script travels beside the engine executables, as data. `--engine` is how
    // every other Blender stage names that folder; the running executable's own
    // folder is the fallback when the stage is started by hand.
    std::string engine_folder = option(argc, argv, "--engine");
    if (engine_folder.empty())
        engine_folder = fs::path(argv[0]).parent_path().generic_string();
    std::string script = option(argc, argv, "--script");
    if (script.empty())
        script = (fs::path(engine_folder) / "rig_import.py").generic_string();
    if (!fs::is_regular_file(script, code)) {
        std::fprintf(stderr,
                     "error: rig_import.py is missing (%s). It installs beside the "
                     "engine executables.\n",
                     script.c_str());
        return 1;
    }

    std::string blender_path = option(argc, argv, "--blender");
    if (blender_path.empty() || !fs::is_regular_file(blender_path, code))
        blender_path = blender::locate(engine_folder);
    if (blender_path.empty()) {
        std::fprintf(stderr,
                     "error: Blender is not provisioned. Unpack a portable Blender 4.5+ in "
                     "tools/blender/ beside the application, or set RGB_MOCAP_BLENDER.\n");
        return 1;
    }

    // Import into a sibling staging folder and publish in one rename, so a failed
    // import never leaves a half descriptor behind for the mapper to read.
    const fs::path staging = out.string() + ".partial";
    fs::remove_all(staging, code);
    fs::create_directories(staging, code);
    if (code) {
        std::fprintf(stderr, "error: cannot create %s: %s\n", staging.string().c_str(),
                     code.message().c_str());
        return 1;
    }

    std::vector<std::string> arguments{
        "-b", "--factory-startup", "--disable-autoexec", "--threads", "3",
        "--python-exit-code", "1", "--python", script, "--",
        "--source", source.generic_string(), "--out", staging.generic_string(),
        "--kind", kind};
    if (flag(argc, argv, "--copy-textures")) arguments.push_back("--copy-textures");

    const std::string log_path = (staging / "blender.log").generic_string();
    int status = 1;
    std::string error;
    if (!run_child(blender_path, arguments, log_path, status, error)) {
        fs::remove_all(staging, code);
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (status != 0) {
        std::fprintf(stderr, "error: Blender could not import the rig: %s\n",
                     tail_of(log_path, 1200).c_str());
        fs::remove_all(staging, code);
        return 1;
    }

    // What came back has to load through the same reader the mapper uses.
    rig_map::Rig rig;
    if (!rig_map::load(staging.generic_string(), rig, error)) {
        std::fprintf(stderr, "error: the imported descriptor is unusable: %s\n", error.c_str());
        fs::remove_all(staging, code);
        return 1;
    }
    Value descriptor;
    std::string parse_error;
    if (!Value::parse(read_text(staging / "rig.json"), descriptor, parse_error)) {
        std::fprintf(stderr, "error: rig.json: %s\n", parse_error.c_str());
        fs::remove_all(staging, code);
        return 1;
    }
    int meshes = 0;
    long long vertices = 0;
    long long weights = 0;
    if (const Value* list = descriptor.find("meshes")) {
        meshes = static_cast<int>(list->items().size());
        for (const Value& mesh : list->items()) {
            if (const Value* count = mesh.find("vertices")) vertices += count->integer64();
            if (const Value* count = mesh.find("weights")) weights += count->integer64();
        }
    }

    fs::remove(staging / "blender.log", code);
    // Publish *over* the folder instead of replacing it. A character that has been assembled
    // before owns a slot map, a baked take and their receipts, and none of them belongs to the
    // import: replacing the folder took all three with it, silently, every time somebody
    // re-imported the same file — which adding a character from a card does. What the import
    // owns (rig.json, rig.bin) is overwritten, and the receipts then say the rig they were made
    // from no longer matches.
    fs::create_directories(out, code);
    if (!code) {
        for (const auto& entry : fs::directory_iterator(staging, code)) {
            if (code) break;
            if (entry.is_regular_file(code)) {
                fs::copy_file(entry.path(), out / entry.path().filename(),
                              fs::copy_options::overwrite_existing, code);
                continue;
            }
            // A directory the import owns — `textures/` with `--copy-textures` — is published
            // too: the loop used to take only regular files, so the copies it logged never
            // reached the character folder and every consumer found no images.
            if (!entry.is_directory(code)) continue;
            fs::path root = entry.path();
            for (const auto& item : fs::recursive_directory_iterator(root, code)) {
                if (code) break;
                const fs::path relative = fs::relative(item.path(), staging, code);
                const fs::path target = out / relative;
                if (item.is_directory(code)) {
                    fs::create_directories(target, code);
                } else if (item.is_regular_file(code)) {
                    fs::create_directories(target.parent_path(), code);
                    fs::copy_file(item.path(), target, fs::copy_options::overwrite_existing,
                                  code);
                }
            }
        }
    }
    fs::remove_all(staging, code);
    if (code) {
        std::fprintf(stderr, "error: cannot publish the rig: %s\n", code.message().c_str());
        return 1;
    }
    const std::string units = descriptor.find("armatures") &&
                                      !descriptor.find("armatures")->items().empty() &&
                                      descriptor.find("armatures")->items().front().find("source_units")
                                  ? descriptor.find("armatures")->items().front().find("source_units")->text()
                                  : "?";
    std::printf("rig=%s bones=%zu meshes=%d vertices=%lld weights=%lld height=%.3f units=%s\n",
                out.generic_string().c_str(), rig.bones.size(), meshes, vertices, weights,
                rig.height, units.c_str());
    return 0;
}
