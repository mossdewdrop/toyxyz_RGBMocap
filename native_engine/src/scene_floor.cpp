#include "scene_floor.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "json.h"

namespace scene_floor {
namespace {

constexpr int kVersion = 1;

std::string read_text(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

bool write_atomic(const std::string& path, const std::string& text, std::string& error) {
    const std::string temporary = path + ".tmp";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream || !(stream << text)) {
            error = "scene floor: cannot write " + temporary;
            return false;
        }
    }
    std::error_code code;
    std::filesystem::remove(path, code);
    std::filesystem::rename(temporary, path, code);
    if (code) {
        error = "scene floor: cannot replace " + path;
        return false;
    }
    return true;
}

jsonlite::Value record_of(const Options& options) {
    jsonlite::Value value = jsonlite::Value::object();
    value.set("auto_floor", jsonlite::Value(options.auto_floor));
    value.set("floor", jsonlite::Value(options.floor));
    if (options.mode != "flat") value.set("mode", jsonlite::Value(options.mode));
    return value;
}

// Python truthiness of a stored flag.
bool truthy(const jsonlite::Value& value, bool fallback) {
    if (value.is_bool()) return value.boolean();
    if (value.is_number()) return value.number() != 0.0;
    if (value.is_string()) return !value.text().empty();
    return value.is_null() ? false : fallback;
}

Options options_of(const jsonlite::Value& value) {
    Options options;
    if (const jsonlite::Value* boolean = value.find("auto_floor"))
        options.auto_floor = truthy(*boolean, true);
    if (const jsonlite::Value* number = value.find("floor")) options.floor = number->number();
    if (const jsonlite::Value* mode = value.find("mode")) options.mode = mode->text();
    return options;
}

// `safe_child` in the reference: a relative path that stays inside the root.
bool safe_child(const std::string& root, const std::string& name, std::string& out) {
    if (name.empty()) return false;
    const std::filesystem::path relative(name);
    if (relative.is_absolute() || relative.has_root_name() || relative.has_root_directory())
        return false;
    for (const std::filesystem::path& part : relative)
        if (part == "..") return false;
    out = (std::filesystem::path(root) / relative).string();
    return true;
}

}  // namespace

bool floor_options(bool auto_floor, double floor, const std::string& mode, Options& out,
                   std::string& error) {
    error.clear();
    // The reference validates the height after the automatic substitution.
    const double value = auto_floor ? 0.0 : floor;
    if (!std::isfinite(value)) {
        error = "Shared floor height must be finite";
        return false;
    }
    out.auto_floor = auto_floor;
    out.floor = value;
    out.mode = mode;
    return true;
}

bool read_config(const std::string& root, bool& found, Options& out, std::string& error) {
    error.clear();
    found = false;
    const std::string path = (std::filesystem::path(root) / "scene_floor.json").string();
    const std::string text = read_text(path);
    if (text.empty()) return true;
    jsonlite::Value value;
    if (!jsonlite::Value::parse(text, value, error) || !value.is_object()) {
        error = "shared floor: malformed settings record";
        return false;
    }
    const jsonlite::Value* version = value.find("version");
    if (version == nullptr || version->integer() != kVersion) {
        error = "Unsupported shared floor settings";
        return false;
    }
    found = true;
    const Options saved = options_of(value);
    return floor_options(saved.auto_floor, saved.floor, saved.mode, out, error);
}

bool save_config(const std::string& root, const Options& options, std::string& error) {
    error.clear();
    bool found = false;
    Options saved;
    if (!read_config(root, found, saved, error)) return false;
    const std::string text = record_of(options).dump();
    if (found && record_of(saved).dump() == text) return true;
    const jsonlite::Value fields = record_of(options);
    jsonlite::Value record = jsonlite::Value::object();
    record.set("version", jsonlite::Value(kVersion));
    for (const auto& member : fields.members()) record.set(member.first, member.second);
    return write_atomic((std::filesystem::path(root) / "scene_floor.json").string(), record.dump(),
                        error);
}

bool ensure_config(const std::string& root, Options& out, std::string& error) {
    error.clear();
    bool found = false;
    if (!read_config(root, found, out, error)) return false;
    if (found) return true;
    // Migrate from the reference actor, never from whichever row was selected.
    bool auto_floor = true;
    double floor = 0.0;
    std::string mode = "flat";
    const std::string text =
        read_text((std::filesystem::path(root) / "people_scene.json").string());
    if (!text.empty()) {
        jsonlite::Value scene;
        if (!jsonlite::Value::parse(text, scene, error) || !scene.is_object()) {
            error = "shared floor: malformed scene record";
            return false;
        }
        const jsonlite::Value* anchor = scene.find("anchor");
        std::string manifest;
        if (anchor == nullptr || !safe_child(root, anchor->text(), manifest)) {
            error = "Invalid person project path";
            return false;
        }
        const std::string manifest_text =
            read_text((std::filesystem::path(manifest) / "project.json").string());
        if (!manifest_text.empty()) {
            jsonlite::Value project;
            if (!jsonlite::Value::parse(manifest_text, project, error) || !project.is_object()) {
                error = "shared floor: malformed person manifest";
                return false;
            }
            if (const jsonlite::Value* correction = project.find("correction")) {
                if (const jsonlite::Value* value = correction->find("auto_floor"))
                    auto_floor = truthy(*value, true);
                if (const jsonlite::Value* value = correction->find("floor"))
                    floor = value->number();
                if (const jsonlite::Value* value = correction->find("mode"))
                    mode = value->text();
            }
        }
    }
    Options options;
    if (!floor_options(auto_floor, floor, mode, options, error)) return false;
    if (!save_config(root, options, error)) return false;
    out = options;
    return true;
}

}  // namespace scene_floor
