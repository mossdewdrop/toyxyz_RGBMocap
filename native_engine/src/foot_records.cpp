#include "foot_records.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>

#include "correction_settings.h"
#include "json.h"

namespace foot_records {
namespace {

const std::string kBases[] = {"initial", "refined", "footmr_initial", "footmr_refined",
                              "handflow_initial", "handflow_refined", "handflow_footmr_initial",
                              "handflow_footmr_refined"};

std::string state_path(const std::string& project, const std::string& base) {
    return (std::filesystem::path(project) / ("footlock_" + base + "_state.json")).string();
}

std::string read_text(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

bool write_atomic(const std::string& path, const std::string& text, std::string& error) {
    const std::string temporary = path + ".tmp";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream) {
            error = "foot lock: cannot write " + temporary;
            return false;
        }
        stream.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!stream) {
            error = "foot lock: cannot write " + temporary;
            return false;
        }
    }
    std::error_code code;
    std::filesystem::remove(path, code);
    std::filesystem::rename(temporary, path, code);
    if (code) {
        error = "foot lock: cannot replace " + path;
        return false;
    }
    return true;
}

std::string new_revision() {
    // A 32-character hex token, matching the reference's uuid4().hex width.
    static thread_local std::mt19937_64 generator{std::random_device{}()};
    std::uniform_int_distribution<int> digit(0, 15);
    std::string token(32, '0');
    for (char& character : token) character = "0123456789abcdef"[digit(generator)];
    return token;
}

bool ends_with(const std::string& text, const std::string& tail) {
    return text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
}

}  // namespace

bool valid_base(const std::string& base) {
    for (const std::string& candidate : kBases)
        if (candidate == base) return true;
    return false;
}

bool contact_state(const std::string& project, const std::string& base, State& out,
                   std::string& error) {
    error.clear();
    out = State{};
    if (!valid_base(base)) {
        error = "Unknown foot-lock base";
        return false;
    }
    const std::string text = read_text(state_path(project, base));
    if (text.empty()) return true;
    jsonlite::Value value;
    if (!jsonlite::Value::parse(text, value, error) || !value.is_object()) {
        error = "foot lock: malformed state record";
        return false;
    }
    out.exists = true;
    if (const jsonlite::Value* manual = value.find("manual")) out.manual = manual->boolean();
    if (const jsonlite::Value* revision = value.find("revision")) out.revision = revision->text();
    if (const jsonlite::Value* file = value.find("file")) out.file = file->text();
    if (const jsonlite::Value* frames = value.find("frames")) out.frames = frames->integer();
    if (const jsonlite::Value* fps = value.find("fps")) out.fps = fps->number();
    if (const jsonlite::Value* sources = value.find("sources")) out.sources = sources->dump();
    return true;
}

bool read_edit(const std::string& project, const std::string& base, const Context& context,
               std::vector<std::vector<std::array<int, 2>>>& ranges, std::string& revision,
               std::string& warning, std::string& error) {
    error.clear();
    warning.clear();
    ranges.clear();
    revision.clear();
    State state;
    if (!contact_state(project, base, state, error)) return false;
    revision = state.revision;
    if (!state.manual) return true;
    // Compare the source stamps structurally: both sides are canonical dumps.
    std::string wanted = "null";
    if (!context.sources.empty()) {
        jsonlite::Value parsed;
        std::string parse_error;
        if (!jsonlite::Value::parse(context.sources, parsed, parse_error)) {
            error = "foot lock: malformed source stamp";
            return false;
        }
        wanted = parsed.dump();
    }
    const bool mismatch = state.frames != context.frames ||
                          std::fabs(state.fps - context.fps) > 0.0 ||
                          state.sources != wanted;
    if (mismatch) {
        warning = "Saved foot-lock edits belong to older motion; automatic contacts are used. "
                  "Review the tracks.";
        return true;
    }
    if (state.file != "footlock_" + base + "_edit0.json" &&
        state.file != "footlock_" + base + "_edit1.json") {
        error = "Invalid foot-lock edit file";
        return false;
    }
    const std::string text = read_text((std::filesystem::path(project) / state.file).string());
    if (text.empty()) {
        error = "Incomplete foot-lock save; edit the tracks again";
        return false;
    }
    jsonlite::Value value;
    if (!jsonlite::Value::parse(text, value, error) || !value.is_object()) {
        error = "foot lock: malformed edit record";
        return false;
    }
    const jsonlite::Value* stored = value.find("revision");
    if (stored == nullptr || stored->text() != state.revision) {
        error = "Incomplete foot-lock save; edit the tracks again";
        return false;
    }
    const jsonlite::Value* saved = value.find("ranges");
    if (saved == nullptr || !saved->is_array()) {
        error = "foot lock: edit record has no ranges";
        return false;
    }
    std::vector<std::vector<std::array<int, 2>>> loaded;
    for (const jsonlite::Value& track : saved->items()) {
        std::vector<std::array<int, 2>> intervals;
        for (const jsonlite::Value& pair : track.items()) {
            if (pair.size() != 2) {
                error = "Invalid foot-lock interval";
                return false;
            }
            intervals.push_back({pair.items()[0].integer(), pair.items()[1].integer()});
        }
        loaded.push_back(std::move(intervals));
    }
    return foot_contacts::normalize(loaded, context.frames, ranges, error);
}

bool save_edit(const std::string& project, const std::string& base,
               const std::vector<std::vector<std::array<int, 2>>>* ranges, const Context& context,
               State& out, std::string& error) {
    error.clear();
    if (!valid_base(base)) {
        error = "Unknown foot-lock base";
        return false;
    }
    if (context.frames < 1 || !std::isfinite(context.fps) || context.fps <= 0.0) {
        error = "Invalid foot-lock time base";
        return false;
    }
    State previous;
    if (!contact_state(project, base, previous, error)) return false;
    jsonlite::Value state = jsonlite::Value::object();
    state.set("frames", jsonlite::Value(context.frames));
    state.set("fps", jsonlite::Value(context.fps));
    if (context.sources.empty()) {
        state.set("sources", jsonlite::Value());
    } else {
        jsonlite::Value sources;
        std::string parse_error;
        if (!jsonlite::Value::parse(context.sources, sources, parse_error)) {
            error = "foot lock: malformed source stamp";
            return false;
        }
        state.set("sources", std::move(sources));
    }
    const std::string revision = new_revision();
    state.set("revision", jsonlite::Value(revision));
    state.set("manual", jsonlite::Value(ranges != nullptr));
    if (ranges != nullptr) {
        std::vector<std::vector<std::array<int, 2>>> normalized;
        if (!foot_contacts::normalize(*ranges, context.frames, normalized, error)) return false;
        jsonlite::Value payload = jsonlite::Value::object();
        payload.set("revision", jsonlite::Value(revision));
        jsonlite::Value tracks = jsonlite::Value::array();
        for (const std::vector<std::array<int, 2>>& track : normalized) {
            jsonlite::Value intervals = jsonlite::Value::array();
            for (const std::array<int, 2>& pair : track) {
                jsonlite::Value values = jsonlite::Value::array();
                values.push(jsonlite::Value(pair[0]));
                values.push(jsonlite::Value(pair[1]));
                intervals.push(std::move(values));
            }
            tracks.push(std::move(intervals));
        }
        payload.set("ranges", std::move(tracks));
        const int slot = ends_with(previous.file, "edit1.json") ? 0 : 1;
        const std::string file = "footlock_" + base + "_edit" + std::to_string(slot) + ".json";
        if (!write_atomic((std::filesystem::path(project) / file).string(), payload.dump(), error))
            return false;
        state.set("file", jsonlite::Value(file));
    }
    if (!write_atomic(state_path(project, base), state.dump(), error)) return false;
    out.exists = true;
    out.manual = ranges != nullptr;
    out.revision = revision;
    out.frames = context.frames;
    out.fps = context.fps;
    out.sources = context.sources;
    const jsonlite::Value* file = state.find("file");
    out.file = (file == nullptr) ? std::string() : file->text();
    return true;
}

}  // namespace foot_records
