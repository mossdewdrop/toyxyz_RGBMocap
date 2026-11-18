// Split one project into takes: the visible intervals of each person.
//
// usage: make_take --project <dir> [--start <f>] [--end <f>] [--person <id>]
//
// A take is a self-contained sub-project that shares the clip by hard link and
// carries a trimmed tracking table, so the motion chain can run on just that
// window. Mirrors the interval rule in `mocap/person_tracking.py`
// (`visible_runs`): a long absence is never bridged.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/json.h"
#include "../src/people_store.h"
#include "../src/project.h"

namespace fs = std::filesystem;

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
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
        case artifacts::Dtype::Bool:
            return array->u8()[index] != 0 ? 1.0 : 0.0;
        default:
            return array->f32()[index];
    }
}

std::string person_folder(int slot) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "people/person_%04d", slot);
    return buffer;
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// The clip is shared, never duplicated: a hard link keeps the take cheap.
bool share_clip(const fs::path& from, const fs::path& to, std::string& error) {
    std::error_code code;
    fs::remove(to, code);
    fs::create_hard_link(from, to, code);
    if (!code) return true;
    fs::copy_file(from, to, fs::copy_options::overwrite_existing, code);
    if (!code) return true;
    error = "take: cannot share the clip";
    return false;
}

// `people.json` lists each person's takes, which is what the People strip shows and
// what the original's take combo reads. A missing manifest (a take of a take) is
// not an error: there is nothing to record.
bool record_take(const fs::path& project, int slot, const fs::path& take, int begin, int end,
                 std::string& error) {
    std::error_code code;
    const fs::path manifest = project / "people.json";
    if (!fs::is_regular_file(manifest, code)) return true;
    bool found = false;
    jsonlite::Value state;
    if (!project::read_json(manifest.generic_string(), found, state, error) || !found ||
        !state.is_object()) {
        if (error.empty()) error = "take: cannot read people.json";
        return false;
    }
    const jsonlite::Value* people = state.find("people");
    if (people == nullptr || !people->is_array()) return true;
    std::error_code relative_code;
    const std::string relative = fs::relative(take, project, relative_code).generic_string();
    if (relative_code || relative.empty()) {
        error = "take: cannot address its folder";
        return false;
    }
    jsonlite::Value entries = jsonlite::Value::array();
    for (const jsonlite::Value& person : people->items()) {
        const jsonlite::Value* id = person.find("id");
        if (id == nullptr || !id->is_integer() || id->integer() != slot) {
            entries.push(person);
            continue;
        }
        jsonlite::Value entry = person;
        jsonlite::Value takes = jsonlite::Value::array();
        if (const jsonlite::Value* existing = person.find("takes")) {
            for (const jsonlite::Value& take_entry : existing->items()) {
                const jsonlite::Value* path = take_entry.find("project");
                const jsonlite::Value* first = take_entry.find("first");
                const jsonlite::Value* last = take_entry.find("end");
                // The same folder or the same interval is replaced, never doubled.
                const bool same = (path != nullptr && path->text() == relative) ||
                                  (first != nullptr && last != nullptr &&
                                   first->integer() == begin && last->integer() == end);
                if (!same) takes.push(take_entry);
            }
        }
        jsonlite::Value take_entry = jsonlite::Value::object();
        take_entry.set("project", jsonlite::Value(relative));
        take_entry.set("first", jsonlite::Value(int64_t{begin}));
        take_entry.set("end", jsonlite::Value(int64_t{end}));
        takes.push(std::move(take_entry));
        entry.set("takes", std::move(takes));
        entries.push(std::move(entry));
    }
    state.set("people", std::move(entries));
    if (!project::atomic_json(manifest.generic_string(), state, error)) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string project_text = option(argc, argv, "--project");
    if (project_text.empty()) {
        std::fprintf(stderr, "usage: make_take --project <dir> [--start <f>] [--end <f>] "
                             "[--person <id>]\n");
        return 2;
    }
    const fs::path project(project_text);
    std::string error;
    bool found = false;
    jsonlite::Value manifest;
    if (!project::read_json((project / "project.json").generic_string(), found, manifest, error) ||
        !found) {
        std::fprintf(stderr, "error: project.json: %s\n", error.c_str());
        return 1;
    }
    const int total = manifest.find("frames") ? manifest.find("frames")->integer() : 0;
    const double fps = manifest.find("fps") ? manifest.find("fps")->number() : 30.0;
    if (total <= 0) {
        std::fprintf(stderr, "error: project.json has no frame count\n");
        return 1;
    }
    const std::string start_text = option(argc, argv, "--start");
    const std::string end_text = option(argc, argv, "--end");
    const int start = start_text.empty() ? 0 : std::max(0, std::atoi(start_text.c_str()));
    const int end = end_text.empty() ? total : std::min(total, std::atoi(end_text.c_str()));
    if (end <= start) {
        std::fprintf(stderr, "error: the range is empty\n");
        return 1;
    }
    const std::string only = option(argc, argv, "--person");

    artifacts::Archive table;
    if (!artifacts::load_any((project / "people/observations.npz").generic_string(), table,
                             error)) {
        std::fprintf(stderr, "error: run Find person first: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* slots = table.find("person");
    const artifacts::Array* frames = table.find("frame");
    if (slots == nullptr || frames == nullptr || slots->count() != frames->count()) {
        std::fprintf(stderr, "error: the observation table is malformed\n");
        return 1;
    }
    std::vector<int> people;
    for (size_t index = 0; index < slots->count(); ++index) {
        const int slot = static_cast<int>(value_at(slots, index));
        if (!only.empty() && slot != std::atoi(only.c_str())) continue;
        if (std::find(people.begin(), people.end(), slot) == people.end()) people.push_back(slot);
    }
    std::sort(people.begin(), people.end());
    if (people.empty()) {
        std::fprintf(stderr, "error: no person was found in this project\n");
        return 1;
    }

    int created = 0;
    for (const int slot : people) {
        std::vector<int> indices;
        for (size_t index = 0; index < slots->count(); ++index)
            if (static_cast<int>(value_at(slots, index)) == slot)
                indices.push_back(static_cast<int>(value_at(frames, index)));
        std::sort(indices.begin(), indices.end());
        const std::vector<std::array<int, 2>> runs =
            people_store::visible_runs(indices, fps, start, end);
        for (const std::array<int, 2>& run : runs) {
            char name[32];
            std::snprintf(name, sizeof(name), "%09d_%09d", run[0], run[1]);
            const fs::path take = project / person_folder(slot) / "takes" / name;
            std::error_code code;
            fs::create_directories(take, code);
            if (code) {
                std::fprintf(stderr, "error: cannot create %s\n", take.generic_string().c_str());
                return 1;
            }
            if (!share_clip(project / "input.mp4", take / "input.mp4", error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }

            // The take keeps the parent's frame grid, so `person_frames` slices it.
            jsonlite::Value state = jsonlite::Value::object();
            state.set("version", jsonlite::Value(int64_t{1}));
            if (const jsonlite::Value* value = manifest.find("name")) state.set("name", *value);
            state.set("frames", jsonlite::Value(total));
            state.set("fps", jsonlite::Value(fps));
            for (const char* key : {"width", "height"}) {
                if (const jsonlite::Value* value = manifest.find(key)) state.set(key, *value);
            }
            jsonlite::Value window = jsonlite::Value::array();
            window.push(jsonlite::Value(run[0]));
            window.push(jsonlite::Value(run[1]));
            state.set("person_frames", std::move(window));
            state.set("people_root", jsonlite::Value("../../../.."));
            state.set("person_id", jsonlite::Value(slot));
            if (const jsonlite::Value* pipeline = manifest.find("pipeline"))
                state.set("pipeline", *pipeline);
            if (!project::atomic_json((take / "project.json").generic_string(), state, error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }

            // Tracking is trimmed to the window; the intrinsics are shared.
            const fs::path source = project / person_folder(slot) / "tracking.npz";
            artifacts::Archive tracking;
            if (!artifacts::load_any(source.generic_string(), tracking, error)) {
                std::fprintf(stderr, "error: tracking: %s\n", error.c_str());
                return 1;
            }
            const artifacts::Array* boxes = tracking.find("boxes");
            const artifacts::Array* observed = tracking.find("observed");
            const artifacts::Array* intrinsic = tracking.find("K");
            const int64_t length = run[1] - run[0];
            if (boxes == nullptr || boxes->count() < run[1] * 4 ||
                observed == nullptr || observed->count() < run[1] ||
                intrinsic == nullptr) {
                std::fprintf(stderr, "error: tracking does not cover the window\n");
                return 1;
            }
            artifacts::Archive trimmed;
            artifacts::Array kept = artifacts::Array::make_f32("boxes", {length, 4});
            std::memcpy(kept.bytes.data(),
                        boxes->bytes.data() + static_cast<size_t>(run[0]) * 4 * sizeof(float),
                        static_cast<size_t>(length) * 4 * sizeof(float));
            trimmed.add(std::move(kept));
            artifacts::Array seen = artifacts::Array::make_bool("observed", {length});
            std::memcpy(seen.bytes.data(), observed->bytes.data() + static_cast<size_t>(run[0]),
                        static_cast<size_t>(length));
            trimmed.add(std::move(seen));
            artifacts::Array shared_intrinsic = artifacts::Array::make_f32("K", {3, 3});
            std::memcpy(shared_intrinsic.bytes.data(), intrinsic->bytes.data(), 9 * sizeof(float));
            trimmed.add(std::move(shared_intrinsic));
            if (!artifacts::save_npz((take / "tracking.npz").generic_string(), trimmed,
                                     error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            if (!record_take(project, slot, take, run[0], run[1], error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            std::printf("take=%s person=%d frames=%lld\n", name, slot,
                        static_cast<long long>(length));
            ++created;
        }
    }
    if (created == 0) {
        std::fprintf(stderr, "error: no visible interval in that range\n");
        return 1;
    }
    return 0;
}
