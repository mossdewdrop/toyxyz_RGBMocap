#include "people_store.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <utility>

#include "project.h"

namespace people_store {
namespace {

bool hex_digits(const std::string& text) {
    if (text.empty()) return false;
    for (const char character : text) {
        const bool digit = character >= '0' && character <= '9';
        const bool lower = character >= 'a' && character <= 'f';
        const bool upper = character >= 'A' && character <= 'F';
        if (!digit && !lower && !upper) return false;
    }
    return true;
}

// JSON integers only: `isinstance(ident, int)` rejects floats and strings.
bool integer_value(const jsonlite::Value& value, int& out) {
    if (value.kind() != jsonlite::Value::Kind::Integer) return false;
    out = value.integer();
    return true;
}

}  // namespace

bool load(const std::string& root, bool& found, jsonlite::Value& out, std::string& error) {
    error.clear();
    found = false;
    const std::string path = (std::filesystem::path(root) / "people.json").string();
    if (!std::filesystem::is_regular_file(path)) return true;
    jsonlite::Value state;
    if (!project::read_json(path, found, state, error) || !state.is_object()) {
        error = "Invalid person list";
        return false;
    }
    project::Stat receipt;
    if (!project::media_receipt(root, receipt)) {
        error = "Person detection is out of date. Run Find person again.";
        return false;
    }
    const jsonlite::Value* version = state.find("version");
    const jsonlite::Value* input = state.find("input");
    const bool input_ok = input != nullptr && input->is_array() && input->items().size() == 2 &&
                          input->items()[0].kind() == jsonlite::Value::Kind::Integer &&
                          input->items()[1].kind() == jsonlite::Value::Kind::Integer &&
                          input->items()[0].integer64() == receipt.size &&
                          input->items()[1].integer64() == receipt.modified;
    if (version == nullptr || version->integer() != kVersion || !input_ok) {
        error = "Person detection is out of date. Run Find person again.";
        return false;
    }
    const jsonlite::Value* people = state.find("people");
    if (people == nullptr || !people->is_array() || people->items().size() > 256) {
        error = "Invalid person list";
        return false;
    }
    std::set<int> ids;
    for (const jsonlite::Value& person : people->items()) {
        int identity = 0;
        const jsonlite::Value* id = person.find("id");
        if (id == nullptr || !integer_value(*id, identity) || identity < 1 ||
            ids.count(identity) != 0) {
            error = "Invalid person identity";
            return false;
        }
        ids.insert(identity);
        const jsonlite::Value* color = person.find("color");
        if (color == nullptr || color->text().size() != 7 || color->text()[0] != '#' ||
            !hex_digits(color->text().substr(1))) {
            error = "Invalid person color";
            return false;
        }
        std::string child;
        const jsonlite::Value* preview = person.find("preview");
        if (preview == nullptr || !project::safe_child(root, preview->text(), child)) {
            error = "Invalid person project path";
            return false;
        }
        if (const jsonlite::Value* takes = person.find("takes")) {
            for (const jsonlite::Value& take : takes->items()) {
                const jsonlite::Value* project_path = take.find("project");
                if (project_path == nullptr ||
                    !project::safe_child(root, project_path->text(), child)) {
                    error = "Invalid person project path";
                    return false;
                }
            }
        }
    }
    out = std::move(state);
    return true;
}

bool save(const std::string& root, const jsonlite::Value& state, std::string& error) {
    return project::atomic_json((std::filesystem::path(root) / "people.json").string(), state,
                                error);
}

bool root_for(const std::string& project, const jsonlite::Value& manifest, std::string& out,
              std::string& error) {
    error.clear();
    std::error_code code;
    const std::filesystem::path base = std::filesystem::canonical(project, code);
    if (code) {
        error = "Invalid person group";
        return false;
    }
    const jsonlite::Value* relative = manifest.find("people_root");
    if (relative == nullptr || relative->is_null()) {
        out = base.string();
        return true;
    }
    const std::filesystem::path root = std::filesystem::canonical(base / relative->text(), code);
    // Actor projects must remain descendants of their group after relocation.
    if (code || root == base) {
        error = "Invalid person group";
        return false;
    }
    const auto mismatch = std::mismatch(root.begin(), root.end(), base.begin(), base.end());
    if (mismatch.first != root.end()) {
        error = "Invalid person group";
        return false;
    }
    out = root.string();
    return true;
}

std::vector<std::array<int, 2>> visible_runs(const std::vector<int>& indices, double fps, int first,
                                             int end, double max_gap_seconds) {
    const int gap = std::max(1, static_cast<int>(std::nearbyint(fps * max_gap_seconds)));
    std::vector<std::array<int, 2>> runs;
    int start = -1, previous = -1, count = 0;
    for (const int index : indices) {
        if (!(first <= index && index < end)) continue;
        if (previous >= 0 && index - previous > gap + 1) {
            if (previous + 1 - start >= 4 && count >= 3) runs.push_back({start, previous + 1});
            start = -1;
            count = 0;
        }
        if (start < 0) start = index;
        previous = index;
        ++count;
    }
    if (start >= 0 && previous + 1 - start >= 4 && count >= 3)
        runs.push_back({start, previous + 1});
    return runs;
}

}  // namespace people_store
