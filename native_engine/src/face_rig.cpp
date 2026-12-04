#include "face_rig.h"

#include "face_bones.h"
#include "json.h"

namespace face_rig {

const std::vector<Binding>& bindings() {
    static const std::vector<Binding> table = [] {
        std::vector<Binding> out;
        const std::vector<std::string>& names = face_bones::names();
        const std::vector<face_bones::Rest>& rest = face_bones::rest();
        out.reserve(names.size());
        for (size_t index = 0; index < names.size() && index < rest.size(); ++index) {
            Binding binding;
            binding.name = names[index];
            binding.at = rest[index].at;
            // A joint with a pivot is aimed at its point; everything else follows it.
            binding.drive = rest[index].rotates ? "track" : "translate";
            out.push_back(std::move(binding));
        }
        return out;
    }();
    return table;
}

std::string document() {
    jsonlite::Value root = jsonlite::Value::object();
    root.set("schema", jsonlite::Value(kSchema));
    root.set("parent", jsonlite::Value(kParent));
    root.set("units", jsonlite::Value(std::string("interocular")));
    jsonlite::Value bones = jsonlite::Value::array();
    for (const Binding& binding : bindings()) {
        jsonlite::Value entry = jsonlite::Value::object();
        entry.set("name", jsonlite::Value(binding.name));
        entry.set("point", jsonlite::Value(binding.name));
        entry.set("drive", jsonlite::Value(binding.drive));
        jsonlite::Value at = jsonlite::Value::array();
        for (double axis : binding.at) at.push(jsonlite::Value(axis));
        entry.set("at", std::move(at));
        bones.push(std::move(entry));
    }
    root.set("bones", std::move(bones));
    return root.dump();
}

}  // namespace face_rig
