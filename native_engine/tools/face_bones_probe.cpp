// The expression bones a parameter set drives, for the checks and for eyeballing.
//
// usage: face_bones_probe [--values <24 comma-separated>] [--table <path>]
//
// Prints the bone table and the pose those parameters produce, in the face's frame
// and in interocular distances, as JSON. With no `--values` the parameters are all
// neutral and every bone must come out at rest.
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/face_bones.h"
#include "../src/face_params.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

std::vector<double> numbers(const std::string& text) {
    std::vector<double> values;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string piece = text.substr(start, comma == std::string::npos ? comma : comma - start);
        if (!piece.empty()) values.push_back(std::atof(piece.c_str()));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return values;
}

void print_vector(std::string& out, const std::array<double, 3>& value) {
    char text[96];
    std::snprintf(text, sizeof(text), "[%.6f,%.6f,%.6f]", value[0], value[1], value[2]);
    out += text;
}

// The whole table as one JSON document: the bones, their rest places and ranges, and
// the pose the given parameters produce.
std::string compose(const std::vector<std::string>& names,
                    const std::vector<face_bones::Rest>& rest,
                    const std::vector<face_bones::Range>& limits,
                    const face_bones::Pose& pose) {
    std::string out = "{\"count\":" + std::to_string(face_bones::kCount) + ",\"names\":[";
    for (size_t index = 0; index < names.size(); ++index) {
        if (index) out += ',';
        out += '"' + names[index] + '"';
    }
    out += "],\"bones\":[";
    for (size_t index = 0; index < rest.size(); ++index) {
        if (index) out += ',';
        char head[192];
        std::snprintf(head, sizeof(head),
                      "{\"name\":\"%s\",\"at\":", names[index].c_str());
        out += head;
        print_vector(out, rest[index].at);
        std::snprintf(head, sizeof(head),
                      ",\"rotates\":%s,\"translates\":%s,\"limit_shift\":%.6f,"
                      "\"limit_rotate\":%.6f,\"rotate\":",
                      rest[index].rotates ? "true" : "false",
                      rest[index].translates ? "true" : "false", limits[index].shift,
                      limits[index].rotate);
        out += head;
        print_vector(out, pose.rotate[index]);
        out += ",\"shift\":";
        print_vector(out, pose.shift[index]);
        out += '}';
    }
    out += "],\"gaze_driven\":";
    out += pose.gaze_driven ? "true}" : "false}";
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    face::Params values;
    if (const std::string text = option(argc, argv, "--values"); !text.empty()) {
        const std::vector<double> numbers_in = numbers(text);
        face::from_values(numbers_in.data(), static_cast<int>(numbers_in.size()), values);
    }
    const face_bones::Pose pose = face_bones::pose(values);

    const std::vector<std::string>& names = face_bones::names();
    const std::string table_path = option(argc, argv, "--table");
    const std::vector<face_bones::Rest>& rest = face_bones::rest();
    const std::vector<face_bones::Range>& limits = face_bones::limits();
    std::string table = compose(names, rest, limits, pose);
    if (table_path.empty()) {
        std::printf("%s\n", table.c_str());
        return 0;
    }
    // As data for a rig tool: the same document the checks compare against, so a
    // Blender or engine script binds the table the engine actually drives.
    std::ofstream out(table_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "error: cannot write %s\n", table_path.c_str());
        return 1;
    }
    out << table << '\n';
    return out.good() ? 0 : 1;
}
