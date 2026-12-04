// Writes the face-rig binding document: one bone per expression, one point driving it.
//
// usage: face_rig_export --out face_rig.json
//
// The document is a property of the *rig model*, not of a take: it names the twenty bones, where
// each sits in interocular distances, and whether its point translates it or aims it. A take
// supplies the points (`face_points.json`) and the target's interocular distance; the Blender
// importer then builds bones, empties and one constraint per bone.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "../src/face_rig.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string out = option(argc, argv, "--out");
    if (out.empty()) {
        std::fprintf(stderr, "usage: face_rig_export --out <face_rig.json>\n");
        return 2;
    }
    const std::string document = face_rig::document();
    std::ofstream stream(out, std::ios::binary);
    if (!stream) {
        std::fprintf(stderr, "face_rig_export: cannot write %s\n", out.c_str());
        return 1;
    }
    stream << document;
    stream.close();
    if (!stream) {
        std::fprintf(stderr, "face_rig_export: cannot write %s\n", out.c_str());
        return 1;
    }
    std::printf("face rig: %d bones -> %s\n", static_cast<int>(face_rig::bindings().size()),
                out.c_str());
    return 0;
}
