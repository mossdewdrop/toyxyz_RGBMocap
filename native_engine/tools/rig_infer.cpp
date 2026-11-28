// Infer the semantic slot mapping of an imported character rig, from geometry.
//
// usage: rig_infer --rig <folder> [--out <map.json>]
//
// Reads the descriptor `rig_import.py` wrote (`rig.json` + `rig.bin`) and prints the
// 22 body slots and 30 finger slots it can fill. Nothing is written unless `--out`
// is given, so `--rig` alone is a safe probe of a character.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "../src/json.h"
#include "../src/rig_map.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    const std::string folder = option(argc, argv, "--rig");
    const std::string out_path = option(argc, argv, "--out");
    if (folder.empty()) {
        std::fprintf(stderr, "usage: rig_infer --rig <folder> [--out <map.json>]\n");
        return 2;
    }

    std::string error;
    rig_map::Rig rig;
    if (!rig_map::load(folder, rig, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const rig_map::Map map = rig_map::infer(rig);

    int body_filled = 0;
    int finger_filled = 0;
    for (const rig_map::Slot& slot : map.body)
        if (!slot.bone.empty()) ++body_filled;
    for (const rig_map::Slot& slot : map.fingers)
        if (!slot.bone.empty()) ++finger_filled;

    std::printf("rig: %zu bones, height %.3f m, floor %.3f m\n", rig.bones.size(),
                rig.height, rig.floor);
    std::printf("proportions: arm %.3f m, leg %.3f m, shoulders %.3f m\n",
                map.arm_length, map.leg_length, map.shoulder_width);
    std::printf("side: %s\n", map.plus_x_is_left ? "+x is the character's left"
                                                 : "+x is the character's right");
    for (int slot = 0; slot < rig_map::kBodySlots; ++slot) {
        const rig_map::Slot& entry = map.body[static_cast<size_t>(slot)];
        std::printf("  %-14s %-14s %s%.2f\n", rig_map::kBodyNames[static_cast<size_t>(slot)],
                    entry.bone.empty() ? "-" : entry.bone.c_str(),
                    entry.bone.empty() ? "confidence " : "confidence ",
                    entry.confidence);
    }
    std::printf("body: %d/%d slots, fingers: %d/%d bones\n", body_filled,
                rig_map::kBodySlots, finger_filled, rig_map::kFingerSlots);

    if (!out_path.empty()) {
        const jsonlite::Value document = rig_map::document(map, folder);
        std::ofstream stream(out_path, std::ios::binary);
        if (!stream) {
            std::fprintf(stderr, "error: cannot write %s\n", out_path.c_str());
            return 1;
        }
        stream << document.dump() << "\n";
        std::printf("wrote %s\n", out_path.c_str());
    }
    return body_filled >= 18 ? 0 : 3;
}
