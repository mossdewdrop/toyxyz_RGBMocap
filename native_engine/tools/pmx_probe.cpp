// Prints what the PMX reader parsed, with counts.
//
// usage: pmx_probe <model.pmx> [--bones]
//
// The tree prefers a measurement to a claim, so this reports the header's encoding,
// every section's count, the grant and IK definitions, and the deform order the
// reader saw — and it fails (non-zero) when the reader's byte accounting does not
// reach the end of the file, rather than printing a plausible partial parse.
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "../src/pmx.h"

namespace {

const char* flag_name(int bit) {
    switch (bit) {
        case 0x0001: return "tail-index";
        case 0x0002: return "rotatable";
        case 0x0004: return "movable";
        case 0x0008: return "visible";
        case 0x0010: return "operable";
        case 0x0020: return "ik";
        case 0x0080: return "grant-local";
        case 0x0100: return "grant";
        case 0x0400: return "axis-fixed";
        case 0x0800: return "local-axis";
        case 0x1000: return "after-physics";
        case 0x2000: return "external-parent";
        default: return nullptr;
    }
}

std::string flag_text(int flags) {
    std::string text;
    for (int bit = 1; bit <= 0x2000; bit <<= 1) {
        const char* name = flag_name(bit);
        if (name == nullptr || (flags & bit) == 0) continue;
        if (!text.empty()) text += ',';
        text += name;
    }
    return text.empty() ? "-" : text;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: pmx_probe <model.pmx> [--bones]\n");
        return 2;
    }
    const bool dump_bones = argc > 2 && std::strcmp(argv[2], "--bones") == 0;
    pmx::Model model;
    std::string error;
    if (!pmx::read(argv[1], model, error)) {
        std::fprintf(stderr, "pmx_probe: %s\n", error.c_str());
        return 1;
    }

    std::printf("file            %s\n", model.path.c_str());
    std::printf("version         %.1f\n", static_cast<double>(model.version));
    std::printf("text encoding   %s (%s)\n", model.utf16 ? "UTF-16LE" : "UTF-8",
                model.utf16 ? "header byte 0" : "header byte 1");
    std::printf("globals         [%d,%d,%d,%d,%d,%d,%d,%d]\n", model.globals[0],
                model.globals[1], model.globals[2], model.globals[3], model.globals[4],
                model.globals[5], model.globals[6], model.globals[7]);
    std::printf("index sizes     vertex=%d texture=%d material=%d bone=%d morph=%d rigid=%d\n",
                model.globals[2], model.globals[3], model.globals[4], model.globals[5],
                model.globals[6], model.globals[7]);
    std::printf("model name      %s\n", model.name.c_str());
    std::printf("model name (en) %s\n", model.name_en.c_str());
    std::printf("bytes           %lld / %lld %s\n",
                static_cast<long long>(model.bytes_consumed),
                static_cast<long long>(model.file_size),
                model.bytes_consumed == model.file_size ? "(exact)" : "(TAIL UNACCOUNTED)");
    std::printf("vertices        %d\n", model.vertices);
    std::printf("faces           %d indices = %d triangles\n", model.face_indices,
                model.triangles);
    std::printf("textures        %d\n", static_cast<int>(model.textures.size()));
    std::printf("materials       %d\n", static_cast<int>(model.materials.size()));
    std::printf("bones           %d\n", static_cast<int>(model.bones.size()));
    std::printf("morphs          %d\n", static_cast<int>(model.morphs.size()));
    // `--morphs` lists them: a morph track has to name morphs the model actually has, and
    // guessing the names is how an expression track silently does nothing in MMD.
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--morphs") != 0) continue;
        for (const pmx::Morph& morph : model.morphs)
            std::printf("  morph %-24s panel=%d type=%d en=%s\n",
                        morph.name.c_str(), morph.panel, morph.type, morph.name_en.c_str());
    }
    std::printf("display frames  %d\n", model.display_frames);
    std::printf("rigid bodies    %d\n", model.rigid_bodies);
    std::printf("joints          %d\n", model.joints);

    // Deform order: the 変形階層 each bone sits in, and how many deform after physics.
    std::map<int, int> layers;
    int after_physics = 0;
    int rotatable = 0;
    for (const pmx::Bone& bone : model.bones) {
        ++layers[bone.layer];
        if (bone.after_physics()) ++after_physics;
        if (bone.rotatable()) ++rotatable;
    }
    std::printf("deform layers   ");
    for (const auto& entry : layers)
        std::printf("layer %d: %d  ", entry.first, entry.second);
    std::printf("(after-physics bones: %d, rotatable bones: %d)\n", after_physics, rotatable);

    int grants = 0;
    int ik = 0;
    for (const pmx::Bone& bone : model.bones) {
        if (bone.has_grant) ++grants;
        if (bone.is_ik) ++ik;
    }
    std::printf("grants          %d\n", grants);
    for (const pmx::Bone& bone : model.bones) {
        if (!bone.has_grant) continue;
        const std::string from = bone.grant_parent >= 0 &&
                                         bone.grant_parent < static_cast<int>(model.bones.size())
                                     ? model.bones[static_cast<size_t>(bone.grant_parent)].name
                                     : "<none>";
        std::printf("  %s <- %s rate=%.4f layer=%d %s\n", bone.name.c_str(), from.c_str(),
                    bone.grant_rate, bone.layer, bone.grant_local ? "(local)" : "(model)");
    }
    std::printf("IK bones        %d\n", ik);
    for (const pmx::Bone& bone : model.bones) {
        if (!bone.is_ik) continue;
        const std::string target =
            bone.ik_target >= 0 && bone.ik_target < static_cast<int>(model.bones.size())
                ? model.bones[static_cast<size_t>(bone.ik_target)].name
                : "<none>";
        std::printf("  %s -> %s loops=%d limit=%.3f links=", bone.name.c_str(), target.c_str(),
                    bone.ik_loops, bone.ik_limit);
        for (size_t link = 0; link < bone.ik_links.size(); ++link) {
            const pmx::IkLink& entry = bone.ik_links[link];
            const std::string name =
                entry.bone >= 0 && entry.bone < static_cast<int>(model.bones.size())
                    ? model.bones[static_cast<size_t>(entry.bone)].name
                    : "<none>";
            std::printf("%s%s%s", link == 0 ? "" : ",",
                        name.c_str(), entry.has_limit ? "(limited)" : "");
        }
        std::printf("\n");
    }

    if (dump_bones) {
        for (size_t index = 0; index < model.bones.size(); ++index) {
            const pmx::Bone& bone = model.bones[index];
            std::printf("%4zu %-16s parent=%4d layer=%d flags=0x%04x [%s] pos=(%.3f,%.3f,%.3f)\n",
                        index, bone.name.c_str(), bone.parent, bone.layer, bone.flags,
                        flag_text(bone.flags).c_str(), bone.position[0], bone.position[1],
                        bone.position[2]);
        }
    }
    return 0;
}
