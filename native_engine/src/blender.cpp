#include "blender.h"

#include "platform.h"

#include <algorithm>
#include <filesystem>
#include <vector>

namespace blender {
namespace {

namespace fs = std::filesystem;

// An environment override may name the executable or the folder holding it.
std::string from_environment(const char* name) {
    const std::string value = platform::env(name);
    if (value.empty()) return {};
    const fs::path candidate(value);
    std::error_code code;
    if (fs::is_regular_file(candidate, code)) return candidate.generic_string();
    const fs::path inside = candidate / platform::exe("blender");
    if (fs::is_regular_file(inside, code)) return inside.generic_string();
    return {};
}

// The newest of the version folders a launcher keeps, so a machine with several
// Blender installs exports with the current one.
std::string newest_under(const std::string& root) {
    std::error_code code;
    if (!fs::is_directory(root, code)) return {};
    std::vector<fs::path> candidates;
    for (const auto& entry : fs::directory_iterator(
             root, fs::directory_options::skip_permission_denied, code)) {
        if (code || !entry.is_directory(code)) continue;
        const fs::path exe = entry.path() / platform::exe("blender");
        if (fs::is_regular_file(exe, code)) candidates.push_back(exe);
    }
    std::sort(candidates.begin(), candidates.end());
    return candidates.empty() ? std::string() : candidates.back().generic_string();
}

}  // namespace

std::string locate(const std::string& root) {
    for (const char* name : {"RGB_MOCAP_BLENDER", "RGBMOCAP_BLENDER"}) {
        const std::string found = from_environment(name);
        if (!found.empty()) return found;
    }
    std::error_code code;
    // A portable runtime the image unpacks beside the application.
    for (const char* relative : {"tools/blender", "blender"}) {
        const fs::path bundle = fs::path(root) / relative;
        const fs::path exe = bundle / platform::exe("blender");
        if (fs::is_regular_file(exe, code)) return exe.generic_string();
        const std::string nested = newest_under(bundle.generic_string());
        if (!nested.empty()) return nested;
    }
    const std::string on_path = platform::find_on_path("blender");
    if (!on_path.empty()) return on_path;
#ifdef _WIN32
    for (const char* pattern : {"C:/Program Files/Blender Foundation",
                                "C:/BlenderLauncher/Blender/stable"}) {
        const std::string found = newest_under(pattern);
        if (!found.empty()) return found;
    }
#else
    // The Linux tarballs unpack as one folder per version; both the usual
    // prefixes and the user's own tool folder are worth a look.
    for (const char* pattern : {"/usr/local", "/opt", "/usr/share/blender"}) {
        const std::string found = newest_under(pattern);
        if (!found.empty()) return found;
    }
#endif
    return {};
}

}  // namespace blender
