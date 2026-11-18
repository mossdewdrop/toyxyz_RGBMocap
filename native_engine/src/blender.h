// Where Blender comes from.
//
// The path is a deployment decision, not a page setting: an operator installs a
// runtime once and every browser session uses it. The order below is what the
// design record in `docs/blender-export.md` promises, so a cloud server can be
// provisioned without touching PATH.
#pragma once

#include <string>

namespace blender {

// First hit wins:
//   1. `RGB_MOCAP_BLENDER` (this project's name) or `RGBMOCAP_BLENDER` (the
//      reference's), either a blender.exe or the folder holding one;
//   2. `<root>/tools/blender/blender.exe` — a portable runtime unpacked beside the
//      application, which is what a server image should ship;
//   3. `<root>/blender/blender.exe`;
//   4. `blender.exe` on PATH;
//   5. the usual install folders.
// Empty when nothing was found.
std::string locate(const std::string& root);

}  // namespace blender
