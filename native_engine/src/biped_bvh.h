// 3ds Max Biped BVH: Character Studio names and one uniform ZXY encoding.
//
// Ports `mocap/biped_bvh.py`. The BVH the export stage writes follows the source
// skeleton, which Biped will not import; this rewrites a copy of it with the
// Character Studio bone names and a single Euler convention per joint. Every
// keyed pose stays the same, so the motion is unchanged.
#pragma once

#include <string>

namespace biped_bvh {

// Converts `source` into `target`. Both files are plain text; the source must be
// a complete 52-joint export BVH, and `target` is left alone on failure.
bool convert(const std::string& source, const std::string& target, std::string& error);

}  // namespace biped_bvh
