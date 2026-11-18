// Re-encoding a clip the OS decoder cannot read.
//
// The product ships no FFmpeg, so this only ever uses one the machine already
// has: the import offers the conversion when it finds a binary and says what to
// re-encode to otherwise.
#pragma once

#include <string>

namespace transcode {

// Locates ffmpeg, preferring MOCAP_FFMPEG over the first one on PATH.
bool locate(std::string& path);

// Re-encodes `source` to 8-bit 4:2:0 H.264 in `target`, a different file: the
// decoder takes that format, and the audio is dropped because the pose chain
// never reads it.
bool to_8bit_h264(const std::string& ffmpeg, const std::string& source,
                  const std::string& target, std::string& error);

}  // namespace transcode
