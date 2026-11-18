#include "transcode.h"

#include "platform.h"

#include <cstddef>
#include <string>
#include <vector>

namespace transcode {
namespace {

// The last non-empty line of what the child said, which is where ffmpeg puts the
// reason it gave up.
std::string last_line(const std::string& text) {
    size_t end = text.find_last_not_of(" \t\r\n");
    if (end == std::string::npos) return {};
    const size_t start = text.find_last_of('\n', end);
    const std::string line =
        text.substr(start == std::string::npos ? 0 : start + 1, end - (start + 1) + 1);
    size_t lead = line.find_first_not_of(" \t\r");
    return lead == std::string::npos ? std::string() : line.substr(lead);
}

}  // namespace

bool locate(std::string& path) {
    const std::string configured = platform::env("MOCAP_FFMPEG");
    if (!configured.empty()) {
        path = configured;
        return true;
    }
    path = platform::find_on_path("ffmpeg");
    if (!path.empty()) return true;
    path.clear();
    return false;
}

bool to_8bit_h264(const std::string& ffmpeg, const std::string& source, const std::string& target,
                  std::string& error) {
    // The pose chain reads 8-bit frames and never touches the audio.
    const std::vector<std::string> arguments{
        "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", source,
        "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", target};
    std::string output;
    int status = 0;
    if (!platform::run_capture(ffmpeg, arguments, "", output, status, error)) {
        error = "cannot run " + ffmpeg;
        return false;
    }
    if (status != 0) {
        const std::string reason = last_line(output);
        error = "ffmpeg exited with " + std::to_string(status) +
                (reason.empty() ? std::string() : ": " + reason);
        return false;
    }
    return true;
}

}  // namespace transcode
