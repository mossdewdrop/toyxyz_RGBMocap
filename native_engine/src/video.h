// Decode an input clip to BGR frames through Media Foundation.
//
// The pipeline needs raw frames for the detector, SAM and HaMeR, and the product
// ships no FFmpeg, so the OS decoder does the work. Frames come out of the source
// reader as NV12 and are converted here with an explicit BT.709 limited-range
// matrix, which keeps the pixels deterministic instead of depending on whichever
// converter the reader happens to insert.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace video {

class Reader {
public:
    Reader() = default;
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    bool open(const std::string& path, std::string& error);
    void close();

    int width() const { return width_; }
    int height() const { return height_; }
    double fps() const { return fps_; }
    int64_t frames() const { return frames_; }
    // Decodes the clip once and reports how many frames the decoder actually hands out. The
    // declared count is a container estimate on both platforms (a duration on Windows, a duration
    // or a packet count elsewhere) and can be one frame long — which fails the stage that asks for
    // the last frame before it does any work.
    bool count_frames(int64_t& out, std::string& error);
    // Byte size of one BGR24 frame.
    size_t frame_bytes() const { return static_cast<size_t>(width_) * height_ * 3; }

    // True when `open` refused the clip because the OS decoder does not
    // implement its pixel format: H.264 above 8-bit 4:2:0 (High 10, 4:2:2,
    // 4:4:4). Such a clip has to be re-encoded to 8-bit 4:2:0 H.264 first.
    bool needs_reencode() const { return needs_reencode_; }
    // The profile that made `open` refuse the clip ("High 10 (10-bit)"), for the
    // message the user gets; empty unless `needs_reencode`.
    const std::string& unplayable_profile() const { return profile_; }

    // Decodes `count` frames starting at `first` into one packed BGR24 buffer,
    // top-down. Seeking backwards restarts the reader.
    bool read(int64_t first, int count, std::vector<uint8_t>& out, std::string& error);

    // Same, but hands back the decoder's NV12 planes untouched, one
    // `stride * height * 3 / 2` block per frame. Used to check the colour
    // conversion against the reference decoder.
    bool read_nv12(int64_t first, int count, std::vector<uint8_t>& out, int& stride,
                   std::string& error);

private:
    bool decode(int64_t first, int count, std::vector<uint8_t>& out, bool raw, int* stride_out,
                std::string& error);

    struct Impl;
    Impl* impl_ = nullptr;
    int width_ = 0;
    int height_ = 0;
    // H.264 stores 1080 lines in 1088 coded lines; the chroma plane follows the
    // coded height, so it is tracked separately from the visible size.
    int coded_height_ = 0;
    double fps_ = 0.0;
    int64_t frames_ = 0;
    bool needs_reencode_ = false;
    std::string profile_;
};

}  // namespace video
