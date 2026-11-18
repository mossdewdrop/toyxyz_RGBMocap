// Encode frames to an H.264 MP4 through the Media Foundation sink writer.
//
// The reference preview export pipes raw frames into an external ffmpeg; the
// product ships no such dependency, so the OS encoder writes the file instead.
// Frames go in as BGR24 and are converted to NV12 here with the same BT.709
// limited-range matrix the decoder uses, which keeps a re-decode of our own file
// close to the pixels that went in.
#pragma once

#include <cstdint>
#include <string>

namespace mp4_writer {

class Writer {
public:
    Writer() = default;
    ~Writer();
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    // Width and height must be even, as H.264 4:2:0 requires.
    bool open(const std::string& path, int width, int height, double fps, std::string& error);
    void close();
    // One packed BGR24 frame, top-down, `width * height * 3` bytes.
    bool write(const uint8_t* bgr, std::string& error);
    // Flushes the encoder and finalises the file.
    bool finish(std::string& error);

    int frames() const { return frames_; }

private:
    void* writer_ = nullptr;   // IMFSinkWriter
    void* stream_ = nullptr;   // the input stream index as an intptr
    int width_ = 0;
    int height_ = 0;
    double fps_ = 30.0;
    int64_t frame_ = 0;
    int frames_ = 0;
    std::string path_;
};

}  // namespace mp4_writer
