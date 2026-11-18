// Encode frames to an H.264 MP4.
//
// On Windows the Media Foundation sink writer does the work. On Linux the frames
// go to an ffmpeg child over a pipe, encoded with libx264. Frames go in as BGR24
// and are converted to NV12 here with the BT.601 limited-range matrix, which
// keeps a re-decode of our own file close to the pixels that went in; the encoder
// is handed NV12 so it never touches the colours itself.
#include "mp4_writer.h"

#include "platform.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>

#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#endif

namespace mp4_writer {
namespace {

uint8_t clamp_byte(double value) {
    return static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::nearbyint(value))));
}

// BGR24 to NV12 with the BT.601 limited-range matrix, chroma averaged over each
// 2x2 block. Untagged H.264 is decoded as BT.601 limited, so a re-decode stays
// close to the pixels that went in.
void convert(const uint8_t* bgr, int width, int height, std::vector<uint8_t>& nv12) {
    nv12.resize(static_cast<size_t>(width) * height * 3 / 2);
    uint8_t* luma = nv12.data();
    uint8_t* chroma = nv12.data() + static_cast<size_t>(width) * height;
    for (int y = 0; y < height; y += 2) {
        for (int x = 0; x < width; x += 2) {
            double blue = 0.0, green = 0.0, red = 0.0;
            for (int row = 0; row < 2; ++row) {
                for (int column = 0; column < 2; ++column) {
                    const size_t offset =
                        (static_cast<size_t>(y + row) * width + static_cast<size_t>(x + column)) * 3;
                    blue += bgr[offset];
                    green += bgr[offset + 1];
                    red += bgr[offset + 2];
                    const double value =
                        0.299 * bgr[offset + 2] + 0.587 * bgr[offset + 1] + 0.114 * bgr[offset];
                    luma[static_cast<size_t>(y + row) * width + static_cast<size_t>(x + column)] =
                        clamp_byte(16.0 + 219.0 / 255.0 * value);
                }
            }
            const double average_blue = blue * 0.25, average_green = green * 0.25,
                         average_red = red * 0.25;
            const double luma_value =
                0.299 * average_red + 0.587 * average_green + 0.114 * average_blue;
            const double u = 128.0 + 224.0 / 255.0 * (average_blue - luma_value) / 1.772;
            const double v = 128.0 + 224.0 / 255.0 * (average_red - luma_value) / 1.402;
            const size_t index = static_cast<size_t>(y / 2) * width + static_cast<size_t>(x);
            chroma[index] = clamp_byte(u);
            chroma[index + 1] = clamp_byte(v);
        }
    }
}

#ifdef _WIN32

template <class T>
void release(T*& pointer) {
    if (pointer) {
        pointer->Release();
        pointer = nullptr;
    }
}

bool startup(std::string& error) {
    static bool com_ready = false;
    static bool mf_ready = false;
    if (!com_ready) {
        const HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(result) && result != RPC_E_CHANGED_MODE) {
            error = "cannot initialise COM (" + std::to_string(result) + ")";
            return false;
        }
        com_ready = true;
    }
    if (!mf_ready) {
        const HRESULT result = MFStartup(MF_VERSION, MFSTARTUP_FULL);
        if (FAILED(result)) {
            error = "cannot start Media Foundation (" + std::to_string(result) + ")";
            return false;
        }
        mf_ready = true;
    }
    return true;
}

std::wstring widen(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    if (size <= 1) return {};
    std::wstring out(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, out.data(), size);
    out.resize(static_cast<size_t>(size - 1));
    return out;
}

#else

// The encoder is the operator's ffmpeg: MOCAP_FFMPEG when set, PATH otherwise.
std::string ffmpeg_path() {
    const std::string configured = platform::env("MOCAP_FFMPEG");
    if (!configured.empty()) return configured;
    return platform::find_on_path("ffmpeg");
}

struct Encoder {
    platform::Pipe child;
};

#endif

}  // namespace

Writer::~Writer() { close(); }

#ifdef _WIN32

bool Writer::open(const std::string& path, int width, int height, double fps, std::string& error) {
    if (width < 2 || height < 2 || (width % 2) != 0 || (height % 2) != 0) {
        error = "the frame size must be positive and even";
        return false;
    }
    if (!(fps > 0.0) || !std::isfinite(fps)) {
        error = "invalid frame rate";
        return false;
    }
    close();
    if (!startup(error)) return false;
    width_ = width;
    height_ = height;
    fps_ = fps;
    path_ = path;

    IMFSinkWriter* writer = nullptr;
    const std::wstring target = widen(path);
    HRESULT result = MFCreateSinkWriterFromURL(target.c_str(), nullptr, nullptr, &writer);
    if (FAILED(result)) {
        error = "cannot create the MP4 sink (" + std::to_string(result) + ")";
        return false;
    }
    const UINT32 numerator = static_cast<UINT32>(std::max(1.0, std::nearbyint(fps * 1000.0)));
    const UINT32 denominator = 1000;

    IMFMediaType* output = nullptr;
    MFCreateMediaType(&output);
    output->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    output->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
    const double bitrate = std::min(40.0e6, std::max(1.0e6, width * height * fps * 0.12));
    output->SetUINT32(MF_MT_AVG_BITRATE, static_cast<UINT32>(bitrate));
    output->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(output, MF_MT_FRAME_SIZE, static_cast<UINT32>(width),
                       static_cast<UINT32>(height));
    MFSetAttributeRatio(output, MF_MT_FRAME_RATE, numerator, denominator);
    MFSetAttributeRatio(output, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    DWORD stream_index = 0;
    result = writer->AddStream(output, &stream_index);
    release(output);
    if (FAILED(result)) {
        release(writer);
        error = "cannot add the video stream (" + std::to_string(result) + ")";
        return false;
    }

    IMFMediaType* input = nullptr;
    MFCreateMediaType(&input);
    input->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    input->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12);
    input->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(input, MF_MT_FRAME_SIZE, static_cast<UINT32>(width),
                       static_cast<UINT32>(height));
    MFSetAttributeRatio(input, MF_MT_FRAME_RATE, numerator, denominator);
    MFSetAttributeRatio(input, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    result = writer->SetInputMediaType(stream_index, input, nullptr);
    release(input);
    if (FAILED(result)) {
        release(writer);
        error = "the encoder rejected the NV12 input (" + std::to_string(result) + ")";
        return false;
    }
    result = writer->BeginWriting();
    if (FAILED(result)) {
        release(writer);
        error = "cannot start the encoder (" + std::to_string(result) + ")";
        return false;
    }
    writer_ = writer;
    stream_ = reinterpret_cast<void*>(static_cast<intptr_t>(stream_index));
    frame_ = 0;
    frames_ = 0;
    return true;
}

bool Writer::write(const uint8_t* bgr, std::string& error) {
    if (writer_ == nullptr) {
        error = "the writer is not open";
        return false;
    }
    auto* writer = static_cast<IMFSinkWriter*>(writer_);
    const DWORD stream_index = static_cast<DWORD>(reinterpret_cast<intptr_t>(stream_));
    std::vector<uint8_t> nv12;
    convert(bgr, width_, height_, nv12);

    IMFMediaBuffer* buffer = nullptr;
    HRESULT result =
        MFCreateMemoryBuffer(static_cast<DWORD>(nv12.size()), &buffer);
    if (SUCCEEDED(result)) {
        BYTE* target = nullptr;
        result = buffer->Lock(&target, nullptr, nullptr);
        if (SUCCEEDED(result)) {
            std::memcpy(target, nv12.data(), nv12.size());
            buffer->Unlock();
            result = buffer->SetCurrentLength(static_cast<DWORD>(nv12.size()));
        }
    }
    IMFSample* sample = nullptr;
    if (SUCCEEDED(result)) result = MFCreateSample(&sample);
    if (SUCCEEDED(result)) result = sample->AddBuffer(buffer);
    if (SUCCEEDED(result)) {
        const LONGLONG duration = static_cast<LONGLONG>(10'000'000.0 / fps_);
        result = sample->SetSampleTime(frame_ * duration);
        if (SUCCEEDED(result)) result = sample->SetSampleDuration(duration);
    }
    if (SUCCEEDED(result)) result = writer->WriteSample(stream_index, sample);
    release(sample);
    release(buffer);
    if (FAILED(result)) {
        error = "cannot write frame " + std::to_string(frames_) + " (" +
                std::to_string(result) + ")";
        return false;
    }
    ++frame_;
    ++frames_;
    return true;
}

bool Writer::finish(std::string& error) {
    if (writer_ == nullptr) return true;
    auto* writer = static_cast<IMFSinkWriter*>(writer_);
    const HRESULT result = writer->Finalize();
    release(writer);
    writer_ = nullptr;
    stream_ = nullptr;
    if (FAILED(result)) {
        error = "cannot finalise " + path_ + " (" + std::to_string(result) + ")";
        return false;
    }
    return true;
}

void Writer::close() {
    if (writer_ == nullptr) return;
    auto* writer = static_cast<IMFSinkWriter*>(writer_);
    writer->Finalize();
    release(writer);
    writer_ = nullptr;
    stream_ = nullptr;
}

#else  // POSIX: the frames go to an ffmpeg child

bool Writer::open(const std::string& path, int width, int height, double fps, std::string& error) {
    if (width < 2 || height < 2 || (width % 2) != 0 || (height % 2) != 0) {
        error = "the frame size must be positive and even";
        return false;
    }
    if (!(fps > 0.0) || !std::isfinite(fps)) {
        error = "invalid frame rate";
        return false;
    }
    close();
    const std::string ffmpeg = ffmpeg_path();
    if (ffmpeg.empty()) {
        error = "ffmpeg is not installed (set MOCAP_FFMPEG or put it on PATH)";
        return false;
    }
    width_ = width;
    height_ = height;
    fps_ = fps;
    path_ = path;
    char rate[32] = {0};
    std::snprintf(rate, sizeof(rate), "%.3f", fps);
    char size[64] = {0};
    std::snprintf(size, sizeof(size), "%dx%d", width, height);
    // The frames arrive as NV12, so the encoder never converts colour.
    const std::vector<std::string> arguments{
        "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "nv12", "-s", size, "-r", rate, "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path};
    auto* encoder = new Encoder();
    if (!platform::spawn_piped(ffmpeg, arguments, "", "", encoder->child, error)) {
        delete encoder;
        error = error.empty() ? "cannot start ffmpeg" : error;
        return false;
    }
    writer_ = encoder;
    frame_ = 0;
    frames_ = 0;
    return true;
}

bool Writer::write(const uint8_t* bgr, std::string& error) {
    if (writer_ == nullptr) {
        error = "the writer is not open";
        return false;
    }
    auto* encoder = static_cast<Encoder*>(writer_);
    std::vector<uint8_t> nv12;
    convert(bgr, width_, height_, nv12);
    if (!platform::write(encoder->child, nv12.data(), nv12.size())) {
        error = "cannot write frame " + std::to_string(frames_);
        return false;
    }
    ++frame_;
    ++frames_;
    return true;
}

bool Writer::finish(std::string& error) {
    if (writer_ == nullptr) return true;
    auto* encoder = static_cast<Encoder*>(writer_);
    platform::close_write(encoder->child);
    if (!platform::wait(encoder->child.process, -1)) {
        platform::terminate(encoder->child.process, true);
        platform::close_handle(encoder->child.process);
        delete encoder;
        writer_ = nullptr;
        error = "cannot finalise " + path_;
        return false;
    }
    const int status = platform::exit_code(encoder->child.process);
    platform::close_handle(encoder->child.process);
    delete encoder;
    writer_ = nullptr;
    if (status != 0) {
        error = "the encoder exited with " + std::to_string(status);
        return false;
    }
    return true;
}

void Writer::close() {
    if (writer_ == nullptr) return;
    auto* encoder = static_cast<Encoder*>(writer_);
    platform::close_pipe(encoder->child);
    platform::terminate(encoder->child.process, true);
    platform::close_handle(encoder->child.process);
    delete encoder;
    writer_ = nullptr;
}

#endif

}  // namespace mp4_writer
