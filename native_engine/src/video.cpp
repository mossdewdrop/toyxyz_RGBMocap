// Decode an input clip to BGR frames.
//
// The pipeline needs raw frames for the detector, SAM and HaMeR. On Windows the
// OS decoder (Media Foundation) does the work; on Linux the same job is done
// through the system libavcodec. Either way frames come out as NV12 and are
// converted here with an explicit BT.601/BT.709 limited-range matrix, which keeps
// the pixels deterministic instead of depending on whichever converter the
// decoder happens to insert.
#include "video.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>

#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#else
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}
#endif

namespace video {
namespace {

// BT.601 or BT.709, limited (16-235) or full (0-255). Clips without colour tags
// are common, and for those the reference decoder falls back to BT.601 limited,
// so that is the default here too.
struct Matrix {
    double kr;
    double kb;
    int low;
    int high;
};

// The conversion is linear in luma and each chroma term, so the four terms are
// pre-scaled by 16 and summed in integers; green needs both chroma inputs.
struct YuvTable {
    int luma[256];
    int red_cr[256];
    int blue_cb[256];
    int green_cb[256];
    int green_cr[256];
};

const YuvTable& yuv_table(const Matrix& matrix) {
    struct Slot {
        YuvTable table{};
        bool built = false;
    };
    static Slot bt601, bt709, bt601_full, bt709_full;
    static std::mutex guard;
    const bool wide = matrix.high == 255;
    const bool hd = matrix.kr == 0.2126;
    Slot& slot = hd ? (wide ? bt709_full : bt709) : (wide ? bt601_full : bt601);
    std::lock_guard<std::mutex> lock(guard);
    if (slot.built) return slot.table;
    YuvTable& table = slot.table;
    const double range = matrix.high - matrix.low;
    const double kg = 1.0 - matrix.kr - matrix.kb;
    const auto scale = [](double value) {
        return static_cast<int>(std::lround(value * 255.0 * 16.0));
    };
    for (int index = 0; index < 256; ++index) {
        table.luma[index] = scale((index - matrix.low) / range);
        const double chroma = (index - 128) / range;
        table.red_cr[index] = scale(2.0 * (1.0 - matrix.kr) * chroma);
        table.blue_cb[index] = scale(2.0 * (1.0 - matrix.kb) * chroma);
        table.green_cb[index] = scale(-2.0 * (1.0 - matrix.kb) * matrix.kb / kg * chroma);
        table.green_cr[index] = scale(-2.0 * (1.0 - matrix.kr) * matrix.kr / kg * chroma);
    }
    slot.built = true;
    return table;
}

bool convert_nv12(const uint8_t* data, int stride, int width, int height, int rows,
                  const YuvTable& table, uint8_t* bgr, std::string& error) {
    if (stride < width) {
        error = "the decoder returned an invalid NV12 stride";
        return false;
    }
    const auto pack = [](int value) {
        const int rounded = (value + 8) >> 4;
        return static_cast<uint8_t>(std::min(255, std::max(0, rounded)));
    };
    const uint8_t* chroma = data + static_cast<size_t>(stride) * static_cast<size_t>(rows);
    for (int y = 0; y < height; ++y) {
        const uint8_t* luma_row = data + static_cast<size_t>(y) * stride;
        const uint8_t* chroma_row = chroma + static_cast<size_t>(y / 2) * stride;
        uint8_t* out = bgr + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x) {
            const int luma = table.luma[luma_row[x]];
            const int u = chroma_row[(x / 2) * 2];
            const int v = chroma_row[(x / 2) * 2 + 1];
            out[0] = pack(luma + table.blue_cb[u]);
            out[1] = pack(luma + table.green_cb[u] + table.green_cr[v]);
            out[2] = pack(luma + table.red_cr[v]);
            out += 3;
        }
    }
    return true;
}

#ifdef _WIN32

template <class T>
void release(T*& pointer) {
    if (pointer) {
        pointer->Release();
        pointer = nullptr;
    }
}

// Media Foundation is refcounted, and every reader has to join the same COM
// apartment story on the thread that uses it.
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

// The Microsoft decoder implements 8-bit 4:2:0 only. A High 10 or high-chroma
// stream is negotiated happily and then fails with a bare E_FAIL on the first
// sample, so the profile is read up front and reported as what it is. Returns
// the label of a profile the decoder cannot play, and nothing when it can.
std::string unsupported_profile(IMFMediaType* native) {
    GUID subtype{};
    if (FAILED(native->GetGUID(MF_MT_SUBTYPE, &subtype)) || subtype != MFVideoFormat_H264)
        return {};
    UINT32 size = 0;
    if (FAILED(native->GetBlobSize(MF_MT_MPEG_SEQUENCE_HEADER, &size)) || size < 5) return {};
    std::vector<uint8_t> header(size);
    UINT32 read = 0;
    if (FAILED(native->GetBlob(MF_MT_MPEG_SEQUENCE_HEADER, header.data(), size, &read)) ||
        read < 5)
        return {};
    // The reader hands the header over Annex-B: start codes around the parameter
    // sets, with the profile in the byte after the sequence parameter set's NAL
    // header (type 7).
    int profile = -1;
    for (UINT32 at = 0; at + 4 < read; ++at) {
        if (header[at] != 0 || header[at + 1] != 0 || header[at + 2] != 1) continue;
        if ((header[at + 3] & 0x1f) != 7) continue;
        profile = header[at + 4];
        break;
    }
    if (profile < 0) return {};
    // Baseline, Main, Extended and High are the ones the decoder knows.
    switch (profile) {
        case 66:
        case 77:
        case 88:
        case 100:
            return {};
        case 110:
            return "High 10 (10-bit)";
        case 122:
            return "High 4:2:2";
        case 244:
            return "High 4:4:4 Predictive";
        case 44:
            return "CAVLC 4:4:4";
        default:
            return "profile " + std::to_string(profile);
    }
}

#else

// The matrix the clip declares, with the untagged default measured against the
// reference decoder.
Matrix matrix_for(const AVCodecParameters* parameters) {
    Matrix matrix{0.299, 0.114, 16, 235};
    switch (parameters->color_space) {
        case AVCOL_SPC_BT709:
            matrix = Matrix{0.2126, 0.0722, 16, 235};
            break;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            matrix = Matrix{0.2627, 0.0593, 16, 235};
            break;
        case AVCOL_SPC_SMPTE240M:
            matrix = Matrix{0.212, 0.087, 16, 235};
            break;
        default:
            break;
    }
    if (parameters->color_range == AVCOL_RANGE_JPEG) {
        matrix.low = 0;
        matrix.high = 255;
    }
    return matrix;
}

int sws_coefficients(const Matrix& matrix) {
    if (matrix.kr == 0.2126) return SWS_CS_ITU709;
    if (matrix.kr == 0.2627) return SWS_CS_BT2020;
    if (matrix.kr == 0.212) return SWS_CS_SMPTE240M;
    return SWS_CS_ITU601;
}

#endif

}  // namespace

#ifdef _WIN32

struct Reader::Impl {
    IMFSourceReader* reader = nullptr;
    int64_t next = 0;   // index of the next frame the reader will hand out
    bool needs_seek = false;
    Matrix matrix{0.299, 0.114, 16, 235};
};

#else

struct Reader::Impl {
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    SwsContext* scaler = nullptr;
    AVFrame* frame = nullptr;
    AVPacket* packet = nullptr;
    int stream = -1;
    AVRational time_base{1, 30};
    int64_t next = 0;
    bool needs_seek = false;
    bool input_done = false;
    Matrix matrix{0.299, 0.114, 16, 235};
};

#endif

Reader::~Reader() { close(); }

bool Reader::read(int64_t first, int count, std::vector<uint8_t>& out, std::string& error) {
    return decode(first, count, out, false, nullptr, error);
}


bool Reader::read_nv12(int64_t first, int count, std::vector<uint8_t>& out, int& stride,
                       std::string& error) {
    return decode(first, count, out, true, &stride, error);
}

#ifdef _WIN32

void Reader::close() {
    if (impl_ == nullptr) return;
    release(impl_->reader);
    delete impl_;
    impl_ = nullptr;
}

bool Reader::open(const std::string& path, std::string& error) {
    close();
    needs_reencode_ = false;
    profile_.clear();
    if (!startup(error)) return false;

    std::wstring wide(path.begin(), path.end());
    IMFSourceReader* reader = nullptr;
    HRESULT result = MFCreateSourceReaderFromURL(wide.c_str(), nullptr, &reader);
    if (FAILED(result) || reader == nullptr) {
        error = "cannot open " + path + " (" + std::to_string(result) + ")";
        release(reader);
        return false;
    }
    const auto fail = [&](const char* what, HRESULT code) {
        error = std::string(what) + " (" + std::to_string(code) + ")";
        release(reader);
        return false;
    };

    IMFMediaType* native = nullptr;
    result = reader->GetNativeMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &native);
    if (FAILED(result) || native == nullptr) return fail("the clip has no video stream", result);
    const std::string profile = unsupported_profile(native);
    if (!profile.empty()) {
        release(native);
        release(reader);
        needs_reencode_ = true;
        profile_ = profile;
        error = "the clip is H.264 " + profile + ", which the Windows decoder cannot play";
        return false;
    }
    UINT32 width = 0, height = 0, numerator = 0, denominator = 0;
    MFGetAttributeSize(native, MF_MT_FRAME_SIZE, &width, &height);
    MFGetAttributeRatio(native, MF_MT_FRAME_RATE, &numerator, &denominator);
    Matrix matrix{0.299, 0.114, 16, 235};  // the untagged default, as measured below
    UINT32 tag = 0;
    if (SUCCEEDED(native->GetUINT32(MF_MT_YUV_MATRIX, &tag))) {
        if (tag == MFVideoTransferMatrix_BT709)
            matrix = Matrix{0.2126, 0.0722, 16, 235};
        else if (tag == MFVideoTransferMatrix_BT2020_10 || tag == MFVideoTransferMatrix_BT2020_12)
            matrix = Matrix{0.2627, 0.0593, 16, 235};
        else if (tag == MFVideoTransferMatrix_SMPTE240M)
            matrix = Matrix{0.212, 0.087, 16, 235};
    }
    UINT32 nominal = 0;
    if (SUCCEEDED(native->GetUINT32(MF_MT_VIDEO_NOMINAL_RANGE, &nominal)) &&
        nominal == MFNominalRange_0_255) {
        matrix.low = 0;
        matrix.high = 255;
    }
    release(native);
    if (width == 0 || height == 0) return fail("the clip reports no frame size", result);
    // Odd sizes have no NV12 layout; the pipeline works on even dimensions anyway.
    width &= ~1u;
    height &= ~1u;

    IMFMediaType* target = nullptr;
    result = MFCreateMediaType(&target);
    if (FAILED(result)) return fail("cannot describe the decode format", result);
    target->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    target->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12);
    result = reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, target);
    release(target);
    if (FAILED(result)) return fail("the decoder cannot produce NV12", result);

    PROPVARIANT duration{};
    PropVariantInit(&duration);
    double seconds = 0.0;
    if (SUCCEEDED(reader->GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE, MF_PD_DURATION,
                                                   &duration)))
        seconds = static_cast<double>(duration.uhVal.QuadPart) / 1e7;
    PropVariantClear(&duration);

    impl_ = new Impl();
    impl_->reader = reader;
    impl_->matrix = matrix;
    width_ = static_cast<int>(width);
    height_ = static_cast<int>(height);
    // The decoder may pad the coded frame (1080 -> 1088); keep that apart from
    // the visible size so the chroma plane is looked up correctly.
    coded_height_ = height_;
    IMFMediaType* negotiated = nullptr;
    UINT32 coded_width = 0, coded = 0;
    if (SUCCEEDED(reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, &negotiated)) &&
        negotiated != nullptr &&
        SUCCEEDED(MFGetAttributeSize(negotiated, MF_MT_FRAME_SIZE, &coded_width, &coded)) &&
        static_cast<int>(coded) >= height_)
        coded_height_ = static_cast<int>(coded);
    release(negotiated);
    fps_ = denominator ? static_cast<double>(numerator) / denominator : 30.0;
    if (fps_ <= 0.0) fps_ = 30.0;
    frames_ = static_cast<int64_t>(std::llround(seconds * fps_));
    return true;
}

bool Reader::decode(int64_t first, int count, std::vector<uint8_t>& out, bool raw, int* stride_out,
                    std::string& error) {
    if (impl_ == nullptr || impl_->reader == nullptr) {
        error = "the clip is not open";
        return false;
    }
    if (first != impl_->next) {
        PROPVARIANT position{};
        position.vt = VT_I8;
        position.hVal.QuadPart = static_cast<LONGLONG>(first / fps_ * 1e7);
        const HRESULT result = impl_->reader->SetCurrentPosition(GUID_NULL, position);
        if (FAILED(result)) {
            error = "cannot seek to frame " + std::to_string(first) + " (" +
                    std::to_string(result) + ")";
            return false;
        }
        impl_->next = first;
        impl_->needs_seek = true;
    }

    // Frames are sized after the first sample: the decoder may pad the stride.
    int stride = width_;
    const auto block = [&]() {
        const int rows = coded_height_ > height_ ? coded_height_ : height_;
        return raw ? static_cast<size_t>(stride) * static_cast<size_t>(rows) * 3 / 2
                   : frame_bytes();
    };
    out.resize(block() * static_cast<size_t>(count));
    int written = 0;
    while (written < count) {
        DWORD flags = 0;
        LONGLONG timestamp = 0;
        IMFSample* sample = nullptr;
        const HRESULT result =
            impl_->reader->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, &flags,
                                      &timestamp, &sample);
        if (FAILED(result)) {
            release(sample);
            error = "cannot decode frame " + std::to_string(impl_->next) + " (" +
                    std::to_string(result) + ")";
            return false;
        }
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) {
            release(sample);
            error = "the clip ended after " + std::to_string(impl_->next) + " frames";
            return false;
        }
        if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
            // The decoder renegotiates its output once it has parsed the stream.
            // That is expected when it confirms the type we asked for; the frame
            // size may only grow, because H.264 pads to whole macroblocks and the
            // padded edges are cropped here.
            IMFMediaType* current = nullptr;
            UINT32 new_width = 0;
            UINT32 new_height = 0;
            GUID subtype{};
            const bool same_format =
                SUCCEEDED(impl_->reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                                                             &current)) &&
                current != nullptr && SUCCEEDED(current->GetGUID(MF_MT_SUBTYPE, &subtype)) &&
                subtype == MFVideoFormat_NV12 &&
                SUCCEEDED(MFGetAttributeSize(current, MF_MT_FRAME_SIZE, &new_width, &new_height)) &&
                static_cast<int>(new_width) >= width_ &&
                static_cast<int>(new_height) >= height_;
            const bool nv12 = subtype == MFVideoFormat_NV12;
            if (same_format) coded_height_ = static_cast<int>(new_height);
            release(current);
            if (!same_format) {
                char detail[128];
                std::snprintf(detail, sizeof(detail), " (%s %ux%u, wanted %dx%d)",
                              nv12 ? "NV12" : "other subtype", new_width, new_height, width_,
                              height_);
                release(sample);
                error = std::string("the decoder changed format mid-clip") + detail;
                return false;
            }
            // The change arrives on its own sample slot; the frame follows.
            if (sample == nullptr) continue;
        }
        if (sample == nullptr) continue;  // gaps between samples
        // After a seek the reader restarts at the keyframe before the request;
        // frames older than half a frame apart from the target are dropped.
        const double seconds = static_cast<double>(timestamp) / 1e7;
        if (impl_->needs_seek && seconds < (first - 0.5) / fps_) {
            release(sample);
            continue;
        }
        impl_->needs_seek = false;
        IMFMediaBuffer* buffer = nullptr;
        HRESULT status = sample->ConvertToContiguousBuffer(&buffer);
        if (FAILED(status) || buffer == nullptr) {
            release(buffer);
            release(sample);
            error = "cannot read the decoded frame";
            return false;
        }
        IMF2DBuffer* planar = nullptr;
        BYTE* bytes = nullptr;
        LONG frame_stride = width_;
        if (SUCCEEDED(buffer->QueryInterface(IID_PPV_ARGS(&planar))) && planar != nullptr) {
            BYTE* scanline = nullptr;
            status = planar->Lock2D(&scanline, &frame_stride);
            bytes = scanline;
        } else {
            status = buffer->Lock(&bytes, nullptr, nullptr);
        }
        if (FAILED(status) || bytes == nullptr) {
            release(planar);
            release(buffer);
            release(sample);
            error = "cannot map the decoded frame";
            return false;
        }
        if (raw && written == 0) {
            stride = frame_stride;
            out.resize(block() * static_cast<size_t>(count));
        }
        if (raw) {
            std::memcpy(out.data() + block() * static_cast<size_t>(written), bytes, block());
        } else if (!convert_nv12(bytes, frame_stride, width_, height_,
                                 coded_height_ > height_ ? coded_height_ : height_,
                                 yuv_table(impl_->matrix),
                                 out.data() + block() * static_cast<size_t>(written), error)) {
            if (planar) planar->Unlock2D(); else buffer->Unlock();
            release(planar);
            release(buffer);
            release(sample);
            return false;
        }
        if (planar) {
            planar->Unlock2D();
        } else {
            buffer->Unlock();
        }
        release(planar);
        release(buffer);
        release(sample);
        ++written;
        ++impl_->next;
    }
    if (stride_out) *stride_out = stride;
    return true;
}

#else  // POSIX: libavcodec

void Reader::close() {
    if (impl_ == nullptr) return;
    if (impl_->packet) av_packet_free(&impl_->packet);
    if (impl_->frame) av_frame_free(&impl_->frame);
    if (impl_->scaler) sws_freeContext(impl_->scaler);
    if (impl_->codec) avcodec_free_context(&impl_->codec);
    if (impl_->format) avformat_close_input(&impl_->format);
    delete impl_;
    impl_ = nullptr;
}

bool Reader::open(const std::string& path, std::string& error) {
    close();
    needs_reencode_ = false;
    profile_.clear();

    AVFormatContext* format = nullptr;
    if (avformat_open_input(&format, path.c_str(), nullptr, nullptr) < 0) {
        error = "cannot open " + path;
        return false;
    }
    const auto fail = [&](const std::string& what) {
        if (format != nullptr) avformat_close_input(&format);
        error = what;
        return false;
    };
    if (avformat_find_stream_info(format, nullptr) < 0) return fail("cannot read " + path);

    const int stream = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream < 0) return fail("the clip has no video stream");
    AVCodecParameters* parameters = format->streams[stream]->codecpar;
    const AVCodec* decoder = avcodec_find_decoder(parameters->codec_id);
    if (decoder == nullptr) return fail("no decoder is installed for this clip");
    AVCodecContext* codec = avcodec_alloc_context3(decoder);
    if (codec == nullptr) return fail("cannot allocate the decoder");
    if (avcodec_parameters_to_context(codec, parameters) < 0 ||
        avcodec_open2(codec, decoder, nullptr) < 0) {
        avcodec_free_context(&codec);
        return fail("the decoder cannot open this clip");
    }
    // Odd sizes have no NV12 layout; the pipeline works on even dimensions anyway.
    const int width = static_cast<int>(parameters->width) & ~1;
    const int height = static_cast<int>(parameters->height) & ~1;
    if (width <= 0 || height <= 0) {
        avcodec_free_context(&codec);
        return fail("the clip reports no frame size");
    }

    impl_ = new Impl();
    impl_->format = format;
    impl_->codec = codec;
    impl_->stream = stream;
    impl_->time_base = format->streams[stream]->time_base;
    impl_->frame = av_frame_alloc();
    impl_->packet = av_packet_alloc();
    impl_->matrix = matrix_for(parameters);
    width_ = width;
    height_ = height;
    // The decoder hands over whole frames here, so the coded height is the
    // visible one.
    coded_height_ = height_;

    const AVRational rate = av_guess_frame_rate(format, format->streams[stream], nullptr);
    fps_ = rate.den > 0 ? static_cast<double>(rate.num) / rate.den : 30.0;
    if (fps_ <= 0.0) fps_ = 30.0;
    // The frame count the decoder will actually hand out. A container may pad its
    // duration (an edit list from a downloaded clip, a trailing audio track), so
    // the stream's own count wins over anything derived from a duration.
    const int64_t counted = format->streams[stream]->nb_frames;
    if (counted > 0) {
        frames_ = counted;
    } else {
        double seconds = 0.0;
        if (format->streams[stream]->duration != AV_NOPTS_VALUE) {
            seconds = static_cast<double>(format->streams[stream]->duration) *
                      av_q2d(impl_->time_base);
        } else if (format->duration != AV_NOPTS_VALUE) {
            seconds = static_cast<double>(format->duration) / AV_TIME_BASE;
        }
        frames_ = seconds > 0.0 ? static_cast<int64_t>(std::llround(seconds * fps_)) : 0;
        // A container without a frame count often rounds its duration up, so the estimate is one
        // frame longer than what the decoder hands out — and the stage that asks for the last
        // frame then fails on a clip that is perfectly good ("the clip ended after 203 frames" on
        // a clip that declared 204). Counting the video packets costs a demux and no decode, and
        // the reader is put back at the start afterwards.
        AVPacket* probe = av_packet_alloc();
        if (probe != nullptr) {
            int64_t packets = 0;
            while (av_read_frame(format, probe) >= 0) {
                if (probe->stream_index == static_cast<int>(stream)) ++packets;
                av_packet_unref(probe);
            }
            av_packet_free(&probe);
            if (packets > 0 &&
                av_seek_frame(format, static_cast<int>(stream), 0, AVSEEK_FLAG_BACKWARD) >= 0) {
                avcodec_flush_buffers(codec);
                frames_ = packets;
            }
        }
    }
    // Even a packet count can be one frame longer than the decoder hands out (a held reference
    // frame), and a clip that declares one frame more than it has fails the stage that asks for
    // the last frame. Confirm the tail decodes and step back if it does not — a seek and one
    // frame, not a pass over the clip.
    for (int adjust = 0; adjust < 4 && frames_ > 1; ++adjust) {
        std::vector<uint8_t> tail;
        int tail_stride = 0;
        std::string why;
        if (decode(frames_ - 1, 1, tail, true, &tail_stride, why)) break;
        frames_ -= 1;
    }
    return true;
}

bool Reader::decode(int64_t first, int count, std::vector<uint8_t>& out, bool raw, int* stride_out,
                    std::string& error) {
    if (impl_ == nullptr || impl_->codec == nullptr) {
        error = "the clip is not open";
        return false;
    }
    if (first != impl_->next) {
        const int64_t stamp = static_cast<int64_t>(
            std::llround(static_cast<double>(first) / fps_ / av_q2d(impl_->time_base)));
        if (av_seek_frame(impl_->format, impl_->stream, stamp, AVSEEK_FLAG_BACKWARD) < 0) {
            error = "cannot seek to frame " + std::to_string(first);
            return false;
        }
        avcodec_flush_buffers(impl_->codec);
        impl_->next = first;
        impl_->needs_seek = true;
        impl_->input_done = false;
    }

    const int stride = width_;
    const size_t block = raw ? static_cast<size_t>(stride) * height_ * 3 / 2 : frame_bytes();
    out.resize(block * static_cast<size_t>(count));
    // The decoder's own frame, repacked to the NV12 layout the rest of the
    // pipeline reads; the colour matrix stays ours.
    std::vector<uint8_t> nv12(static_cast<size_t>(stride) * height_ * 3 / 2);
    const YuvTable& table = yuv_table(impl_->matrix);
    int written = 0;
    while (written < count) {
        const int status = avcodec_receive_frame(impl_->codec, impl_->frame);
        if (status == AVERROR(EAGAIN)) {
            if (impl_->input_done) {
                error = "the clip ended after " + std::to_string(impl_->next) + " frames";
                return false;
            }
            bool fed = false;
            while (!fed) {
                const int read = av_read_frame(impl_->format, impl_->packet);
                if (read < 0) {
                    // Drain the decoder; the end is reported on the next round.
                    avcodec_send_packet(impl_->codec, nullptr);
                    impl_->input_done = true;
                    break;
                }
                if (impl_->packet->stream_index != impl_->stream) {
                    av_packet_unref(impl_->packet);
                    continue;
                }
                const int sent = avcodec_send_packet(impl_->codec, impl_->packet);
                av_packet_unref(impl_->packet);
                if (sent < 0 && sent != AVERROR(EAGAIN)) {
                    error = "cannot decode frame " + std::to_string(impl_->next);
                    return false;
                }
                fed = true;
            }
            continue;
        }
        if (status < 0) {
            error = "the clip ended after " + std::to_string(impl_->next) + " frames";
            return false;
        }
        AVFrame* frame = impl_->frame;
        // After a seek the decoder restarts at the keyframe before the request;
        // frames older than half a frame apart from the target are dropped.
        const int64_t stamp = frame->best_effort_timestamp != AV_NOPTS_VALUE
                                  ? frame->best_effort_timestamp
                                  : frame->pts;
        const double seconds = stamp == AV_NOPTS_VALUE
                                   ? 0.0
                                   : static_cast<double>(stamp) * av_q2d(impl_->time_base);
        if (impl_->needs_seek && seconds < (first - 0.5) / fps_) {
            av_frame_unref(frame);
            continue;
        }
        impl_->needs_seek = false;

        if (impl_->scaler == nullptr) {
            impl_->scaler = sws_getContext(
                width_, height_, static_cast<AVPixelFormat>(frame->format), width_, height_,
                AV_PIX_FMT_NV12, SWS_POINT, nullptr, nullptr, nullptr);
            if (impl_->scaler == nullptr) {
                error = "the decoder produced a format that cannot be converted";
                return false;
            }
            // The same coefficients on both sides, so sws only repacks the
            // planes; the conversion to RGB stays in convert_nv12.
            const int coefficients = sws_coefficients(impl_->matrix);
            const int full = impl_->matrix.high == 255 ? 1 : 0;
            sws_setColorspaceDetails(impl_->scaler, sws_getCoefficients(coefficients), full,
                                     sws_getCoefficients(coefficients), full, 0, 1 << 16,
                                     1 << 16);
        }
        uint8_t* destination[4] = {nv12.data(),
                                   nv12.data() + static_cast<size_t>(stride) * height_, nullptr,
                                   nullptr};
        int destination_stride[4] = {stride, stride, 0, 0};
        sws_scale(impl_->scaler, frame->data, frame->linesize, 0, height_, destination,
                  destination_stride);
        av_frame_unref(frame);

        uint8_t* target = out.data() + block * static_cast<size_t>(written);
        if (raw) {
            std::memcpy(target, nv12.data(), block);
        } else if (!convert_nv12(nv12.data(), stride, width_, height_, height_, table, target,
                                 error)) {
            return false;
        }
        ++written;
        ++impl_->next;
    }
    if (stride_out) *stride_out = stride;
    return true;
}

#endif

// One definition for both backends: the loop rides on `decode`, which is the only thing that knows
// how many frames the platform's decoder really produces.
bool Reader::count_frames(int64_t& out, std::string& error) {
    out = 0;
    if (impl_ == nullptr) {
        error = "the clip is not open";
        return false;
    }
    const int chunk = 8;
    std::vector<uint8_t> buffer;
    int stride = 0;
    int64_t next = 0;
    while (next <= frames_) {
        std::string why;
        if (!decode(next, chunk, buffer, true, &stride, why)) break;
        next += chunk;
    }
    // The tail is rarely a whole chunk; walk it one frame at a time.
    while (next <= frames_ + chunk) {
        std::vector<uint8_t> one;
        std::string why;
        if (!decode(next, 1, one, true, &stride, why)) break;
        next += 1;
    }
    out = next;
    error.clear();
    return out > 0;
}

}  // namespace video
