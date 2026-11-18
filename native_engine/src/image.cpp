#include "image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace image {
namespace {

constexpr int kCoefficientBits = 11;
constexpr int kCoefficientScale = 1 << kCoefficientBits;
constexpr int kRound = 1 << (2 * kCoefficientBits - 1);

// Destination-to-source mapping used by cv2.INTER_LINEAR: pixel centres, with
// the taps pinned to the border instead of being extrapolated.
struct Taps {
    int first;
    int second;
    int alpha;  // weight of `first`, in 1/2048 units
};

Taps linear_taps(int index, int source_size, int target_size) {
    const float scale = static_cast<float>(source_size) / static_cast<float>(target_size);
    float coordinate = static_cast<float>((index + 0.5) * scale - 0.5);
    int whole = static_cast<int>(std::floor(coordinate));
    float fraction = coordinate - whole;
    if (whole < 0) {
        whole = 0;
        fraction = 0.0f;
    }
    if (whole >= source_size - 1) {
        whole = source_size - 1;
        fraction = 0.0f;
    }
    Taps taps;
    taps.first = whole;
    taps.second = std::min(whole + 1, source_size - 1);
    taps.alpha = static_cast<int>(std::lround(fraction * kCoefficientScale));
    return taps;
}

uint32_t crc32(const uint8_t* data, size_t size, uint32_t crc = 0xFFFFFFFFu) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t index = 0; index < 256; ++index) {
            uint32_t value = index;
            for (int bit = 0; bit < 8; ++bit)
                value = (value & 1u) ? 0xEDB88320u ^ (value >> 1) : value >> 1;
            table[index] = value;
        }
        ready = true;
    }
    for (size_t index = 0; index < size; ++index)
        crc = table[(crc ^ data[index]) & 0xFFu] ^ (crc >> 8);
    return crc;
}

uint32_t adler32(const uint8_t* data, size_t size) {
    uint32_t first = 1, second = 0;
    for (size_t index = 0; index < size; ++index) {
        first = (first + data[index]) % 65521u;
        second = (second + first) % 65521u;
    }
    return (second << 16) | first;
}

void write_big_endian(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value >> 24));
    out.push_back(static_cast<uint8_t>(value >> 16));
    out.push_back(static_cast<uint8_t>(value >> 8));
    out.push_back(static_cast<uint8_t>(value));
}

void write_chunk(std::vector<uint8_t>& out, const char* kind, const std::vector<uint8_t>& data) {
    write_big_endian(out, static_cast<uint32_t>(data.size()));
    std::vector<uint8_t> body;
    body.reserve(data.size() + 4);
    for (int index = 0; index < 4; ++index) body.push_back(static_cast<uint8_t>(kind[index]));
    body.insert(body.end(), data.begin(), data.end());
    out.insert(out.end(), body.begin(), body.end());
    write_big_endian(out, crc32(body.data(), body.size()) ^ 0xFFFFFFFFu);
}

}  // namespace

bool write_png(const std::string& path, const uint8_t* rgb, int width, int height,
               std::string& error) {
    if (width <= 0 || height <= 0) {
        error = "invalid image size";
        return false;
    }
    // Scanlines are prefixed with a filter byte; filter 0 keeps rows verbatim.
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(height) * (1 + static_cast<size_t>(width) * 3));
    for (int row = 0; row < height; ++row) {
        raw.push_back(0);
        const uint8_t* line = rgb + static_cast<size_t>(row) * width * 3;
        raw.insert(raw.end(), line, line + static_cast<size_t>(width) * 3);
    }
    // zlib stream made of stored blocks: 78 01, then 5-byte headers per 65535.
    std::vector<uint8_t> stream{0x78, 0x01};
    size_t offset = 0;
    while (offset < raw.size()) {
        const size_t block = std::min<size_t>(65535, raw.size() - offset);
        const bool last = offset + block >= raw.size();
        stream.push_back(last ? 0x01 : 0x00);
        stream.push_back(static_cast<uint8_t>(block & 0xFF));
        stream.push_back(static_cast<uint8_t>(block >> 8));
        stream.push_back(static_cast<uint8_t>(~block & 0xFF));
        stream.push_back(static_cast<uint8_t>((~block >> 8) & 0xFF));
        stream.insert(stream.end(), raw.begin() + static_cast<long>(offset),
                      raw.begin() + static_cast<long>(offset + block));
        offset += block;
    }
    const uint32_t checksum = adler32(raw.data(), raw.size());
    write_big_endian(stream, checksum);

    std::vector<uint8_t> file{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> header;
    write_big_endian(header, static_cast<uint32_t>(width));
    write_big_endian(header, static_cast<uint32_t>(height));
    header.push_back(8);  // bit depth
    header.push_back(2);  // truecolour
    header.push_back(0);  // deflate
    header.push_back(0);  // adaptive filtering
    header.push_back(0);  // no interlace
    write_chunk(file, "IHDR", header);
    write_chunk(file, "IDAT", stream);
    write_chunk(file, "IEND", {});

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        error = "cannot write " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    if (!out.good()) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

void resize_bilinear(const uint8_t* source, int source_width, int source_height, uint8_t* target,
                     int target_width, int target_height, int channels) {
    if (source_width == target_width && source_height == target_height) {
        std::memcpy(target, source, static_cast<size_t>(source_width) * source_height * channels);
        return;
    }
    // Horizontal pass into an integer buffer, then the vertical pass with the
    // same fixed-point weights, which is how OpenCV keeps 8-bit rounding stable.
    std::vector<int> rows(static_cast<size_t>(source_height) * target_width * channels);
    std::vector<Taps> horizontal(static_cast<size_t>(target_width));
    for (int x = 0; x < target_width; ++x)
        horizontal[x] = linear_taps(x, source_width, target_width);
    for (int y = 0; y < source_height; ++y) {
        const uint8_t* line = source + static_cast<size_t>(y) * source_width * channels;
        int* out = rows.data() + static_cast<size_t>(y) * target_width * channels;
        for (int x = 0; x < target_width; ++x) {
            const Taps& taps = horizontal[x];
            const uint8_t* first = line + static_cast<size_t>(taps.first) * channels;
            const uint8_t* second = line + static_cast<size_t>(taps.second) * channels;
            for (int channel = 0; channel < channels; ++channel) {
                // `alpha` weights the *second* tap, which is how OpenCV stores
                // the fractional part of the source coordinate.
                *out++ = first[channel] * (kCoefficientScale - taps.alpha) +
                         second[channel] * taps.alpha;
            }
        }
    }
    std::vector<Taps> vertical(static_cast<size_t>(target_height));
    for (int y = 0; y < target_height; ++y)
        vertical[y] = linear_taps(y, source_height, target_height);
    for (int y = 0; y < target_height; ++y) {
        const Taps& taps = vertical[y];
        const int* first = rows.data() + static_cast<size_t>(taps.first) * target_width * channels;
        const int* second = rows.data() + static_cast<size_t>(taps.second) * target_width * channels;
        uint8_t* out = target + static_cast<size_t>(y) * target_width * channels;
        for (int index = 0; index < target_width * channels; ++index) {
            const int value = (first[index] * (kCoefficientScale - taps.alpha) +
                               second[index] * taps.alpha + kRound) >>
                              (2 * kCoefficientBits);
            *out++ = static_cast<uint8_t>(std::min(255, std::max(0, value)));
        }
    }
}

namespace {

// PIL's bicubic kernel with a = -0.5.
double bicubic_filter(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

struct Coefficients {
    int first = 0;
    std::vector<float> weights;
};

// PIL widens the kernel support by the reduction factor and renormalises, which
// is why its bicubic downscale does not alias the way a plain 4-tap would.
std::vector<Coefficients> bicubic_coefficients(int source_size, int target_size) {
    std::vector<Coefficients> table(static_cast<size_t>(target_size));
    const double scale = static_cast<double>(source_size) / target_size;
    const double filterscale = std::max(1.0, scale);
    const double support = 2.0 * filterscale;
    for (int index = 0; index < target_size; ++index) {
        const double centre = (index + 0.5) * scale;
        int first = static_cast<int>(std::floor(centre - support + 0.5));
        if (first < 0) first = 0;
        int last = static_cast<int>(std::floor(centre + support + 0.5));
        if (last > source_size) last = source_size;
        Coefficients& entry = table[static_cast<size_t>(index)];
        entry.first = first;
        entry.weights.assign(static_cast<size_t>(std::max(0, last - first)), 0.0f);
        double total = 0.0;
        for (size_t offset = 0; offset < entry.weights.size(); ++offset) {
            const double position =
                (static_cast<double>(first) + static_cast<double>(offset) - centre + 0.5) /
                filterscale;
            const double weight = bicubic_filter(position);
            entry.weights[offset] = static_cast<float>(weight);
            total += weight;
        }
        if (total != 0.0)
            for (float& weight : entry.weights) weight = static_cast<float>(weight / total);
    }
    return table;
}

}  // namespace

void resize_bicubic(const uint8_t* source, int source_width, int source_height, uint8_t* target,
                    int target_width, int target_height, int channels) {
    if (source_width == target_width && source_height == target_height) {
        std::memcpy(target, source, static_cast<size_t>(source_width) * source_height * channels);
        return;
    }
    const std::vector<Coefficients> horizontal = bicubic_coefficients(source_width, target_width);
    const std::vector<Coefficients> vertical = bicubic_coefficients(source_height, target_height);
    std::vector<float> rows(static_cast<size_t>(source_height) * target_width * channels, 0.0f);
    for (int y = 0; y < source_height; ++y) {
        const uint8_t* line = source + static_cast<size_t>(y) * source_width * channels;
        float* out = rows.data() + static_cast<size_t>(y) * target_width * channels;
        for (int x = 0; x < target_width; ++x) {
            const Coefficients& taps = horizontal[static_cast<size_t>(x)];
            for (size_t offset = 0; offset < taps.weights.size(); ++offset) {
                const uint8_t* pixel =
                    line + static_cast<size_t>(taps.first + static_cast<int>(offset)) * channels;
                const float weight = taps.weights[offset];
                for (int channel = 0; channel < channels; ++channel)
                    out[channel] += pixel[channel] * weight;
            }
            out += channels;
        }
    }
    const auto pack = [](float value) {
        return static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(value))));
    };
    for (int y = 0; y < target_height; ++y) {
        const Coefficients& taps = vertical[static_cast<size_t>(y)];
        uint8_t* out = target + static_cast<size_t>(y) * target_width * channels;
        for (int x = 0; x < target_width * channels; ++x) {
            float value = 0.0f;
            for (size_t offset = 0; offset < taps.weights.size(); ++offset)
                value += rows[(static_cast<size_t>(taps.first + static_cast<int>(offset)) *
                               target_width * channels) +
                              static_cast<size_t>(x)] *
                         taps.weights[offset];
            *out++ = pack(value);
        }
    }
}

Rect clip_rect(float x1, float y1, float x2, float y2, int image_width, int image_height) {    int left = static_cast<int>(x1);
    int top = static_cast<int>(y1);
    int right = static_cast<int>(x2);
    int bottom = static_cast<int>(y2);
    left = std::max(0, left);
    top = std::max(0, top);
    right = std::min(image_width, std::max(left + 1, right));
    bottom = std::min(image_height, std::max(top + 1, bottom));
    Rect rect;
    rect.x = left;
    rect.y = top;
    rect.width = right - left;
    rect.height = bottom - top;
    return rect;
}

void copy_rect(const uint8_t* source, int image_width, int image_height, int channels,
               const Rect& rect, uint8_t* target) {
    (void)image_height;
    const size_t row_bytes = static_cast<size_t>(rect.width) * channels;
    for (int row = 0; row < rect.height; ++row) {
        const uint8_t* line =
            source + (static_cast<size_t>(rect.y + row) * image_width + rect.x) * channels;
        std::memcpy(target + static_cast<size_t>(row) * row_bytes, line, row_bytes);
    }
}

}  // namespace image
