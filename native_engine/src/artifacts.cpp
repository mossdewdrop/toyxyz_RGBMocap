// numpy artifact I/O: .npy parsing plus a zip layer for .npz archives.
//
// The deflate decoder is a compact implementation of the format (stored, fixed and
// dynamic Huffman blocks) so reading `savez_compressed` members needs no library.
// Archives are written with stored members, which numpy reads as-is.
#include "artifacts.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace artifacts {
namespace {

// -- helpers -------------------------------------------------------------------

uint32_t crc32_table[256];
bool crc32_ready = false;

void prepare_crc32() {
    if (crc32_ready) return;
    for (uint32_t index = 0; index < 256; ++index) {
        uint32_t value = index;
        for (int bit = 0; bit < 8; ++bit)
            value = (value & 1) ? 0xEDB88320u ^ (value >> 1) : value >> 1;
        crc32_table[index] = value;
    }
    crc32_ready = true;
}

uint32_t crc32(const uint8_t* data, size_t size) {
    prepare_crc32();
    uint32_t value = 0xFFFFFFFFu;
    for (size_t index = 0; index < size; ++index)
        value = crc32_table[(value ^ data[index]) & 0xFF] ^ (value >> 8);
    return value ^ 0xFFFFFFFFu;
}

uint32_t read_u32(const uint8_t* data) {
    return static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8) |
           (static_cast<uint32_t>(data[2]) << 16) | (static_cast<uint32_t>(data[3]) << 24);
}

uint16_t read_u16(const uint8_t* data) {
    return static_cast<uint16_t>(data[0] | (data[1] << 8));
}

void put_u32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value >> 8));
    out.push_back(static_cast<uint8_t>(value >> 16));
    out.push_back(static_cast<uint8_t>(value >> 24));
}

void put_u16(std::vector<uint8_t>& out, uint16_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value >> 8));
}

bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot open " + path;
        return false;
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    if (size > 0 && !stream.read(reinterpret_cast<char*>(out.data()), size)) {
        error = "cannot read " + path;
        return false;
    }
    return true;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& data, std::string& error) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        error = "cannot create " + path;
        return false;
    }
    stream.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(data.size()));
    if (!stream) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

// -- inflate (RFC 1951) ---------------------------------------------------------

struct BitReader {
    const uint8_t* data;
    size_t size;
    size_t position = 0;
    uint32_t buffer = 0;
    int bits = 0;
    bool failed = false;

    BitReader(const uint8_t* bytes, size_t length) : data(bytes), size(length) {}

    int take(int count) {
        while (bits < count) {
            if (position >= size) {
                failed = true;
                return 0;
            }
            buffer |= static_cast<uint32_t>(data[position++]) << bits;
            bits += 8;
        }
        const int value = static_cast<int>(buffer & ((1u << count) - 1u));
        buffer >>= count;
        bits -= count;
        return value;
    }
};

struct Huffman {
    int16_t counts[16] = {0};
    int16_t symbols[288] = {0};
};

void build_huffman(Huffman& table, const uint8_t* lengths, int symbols) {
    for (int index = 0; index < 16; ++index) table.counts[index] = 0;
    for (int index = 0; index < symbols; ++index) table.counts[lengths[index]]++;
    int16_t offsets[16] = {0};
    offsets[1] = 0;
    for (int length = 1; length < 15; ++length)
        offsets[length + 1] = static_cast<int16_t>(offsets[length] + table.counts[length]);
    for (int symbol = 0; symbol < symbols; ++symbol)
        if (lengths[symbol]) table.symbols[offsets[lengths[symbol]]++] = static_cast<int16_t>(symbol);
}

int decode_symbol(BitReader& reader, const Huffman& table) {
    // Canonical Huffman: one bit at a time, most significant bit first.
    int code = 0, first = 0, index = 0;
    for (int length = 1; length < 16; ++length) {
        code |= reader.take(1);
        if (reader.failed) return -1;
        const int count = table.counts[length];
        if (code - count < first) return table.symbols[index + (code - first)];
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

const int kLengthBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                             31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const int kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                              2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const int kDistanceBase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                               33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                               1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const int kDistanceExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

bool inflate_block(BitReader& reader, const Huffman& lengths, const Huffman& distances,
                   std::vector<uint8_t>& out) {
    while (true) {
        const int symbol = decode_symbol(reader, lengths);
        if (symbol < 0) return false;
        if (symbol < 256) {
            out.push_back(static_cast<uint8_t>(symbol));
            continue;
        }
        if (symbol == 256) return true;
        const int length_index = symbol - 257;
        if (length_index >= 29) return false;
        const int length = kLengthBase[length_index] + reader.take(kLengthExtra[length_index]);
        const int distance_symbol = decode_symbol(reader, distances);
        if (distance_symbol < 0 || distance_symbol >= 30) return false;
        const int distance = kDistanceBase[distance_symbol] +
                             reader.take(kDistanceExtra[distance_symbol]);
        if (reader.failed || distance <= 0 || static_cast<size_t>(distance) > out.size())
            return false;
        const size_t begin = out.size() - static_cast<size_t>(distance);
        for (int index = 0; index < length; ++index) out.push_back(out[begin + index]);
    }
}

bool inflate_raw(const uint8_t* data, size_t size, std::vector<uint8_t>& out) {
    BitReader reader(data, size);
    bool final_block = false;
    while (!final_block) {
        final_block = reader.take(1) == 1;
        const int type = reader.take(2);
        if (reader.failed) return false;
        if (type == 0) {  // stored
            reader.bits = 0;
            reader.buffer = 0;
            if (reader.position + 4 > reader.size) return false;
            const int length = reader.data[reader.position] |
                               (reader.data[reader.position + 1] << 8);
            reader.position += 4;
            if (reader.position + length > reader.size) return false;
            out.insert(out.end(), data + reader.position, data + reader.position + length);
            reader.position += length;
            continue;
        }
        Huffman lengths, distances;
        if (type == 1) {  // fixed
            uint8_t literal[288];
            for (int index = 0; index < 144; ++index) literal[index] = 8;
            for (int index = 144; index < 256; ++index) literal[index] = 9;
            for (int index = 256; index < 280; ++index) literal[index] = 7;
            for (int index = 280; index < 288; ++index) literal[index] = 8;
            uint8_t distance_lengths[30];
            for (int index = 0; index < 30; ++index) distance_lengths[index] = 5;
            build_huffman(lengths, literal, 288);
            build_huffman(distances, distance_lengths, 30);
        } else if (type == 2) {  // dynamic
            const int literals = reader.take(5) + 257;
            const int distance_count = reader.take(5) + 1;
            const int code_count = reader.take(4) + 4;
            static const int order[19] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                                          11, 4,  12, 3, 13, 2, 14, 1, 15};
            uint8_t code_lengths[19] = {0};
            for (int index = 0; index < code_count; ++index)
                code_lengths[order[index]] = static_cast<uint8_t>(reader.take(3));
            Huffman codes;
            build_huffman(codes, code_lengths, 19);
            uint8_t lengths_all[288 + 30] = {0};
            int index = 0;
            while (index < literals + distance_count) {
                const int symbol = decode_symbol(reader, codes);
                if (symbol < 0) return false;
                if (symbol < 16) {
                    lengths_all[index++] = static_cast<uint8_t>(symbol);
                } else if (symbol == 16) {
                    if (index == 0) return false;
                    const int repeat = 3 + reader.take(2);
                    const uint8_t previous = lengths_all[index - 1];
                    for (int count = 0; count < repeat && index < literals + distance_count;
                         ++count)
                        lengths_all[index++] = previous;
                } else if (symbol == 17) {
                    const int repeat = 3 + reader.take(3);
                    index += repeat;
                } else {
                    const int repeat = 11 + reader.take(7);
                    index += repeat;
                }
                if (reader.failed) return false;
            }
            if (index > literals + distance_count) return false;
            build_huffman(lengths, lengths_all, literals);
            build_huffman(distances, lengths_all + literals, distance_count);
        } else {
            return false;
        }
        if (!inflate_block(reader, lengths, distances, out)) return false;
    }
    return true;
}

// -- npy -----------------------------------------------------------------------

const char kNpyMagic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};

bool parse_descr(const std::string& header, Dtype& dtype, size_t& item_size) {
    const size_t position = header.find("'descr'");
    if (position == std::string::npos) return false;
    const size_t colon = header.find('\'', header.find(':', position) + 1);
    if (colon == std::string::npos || colon + 2 >= header.size()) return false;
    const size_t end = header.find('\'', colon + 2);
    if (end == std::string::npos) return false;
    const std::string descr = header.substr(colon + 1, end - colon - 1);
    if (descr == "<f4" || descr == "|f4") { dtype = Dtype::F32; item_size = 4; }
    else if (descr == "<f8") { dtype = Dtype::F64; item_size = 8; }
    else if (descr == "<i8") { dtype = Dtype::I64; item_size = 8; }
    else if (descr == "<i4") { dtype = Dtype::I32; item_size = 4; }
    else if (descr == "<i2") { dtype = Dtype::I16; item_size = 2; }
    else if (descr == "|u1" || descr == "<u1") { dtype = Dtype::U8; item_size = 1; }
    else if (descr == "<u4" || descr == "|u4") { dtype = Dtype::U32; item_size = 4; }
    else if (descr == "|b1" || descr == "<b1") { dtype = Dtype::Bool; item_size = 1; }
    else if (descr.size() > 2 && (descr[0] == '<' || descr[0] == '|') && descr[1] == 'U') {
        dtype = Dtype::Text;
        item_size = static_cast<size_t>(std::stoul(descr.substr(2))) * 4;
    }
    else return false;
    return true;
}

bool parse_shape(const std::string& header, std::vector<int64_t>& shape) {
    const size_t position = header.find("'shape'");
    if (position == std::string::npos) return false;
    size_t cursor = header.find('(', position);
    if (cursor == std::string::npos) return false;
    const size_t end = header.find(')', cursor);
    if (end == std::string::npos) return false;
    shape.clear();
    std::string current;
    for (size_t index = cursor + 1; index < end; ++index) {
        const char character = header[index];
        if (character == ',' || character == ' ') {
            if (!current.empty()) {
                shape.push_back(std::stoll(current));
                current.clear();
            }
            continue;
        }
        if (character >= '0' && character <= '9') current.push_back(character);
    }
    if (!current.empty()) shape.push_back(std::stoll(current));
    return true;
}

bool parse_npy(const std::string& name, const uint8_t* data, size_t size, Array& array,
               std::string& error) {
    if (size < 10 || std::memcmp(data, kNpyMagic, 6) != 0) {
        error = "not an npy payload";
        return false;
    }
    const int major = data[6];
    size_t header_length = 0;
    size_t header_offset = 0;
    if (major == 1) {
        header_length = read_u16(data + 8);
        header_offset = 10;
    } else {
        if (size < 12) {
            error = "truncated npy header";
            return false;
        }
        header_length = read_u32(data + 8);
        header_offset = 12;
    }
    if (header_offset + header_length > size) {
        error = "npy header exceeds payload";
        return false;
    }
    const std::string header(reinterpret_cast<const char*>(data + header_offset), header_length);
    const bool fortran = header.find("'fortran_order': True") != std::string::npos;
    size_t item_size = 0;
    if (!parse_descr(header, array.dtype, item_size) || !parse_shape(header, array.shape)) {
        error = "unsupported npy descriptor";
        return false;
    }
    array.name = name;
    array.itemsize = item_size;
    const size_t payload = size - header_offset - header_length;
    const size_t expected = array.size_bytes();
    if (payload != expected) {
        error = "npy payload size mismatch";
        return false;
    }
    array.bytes.assign(data + header_offset + header_length, data + size);
    if (fortran && array.shape.size() > 1) {
        // Reorder into C layout: the first axis varies fastest on disk.
        std::vector<int64_t> strides(array.shape.size(), 1);
        for (size_t axis = 1; axis < array.shape.size(); ++axis)
            strides[axis] = strides[axis - 1] * array.shape[axis - 1];
        std::vector<uint8_t> reordered(array.bytes.size());
        std::vector<int64_t> index(array.shape.size(), 0);
        const int64_t total = array.count();
        for (int64_t flat = 0; flat < total; ++flat) {
            int64_t source = 0;
            for (size_t axis = 0; axis < array.shape.size(); ++axis)
                source += index[axis] * strides[axis];
            std::memcpy(&reordered[static_cast<size_t>(flat) * array.itemsize],
                        &array.bytes[static_cast<size_t>(source) * array.itemsize],
                        array.itemsize);
            for (size_t axis = array.shape.size(); axis-- > 0;) {
                if (++index[axis] < array.shape[axis]) break;
                index[axis] = 0;
            }
        }
        array.bytes = std::move(reordered);
    }
    return true;
}

std::vector<uint8_t> build_npy(const Array& array) {
    std::ostringstream header;
    header << "{'descr': '";
    switch (array.dtype) {
        case Dtype::F32: header << "<f4"; break;
        case Dtype::F64: header << "<f8"; break;
        case Dtype::I64: header << "<i8"; break;
        case Dtype::I32: header << "<i4"; break;
        case Dtype::I16: header << "<i2"; break;
        case Dtype::U8: header << "|u1"; break;
        case Dtype::U32: header << "<u4"; break;
        case Dtype::Bool: header << "|b1"; break;
        case Dtype::Text: header << "<U" << (array.itemsize / 4); break;
        default: header << "<f4"; break;
    }
    header << "', 'fortran_order': False, 'shape': (";
    for (size_t index = 0; index < array.shape.size(); ++index) {
        if (index) header << ", ";
        header << array.shape[index];
    }
    if (array.shape.size() == 1) header << ",";
    header << "), }";
    std::string text = header.str();
    // The data starts on a 64-byte boundary, as numpy writes it.
    const size_t total = 10 + text.size() + 1;
    const size_t padding = (64 - (total % 64)) % 64;
    text.append(padding, ' ');
    text.push_back('\n');

    std::vector<uint8_t> out;
    out.insert(out.end(), kNpyMagic, kNpyMagic + 6);
    out.push_back(1);
    out.push_back(0);
    put_u16(out, static_cast<uint16_t>(text.size()));
    out.insert(out.end(), text.begin(), text.end());
    out.insert(out.end(), array.bytes.begin(), array.bytes.end());
    return out;
}

// -- zip -----------------------------------------------------------------------

struct ZipEntry {
    std::string name;
    uint16_t method = 0;
    uint32_t compressed_size = 0;
    uint32_t uncompressed_size = 0;
    uint32_t local_offset = 0;
};

bool read_archive(const std::vector<uint8_t>& data, std::vector<ZipEntry>& entries,
                  std::string& error) {
    if (data.size() < 22) {
        error = "file too small for a zip archive";
        return false;
    }
    size_t eocd = std::string::npos;
    const size_t limit = data.size() > 66000 ? data.size() - 66000 : 0;
    for (size_t position = data.size() - 22 + 1; position-- > limit;) {
        if (read_u32(data.data() + position) == 0x06054b50u) {
            eocd = position;
            break;
        }
        if (position == 0) break;
    }
    if (eocd == std::string::npos) {
        error = "zip end-of-directory not found";
        return false;
    }
    const uint16_t count = read_u16(data.data() + eocd + 10);
    uint32_t offset = read_u32(data.data() + eocd + 16);
    for (uint16_t index = 0; index < count; ++index) {
        if (offset + 46 > data.size() || read_u32(data.data() + offset) != 0x02014b50u) {
            error = "corrupt zip central directory";
            return false;
        }
        ZipEntry entry;
        entry.method = read_u16(data.data() + offset + 10);
        entry.compressed_size = read_u32(data.data() + offset + 20);
        entry.uncompressed_size = read_u32(data.data() + offset + 24);
        const uint16_t name_length = read_u16(data.data() + offset + 28);
        const uint16_t extra_length = read_u16(data.data() + offset + 30);
        const uint16_t comment_length = read_u16(data.data() + offset + 32);
        entry.local_offset = read_u32(data.data() + offset + 42);
        if (offset + 46 + name_length > data.size()) {
            error = "corrupt zip member name";
            return false;
        }
        entry.name.assign(reinterpret_cast<const char*>(data.data() + offset + 46), name_length);
        entries.push_back(std::move(entry));
        offset += 46u + name_length + extra_length + comment_length;
    }
    return true;
}

bool extract_member(const std::vector<uint8_t>& data, const ZipEntry& entry,
                    std::vector<uint8_t>& out, std::string& error) {
    const size_t header = entry.local_offset;
    if (header + 30 > data.size() || read_u32(data.data() + header) != 0x04034b50u) {
        error = "corrupt zip local header for " + entry.name;
        return false;
    }
    const uint16_t name_length = read_u16(data.data() + header + 26);
    const uint16_t extra_length = read_u16(data.data() + header + 28);
    const size_t start = header + 30 + name_length + extra_length;
    if (start + entry.compressed_size > data.size()) {
        error = "zip member exceeds file: " + entry.name;
        return false;
    }
    const uint8_t* payload = data.data() + start;
    if (entry.method == 0) {
        out.assign(payload, payload + entry.compressed_size);
        return true;
    }
    if (entry.method == 8) {
        // Zip members hold raw deflate; a zlib stream (header plus checksum) is
        // only accepted as a fallback so hand-made archives still load.
        out.clear();
        out.reserve(entry.uncompressed_size);
        if (!inflate_raw(payload, entry.compressed_size, out)) {
            const bool zlib = entry.compressed_size > 6 && (payload[0] & 0x0F) == 8;
            out.clear();
            if (!zlib || !inflate_raw(payload + 2, entry.compressed_size - 6, out)) {
                error = "cannot inflate " + entry.name;
                return false;
            }
        }
        if (out.size() != entry.uncompressed_size) {
            error = "inflated size mismatch for " + entry.name;
            return false;
        }
        return true;
    }
    error = "unsupported zip compression method " + std::to_string(entry.method) +
            " for " + entry.name;
    return false;
}

bool ends_with(const std::string& text, const char* suffix) {
    const size_t length = std::strlen(suffix);
    return text.size() >= length && text.compare(text.size() - length, length, suffix) == 0;
}

}  // namespace

// -- public API ----------------------------------------------------------------

const char* dtype_name(Dtype dtype) {
    switch (dtype) {
        case Dtype::F32: return "float32";
        case Dtype::F64: return "float64";
        case Dtype::I64: return "int64";
        case Dtype::I32: return "int32";
        case Dtype::I16: return "int16";
        case Dtype::U8: return "uint8";
        case Dtype::U32: return "uint32";
        case Dtype::Bool: return "bool";
        case Dtype::Text: return "str";
        default: return "unknown";
    }
}

size_t dtype_size(Dtype dtype) {
    switch (dtype) {
        case Dtype::F32: return 4;
        case Dtype::F64: return 8;
        case Dtype::I64: return 8;
        case Dtype::I32: return 4;
        case Dtype::I16: return 2;
        case Dtype::U8: return 1;
        case Dtype::U32: return 4;
        case Dtype::Bool: return 1;
        case Dtype::Text: return 4;  // one UTF-32 code point
        default: return 0;
    }
}

Array Array::make_f32(std::string name, std::vector<int64_t> shape) {
    Array array;
    array.name = std::move(name);
    array.dtype = Dtype::F32;
    array.shape = std::move(shape);
    array.bytes.assign(array.size_bytes(), 0);
    return array;
}

Array Array::make_f64(std::string name, std::vector<int64_t> shape) {
    Array array = make_f32(std::move(name), std::move(shape));
    array.dtype = Dtype::F64;
    array.bytes.assign(array.size_bytes(), 0);
    return array;
}

Array Array::make_i64(std::string name, std::vector<int64_t> shape) {
    Array array = make_f32(std::move(name), std::move(shape));
    array.dtype = Dtype::I64;
    array.bytes.assign(array.size_bytes(), 0);
    return array;
}

Array Array::make_bool(std::string name, std::vector<int64_t> shape) {
    Array array = make_f32(std::move(name), std::move(shape));
    array.dtype = Dtype::Bool;
    array.bytes.assign(array.size_bytes(), 0);
    return array;
}

Array Array::make_u8(std::string name, std::vector<int64_t> shape) {
    Array array = make_f32(std::move(name), std::move(shape));
    array.dtype = Dtype::U8;
    array.bytes.assign(array.size_bytes(), 0);
    return array;
}

std::string Array::text() const {
    // UTF-32 little-endian code points to UTF-8, stopping at the terminator.
    std::string out;
    for (size_t offset = 0; offset + 4 <= bytes.size(); offset += 4) {
        const uint32_t code = static_cast<uint32_t>(bytes[offset]) |
                              (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
                              (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
                              (static_cast<uint32_t>(bytes[offset + 3]) << 24);
        if (code == 0) break;
        if (code < 0x80) {
            out.push_back(static_cast<char>(code));
        } else if (code < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else if (code < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (code >> 18)));
            out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
    }
    return out;
}

Array Array::make_text(std::string name, const std::string& value) {
    // Decode UTF-8 into the UTF-32 layout numpy uses for `<U<n>` members.
    std::vector<uint32_t> code_points;
    for (size_t index = 0; index < value.size();) {
        const unsigned char lead = static_cast<unsigned char>(value[index]);
        uint32_t code = lead;
        size_t extra = 0;
        if (lead >= 0xF0) { code = lead & 0x07u; extra = 3; }
        else if (lead >= 0xE0) { code = lead & 0x0Fu; extra = 2; }
        else if (lead >= 0xC0) { code = lead & 0x1Fu; extra = 1; }
        ++index;
        for (size_t step = 0; step < extra && index < value.size(); ++step, ++index)
            code = (code << 6) | (static_cast<unsigned char>(value[index]) & 0x3Fu);
        code_points.push_back(code);
    }
    Array array;
    array.name = std::move(name);
    array.dtype = Dtype::Text;
    array.shape = {};
    array.itemsize = code_points.size() * 4;
    array.bytes.resize(array.itemsize);
    for (size_t index = 0; index < code_points.size(); ++index) {
        array.bytes[index * 4 + 0] = static_cast<uint8_t>(code_points[index]);
        array.bytes[index * 4 + 1] = static_cast<uint8_t>(code_points[index] >> 8);
        array.bytes[index * 4 + 2] = static_cast<uint8_t>(code_points[index] >> 16);
        array.bytes[index * 4 + 3] = static_cast<uint8_t>(code_points[index] >> 24);
    }
    return array;
}

const Array* Archive::find(const std::string& name) const {
    for (const Array& array : arrays)
        if (array.name == name) return &array;
    return nullptr;
}

Array* Archive::find(const std::string& name) {
    for (Array& array : arrays)
        if (array.name == name) return &array;
    return nullptr;
}

bool load_npz(const std::string& path, Archive& archive, std::string& error) {
    std::vector<uint8_t> data;
    if (!read_file(path, data, error)) return false;
    std::vector<ZipEntry> entries;
    if (!read_archive(data, entries, error)) return false;
    archive.arrays.clear();
    archive.skipped = 0;
    for (const ZipEntry& entry : entries) {
        if (!ends_with(entry.name, ".npy")) continue;
        std::vector<uint8_t> payload;
        if (!extract_member(data, entry, payload, error)) return false;
        Array array;
        std::string name = entry.name;
        if (ends_with(name, ".npy")) name.resize(name.size() - 4);
        if (!parse_npy(name, payload.data(), payload.size(), array, error)) {
            // Members in a format this reader does not model (byte strings) are
            // skipped; the stage code only asks for the arrays it names.
            if (error.rfind("unsupported", 0) == 0) {
                ++archive.skipped;
                continue;
            }
            error = entry.name + ": " + error;
            return false;
        }
        archive.arrays.push_back(std::move(array));
    }
    return true;
}

bool load_npy(const std::string& path, std::vector<Array>& arrays, std::string& error) {
    std::vector<uint8_t> data;
    if (!read_file(path, data, error)) return false;
    Array array;
    if (!parse_npy("", data.data(), data.size(), array, error)) return false;
    arrays.clear();
    arrays.push_back(std::move(array));
    return true;
}

bool load_any(const std::string& path, Archive& archive, std::string& error) {
    if (ends_with(path, ".npy")) {
        std::vector<Array> arrays;
        if (!load_npy(path, arrays, error)) return false;
        archive.arrays = std::move(arrays);
        return true;
    }
    return load_npz(path, archive, error);
}

bool save_npz(const std::string& path, const Archive& archive, std::string& error) {
    std::vector<ZipMember> members;
    members.reserve(archive.arrays.size());
    for (const Array& array : archive.arrays) {
        ZipMember member;
        member.name = array.name + ".npy";
        member.bytes = build_npy(array);
        members.push_back(std::move(member));
    }
    return save_zip(path, members, error);
}

bool save_zip(const std::string& path, const std::vector<ZipMember>& members, std::string& error) {
    std::vector<uint8_t> out;
    struct Written {
        std::string name;
        uint32_t crc;
        uint32_t size;
        uint32_t offset;
    };
    std::vector<Written> written;
    for (const ZipMember& member : members) {
        Written entry{member.name, crc32(member.bytes.data(), member.bytes.size()),
                      static_cast<uint32_t>(member.bytes.size()),
                      static_cast<uint32_t>(out.size())};
        put_u32(out, 0x04034b50u);
        put_u16(out, 20);
        put_u16(out, 0);
        put_u16(out, 0);  // stored
        put_u16(out, 0);
        put_u16(out, 0);
        put_u32(out, entry.crc);
        put_u32(out, entry.size);
        put_u32(out, entry.size);
        put_u16(out, static_cast<uint16_t>(entry.name.size()));
        put_u16(out, 0);
        out.insert(out.end(), entry.name.begin(), entry.name.end());
        out.insert(out.end(), member.bytes.begin(), member.bytes.end());
        written.push_back(std::move(entry));
    }
    const uint32_t directory_offset = static_cast<uint32_t>(out.size());
    for (const Written& entry : written) {
        put_u32(out, 0x02014b50u);
        put_u16(out, 20);
        put_u16(out, 20);
        put_u16(out, 0);
        put_u16(out, 0);  // stored
        put_u16(out, 0);
        put_u16(out, 0);
        put_u32(out, entry.crc);
        put_u32(out, entry.size);
        put_u32(out, entry.size);
        put_u16(out, static_cast<uint16_t>(entry.name.size()));
        put_u16(out, 0);
        put_u16(out, 0);
        put_u16(out, 0);
        put_u16(out, 0);
        put_u32(out, 0);
        put_u32(out, entry.offset);
        out.insert(out.end(), entry.name.begin(), entry.name.end());
    }
    const uint32_t directory_size = static_cast<uint32_t>(out.size()) - directory_offset;
    put_u32(out, 0x06054b50u);
    put_u16(out, 0);
    put_u16(out, 0);
    put_u16(out, static_cast<uint16_t>(written.size()));
    put_u16(out, static_cast<uint16_t>(written.size()));
    put_u32(out, directory_size);
    put_u32(out, directory_offset);
    put_u16(out, 0);
    return write_file(path, out, error);
}

bool save_npy(const std::string& path, const Array& array, std::string& error) {
    return write_file(path, build_npy(array), error);
}

bool save_zip_files(const std::string& path, const std::vector<ZipFileMember>& members,
                    std::string& error) {
    // Streamed rather than assembled in memory: a Blender bundle carries the source
    // clip and one baked surface cache per person, which is far more than a job
    // should ever hold at once.
    struct Written {
        std::string name;
        uint32_t crc = 0;
        uint32_t size = 0;
        uint32_t offset = 0;
    };
    std::vector<Written> written;
    const std::string temporary = path + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        error = "cannot write " + temporary;
        return false;
    }
    std::vector<char> buffer(4 * 1024 * 1024);
    uint64_t offset = 0;
    const auto emit = [&out, &offset](const void* data, size_t size) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        offset += size;
    };
    const auto put16 = [&emit](uint16_t value) {
        uint8_t bytes[2] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8)};
        emit(bytes, sizeof(bytes));
    };
    const auto put32 = [&emit](uint32_t value) {
        uint8_t bytes[4] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8),
                            static_cast<uint8_t>(value >> 16),
                            static_cast<uint8_t>(value >> 24)};
        emit(bytes, sizeof(bytes));
    };
    for (const ZipFileMember& member : members) {
        std::ifstream input(member.path, std::ios::binary);
        if (!input) {
            error = "cannot read " + member.path;
            return false;
        }
        // One pass for the checksum and the length the header needs, one to copy.
        uint32_t crc = 0xFFFFFFFFu;
        uint64_t size = 0;
        prepare_crc32();
        while (input) {
            input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const std::streamsize got = input.gcount();
            if (got <= 0) break;
            for (std::streamsize index = 0; index < got; ++index)
                crc = crc32_table[(crc ^ static_cast<uint8_t>(buffer[static_cast<size_t>(index)])) &
                                  0xFF] ^
                      (crc >> 8);
            size += static_cast<uint64_t>(got);
        }
        Written entry;
        entry.name = member.name;
        entry.crc = crc ^ 0xFFFFFFFFu;
        entry.size = static_cast<uint32_t>(size);
        entry.offset = static_cast<uint32_t>(offset);
        put32(0x04034b50u);
        put16(20);
        put16(0);
        put16(0);  // stored
        put16(0);
        put16(0);
        put32(entry.crc);
        put32(entry.size);
        put32(entry.size);
        put16(static_cast<uint16_t>(entry.name.size()));
        put16(0);
        emit(entry.name.data(), entry.name.size());
        input.clear();
        input.seekg(0, std::ios::beg);
        while (input) {
            input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const std::streamsize got = input.gcount();
            if (got <= 0) break;
            emit(buffer.data(), static_cast<size_t>(got));
        }
        written.push_back(std::move(entry));
    }
    const uint32_t directory_offset = static_cast<uint32_t>(offset);
    for (const Written& entry : written) {
        put32(0x02014b50u);
        put16(20);
        put16(20);
        put16(0);
        put16(0);  // stored
        put16(0);
        put16(0);
        put32(entry.crc);
        put32(entry.size);
        put32(entry.size);
        put16(static_cast<uint16_t>(entry.name.size()));
        put16(0);
        put16(0);
        put16(0);
        put16(0);
        put32(0);
        put32(entry.offset);
        emit(entry.name.data(), entry.name.size());
    }
    const uint32_t directory_size = static_cast<uint32_t>(offset) - directory_offset;
    put32(0x06054b50u);
    put16(0);
    put16(0);
    put16(static_cast<uint16_t>(written.size()));
    put16(static_cast<uint16_t>(written.size()));
    put32(directory_size);
    put32(directory_offset);
    put16(0);
    out.flush();
    const bool good = out.good();
    out.close();
    if (!good) {
        error = "cannot finish " + temporary;
        return false;
    }
    std::error_code code;
    std::filesystem::remove(path, code);
    std::filesystem::rename(temporary, path, code);
    if (code) {
        error = "cannot replace " + path;
        return false;
    }
    return true;
}

}  // namespace artifacts
