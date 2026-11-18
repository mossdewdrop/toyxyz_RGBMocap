// Reading and writing the project's numpy artifacts from C++.
//
// Every stage exchanges `.npz` archives (a zip of `.npy` members) and a few plain
// `.npy` files. Keeping that format means the C++ pipeline can be diffed against
// the Python one file by file, so this reader accepts both stored and deflated
// members and the writer emits stored members that numpy reads directly.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace artifacts {

enum class Dtype { F32, F64, I64, I32, I16, U8, U32, Bool, Text, Unknown };

const char* dtype_name(Dtype dtype);
size_t dtype_size(Dtype dtype);

struct Array {
    std::string name;               // member name inside an archive
    Dtype dtype = Dtype::Unknown;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;     // row-major, little-endian, exactly numel * itemsize
    size_t itemsize = 0;            // bytes per element; 0 means "from the dtype"

    int64_t count() const {
        int64_t total = 1;
        for (const int64_t dimension : shape) total *= dimension;
        return total;
    }
    size_t size_bytes() const {
        return static_cast<size_t>(count()) * (itemsize ? itemsize : dtype_size(dtype));
    }
    // Unicode members (numpy `<U<n>`) hold UTF-32 and expose their text here.
    std::string text() const;
    const float* f32() const { return reinterpret_cast<const float*>(bytes.data()); }
    float* f32() { return reinterpret_cast<float*>(bytes.data()); }
    const double* f64() const { return reinterpret_cast<const double*>(bytes.data()); }
    double* f64() { return reinterpret_cast<double*>(bytes.data()); }
    const int64_t* i64() const { return reinterpret_cast<const int64_t*>(bytes.data()); }
    const uint32_t* u32() const { return reinterpret_cast<const uint32_t*>(bytes.data()); }
    const int32_t* i32() const { return reinterpret_cast<const int32_t*>(bytes.data()); }
    const uint8_t* u8() const { return bytes.data(); }
    uint8_t* u8() { return bytes.data(); }

    static Array make_f32(std::string name, std::vector<int64_t> shape);
    static Array make_f64(std::string name, std::vector<int64_t> shape);
    static Array make_i64(std::string name, std::vector<int64_t> shape);
    static Array make_bool(std::string name, std::vector<int64_t> shape);
    static Array make_u8(std::string name, std::vector<int64_t> shape);
    static Array make_text(std::string name, const std::string& value);
};

// One archive, in the order the members appear on disk.
struct Archive {
    std::vector<Array> arrays;
    int skipped = 0;   // members in an unsupported format (e.g. bytes strings)
    const Array* find(const std::string& name) const;
    Array* find(const std::string& name);
    void add(Array array) { arrays.push_back(std::move(array)); }
};

bool load_npz(const std::string& path, Archive& archive, std::string& error);
bool load_npy(const std::string& path, std::vector<Array>& arrays, std::string& error);
bool load_any(const std::string& path, Archive& archive, std::string& error);
bool save_npz(const std::string& path, const Archive& archive, std::string& error);
// One array as a plain `.npy`, the form the reference writes for single outputs.
bool save_npy(const std::string& path, const Array& array, std::string& error);

// One member of a plain zip archive.
struct ZipMember {
    std::string name;
    std::vector<uint8_t> bytes;
};

// A member that stays on disk, for archives too large to assemble in memory.
struct ZipFileMember {
    std::string name;   // path inside the archive
    std::string path;   // file to read from
};

// A stored (uncompressed) zip, the layout `save_npz` uses: the browser, numpy and
// unzip all read it, and the bundle it carries is already-compressed media.
bool save_zip(const std::string& path, const std::vector<ZipMember>& members,
              std::string& error);
// The same stored zip, streamed from files: peak memory is one read buffer.
bool save_zip_files(const std::string& path, const std::vector<ZipFileMember>& members,
                    std::string& error);

}  // namespace artifacts
