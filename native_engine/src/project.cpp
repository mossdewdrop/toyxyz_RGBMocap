#include "project.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#ifndef _WIN32
#include <sys/stat.h>
#endif
#include <thread>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace project {
namespace {

constexpr uint32_t kRound[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2};

inline uint32_t rotate(uint32_t value, int bits) {
    return (value >> bits) | (value << (32 - bits));
}

void compress(uint32_t state[8], const uint8_t* block) {
    uint32_t words[64];
    for (int index = 0; index < 16; ++index)
        words[index] = (static_cast<uint32_t>(block[index * 4]) << 24) |
                       (static_cast<uint32_t>(block[index * 4 + 1]) << 16) |
                       (static_cast<uint32_t>(block[index * 4 + 2]) << 8) |
                       static_cast<uint32_t>(block[index * 4 + 3]);
    for (int index = 16; index < 64; ++index) {
        const uint32_t s0 = rotate(words[index - 15], 7) ^ rotate(words[index - 15], 18) ^
                            (words[index - 15] >> 3);
        const uint32_t s1 = rotate(words[index - 2], 17) ^ rotate(words[index - 2], 19) ^
                            (words[index - 2] >> 10);
        words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int index = 0; index < 64; ++index) {
        const uint32_t s1 = rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25);
        const uint32_t choose = (e & f) ^ (~e & g);
        const uint32_t temp1 = h + s1 + choose + kRound[index] + words[index];
        const uint32_t s0 = rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

std::string hex(const uint32_t state[8]) {
    static const char* digits = "0123456789abcdef";
    std::string out(64, '0');
    for (int index = 0; index < 8; ++index)
        for (int nibble = 0; nibble < 8; ++nibble) {
            const uint32_t value = (state[index] >> (28 - nibble * 4)) & 0xFu;
            out[static_cast<size_t>(index * 8 + nibble)] = digits[value];
        }
    return out;
}

class Sha256 {
public:
    void update(const uint8_t* data, size_t size) {
        total_ += size;
        while (size > 0) {
            const size_t take = std::min(block_.size() - filled_, size);
            std::memcpy(block_.data() + filled_, data, take);
            filled_ += take;
            data += take;
            size -= take;
            if (filled_ == block_.size()) {
                compress(state_, block_.data());
                filled_ = 0;
            }
        }
    }

    std::string finish() {
        const uint64_t bits = total_ * 8;
        block_[filled_++] = 0x80;
        if (filled_ > 56) {
            std::fill(block_.begin() + static_cast<long>(filled_), block_.end(), 0);
            compress(state_, block_.data());
            filled_ = 0;
        }
        std::fill(block_.begin() + static_cast<long>(filled_), block_.begin() + 56, 0);
        for (int index = 0; index < 8; ++index)
            block_[56 + index] = static_cast<uint8_t>(bits >> (56 - index * 8));
        compress(state_, block_.data());
        return hex(state_);
    }

private:
    uint32_t state_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<uint8_t, 64> block_{};
    uint64_t total_ = 0;
    size_t filled_ = 0;
};

void write_number(std::string& out, double value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    const std::string text(buffer, result.ptr);
    out += text;
    if (text.find('.') == std::string::npos && text.find('e') == std::string::npos &&
        text.find('E') == std::string::npos)
        out += ".0";
}

void write_value(std::string& out, const jsonlite::Value& value, int depth) {
    const std::string pad(static_cast<size_t>(depth) * 2, ' ');
    const std::string inner(static_cast<size_t>(depth + 1) * 2, ' ');
    switch (value.kind()) {
        case jsonlite::Value::Kind::Null:
            out += "null";
            return;
        case jsonlite::Value::Kind::Bool:
            out += value.boolean() ? "true" : "false";
            return;
        case jsonlite::Value::Kind::Number:
            write_number(out, value.number());
            return;
        case jsonlite::Value::Kind::Integer:
            out += std::to_string(value.integer64());
            return;
        case jsonlite::Value::Kind::String:
            out += jsonlite::Value(value.text()).dump();
            return;
        case jsonlite::Value::Kind::Array: {
            if (value.items().empty()) {
                out += "[]";
                return;
            }
            out += "[\n";
            for (size_t index = 0; index < value.items().size(); ++index) {
                out += inner;
                write_value(out, value.items()[index], depth + 1);
                if (index + 1 < value.items().size()) out += ",";
                out += "\n";
            }
            out += pad + "]";
            return;
        }
        case jsonlite::Value::Kind::Object: {
            if (value.members().empty()) {
                out += "{}";
                return;
            }
            out += "{\n";
            size_t count = 0;
            for (const auto& member : value.members()) {
                out += inner + jsonlite::Value(member.first).dump() + ": ";
                write_value(out, member.second, depth + 1);
                if (++count < value.members().size()) out += ",";
                out += "\n";
            }
            out += pad + "}";
            return;
        }
    }
}

std::string read_text(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

}  // namespace

bool file_stat(const std::string& path, Stat& out) {
#ifdef _WIN32
    // `st_mtime_ns` in the reference is the raw FILETIME in Unix nanoseconds, so
    // read the same field instead of going through std::filesystem's clock.
    WIN32_FILE_ATTRIBUTE_DATA data;
    if (!GetFileAttributesExW(std::filesystem::path(path).wstring().c_str(),
                              GetFileExInfoStandard, &data))
        return false;
    if ((data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) return false;
    const ULARGE_INTEGER stamp{{data.ftLastWriteTime.dwLowDateTime,
                                data.ftLastWriteTime.dwHighDateTime}};
    constexpr uint64_t kUnixEpochInFileTime = 116444736000000000ULL;  // 1601 -> 1970
    if (stamp.QuadPart < kUnixEpochInFileTime) return false;
    out.size = static_cast<int64_t>((static_cast<uint64_t>(data.nFileSizeHigh) << 32) |
                                    data.nFileSizeLow);
    out.modified = static_cast<int64_t>((stamp.QuadPart - kUnixEpochInFileTime) * 100ULL);
    return true;
#else
    std::error_code code;
    if (!std::filesystem::is_regular_file(path, code)) return false;
    // `std::filesystem::file_time_type` has no defined relation to the system clock, and the
    // usual conversion — `(stamp - file_clock::now()) + system_clock::now()` — reads the clock
    // twice, so the value drifts by a few hundred nanoseconds between two calls. A receipt that
    // records one reading therefore never matches the next, and every staleness test on this
    // platform says "changed". `stat` gives the modification time exactly.
    struct stat info;
    if (::stat(path.c_str(), &info) != 0) return false;
    out.size = static_cast<int64_t>(info.st_size);
    out.modified = static_cast<int64_t>(info.st_mtim.tv_sec) * 1000000000LL +
                   static_cast<int64_t>(info.st_mtim.tv_nsec);
    return true;
#endif
}

bool media_receipt(const std::string& root, Stat& out) {
    return file_stat((std::filesystem::path(root) / "input.mp4").string(), out);
}

std::string sha256(const std::string& path, std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "project: cannot read " + path;
        return {};
    }
    Sha256 digest;
    std::array<char, 64 * 1024> buffer{};
    while (stream) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        digest.update(reinterpret_cast<const uint8_t*>(buffer.data()),
                      static_cast<size_t>(stream.gcount()));
    }
    return digest.finish();
}

std::string digest_text(const std::string& text) {
    Sha256 digest;
    digest.update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    return digest.finish();
}

std::string project_key(const std::string& source, double start, double end, std::string& error) {
    std::error_code code;
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(source, code);
    if (code) {
        error = "project: cannot resolve " + source;
        return {};
    }
    const std::filesystem::path spelling = code ? std::filesystem::absolute(source) : resolved;
    Stat receipt;
    if (!file_stat(spelling.string(), receipt)) {
        error = "project: cannot stat " + source;
        return {};
    }
    char start_text[64], end_text[64];
    const auto first = std::to_chars(start_text, start_text + sizeof(start_text), start,
                                     std::chars_format::fixed, 6);
    const auto second =
        std::to_chars(end_text, end_text + sizeof(end_text), end, std::chars_format::fixed, 6);
    const std::string payload = spelling.string() + "|" + std::to_string(receipt.size) + "|" +
                                std::to_string(receipt.modified) + "|" +
                                std::string(start_text, first.ptr) + "|" +
                                std::string(end_text, second.ptr) + "|v1";
    Sha256 digest;
    digest.update(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
    return digest.finish().substr(0, 14);
}

bool atomic_json(const std::string& path, const jsonlite::Value& value, std::string& error) {
    const std::filesystem::path target(path);
    std::error_code code;
    if (target.has_parent_path()) std::filesystem::create_directories(target.parent_path(), code);
    std::string text;
    write_value(text, value, 0);
    const std::filesystem::path temporary =
        target.parent_path() / (target.filename().string() + ".tmp");
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream || !(stream << text)) {
            error = "project: cannot write " + temporary.string();
            return false;
        }
    }
    for (int attempt = 0; attempt < 6; ++attempt) {
        std::filesystem::remove(target, code);
        code.clear();
        std::filesystem::rename(temporary, target, code);
        if (!code) return true;
        // NTFS readers and antivirus can briefly hold a just-replaced name.
        std::this_thread::sleep_for(std::chrono::milliseconds(1 << attempt));
    }
    error = "project: cannot replace " + path;
    return false;
}

bool read_json(const std::string& path, bool& found, jsonlite::Value& out, std::string& error) {
    found = false;
    const std::string text = read_text(path);
    if (text.empty()) return true;
    found = true;
    if (!jsonlite::Value::parse(text, out, error)) {
        error = "project: malformed " + path;
        return false;
    }
    return true;
}

bool record_stage(const std::string& manifest, const std::string& stage,
                  const std::string& status, double elapsed, const std::string& message,
                  const std::string& key) {
    bool found = false;
    jsonlite::Value state;
    std::string error;
    if (!read_json(manifest, found, state, error)) return false;
    if (!state.is_object()) state = jsonlite::Value::object();
    jsonlite::Value stages = jsonlite::Value::object();
    if (const jsonlite::Value* existing = state.find("stages")) stages = *existing;
    jsonlite::Value entry = jsonlite::Value::object();
    entry.set("status", jsonlite::Value(status));
    if (elapsed > 0.0) entry.set("elapsed", jsonlite::Value(elapsed));
    if (!message.empty()) entry.set("error", jsonlite::Value(message));
    // What the stage read, so a later change is visible instead of assumed.
    if (!key.empty()) entry.set("key", jsonlite::Value(key));
    stages.set(stage, std::move(entry));
    state.set("stages", std::move(stages));
    return atomic_json(manifest, state, error);
}

bool safe_child(const std::string& root, const std::string& relative, std::string& out) {
    if (relative.empty()) return false;
    const std::filesystem::path name(relative);
    if (name.is_absolute() || name.has_root_name() || name.has_root_directory()) return false;
    for (const std::filesystem::path& part : name)
        if (part == "..") return false;
    std::error_code code;
    const std::filesystem::path base = std::filesystem::weakly_canonical(root, code);
    if (code) return false;
    const std::filesystem::path path = std::filesystem::weakly_canonical(base / name, code);
    if (code) return false;
    if (path == base) return false;
    const auto mismatch = std::mismatch(base.begin(), base.end(), path.begin(), path.end());
    if (mismatch.first != base.end()) return false;
    out = path.string();
    return true;
}

}  // namespace project
