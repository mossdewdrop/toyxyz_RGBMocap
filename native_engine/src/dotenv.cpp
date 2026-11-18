#include "dotenv.h"

#include "platform.h"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace dotenv {
namespace {

namespace fs = std::filesystem;

bool defined(const std::string& key) { return !platform::env(key).empty(); }

std::string trim(const std::string& text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return text.substr(begin, end - begin);
}

bool valid_key(const std::string& key) {
    if (key.empty()) return false;
    if (!std::isalpha(static_cast<unsigned char>(key[0])) && key[0] != '_') return false;
    for (const char character : key)
        if (!std::isalnum(static_cast<unsigned char>(character)) && character != '_')
            return false;
    return true;
}

}  // namespace

std::string load(const std::string& folder, std::string& error) {
    error.clear();
    const fs::path path = fs::path(folder) / ".env";
    std::error_code code;
    if (!fs::is_regular_file(path, code)) return {};
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "cannot read " + path.generic_string();
        return {};
    }
    std::string line;
    int number = 0;
    while (std::getline(stream, line)) {
        ++number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string text = trim(line);
        if (text.empty() || text[0] == '#') continue;
        if (text.rfind("export ", 0) == 0) text = trim(text.substr(7));
        const size_t equals = text.find('=');
        if (equals == std::string::npos) {
            error = path.generic_string() + ":" + std::to_string(number) +
                    ": expected KEY=VALUE";
            return {};
        }
        const std::string key = trim(text.substr(0, equals));
        std::string value = trim(text.substr(equals + 1));
        if (!valid_key(key)) {
            error = path.generic_string() + ":" + std::to_string(number) +
                    ": '" + key + "' is not a valid key";
            return {};
        }
        // Quotes keep a value exactly as written, including spaces and '#';
        // an unquoted value ends at a comment.
        if (value.size() >= 2 && (value.front() == '"' || value.front() == '\'') &&
            value.back() == value.front()) {
            value = value.substr(1, value.size() - 2);
        } else if (const size_t comment = value.find(" #"); comment != std::string::npos) {
            value = trim(value.substr(0, comment));
        }
        // The outside world wins: a service manager or container decides.
        if (defined(key)) continue;
        platform::set_env(key, value);
    }
    return path.generic_string();
}

std::string text(const char* key, const std::string& fallback) {
    const std::string value = trim(platform::env(key));
    return value.empty() ? fallback : value;
}

bool flag(const char* key, bool fallback) {
    const std::string value = text(key, {});
    if (value.empty()) return fallback;
    std::string lowered;
    for (const char character : value)
        lowered += static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    if (lowered == "1" || lowered == "true" || lowered == "yes" || lowered == "on")
        return true;
    if (lowered == "0" || lowered == "false" || lowered == "no" || lowered == "off")
        return false;
    return fallback;
}

long long number(const char* key, long long fallback) {
    const std::string value = text(key, {});
    if (value.empty()) return fallback;
    char* end = nullptr;
    const long long parsed = std::strtoll(value.c_str(), &end, 10);
    if (end == value.c_str() || (end != nullptr && *end != '\0')) return fallback;
    return parsed;
}

bool is_loopback(const std::string& address) {
    if (address == "localhost") return true;
    return address.rfind("127.", 0) == 0;
}

}  // namespace dotenv
