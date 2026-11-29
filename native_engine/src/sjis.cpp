#include "sjis.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <iconv.h>
#endif

namespace cp932 {

bool encode(const std::string& utf8, std::string& out, std::string& error) {
    out.clear();
    if (utf8.empty()) return true;
#ifdef _WIN32
    const int wide_length =
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(),
                            static_cast<int>(utf8.size()), nullptr, 0);
    if (wide_length <= 0) {
        error = "the name is not valid UTF-8";
        return false;
    }
    std::wstring wide(static_cast<size_t>(wide_length), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(),
                        static_cast<int>(utf8.size()), wide.data(), wide_length);
    BOOL used_default = FALSE;
    const int bytes = WideCharToMultiByte(932, WC_NO_BEST_FIT_CHARS, wide.data(), wide_length,
                                          nullptr, 0, nullptr, &used_default);
    if (bytes <= 0 || used_default) {
        error = "the name has a character CP932 cannot represent";
        return false;
    }
    std::string result(static_cast<size_t>(bytes), '\0');
    used_default = FALSE;
    WideCharToMultiByte(932, WC_NO_BEST_FIT_CHARS, wide.data(), wide_length, result.data(),
                        bytes, nullptr, &used_default);
    if (used_default) {
        error = "the name has a character CP932 cannot represent";
        return false;
    }
    out = std::move(result);
    return true;
#else
    iconv_t codec = iconv_open("CP932", "UTF-8");
    if (codec == reinterpret_cast<iconv_t>(-1)) {
        error = "the host has no CP932 iconv codec";
        return false;
    }
    // CP932 is at most two bytes per character and UTF-8 at most four, so an
    // output buffer of twice the input is always enough.
    std::string result(utf8.size() * 2 + 8, '\0');
    char* input = const_cast<char*>(utf8.data());
    size_t input_left = utf8.size();
    char* output = result.data();
    size_t output_left = result.size();
    const size_t converted = iconv(codec, &input, &input_left, &output, &output_left);
    iconv_close(codec);
    if (converted == static_cast<size_t>(-1) || input_left != 0) {
        error = "the name has a character CP932 cannot represent";
        return false;
    }
    out.assign(result.data(), result.size() - output_left);
    return true;
#endif
}

std::string truncate(const std::string& encoded, size_t limit) {
    if (encoded.size() <= limit) return encoded;
    size_t cut = 0;
    while (cut < encoded.size()) {
        const unsigned char lead = static_cast<unsigned char>(encoded[cut]);
        const size_t width =
            ((lead >= 0x81 && lead <= 0x9F) || (lead >= 0xE0 && lead <= 0xFC)) ? 2 : 1;
        if (cut + width > limit) break;
        cut += width;
    }
    return encoded.substr(0, cut);
}

}  // namespace cp932
