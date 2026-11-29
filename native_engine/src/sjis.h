// UTF-8 -> CP932 (Windows-31J / Shift-JIS) encoding for VMD name tables.
//
// PMX stores UTF-16; VMD stores Shift-JIS. The two are different formats with
// different encodings, so an exporter that writes VMD has to transcode, and a name
// a CP932 table cannot represent must be refused rather than replaced with '?': a
// substituted byte would silently address a different (or no) bone in MMD.
//
// No table is embedded. The host's own CP932 codec is used — `WideCharToMultiByte`
// with code page 932 on Windows, `iconv` on Linux — because both are part of the
// platform and stay correct for the whole character set rather than the handful of
// names a fixture happens to contain.
#pragma once

#include <string>

namespace cp932 {

// Encodes `utf8` to CP932. Returns false, with the first code point that cannot be
// represented, when the host codec rejects any character (or the host has no CP932
// codec at all).
bool encode(const std::string& utf8, std::string& out, std::string& error);

// Cuts already-encoded CP932 bytes to at most `limit` bytes without leaving a
// dangling lead byte. VMD's bone- and IK-name fields are fixed and NUL-padded; a
// name longer than the field is refused by the caller, not silently shortened.
std::string truncate(const std::string& encoded, size_t limit);

}  // namespace cp932
