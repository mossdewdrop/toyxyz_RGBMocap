// Deployment configuration, read from `<root>/.env`.
//
// One file decides how this installation behaves: where it listens, whether it may
// leave loopback, where Blender and ffmpeg are, which mirror model downloads use.
// Every key is exported into the process environment, so the stages the server
// starts inherit exactly the same settings without a second parser anywhere.
//
// A key already present in the real environment wins. That is what lets a service
// manager, a container or a CI job override one setting without editing the file.
#pragma once

#include <string>

namespace dotenv {

// Reads `<folder>/.env` when it exists. Returns the file that was read, or empty
// when there was none; a malformed line is reported through `error` rather than
// silently ignored.
std::string load(const std::string& folder, std::string& error);

// Typed reads over the environment, with the file already applied.
std::string text(const char* key, const std::string& fallback = {});
bool flag(const char* key, bool fallback);
long long number(const char* key, long long fallback);

// True for `127.x.x.x` and `localhost`: the only addresses that need no permission.
bool is_loopback(const std::string& address);

}  // namespace dotenv
