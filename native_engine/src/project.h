// Project storage: receipts, atomic manifests and cache keys.
//
// Mirrors `mocap/storage.py` and the pure parts of `mocap/people_store.py`:
// every cached result is keyed by `[size, mtime_ns]` receipts, and every
// manifest is replaced atomically so a reader never sees a partial file.
#pragma once

#include <cstdint>
#include <string>

#include "json.h"

namespace project {

// `[size, mtime_ns]` of one file, the receipt shape the reference uses.
struct Stat {
    int64_t size = 0;
    int64_t modified = 0;
};

bool file_stat(const std::string& path, Stat& out);

// Receipt of the clip every stage derives from.
bool media_receipt(const std::string& root, Stat& out);

std::string sha256(const std::string& path, std::string& error);

// A digest of text that was never a file: stage fingerprints are built from the
// receipts of a stage's inputs and the settings it ran with.
std::string digest_text(const std::string& text);

// `storage.project_key`: a short digest of the source identity and the segment.
std::string project_key(const std::string& source, double start, double end, std::string& error);

// Writes pretty JSON beside the target and replaces it in one rename.
bool atomic_json(const std::string& path, const jsonlite::Value& value, std::string& error);

// Reads a JSON record; `found` stays false when the file does not exist.
bool read_json(const std::string& path, bool& found, jsonlite::Value& out, std::string& error);

// Merges one stage's state into a project manifest, keeping every other field.
bool record_stage(const std::string& manifest, const std::string& stage,
                  const std::string& status, double elapsed, const std::string& message,
                  const std::string& key = {});

// Resolves `relative` under `root`, rejecting absolute paths and escapes. This
// is `people_store.safe_child`, including its "Invalid person project path".
bool safe_child(const std::string& root, const std::string& relative, std::string& out);

}  // namespace project
