// Person manifests: the small, relocatable records a people group keeps.
//
// Mirrors `mocap/people_store.py`: strict validation of `people.json` against the
// clip receipt, the group-root rule, and the visible-run split that stops a long
// absence from being bridged with invented full-body motion.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "json.h"

namespace people_store {

constexpr int kVersion = 1;

// Reads and validates `<root>/people.json`. `found` stays false when the file is
// missing; every rejection uses the reference's message.
bool load(const std::string& root, bool& found, jsonlite::Value& out, std::string& error);

bool save(const std::string& root, const jsonlite::Value& state, std::string& error);

// `root_for`: a project inside a people group resolves to the group root.
bool root_for(const std::string& project, const jsonlite::Value& manifest, std::string& out,
              std::string& error);

// Splits one person's frame indices into usable runs.
std::vector<std::array<int, 2>> visible_runs(const std::vector<int>& indices, double fps, int first,
                                             int end, double max_gap_seconds = 0.5);

}  // namespace people_store
