// Foot-lock timing records: the small JSON files a project keeps beside a take.
//
// Mirrors the file half of `mocap/foot_contacts.py`: a state record beside two
// bounded payload slots, so a saved edit is never half-written.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace foot_records {

// The time base a saved edit was made against; a mismatch retires it.
struct Context {
    int frames = 0;
    double fps = 0.0;
    std::string sources;  // opaque stamp of the source motion
};

struct State {
    bool exists = false;
    bool manual = false;
    std::string revision;
    std::string file;
    int frames = 0;
    double fps = 0.0;
    std::string sources;
};

bool valid_base(const std::string& base);

// Reads `<project>/footlock_<base>_state.json`; a missing file is not an error.
bool contact_state(const std::string& project, const std::string& base, State& out,
                   std::string& error);

// Returns the saved intervals when they still belong to this motion. `warning`
// explains why a saved edit was ignored; `ranges` stays empty in that case.
bool read_edit(const std::string& project, const std::string& base, const Context& context,
               std::vector<std::vector<std::array<int, 2>>>& ranges, std::string& revision,
               std::string& warning, std::string& error);

// Writes a new revision. `ranges` may be null, which clears manual timing. The
// payload alternates between two slots, so a crash leaves the previous one whole.
bool save_edit(const std::string& project, const std::string& base,
               const std::vector<std::vector<std::array<int, 2>>>* ranges,
               const Context& context, State& out, std::string& error);

}  // namespace foot_records
