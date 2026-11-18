// Machine-readable progress for the page.
//
// The server tails the job log and lifts the last `progress` line into the job
// record, so a long stage shows a real percentage instead of an idle spinner.
#pragma once

#include <cstdio>

namespace progress {

inline void report(long long done, long long total, const char* label) {
    std::printf("progress %lld %lld %s\n", done, total, label ? label : "");
    std::fflush(stdout);
}

}  // namespace progress
