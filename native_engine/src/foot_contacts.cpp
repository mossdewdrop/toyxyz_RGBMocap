// Foot/hand contact interval handling, split out of `correction_settings.cpp` so
// the server can normalise a saved edit without linking the whole solver.
#include "correction_settings.h"

#include <algorithm>

namespace foot_contacts {

bool normalize(const std::vector<std::vector<std::array<int, 2>>>& ranges, int frames,
               std::vector<std::vector<std::array<int, 2>>>& out, std::string& error) {
    error.clear();
    out.clear();
    if (ranges.size() != 2 && ranges.size() != 4) {
        error = "Expected two foot or four foot/hand tracks";
        return false;
    }
    for (const std::vector<std::array<int, 2>>& track : ranges) {
        std::vector<std::array<int, 2>> sorted = track;
        std::sort(sorted.begin(), sorted.end(),
                  [](const std::array<int, 2>& left, const std::array<int, 2>& right) {
                      if (left[0] != right[0]) return left[0] < right[0];
                      return left[1] < right[1];
                  });
        std::vector<std::array<int, 2>> normalized;
        for (const std::array<int, 2>& pair : sorted) {
            const int start = pair[0];
            const int end = pair[1];
            if (!(start >= 0 && start < end && end <= frames)) {
                error = "Foot-lock intervals must be within the motion frame range";
                return false;
            }
            if (!normalized.empty() && start < normalized.back()[1]) {
                normalized.back()[1] = std::max(end, normalized.back()[1]);
            } else {
                normalized.push_back({start, end});
            }
        }
        out.push_back(std::move(normalized));
    }
    return true;
}

void from_segments(const std::vector<correction::Segment>& segments,
                   std::vector<std::vector<std::array<int, 2>>>& out) {
    out.assign(2, std::vector<std::array<int, 2>>());
    for (const correction::Segment& segment : segments) {
        if (segment.foot < 0 || segment.foot > 1) continue;
        out[static_cast<size_t>(segment.foot)].push_back({segment.start, segment.end});
    }
}

}  // namespace foot_contacts
