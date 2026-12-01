#include "bvh_symmetric.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace bvh_symmetric {
namespace {

constexpr size_t kMaxLine = 65536;
constexpr int kMaxHierarchyLines = 4096;
constexpr int kBones = 52;
constexpr int kChannels = 159;
constexpr int kEndSite = -1;

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> tokens;
    std::istringstream stream(line);
    std::string token;
    while (stream >> token) tokens.push_back(token);
    return tokens;
}

std::string indent_of(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : line.substr(0, first);
}

std::string format(double value) {
    char field[32];
    std::snprintf(field, sizeof(field), "%.9f", value);
    return field;
}

// `Position` from the header, so the mirroring rules can be shared with the FBX writer.
using Vec3 = Position;

Vec3 subtract(const Vec3& left, const Vec3& right) {
    Vec3 out;
    for (int axis = 0; axis < 3; ++axis) out[axis] = left[axis] - right[axis];
    return out;
}

Vec3 add(const Vec3& left, const Vec3& right) {
    Vec3 out;
    for (int axis = 0; axis < 3; ++axis) out[axis] = left[axis] + right[axis];
    return out;
}

Vec3 scale(const Vec3& value, double factor) {
    Vec3 out;
    for (int axis = 0; axis < 3; ++axis) out[axis] = value[axis] * factor;
    return out;
}

double length(const Vec3& value) {
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

}  // namespace

bool rest_pose(const std::vector<std::string>& names, const std::vector<int>& parents,
               const std::vector<Position>& local, const std::vector<Position>& ends,
               std::vector<Position>& rest, std::vector<Position>& tips, std::string& error) {
    error.clear();
    const auto fail = [&](const std::string& message) {
        error = message;
        return false;
    };
    const size_t count = names.size();
    if (count != static_cast<size_t>(kBones) || parents.size() != count || local.size() != count ||
        ends.size() != count)
        return fail("Expected the complete 52-bone skeleton");
    if (names[0] != "Hips" || parents[0] != -1) return fail("Invalid export hierarchy");
    for (size_t joint = 1; joint < count; ++joint)
        if (parents[joint] < 0 || static_cast<size_t>(parents[joint]) >= joint)
            return fail("Invalid export hierarchy");
    for (size_t joint = 0; joint < count; ++joint) {
        for (int axis = 0; axis < 3; ++axis) {
            // Naming the bone and the table is what makes this diagnosable from a log: the
            // export builds both from the model, and which one went non-finite picks the culprit.
            if (!std::isfinite(local[joint][static_cast<size_t>(axis)]))
                return fail("Non-finite rest pose: " + names[joint] + " rest");
            if (!std::isfinite(ends[joint][static_cast<size_t>(axis)]))
                return fail("Non-finite rest pose: " + names[joint] + " end");
        }
    }

    std::array<Vec3, kBones> offsets;
    std::array<Vec3, kBones> leaf;
    for (size_t joint = 0; joint < count; ++joint) {
        offsets[joint] = local[joint];
        leaf[joint] = ends[joint];
    }
    std::map<std::string, int> lookup;
    for (size_t joint = 0; joint < count; ++joint) lookup[names[joint]] = static_cast<int>(joint);
    const std::array<std::string, 6> central{{"Hips", "Spine", "Spine1", "Spine2", "Neck",
                                             "Head"}};
    for (size_t joint = 0; joint < count; ++joint) {
        const std::string& name = names[joint];
        if (std::find(central.begin(), central.end(), name) != central.end()) {
            // The central chain is laid onto the vertical axis; the length has to
            // be measured before the sideways components are dropped.
            for (auto* values : {&offsets, &leaf}) {
                Vec3& value = (*values)[joint];
                const double size = length(value);
                value = Vec3{};
                value[1] = size;
            }
        } else if (name.rfind("Left", 0) == 0) {
            const std::string other = "Right" + name.substr(4);
            const auto found = lookup.find(other);
            if (found == lookup.end()) return fail("Missing paired bone: " + other);
            const size_t paired = static_cast<size_t>(found->second);
            std::string expected = names[static_cast<size_t>(parents[joint])];
            if (expected.rfind("Left", 0) == 0) expected = "Right" + expected.substr(4);
            const int paired_parent = parents[paired];
            if (paired_parent < 0 || names[static_cast<size_t>(paired_parent)] != expected)
                return fail("Mismatched paired hierarchy");
            // The mirror flips X only, exactly like the reference's [-1, 1, 1].
            for (auto* values : {&offsets, &leaf}) {
                const Vec3 left = (*values)[joint];
                Vec3 right = (*values)[paired];
                right[0] = -right[0];
                const double size = (length(left) + length(right)) * 0.5;
                const Vec3 direction = add(left, right);
                const double norm = length(direction);
                if (size > 1e-10 && norm < 1e-10)
                    return fail("Opposed paired rest directions");
                const Vec3 mirrored = norm > 1e-10 ? scale(direction, size / norm) : Vec3{};
                (*values)[joint] = mirrored;
                Vec3 flipped = mirrored;
                flipped[0] = -flipped[0];
                (*values)[paired] = flipped;
            }
        } else if (name.rfind("Right", 0) == 0) {
            if (lookup.find("Left" + name.substr(5)) == lookup.end())
                return fail("Missing paired bone: " + name);
        } else {
            return fail("Unsupported anatomical bone: " + name);
        }
    }

    std::array<Vec3, kBones> result;
    for (size_t joint = 0; joint < count; ++joint) {
        const int parent = parents[joint];
        result[joint] = parent < 0 ? offsets[joint]
                                   : add(result[static_cast<size_t>(parent)], offsets[joint]);
    }
    const double floor = std::min(result[static_cast<size_t>(lookup["LeftToeBase"])][1],
                                  result[static_cast<size_t>(lookup["RightToeBase"])][1]);
    for (size_t joint = 0; joint < count; ++joint) result[joint][1] -= floor;

    rest.assign(result.begin(), result.end());
    tips.assign(leaf.begin(), leaf.end());
    return true;
}

bool apply(const std::string& path, std::string& error) {
    error.clear();
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        error = "cannot open " + path;
        return false;
    }
    const std::string temporary = path + ".symmetric";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) {
        error = "cannot write " + temporary;
        return false;
    }
    const auto fail = [&](const std::string& message) {
        input.close();
        output.close();
        std::error_code ignored;
        fs::remove(temporary, ignored);
        error = message;
        return false;
    };

    std::vector<std::string> lines;
    std::vector<std::string> names;
    std::vector<int> parents;
    // Value-initialized, not merely declared: only the bones with an End Site are written, and the
    // rest have to read as the zero tip the export skeleton uses. Left indeterminate, they read
    // whatever the allocation held — zeros under MSVC, NaN under GCC, which made the symmetric
    // export fail on Linux only and name a different bone each run.
    std::array<Vec3, kBones> offsets{};
    std::array<Vec3, kBones> ends{};
    std::array<int, kBones> offset_line;
    std::array<int, kBones> end_line;
    offset_line.fill(-1);
    end_line.fill(-1);
    std::array<bool, kBones> has_offset{};
    std::vector<int> stack;
    int pending = 0;
    int channels = 0;
    bool motion = false;
    for (int line_count = 0; line_count < kMaxHierarchyLines; ++line_count) {
        std::string line;
        if (!std::getline(input, line)) break;
        if (line.size() > kMaxLine) return fail("Invalid BVH hierarchy");
        const int index = static_cast<int>(lines.size());
        lines.push_back(line);
        const std::vector<std::string> tokens = split(line);
        if (!tokens.empty() && (tokens[0] == "ROOT" || tokens[0] == "JOINT")) {
            if (tokens.size() != 2) return fail("Invalid BVH joint");
            if ((tokens[0] == "ROOT") != names.empty()) return fail("Invalid BVH hierarchy root");
            if (static_cast<int>(names.size()) >= kBones)
                return fail("Expected 52 anatomical bones");
            // The root has no parent; an End Site is not a parent at all.
            if (!stack.empty() && stack.back() == kEndSite)
                return fail("Invalid BVH hierarchy");
            const int parent = stack.empty() ? -1 : stack.back();
            pending = static_cast<int>(names.size());
            names.push_back(tokens[1]);
            parents.push_back(parent);
        } else if (tokens.size() == 2 && tokens[0] == "End" && tokens[1] == "Site") {
            pending = kEndSite;
        } else if (tokens.size() == 1 && tokens[0] == "{") {
            stack.push_back(pending);
        } else if (tokens.size() == 1 && tokens[0] == "}") {
            if (stack.empty()) return fail("Invalid BVH braces");
            stack.pop_back();
        } else if (!tokens.empty() && tokens[0] == "OFFSET") {
            if (tokens.size() != 4 || stack.empty()) return fail("Invalid BVH offset");
            Vec3 value;
            for (int axis = 0; axis < 3; ++axis) {
                try {
                    value[axis] = std::stod(tokens[static_cast<size_t>(axis) + 1]);
                } catch (...) {
                    return fail("Invalid BVH offset");
                }
                if (!std::isfinite(value[axis])) return fail("Non-finite rest pose");
            }
            if (stack.back() == kEndSite) {
                if (stack.size() < 2) return fail("Invalid BVH offset");
                const int joint = stack[stack.size() - 2];
                ends[static_cast<size_t>(joint)] = value;
                end_line[static_cast<size_t>(joint)] = index;
            } else {
                const int joint = stack.back();
                offsets[static_cast<size_t>(joint)] = value;
                offset_line[static_cast<size_t>(joint)] = index;
                has_offset[static_cast<size_t>(joint)] = true;
            }
        } else if (!tokens.empty() && tokens[0] == "CHANNELS") {
            int count = 0;
            try {
                count = std::stoi(tokens[1]);
            } catch (...) {
                return fail("Invalid BVH channel count");
            }
            const int joint = stack.empty() ? -1 : stack.back();
            if (joint < 0) return fail("Invalid BVH channels");
            const int expected = joint == 0 ? 6 : 3;
            if (count != expected || static_cast<int>(tokens.size()) != count + 2)
                return fail("Invalid BVH channel count");
            channels += count;
        }
        const std::string trimmed = line.find_first_not_of(" \t\r") == std::string::npos
                                        ? std::string()
                                        : line.substr(line.find_first_not_of(" \t"),
                                                      line.find_last_not_of(" \t\r") -
                                                          line.find_first_not_of(" \t") + 1);
        if (trimmed == "MOTION") {
            motion = true;
            break;
        }
    }
    if (!motion) return fail("BVH hierarchy is too large");
    if (static_cast<int>(names.size()) != kBones || channels != kChannels)
        return fail("Expected the complete 52-bone BVH");
    for (int joint = 0; joint < kBones; ++joint)
        if (!has_offset[static_cast<size_t>(joint)]) return fail("Expected the complete 52-bone BVH");

    // The reference's mirroring rules; the FBX writer calls the same function.
    std::vector<Vec3> local_positions(offsets.begin(), offsets.end());
    std::vector<Vec3> end_positions(ends.begin(), ends.end());
    std::vector<Vec3> rest_positions;
    std::vector<Vec3> tip_positions;
    std::string reason;
    if (!rest_pose(names, parents, local_positions, end_positions, rest_positions, tip_positions,
                   reason))
        return fail(reason);
    std::array<Vec3, kBones> rest;
    std::array<Vec3, kBones> tips;
    std::copy(rest_positions.begin(), rest_positions.end(), rest.begin());
    std::copy(tip_positions.begin(), tip_positions.end(), tips.begin());

    // Rewrite only the offset lines; every other line, including the motion, is
    // copied through untouched.
    for (size_t index = 0; index < lines.size(); ++index) {
        const std::string& line = lines[index];
        int target = -1;
        bool end_site = false;
        for (int joint = 0; joint < kBones; ++joint) {
            if (offset_line[static_cast<size_t>(joint)] == static_cast<int>(index))
                target = joint;
            if (end_line[static_cast<size_t>(joint)] == static_cast<int>(index)) {
                target = joint;
                end_site = true;
            }
        }
        if (target < 0) {
            output << line << '\n';
            continue;
        }
        Vec3 value;
        if (end_site) {
            value = tips[static_cast<size_t>(target)];
        } else {
            const int parent = parents[static_cast<size_t>(target)];
            value = parent < 0 ? rest[static_cast<size_t>(target)]
                               : subtract(rest[static_cast<size_t>(target)],
                                          rest[static_cast<size_t>(parent)]);
        }
        output << indent_of(line) << "OFFSET " << format(value[0]) << ' ' << format(value[1])
               << ' ' << format(value[2]) << '\n';
    }
    std::string line;
    while (std::getline(input, line)) output << line << '\n';
    output.flush();
    if (!output) return fail("cannot write " + temporary);
    input.close();
    output.close();
    std::error_code code;
    fs::rename(temporary, path, code);
    if (code) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        error = "cannot replace " + path;
        return false;
    }
    return true;
}

}  // namespace bvh_symmetric
