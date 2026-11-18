#include "bvh_edit.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace bvh_edit {
namespace {

constexpr size_t kMaxLine = 65536;
constexpr int kMaxHierarchyLines = 4096;

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> tokens;
    std::istringstream stream(line);
    std::string token;
    while (stream >> token) tokens.push_back(token);
    return tokens;
}

std::string format(double value) {
    char field[32];
    std::snprintf(field, sizeof(field), "%.9f", value);
    return field;
}

}  // namespace

bool prepend_rest_frame(const std::string& path, std::string& error) {
    error.clear();
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        error = "cannot open " + path;
        return false;
    }
    const std::string temporary = path + ".tpose";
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

    bool motion = false;
    for (int line_count = 0; line_count < kMaxHierarchyLines; ++line_count) {
        std::string line;
        if (!std::getline(input, line)) break;
        if (line.size() > kMaxLine) return fail("Invalid BVH hierarchy");
        output << line << '\n';
        const std::vector<std::string> tokens = split(line);
        if (!tokens.empty() && tokens[0] == "MOTION") {
            motion = true;
            break;
        }
    }
    if (!motion) return fail("Invalid BVH hierarchy");

    std::string count_line;
    std::string time_line;
    if (!std::getline(input, count_line) || !std::getline(input, time_line))
        return fail("Invalid BVH header");
    if (count_line.rfind("Frames:", 0) != 0 || time_line.rfind("Frame Time:", 0) != 0)
        return fail("Invalid BVH header");
    int frames = 0;
    try {
        frames = std::stoi(count_line.substr(count_line.find(':') + 1));
    } catch (...) {
        return fail("Invalid BVH timing");
    }
    if (frames < 1) return fail("Invalid BVH timing");

    std::string first_row;
    if (!std::getline(input, first_row)) return fail("Invalid BVH motion");
    if (first_row.size() > kMaxLine) return fail("Invalid BVH motion");
    const std::vector<std::string> fields = split(first_row);
    if (fields.size() < 6) return fail("Invalid BVH motion");
    // The rest frame keeps the first root position; every rotation is zero.
    std::string pose;
    for (size_t index = 0; index < fields.size(); ++index) {
        double value = 0.0;
        if (index < 3) {
            try {
                value = std::stod(fields[index]);
            } catch (...) {
                return fail("Invalid BVH motion");
            }
        }
        if (index) pose.push_back(' ');
        pose += format(value);
    }
    output << "Frames: " << (frames + 1) << '\n' << time_line << '\n' << pose << '\n'
           << first_row << '\n';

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

bool place_at_origin(const std::string& path, std::string& error) {
    error.clear();
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        error = "cannot open " + path;
        return false;
    }
    const std::string temporary = path + ".origin";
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

    bool motion = false;
    for (int line_count = 0; line_count < kMaxHierarchyLines; ++line_count) {
        std::string line;
        if (!std::getline(input, line)) break;
        if (line.size() > kMaxLine) return fail("Invalid BVH hierarchy");
        output << line << '\n';
        const std::vector<std::string> tokens = split(line);
        if (!tokens.empty() && tokens[0] == "MOTION") {
            motion = true;
            break;
        }
    }
    if (!motion) return fail("Invalid BVH hierarchy");

    std::string count_line;
    std::string time_line;
    if (!std::getline(input, count_line) || !std::getline(input, time_line))
        return fail("Invalid BVH header");
    if (count_line.rfind("Frames:", 0) != 0 || time_line.rfind("Frame Time:", 0) != 0)
        return fail("Invalid BVH header");
    output << count_line << '\n' << time_line << '\n';

    // The first frame fixes the offset; every row then keeps its relative motion.
    double dx = 0.0;
    double dz = 0.0;
    bool anchored = false;
    std::string line;
    while (std::getline(input, line)) {
        if (line.size() > kMaxLine) return fail("Invalid BVH frame");
        const std::vector<std::string> tokens = split(line);
        if (tokens.size() < 6) return fail("Invalid BVH frame");
        double root[3] = {0.0, 0.0, 0.0};
        for (size_t axis = 0; axis < 3; ++axis) {
            try {
                root[axis] = std::stod(tokens[axis]);
            } catch (...) {
                return fail("Invalid BVH frame");
            }
            if (!std::isfinite(root[axis])) return fail("Non-finite BVH root");
        }
        if (!anchored) {
            dx = root[0];
            dz = root[2];
            anchored = true;
        }
        std::string row = format(root[0] - dx) + " " + format(root[1]) + " " +
                          format(root[2] - dz);
        for (size_t index = 3; index < tokens.size(); ++index) {
            row.push_back(' ');
            row += tokens[index];
        }
        output << row << '\n';
    }
    if (!anchored) return fail("Invalid BVH motion");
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

}  // namespace bvh_edit
