#include "biped_bvh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

#include "mixamo.h"

namespace biped_bvh {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kJoints = 52;
constexpr int kFrameValues = kJoints * 3 + 3;
// The reference reads the whole file in bounded slices; these mirror its limits.
constexpr size_t kMaxLine = 65536;
constexpr int kMaxHierarchyLines = 4096;

const std::map<std::string, std::string>& bone_names() {
    static const std::map<std::string, std::string> names = [] {
        std::map<std::string, std::string> table{
            {"Hips", "Hips"},
            {"Spine", "Chest"},
            {"Spine1", "Chest2"},
            {"Spine2", "Chest3"},
            {"Neck", "Neck"},
            {"Head", "Head"},
        };
        const std::array<std::array<const char*, 2>, 8> limbs{{
            {"UpLeg", "Hip"},
            {"Leg", "Knee"},
            {"Foot", "Ankle"},
            {"ToeBase", "Toe"},
            {"Shoulder", "Collar"},
            {"Arm", "Shoulder"},
            {"ForeArm", "Elbow"},
            {"Hand", "Wrist"},
        }};
        const std::array<const char*, 5> fingers{{"Thumb", "Index", "Middle", "Ring", "Pinky"}};
        for (const char* side : {"Left", "Right"}) {
            for (const auto& limb : limbs)
                table[std::string(side) + limb[0]] = std::string(side) + limb[1];
            for (size_t digit = 0; digit < fingers.size(); ++digit) {
                for (int segment = 1; segment <= 3; ++segment) {
                    std::string source = std::string(side) + "Hand" + fingers[digit] +
                                         std::to_string(segment);
                    std::string target =
                        std::string(side) + "Finger" + std::to_string(digit) +
                        (segment == 1 ? std::string() : std::to_string(segment - 1));
                    table[source] = target;
                }
            }
        }
        return table;
    }();
    return names;
}

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> tokens;
    std::istringstream stream(line);
    std::string token;
    while (stream >> token) tokens.push_back(token);
    return tokens;
}

std::string trimmed(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const size_t last = line.find_last_not_of(" \t\r\n");
    return line.substr(first, last - first + 1);
}

std::string indent_of(const std::string& line) {
    const size_t first = line.find_first_not_of(" \t");
    return first == std::string::npos ? std::string() : line.substr(0, first);
}

bool rotation_axis(const std::string& channel, int& axis) {
    if (channel.size() != 9 || channel.compare(1, 8, "rotation") != 0) return false;
    switch (channel[0]) {
        case 'X': axis = 0; return true;
        case 'Y': axis = 1; return true;
        case 'Z': axis = 2; return true;
        default: return false;
    }
}

void axis_matrix(int axis, double angle, double* out) {
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    double matrix[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const int first = (axis + 1) % 3;
    const int second = (axis + 2) % 3;
    matrix[first * 3 + first] = cosine;
    matrix[first * 3 + second] = -sine;
    matrix[second * 3 + first] = sine;
    matrix[second * 3 + second] = cosine;
    std::copy(matrix, matrix + 9, out);
}

void multiply(const double* first, const double* second, double* out) {
    double product[9];
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            product[row * 3 + column] = first[row * 3] * second[column] +
                                        first[row * 3 + 1] * second[3 + column] +
                                        first[row * 3 + 2] * second[6 + column];
    std::copy(product, product + 9, out);
}

// `scipy.spatial.transform.Rotation.from_euler(order, angles)`: uppercase letters
// are intrinsic, so the matrix is the product of the axis rotations in order.
void from_euler(const std::string& order, const double* angles, double* out) {
    double matrix[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    for (size_t index = 0; index < order.size(); ++index) {
        const int axis = order[index] == 'X' ? 0 : (order[index] == 'Y' ? 1 : 2);
        double rotation[9];
        axis_matrix(axis, angles[index], rotation);
        multiply(matrix, rotation, matrix);
    }
    std::copy(matrix, matrix + 9, out);
}

// numpy rounds halves to even, which is what std::nearbyint does in the default
// rounding mode.
double turns(double value) { return std::nearbyint(value / (2.0 * kPi)); }

double distance(const std::array<double, 3>& left, const std::array<double, 3>& right) {
    const double x = left[0] - right[0];
    const double y = left[1] - right[1];
    const double z = left[2] - right[2];
    return std::sqrt(x * x + y * y + z * z);
}

void write_row(std::ofstream& out, const std::vector<double>& values) {
    std::string line;
    line.reserve(values.size() * 13);
    char field[32];
    for (size_t index = 0; index < values.size(); ++index) {
        if (index) line.push_back(' ');
        std::snprintf(field, sizeof(field), "%.9f", values[index]);
        line += field;
    }
    line.push_back('\n');
    out.write(line.data(), static_cast<std::streamsize>(line.size()));
}

}  // namespace

bool convert(const std::string& source, const std::string& target, std::string& error) {
    error.clear();
    std::ifstream input(source, std::ios::binary);
    if (!input) {
        error = "cannot open " + source;
        return false;
    }
    std::ofstream output(target, std::ios::binary | std::ios::trunc);
    if (!output) {
        error = "cannot write " + target;
        return false;
    }
    const std::map<std::string, std::string>& names = bone_names();
    std::vector<std::string> orders;  // source channel order per joint
    std::set<std::string> seen;
    bool hierarchy_end = false;
    for (int line_count = 0; line_count < kMaxHierarchyLines; ++line_count) {
        std::string line;
        if (!std::getline(input, line)) break;
        if (line.size() > kMaxLine) {
            error = "Invalid BVH hierarchy";
            return false;
        }
        const std::vector<std::string> tokens = split(line);
        if (!tokens.empty() && (tokens[0] == "ROOT" || tokens[0] == "JOINT")) {
            if (tokens.size() != 2) {
                error = "Invalid BVH joint declaration";
                return false;
            }
            const std::string& name = tokens[1];
            const auto mapped = names.find(name);
            if (mapped == names.end()) {
                error = "Unsupported Biped bone: " + name;
                return false;
            }
            if (seen.count(name) || (seen.empty() && tokens[0] != "ROOT") ||
                (!seen.empty() && tokens[0] == "ROOT")) {
                error = "Invalid BVH hierarchy root or duplicate joint";
                return false;
            }
            if (seen.empty() && name != "Hips") {
                error = "Expected Hips as BVH root";
                return false;
            }
            seen.insert(name);
            // Replace only the name token, keeping the rest of the line intact.
            const size_t at = line.find(name);
            line.replace(at, name.size(), mapped->second);
        } else if (!tokens.empty() && tokens[0] == "CHANNELS") {
            if (tokens.size() < 2) {
                error = "Invalid BVH channels";
                return false;
            }
            int count = 0;
            try {
                count = std::stoi(tokens[1]);
            } catch (...) {
                error = "Invalid BVH channels";
                return false;
            }
            const size_t first_rotation = orders.empty() ? 5 : 2;
            if (tokens.size() <= first_rotation) {
                error = "Unsupported BVH channels";
                return false;
            }
            if (orders.empty() &&
                (tokens[2] != "Xposition" || tokens[3] != "Yposition" ||
                 tokens[4] != "Zposition")) {
                error = "Unsupported BVH root translation channels";
                return false;
            }
            std::string order;
            std::array<bool, 3> used{{false, false, false}};
            for (size_t index = first_rotation; index < tokens.size(); ++index) {
                int axis = 0;
                if (!rotation_axis(tokens[index], axis)) {
                    error = "Unsupported BVH channels";
                    return false;
                }
                used[static_cast<size_t>(axis)] = true;
                order.push_back(static_cast<char>('X' + axis));
            }
            const int expected = orders.empty() ? 6 : 3;
            if (count != expected || !used[0] || !used[1] || !used[2]) {
                error = "Unsupported BVH channels";
                return false;
            }
            orders.push_back(order);
            line = indent_of(line) +
                   (orders.size() == 1
                        ? "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
                        : "CHANNELS 3 Zrotation Xrotation Yrotation");
        }
        output << line << '\n';
        if (trimmed(line) == "MOTION") {
            hierarchy_end = true;
            break;
        }
    }
    if (!hierarchy_end) {
        error = "BVH hierarchy too large";
        return false;
    }
    if (static_cast<int>(orders.size()) != kJoints ||
        static_cast<int>(seen.size()) != kJoints || seen.size() != names.size()) {
        error = "Expected complete source skeleton";
        return false;
    }
    std::string count_line;
    std::string time_line;
    if (!std::getline(input, count_line) || !std::getline(input, time_line)) {
        error = "Invalid BVH header";
        return false;
    }
    if (count_line.rfind("Frames:", 0) != 0 || time_line.rfind("Frame Time:", 0) != 0) {
        error = "Invalid BVH header";
        return false;
    }
    int frames = 0;
    double step = 0.0;
    try {
        frames = std::stoi(count_line.substr(count_line.find(':') + 1));
        step = std::stod(time_line.substr(time_line.find(':') + 1));
    } catch (...) {
        error = "Invalid BVH timing";
        return false;
    }
    if (frames < 1 || !std::isfinite(step) || step <= 0.0) {
        error = "Invalid BVH timing";
        return false;
    }
    output << count_line << '\n' << time_line << '\n';
    std::vector<std::array<double, 3>> previous(static_cast<size_t>(kJoints),
                                                std::array<double, 3>{{0.0, 0.0, 0.0}});
    std::vector<double> values(static_cast<size_t>(kFrameValues));
    for (int frame = 0; frame < frames; ++frame) {
        std::string line;
        if (!std::getline(input, line)) {
            error = "Invalid BVH frame";
            return false;
        }
        if (line.size() > kMaxLine) {
            error = "BVH frame too large";
            return false;
        }
        const std::vector<std::string> tokens = split(line);
        if (static_cast<int>(tokens.size()) != kFrameValues) {
            error = "Invalid BVH frame";
            return false;
        }
        for (int index = 0; index < kFrameValues; ++index) {
            try {
                values[static_cast<size_t>(index)] = std::stod(tokens[static_cast<size_t>(index)]);
            } catch (...) {
                error = "Invalid BVH frame";
                return false;
            }
            if (!std::isfinite(values[static_cast<size_t>(index)])) {
                error = "Non-finite BVH motion";
                return false;
            }
        }
        for (int joint = 0; joint < kJoints; ++joint) {
            const size_t column = static_cast<size_t>(3 + 3 * joint);
            double degrees[3] = {values[column], values[column + 1], values[column + 2]};
            double radians[3];
            for (int axis = 0; axis < 3; ++axis) radians[axis] = degrees[axis] * kPi / 180.0;
            double matrix[9];
            from_euler(orders[static_cast<size_t>(joint)], radians, matrix);
            double angles[3];
            mixamo::euler_axes(matrix, 2, 0, 1, false, angles);
            std::array<double, 3>& last = previous[static_cast<size_t>(joint)];
            // Every Euler triple has a second solution: first axis shifted by half
            // a turn, middle mirrored, last shifted by half a turn. Both are
            // unwrapped against the previous frame and the closer one is kept.
            std::array<double, 3> plain{{angles[0], angles[1], angles[2]}};
            std::array<double, 3> flipped{{angles[0] + kPi, kPi - angles[1],
                                          angles[2] + kPi}};
            for (int axis = 0; axis < 3; ++axis) {
                const size_t at = static_cast<size_t>(axis);
                plain[at] += 2.0 * kPi * turns(last[at] - plain[at]);
                flipped[at] += 2.0 * kPi * turns(last[at] - flipped[at]);
            }
            const std::array<double, 3> chosen =
                distance(plain, last) <= distance(flipped, last) ? plain : flipped;
            last = chosen;
            values[column] = chosen[0] * 180.0 / kPi;
            values[column + 1] = chosen[1] * 180.0 / kPi;
            values[column + 2] = chosen[2] * 180.0 / kPi;
        }
        write_row(output, values);
    }
    // Anything past the last frame means the frame count and the data disagree.
    std::string trailing;
    if (input.peek() != std::char_traits<char>::eof()) {
        error = "Unexpected BVH trailing data";
        return false;
    }
    output.flush();
    if (!output) {
        error = "cannot write " + target;
        return false;
    }
    return true;
}

}  // namespace biped_bvh
