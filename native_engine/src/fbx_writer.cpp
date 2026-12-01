#include "fbx_writer.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "mixamo.h"

namespace fbx_writer {
namespace {

constexpr int kVersion = 7400;
constexpr int64_t kTicks = 46186158000LL;
constexpr double kPi = 3.14159265358979323846;
// The take carries its own joint count: a character rig is written with the
// same writer the 52-bone source export uses, so nothing here may assume 52.

// The reference appends a NUL, a class tag byte and the class name to every
// object name; the bytes are part of the format, not decoration.
const std::string kModelSuffix("\0\1Model", 7);
const std::string kNodeAttributeSuffix("\0\1NodeAttribute", 15);
const std::string kEndModelSuffix("_end\0\1Model", 11);
const std::string kEndAttributeSuffix("_end\0\1NodeAttribute", 19);
const std::string kPoseSuffix("\0\1Pose", 6);
const std::string kAnimStackSuffix("\0\1AnimStack", 11);
const std::string kAnimLayerSuffix("\0\1AnimLayer", 11);
const std::string kAnimCurveNodeSuffix("\0\1AnimCurveNode", 15);
const std::string kAnimCurveSuffix("\0\1AnimCurve", 11);

const char kFirstFooterMagic[16] = {'\xfa', '\xbc', '\xab', '\x09', '\xd0', '\xc8', '\xd4', '\x66',
                                    '\xb1', '\x76', '\xfb', '\x83', '\x1c', '\xf7', '\x26', '\x7e'};
const char kSecondFooterMagic[16] = {'\xf8', '\x5a', '\x8c', '\x6a', '\xde', '\xf5', '\xd9', '\x7e',
                                     '\xec', '\xe9', '\x0c', '\xe3', '\x75', '\x8f', '\x29', '\x0b'};

// --- little-endian byte helpers ---------------------------------------------
void put_u32(std::string& out, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8)
        out.push_back(static_cast<char>((value >> shift) & 0xFF));
}

void put_u64(std::string& out, uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8)
        out.push_back(static_cast<char>((value >> shift) & 0xFF));
}

void put_f64(std::string& out, double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    put_u64(out, bits);
}

uint32_t adler32(const uint8_t* data, size_t size) {
    uint32_t low = 1, high = 0;
    for (size_t index = 0; index < size; ++index) {
        low = (low + data[index]) % 65521;
        high = (high + low) % 65521;
    }
    return (high << 16) | low;
}

// A zlib stream built from stored deflate blocks: valid for every reader, which
// is all the file needs (nothing here ships a decompressor).
std::string zlib_stored(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    std::string out;
    out.push_back(static_cast<char>(0x78));
    out.push_back(static_cast<char>(0x01));
    size_t offset = 0;
    do {
        const size_t chunk = size - offset > 65535 ? 65535 : size - offset;
        out.push_back(static_cast<char>(offset + chunk >= size ? 1 : 0));
        // A stored block carries its length and its one's complement, 16 bits each.
        out.push_back(static_cast<char>(chunk & 0xFF));
        out.push_back(static_cast<char>((chunk >> 8) & 0xFF));
        const uint32_t complement = static_cast<uint32_t>(~chunk & 0xFFFF);
        out.push_back(static_cast<char>(complement & 0xFF));
        out.push_back(static_cast<char>((complement >> 8) & 0xFF));
        out.append(reinterpret_cast<const char*>(bytes + offset), chunk);
        offset += chunk;
    } while (offset < size);
    // The zlib trailer is the uncompressed-data checksum, most significant byte first.
    const uint32_t check = adler32(bytes, size);
    for (int shift = 24; shift >= 0; shift -= 8)
        out.push_back(static_cast<char>((check >> shift) & 0xFF));
    return out;
}

// --- properties -------------------------------------------------------------
struct Props {
    std::string bytes;
    int count = 0;
};

void add_string(Props& props, const std::string& value) {
    props.bytes.push_back('S');
    put_u32(props.bytes, static_cast<uint32_t>(value.size()));
    props.bytes += value;
    ++props.count;
}

void add_i32(Props& props, int value) {
    props.bytes.push_back('I');
    put_u32(props.bytes, static_cast<uint32_t>(value));
    ++props.count;
}

void add_i64(Props& props, int64_t value) {
    props.bytes.push_back('L');
    put_u64(props.bytes, static_cast<uint64_t>(value));
    ++props.count;
}

void add_f64(Props& props, double value) {
    props.bytes.push_back('D');
    put_f64(props.bytes, value);
    ++props.count;
}

// Arrays carry (count, encoding, deflated byte length) after their type code. The
// payload below is a zlib stream, so the encoding has to say so (1); a reader that
// believes it is raw reads the wrong number of bytes and rejects the file.
void add_array(Props& props, char code, const void* data, size_t count, size_t itemsize) {
    const std::string packed = zlib_stored(data, count * itemsize);
    props.bytes.push_back(code);
    put_u32(props.bytes, static_cast<uint32_t>(count));
    put_u32(props.bytes, 1);  // deflate
    put_u32(props.bytes, static_cast<uint32_t>(packed.size()));
    props.bytes += packed;
    ++props.count;
}

void add_f32_array(Props& props, const float* values, size_t count) {
    add_array(props, 'f', values, count, sizeof(float));
}

void add_i32_array(Props& props, const int32_t* values, size_t count) {
    add_array(props, 'i', values, count, sizeof(int32_t));
}

void add_i64_array(Props& props, const int64_t* values, size_t count) {
    add_array(props, 'l', values, count, sizeof(int64_t));
}

void add_f64_array(Props& props, const double* values, size_t count) {
    add_array(props, 'd', values, count, sizeof(double));
}

// --- elements ---------------------------------------------------------------
struct Element {
    std::string name;
    Props props;
    std::vector<Element> children;
};

Element element(const std::string& name) {
    Element node;
    node.name = name;
    return node;
}

// A bare integer property is the reference's int64 encoding.
Element with_int(const std::string& name, int64_t value) {
    Element node = element(name);
    add_i64(node.props, value);
    return node;
}

Element with_string(const std::string& name, const std::string& value) {
    Element node = element(name);
    add_string(node.props, value);
    return node;
}

Element with_double(const std::string& name, double value) {
    Element node = element(name);
    add_f64(node.props, value);
    return node;
}

// One `P` record: name, kind, subtype, flags, then the values. The subtype comes
// from the kind for `int` and `double` only, as the reference derives it.
Element property(const std::string& name, const std::string& kind,
                 const std::vector<int>& integers, const std::vector<double>& doubles,
                 const std::string& flags = "") {
    Element record = element("P");
    add_string(record.props, name);
    add_string(record.props, kind);
    add_string(record.props, kind == "int" ? "Integer" : (kind == "double" ? "Number" : ""));
    add_string(record.props, flags);
    for (const int value : integers) add_i32(record.props, value);
    for (const double value : doubles) add_f64(record.props, value);
    return record;
}

Element int_property(const std::string& name, const std::string& kind, int value) {
    return property(name, kind, {value}, {});
}

Element number_property(const std::string& name, const std::string& kind, double value) {
    return property(name, kind, {}, {value});
}

// A `P` record whose value is text — `ApertureMode` is one, and its value is a word.
Element text_property(const std::string& name, const std::string& kind,
                      const std::string& value) {
    Element record = element("P");
    add_string(record.props, name);
    add_string(record.props, kind);
    add_string(record.props, "");
    add_string(record.props, "A");
    add_string(record.props, value);
    return record;
}

// `KTime` values stay plain integers, which the reference encodes as int64.
Element time_property(const std::string& name, int64_t value) {
    Element record = element("P");
    add_string(record.props, name);
    add_string(record.props, "KTime");
    add_string(record.props, "");
    add_string(record.props, "");
    add_i64(record.props, value);
    return record;
}

Element empty_properties() { return element("Properties70"); }

// 13 header bytes patched with the sizes once the children are known, then the
// name, the properties and the children. Children are written into the same
// buffer, because every record stores its absolute end offset.
bool serialize(const Element& node, std::string& out, std::string& error) {
    const size_t start = out.size();
    out.append(13, '\0');
    out += node.name;
    out += node.props.bytes;
    for (const Element& child : node.children)
        if (!serialize(child, out, error)) return false;
    if (!node.children.empty()) out.append(13, '\0');
    const size_t end = out.size();
    if (end >= (1ull << 32)) {
        error = "the FBX exceeds the 4 GiB format limit";
        return false;
    }
    const uint32_t header[3] = {static_cast<uint32_t>(end), static_cast<uint32_t>(node.props.count),
                                static_cast<uint32_t>(node.props.bytes.size())};
    for (int index = 0; index < 3; ++index)
        for (int shift = 0; shift < 32; shift += 8)
            out[start + static_cast<size_t>(index) * 4 + static_cast<size_t>(shift / 8)] =
                static_cast<char>((header[index] >> shift) & 0xFF);
    out[start + 12] = static_cast<char>(node.name.size());
    return true;
}

// --- 3x3 helpers ------------------------------------------------------------
using Vec3 = std::array<double, 3>;

void mat3_mul(const double* first, const double* second, double* out) {
    double result[9];
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int inner = 0; inner < 3; ++inner)
                sum += first[row * 3 + inner] * second[inner * 3 + column];
            result[row * 3 + column] = sum;
        }
    std::memcpy(out, result, sizeof(result));
}

// first^T * second, what the reference writes as `a.swapaxes(-1,-2) @ b`.
void mat3_mul_transposed(const double* first, const double* second, double* out) {
    double result[9];
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int inner = 0; inner < 3; ++inner)
                sum += first[inner * 3 + row] * second[inner * 3 + column];
            result[row * 3 + column] = sum;
        }
    std::memcpy(out, result, sizeof(result));
}

Vec3 mat3_vec(const double* matrix, const Vec3& vector) {
    return {matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
            matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2],
            matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2]};
}

Vec3 mat3_tvec(const double* matrix, const Vec3& vector) {
    return {matrix[0] * vector[0] + matrix[3] * vector[1] + matrix[6] * vector[2],
            matrix[1] * vector[0] + matrix[4] * vector[1] + matrix[7] * vector[2],
            matrix[2] * vector[0] + matrix[5] * vector[1] + matrix[8] * vector[2]};
}

const double* joint_transform(const std::vector<double>& frames, int joints, int frame, int joint) {
    return frames.data() + (static_cast<size_t>(frame) * static_cast<size_t>(joints) +
                            static_cast<size_t>(joint)) * 16;
}

// The rotation part as a packed 3x3; the stored transforms carry a fourth row
// and column, so they cannot be handed to the 3x3 helpers directly.
void joint_rotation(const std::vector<double>& frames, int joints, int frame, int joint,
                   double* out) {
    const double* matrix = joint_transform(frames, joints, frame, joint);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) out[row * 3 + column] = matrix[row * 4 + column];
}

Vec3 joint_position(const std::vector<double>& frames, int joints, int frame, int joint) {
    const double* matrix = joint_transform(frames, joints, frame, joint);
    return {matrix[3], matrix[7], matrix[11]};
}

// A bone name travels as bytes in FBX, and MMD rigs name their bones in Japanese (下半身,
// ひじ.L): refusing every byte above 0x7F refused every MMD character. What is genuinely
// illegal is the separator the format splits compound names on, control bytes, and a
// multi-byte sequence that is not valid UTF-8 — a name decoded wrongly has to fail here
// rather than in the reader.
bool name_bytes_ok(const std::string& name) {
    if (name.empty()) return false;
    size_t index = 0;
    while (index < name.size()) {
        const auto value = static_cast<unsigned char>(name[index]);
        if (value < 0x20 || value == 0x7F || value == ':') return false;
        if (value < 0x80) {
            ++index;
            continue;
        }
        size_t extra = 0;
        if ((value & 0xE0) == 0xC0) extra = 1;
        else if ((value & 0xF0) == 0xE0) extra = 2;
        else if ((value & 0xF8) == 0xF0) extra = 3;
        else return false;
        if (index + extra >= name.size()) return false;
        for (size_t step = 1; step <= extra; ++step)
            if ((static_cast<unsigned char>(name[index + step]) & 0xC0) != 0x80) return false;
        index += extra + 1;
    }
    return true;
}

bool orthonormal(const double* matrix) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int inner = 0; inner < 3; ++inner)
                sum += matrix[inner * 3 + row] * matrix[inner * 3 + column];
            if (std::abs(sum - (row == column ? 1.0 : 0.0)) > 1e-5) return false;
        }
    return true;
}

}  // namespace

void euler_degrees(const double* matrix, double* angles) {
    double radians[3] = {0.0, 0.0, 0.0};
    mixamo::euler_axes(matrix, 0, 1, 2, true, radians);
    for (int index = 0; index < 3; ++index) angles[index] = radians[index] * 180.0 / kPi;
}

void continuous_angles(std::vector<std::array<double, 3>>& angles) {
    std::array<double, 3> previous{0.0, 0.0, 0.0};
    for (auto& frame : angles) {
        std::array<double, 3> first = frame;
        std::array<double, 3> flipped = frame;
        flipped[0] += kPi;
        flipped[1] = kPi - flipped[1];
        flipped[2] += kPi;
        double distance_first = 0.0, distance_flipped = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            first[static_cast<size_t>(axis)] +=
                2.0 * kPi * std::nearbyint((previous[static_cast<size_t>(axis)] -
                                            first[static_cast<size_t>(axis)]) / (2.0 * kPi));
            flipped[static_cast<size_t>(axis)] +=
                2.0 * kPi * std::nearbyint((previous[static_cast<size_t>(axis)] -
                                            flipped[static_cast<size_t>(axis)]) / (2.0 * kPi));
            const double move_first = first[static_cast<size_t>(axis)] - previous[static_cast<size_t>(axis)];
            const double move_flipped = flipped[static_cast<size_t>(axis)] - previous[static_cast<size_t>(axis)];
            distance_first += move_first * move_first;
            distance_flipped += move_flipped * move_flipped;
        }
        frame = distance_first <= distance_flipped ? first : flipped;
        previous = frame;
    }
}

bool write(const std::string& path, const Take& take, std::string& error) {
    const int count = take.count;
    const int joints = static_cast<int>(take.names.size());
    if (count < 1 || !std::isfinite(take.fps) || take.fps <= 0.0) {
        error = "invalid frame count or timing";
        return false;
    }
    if (joints < 2 || take.parents.size() != take.names.size() || take.parents[0] != -1) {
        error = "expected a hierarchy with one root first and a parent per bone";
        return false;
    }
    for (int joint = 0; joint < joints; ++joint) {
        if (!name_bytes_ok(take.names[static_cast<size_t>(joint)])) {
            error = "invalid bone name";
            return false;
        }
        const int parent = take.parents[static_cast<size_t>(joint)];
        if (joint > 0 && (parent < 0 || parent >= joint)) {
            error = "invalid bone parents";
            return false;
        }
    }
    if (take.rest.size() != joints || take.tip.size() != joints ||
        take.rest_frames.size() != joints * 9 ||
        take.display.size() != joints * 9) {
        error = "invalid rest dimensions";
        return false;
    }
    if (take.frames.size() != static_cast<size_t>(count) * joints * 16) {
        error = "invalid frame dimensions";
        return false;
    }
    if (!name_bytes_ok(take.rig_name)) {
        error = "invalid rig name";
        return false;
    }
    for (const double value : take.frames)
        if (!std::isfinite(value)) {
            error = "the motion is not finite";
            return false;
        }
    for (int joint = 0; joint < joints; ++joint) {
        if (!orthonormal(&take.rest_frames[joint * 9]) || !orthonormal(&take.display[joint * 9])) {
            error = "invalid rest rotation";
            return false;
        }
        for (int axis = 0; axis < 3; ++axis)
            if (!std::isfinite(take.rest[static_cast<size_t>(joint)][static_cast<size_t>(axis)]) ||
                !std::isfinite(take.tip[static_cast<size_t>(joint)][static_cast<size_t>(axis)])) {
                error = "invalid rest data";
                return false;
            }
    }
    // The scene transform is a rigid 4x4: check its rotation and its last row.
    double rotation[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            rotation[row * 3 + column] = take.transform[row * 4 + column];
    if (!orthonormal(rotation) || std::abs(take.transform[12]) > 1e-9 ||
        std::abs(take.transform[13]) > 1e-9 || std::abs(take.transform[14]) > 1e-9 ||
        std::abs(take.transform[15] - 1.0) > 1e-9) {
        error = "invalid scene transform";
        return false;
    }

    // Rest data in each bone's own frame: what the node defaults carry.
    std::vector<double> local_rest(joints * 9);
    std::vector<double> source_offsets(joints * 3);
    for (int joint = 0; joint < joints; ++joint) {
        const int parent = take.parents[static_cast<size_t>(joint)];
        if (parent < 0) {
            std::memcpy(&local_rest[static_cast<size_t>(joint) * 9],
                        &take.rest_frames[static_cast<size_t>(joint) * 9], sizeof(double) * 9);
            std::memcpy(&source_offsets[static_cast<size_t>(joint) * 3],
                        take.rest[static_cast<size_t>(joint)].data(), sizeof(double) * 3);
            continue;
        }
        const double* parent_frames = &take.rest_frames[static_cast<size_t>(parent) * 9];
        mat3_mul_transposed(parent_frames, &take.rest_frames[static_cast<size_t>(joint) * 9],
                            &local_rest[static_cast<size_t>(joint) * 9]);
        const Vec3 child = take.rest[static_cast<size_t>(joint)];
        const Vec3 origin = take.rest[static_cast<size_t>(parent)];
        const Vec3 offset = mat3_tvec(parent_frames, {child[0] - origin[0], child[1] - origin[1],
                                                      child[2] - origin[2]});
        std::memcpy(&source_offsets[static_cast<size_t>(joint) * 3], offset.data(),
                    sizeof(double) * 3);
    }

    std::vector<Element> objects;
    std::vector<Element> connections;
    const auto link = [&connections](int64_t child, int64_t parent, const std::string& property_name) {
        Element record = element("C");
        add_string(record.props, property_name.empty() ? "OO" : "OP");
        add_i64(record.props, child);
        add_i64(record.props, parent);
        if (!property_name.empty()) add_string(record.props, property_name);
        connections.push_back(std::move(record));
    };

    // The armature container: an empty model, not an extra animated bone.
    Element rig_model = element("Model");
    add_i64(rig_model.props, 900);
    add_string(rig_model.props, take.rig_name + kModelSuffix);
    add_string(rig_model.props, "Null");
    rig_model.children.push_back(with_int("Version", 232));
    rig_model.children.push_back(empty_properties());
    objects.push_back(std::move(rig_model));
    link(900, 0, "");

    for (int joint = 0; joint < joints; ++joint) {
        const int parent = take.parents[static_cast<size_t>(joint)];
        Element model = element("Model");
        add_i64(model.props, 1000 + joint);
        add_string(model.props, take.names[static_cast<size_t>(joint)] + kModelSuffix);
        add_string(model.props, "LimbNode");
        model.children.push_back(with_int("Version", 232));
        Element values = empty_properties();
        const double* offset = &source_offsets[static_cast<size_t>(joint) * 3];
        values.children.push_back(
            property("Lcl Translation", "Lcl Translation", {}, {offset[0], offset[1], offset[2]}, "A"));
        values.children.push_back(property("Lcl Rotation", "Lcl Rotation", {}, {0.0, 0.0, 0.0}, "A"));
        values.children.push_back(property("Lcl Scaling", "Lcl Scaling", {}, {1.0, 1.0, 1.0}, "A"));
        double euler[3] = {0.0, 0.0, 0.0};
        euler_degrees(&local_rest[static_cast<size_t>(joint) * 9], euler);
        values.children.push_back(
            property("PreRotation", "Vector3D", {}, {euler[0], euler[1], euler[2]}));
        values.children.push_back(property("RotationActive", "bool", {1}, {}));
        values.children.push_back(int_property("RotationOrder", "enum", 0));
        values.children.push_back(int_property("InheritType", "enum", 1));
        model.children.push_back(std::move(values));
        objects.push_back(std::move(model));

        Element attribute = element("NodeAttribute");
        add_i64(attribute.props, 2000 + joint);
        add_string(attribute.props, take.names[static_cast<size_t>(joint)] + kNodeAttributeSuffix);
        add_string(attribute.props, "LimbNode");
        attribute.children.push_back(with_string("TypeFlags", "Skeleton"));
        objects.push_back(std::move(attribute));
        link(2000 + joint, 1000 + joint, "");
        link(1000 + joint, parent < 0 ? 900 : 1000 + parent, "");
    }

    // Leaf markers keep the terminal lengths an importer would otherwise lose.
    std::vector<bool> has_children(joints, false);
    for (int joint = 1; joint < joints; ++joint)
        if (take.parents[static_cast<size_t>(joint)] >= 0)
            has_children[static_cast<size_t>(take.parents[static_cast<size_t>(joint)])] = true;
    for (int joint = 0; joint < joints; ++joint) {
        if (has_children[static_cast<size_t>(joint)]) continue;
        Element marker = element("Model");
        add_i64(marker.props, 3000 + joint);
        add_string(marker.props, take.names[static_cast<size_t>(joint)] + kEndModelSuffix);
        add_string(marker.props, "LimbNode");
        marker.children.push_back(with_int("Version", 232));
        Element values = empty_properties();
        const Vec3 tip = take.tip[static_cast<size_t>(joint)];
        values.children.push_back(
            property("Lcl Translation", "Lcl Translation", {}, {tip[0], tip[1], tip[2]}, "A"));
        marker.children.push_back(std::move(values));
        objects.push_back(std::move(marker));

        Element attribute = element("NodeAttribute");
        add_i64(attribute.props, 4000 + joint);
        add_string(attribute.props, take.names[static_cast<size_t>(joint)] + kEndAttributeSuffix);
        add_string(attribute.props, "LimbNode");
        attribute.children.push_back(with_string("TypeFlags", "Skeleton"));
        objects.push_back(std::move(attribute));
        link(4000 + joint, 3000 + joint, "");
        link(3000 + joint, 1000 + joint, "");
    }

    // The bind pose is stored explicitly as well as in the node defaults.
    Element pose = element("Pose");
    add_i64(pose.props, 5000);
    add_string(pose.props, "BindPose" + kPoseSuffix);
    add_string(pose.props, "BindPose");
    pose.children.push_back(with_string("Type", "BindPose"));
    pose.children.push_back(with_int("Version", 100));
    {
        std::vector<Element> nodes;
        Element scene = element("PoseNode");
        scene.children.push_back(with_int("Node", 900));
        const double identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        Props identity_values;
        add_f64_array(identity_values, identity, 16);
        scene.children.push_back(element("Matrix"));
        scene.children.back().props = std::move(identity_values);
        nodes.push_back(std::move(scene));
        for (int joint = 0; joint < joints; ++joint) {
            // M row-major; the file stores the column-major flattening of M.
            double values[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    values[column * 4 + row] =
                        take.rest_frames[static_cast<size_t>(joint) * 9 + row * 3 + column];
            for (int row = 0; row < 3; ++row)
                values[12 + row] = take.rest[static_cast<size_t>(joint)][static_cast<size_t>(row)];
            Element node = element("PoseNode");
            node.children.push_back(with_int("Node", 1000 + joint));
            Props matrix_values;
            add_f64_array(matrix_values, values, 16);
            node.children.push_back(element("Matrix"));
            node.children.back().props = std::move(matrix_values);
            nodes.push_back(std::move(node));
        }
        pose.children.push_back(with_int("NbPoseNodes", static_cast<int64_t>(nodes.size())));
        for (Element& node : nodes) pose.children.push_back(std::move(node));
    }
    objects.push_back(std::move(pose));

    // The camera the shot was filmed with, when the caller has one. It hangs under the scene
    // root rather than the armature, so an importer places it in the world the joints live in;
    // position and rotation animate, while the lens is a static property of the attribute.
    int64_t camera_model = -1;
    if (take.camera.present) {
        camera_model = 7000;
        const int64_t camera_attribute = 7001;
        double first[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        if (take.camera.frames.size() >= 16)
            for (int cell = 0; cell < 16; ++cell)
                first[cell] = take.camera.frames[static_cast<size_t>(cell)];
        double basis[9];
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                basis[row * 3 + column] = first[row * 4 + column];
        double euler[3] = {0.0, 0.0, 0.0};
        euler_degrees(basis, euler);

        Element model = element("Model");
        add_i64(model.props, camera_model);
        add_string(model.props, "Camera" + kModelSuffix);
        add_string(model.props, "Camera");
        model.children.push_back(with_int("Version", 232));
        Element values = empty_properties();
        values.children.push_back(property("Lcl Translation", "Lcl Translation", {},
                                           {first[3], first[7], first[11]}, "A"));
        values.children.push_back(property("Lcl Rotation", "Lcl Rotation", {},
                                           {euler[0], euler[1], euler[2]}, "A"));
        values.children.push_back(property("Lcl Scaling", "Lcl Scaling", {},
                                           {1.0, 1.0, 1.0}, "A"));
        // The same rotation contract the joints carry: without it an importer falls back to its
        // own camera default, which is a quarter turn the file never asked for.
        values.children.push_back(property("PreRotation", "Vector3D", {}, {0.0, 0.0, 0.0}));
        values.children.push_back(property("RotationActive", "bool", {1}, {}));
        values.children.push_back(int_property("RotationOrder", "enum", 0));
        values.children.push_back(int_property("InheritType", "enum", 1));
        model.children.push_back(std::move(values));
        objects.push_back(std::move(model));

        Element attribute = element("NodeAttribute");
        add_i64(attribute.props, camera_attribute);
        add_string(attribute.props, "Camera" + kNodeAttributeSuffix);
        add_string(attribute.props, "Camera");
        attribute.children.push_back(with_string("TypeFlags", "Camera"));
        Element lens = empty_properties();
        lens.children.push_back(number_property("FocalLength", "Number", take.camera.focal_mm));
        lens.children.push_back(number_property("FilmWidth", "Number", take.camera.film_mm));
        lens.children.push_back(number_property("FilmHeight", "Number", take.camera.film_mm));
        lens.children.push_back(number_property("NearPlane", "Number", 0.01));
        lens.children.push_back(number_property("FarPlane", "Number", 10000.0));
        lens.children.push_back(text_property("ApertureMode", "enum", "Horizontal"));
        attribute.children.push_back(std::move(lens));
        objects.push_back(std::move(attribute));
        link(camera_attribute, camera_model, "");
        link(camera_model, 900, "");
    }

    // Times are 64-bit ticks; zero-based keys import at frame 1 in Blender.
    const int keys = count + (take.prepend_tpose ? 1 : 0);
    std::vector<int64_t> times(static_cast<size_t>(keys));
    for (int index = 0; index < keys; ++index)
        times[static_cast<size_t>(index)] = static_cast<int64_t>(
            std::nearbyint(static_cast<double>(index) * static_cast<double>(kTicks) / take.fps));
    const int64_t stop = times.back();

    Element stack = element("AnimationStack");
    add_i64(stack.props, 6000);
    add_string(stack.props, "Motion" + kAnimStackSuffix);
    add_string(stack.props, "");
    {
        Element values = empty_properties();
        values.children.push_back(time_property("LocalStart", 0));
        values.children.push_back(time_property("LocalStop", stop));
        values.children.push_back(time_property("ReferenceStart", 0));
        values.children.push_back(time_property("ReferenceStop", stop));
        stack.children.push_back(std::move(values));
    }
    objects.push_back(std::move(stack));

    Element layer = element("AnimationLayer");
    add_i64(layer.props, 6001);
    add_string(layer.props, "BaseLayer" + kAnimLayerSuffix);
    add_string(layer.props, "");
    layer.children.push_back(empty_properties());
    objects.push_back(std::move(layer));
    link(6001, 6000, "");

    // Definitions reports the object count before the curves are appended.
    const size_t defined_objects = objects.size();

    int64_t next_id = 10000;
    const auto curves = [&](int64_t target, const std::string& property_name,
                           const std::string& label, const std::vector<double>& values) {
        const int64_t curve_node = next_id++;
        Element node = element("AnimationCurveNode");
        add_i64(node.props, curve_node);
        add_string(node.props, label + kAnimCurveNodeSuffix);
        add_string(node.props, "");
        Element defaults = empty_properties();
        for (const char axis : std::string("XYZ"))
            defaults.children.push_back(number_property(std::string("d|") + axis, "Number", 0.0));
        node.children.push_back(std::move(defaults));
        objects.push_back(std::move(node));
        link(curve_node, 6001, "");
        link(curve_node, target, property_name);

        const std::string axes("XYZ");
        for (size_t axis = 0; axis < 3; ++axis) {
            const int64_t curve = next_id++;
            std::vector<float> key_values(static_cast<size_t>(keys));
            for (int index = 0; index < keys; ++index)
                key_values[static_cast<size_t>(index)] =
                    static_cast<float>(values[static_cast<size_t>(index) * 3 + axis]);
            Element record = element("AnimationCurve");
            add_i64(record.props, curve);
            add_string(record.props, kAnimCurveSuffix);
            add_string(record.props, "");
            record.children.push_back(with_double("Default", values[axis]));
            record.children.push_back(with_int("KeyVer", 4008));
            Props time_values;
            add_i64_array(time_values, times.data(), times.size());
            record.children.push_back(element("KeyTime"));
            record.children.back().props = std::move(time_values);
            Props floats;
            add_f32_array(floats, key_values.data(), key_values.size());
            record.children.push_back(element("KeyValueFloat"));
            record.children.back().props = std::move(floats);
            const int32_t flags[1] = {4};
            Props flag_values;
            add_i32_array(flag_values, flags, 1);
            record.children.push_back(element("KeyAttrFlags"));
            record.children.back().props = std::move(flag_values);
            const float attributes[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            Props attribute_values;
            add_f32_array(attribute_values, attributes, 4);
            record.children.push_back(element("KeyAttrDataFloat"));
            record.children.back().props = std::move(attribute_values);
            const int32_t references[1] = {static_cast<int32_t>(keys)};
            Props reference_values;
            add_i32_array(reference_values, references, 1);
            record.children.push_back(element("KeyAttrRefCount"));
            record.children.back().props = std::move(reference_values);
            objects.push_back(std::move(record));
            link(curve, curve_node, std::string("d|") + axes[axis]);
        }
    };

    // The scene transform is 4x4; the maths below needs its packed rotation.
    const double* transform = take.transform.data();
    double transform_rotation[9];
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            transform_rotation[row * 3 + column] = transform[row * 4 + column];
    for (int joint = 0; joint < joints; ++joint) {
        const int parent = take.parents[static_cast<size_t>(joint)];
        const double* display = &take.display[static_cast<size_t>(joint) * 9];
        const bool moving = joint < static_cast<int>(take.translate.size()) &&
                            take.translate[static_cast<size_t>(joint)] != 0;
        std::vector<double> locals(static_cast<size_t>(keys) * 9, 0.0);
        std::vector<double> local_translation;
        if (moving) local_translation.assign(static_cast<size_t>(keys) * 3, 0.0);
        const int offset = take.prepend_tpose ? 1 : 0;
        if (take.prepend_tpose) {
            // The first key is the straight-arm bind pose. The node carries the
            // scene transform and its own display axes there, so folding its
            // PreRotation out leaves that frame, not the identity.
            if (parent < 0)
                mat3_mul(transform_rotation, display, &locals[0]);
            else
                std::memcpy(&locals[0], &local_rest[static_cast<size_t>(joint) * 9],
                            sizeof(double) * 9);
        }

        std::vector<double> translation;
        if (parent < 0) {
            translation.assign(static_cast<size_t>(keys) * 3, 0.0);
            for (int frame = 0; frame < count; ++frame) {
                double frame_rotation[9];
                joint_rotation(take.frames, joints, frame, joint, frame_rotation);
                // The scene transform carries the motion and the bone's own display
                // frame carries the axes an importer rebuilds: node world rotation
                // = PreRotation * LclRotation = local_rest * (local_rest^T * local).
                double placed_rotation[9];
                mat3_mul(transform_rotation, frame_rotation, placed_rotation);
                mat3_mul(placed_rotation, display,
                         &locals[static_cast<size_t>(frame + offset) * 9]);
                const Vec3 position = joint_position(take.frames, joints, frame, 0);
                const Vec3 placed = mat3_vec(transform_rotation, position);
                for (int axis = 0; axis < 3; ++axis)
                    translation[static_cast<size_t>(frame + offset) * 3 + static_cast<size_t>(axis)] =
                        placed[static_cast<size_t>(axis)] + transform[12 + axis];
            }
            if (take.prepend_tpose)
                for (int axis = 0; axis < 3; ++axis)
                    translation[static_cast<size_t>(axis)] = translation[3 + static_cast<size_t>(axis)];
        } else {
            const double* parent_display = &take.display[static_cast<size_t>(parent) * 9];
            for (int frame = 0; frame < count; ++frame) {
                double joint_frame[9], parent_frame_rest[9];
                joint_rotation(take.frames, joints, frame, joint, joint_frame);
                joint_rotation(take.frames, joints, frame, parent, parent_frame_rest);
                // Both sides of the parent relation in the axes their nodes present:
                // local = (parent_world * parent_display)^T * (joint_world * display).
                double parent_world[9], joint_world[9];
                mat3_mul(parent_frame_rest, parent_display, parent_world);
                mat3_mul(joint_frame, display, joint_world);
                mat3_mul_transposed(parent_world, joint_world,
                                    &locals[static_cast<size_t>(frame + offset) * 9]);
                // A committed take must hold each bone's offset in its parent.
                const Vec3 child = joint_position(take.frames, joints, frame, joint);
                const Vec3 origin = joint_position(take.frames, joints, frame, parent);
                const Vec3 actual = mat3_tvec(parent_world, {child[0] - origin[0],
                                                             child[1] - origin[1],
                                                             child[2] - origin[2]});
                if (moving) {
                    // This joint moves on purpose, so its offset is a track and not a check.
                    for (int axis = 0; axis < 3; ++axis)
                        local_translation[static_cast<size_t>(frame + offset) * 3 +
                                          static_cast<size_t>(axis)] =
                            actual[static_cast<size_t>(axis)];
                    continue;
                }
                for (int axis = 0; axis < 3; ++axis)
                    if (std::abs(actual[static_cast<size_t>(axis)] -
                                 source_offsets[static_cast<size_t>(joint) * 3 + axis]) > 2e-5) {
                        error = "bone " + std::to_string(joint) + " does not hold its offset (" +
                                std::to_string(actual[static_cast<size_t>(axis)] -
                                               source_offsets[static_cast<size_t>(joint) * 3 + axis]) +
                                " in axis " + std::to_string(axis) + ")";
                        return false;
                    }
            }
        }

        std::vector<std::array<double, 3>> angles(static_cast<size_t>(keys));
        for (int frame = 0; frame < keys; ++frame) {
            double relative[9];
            mat3_mul_transposed(&local_rest[static_cast<size_t>(joint) * 9],
                                &locals[static_cast<size_t>(frame) * 9], relative);
            double radians[3] = {0.0, 0.0, 0.0};
            mixamo::euler_axes(relative, 0, 1, 2, true, radians);
            for (int axis = 0; axis < 3; ++axis)
                angles[static_cast<size_t>(frame)][static_cast<size_t>(axis)] =
                    radians[static_cast<size_t>(axis)];
        }
        continuous_angles(angles);
        std::vector<double> degrees(static_cast<size_t>(keys) * 3);
        for (int frame = 0; frame < keys; ++frame)
            for (int axis = 0; axis < 3; ++axis)
                degrees[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                    angles[static_cast<size_t>(frame)][static_cast<size_t>(axis)] * 180.0 / kPi;

        if (parent < 0) curves(1000 + joint, "Lcl Translation", "T", translation);
        else if (moving) curves(1000 + joint, "Lcl Translation", "T", local_translation);
        curves(1000 + joint, "Lcl Rotation", "R", degrees);
    }

    // The camera's own motion: position and rotation, in the same key grid as the skeleton. The
    // lens stays where the first frame put it, because a fixed lens is what a phone clip's
    // intrinsics amount to once they are rounded into a single focal length.
    if (camera_model >= 0 && take.camera.animated && take.camera.count == count &&
        take.camera.frames.size() >= static_cast<size_t>(count) * 16) {
        std::vector<double> translation(static_cast<size_t>(count) * 3, 0.0);
        std::vector<std::array<double, 3>> angles(static_cast<size_t>(count));
        for (int frame = 0; frame < count; ++frame) {
            const double* matrix = &take.camera.frames[static_cast<size_t>(frame) * 16];
            for (int axis = 0; axis < 3; ++axis)
                translation[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                    matrix[axis * 4 + 3];
            double basis[9];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    basis[row * 3 + column] = matrix[row * 4 + column];
            double radians[3] = {0.0, 0.0, 0.0};
            mixamo::euler_axes(basis, 0, 1, 2, true, radians);
            for (int axis = 0; axis < 3; ++axis)
                angles[static_cast<size_t>(frame)][static_cast<size_t>(axis)] =
                    radians[static_cast<size_t>(axis)];
        }
        continuous_angles(angles);
        std::vector<double> degrees(static_cast<size_t>(count) * 3);
        for (int frame = 0; frame < count; ++frame)
            for (int axis = 0; axis < 3; ++axis)
                degrees[static_cast<size_t>(frame) * 3 + static_cast<size_t>(axis)] =
                    angles[static_cast<size_t>(frame)][static_cast<size_t>(axis)] * 180.0 / kPi;
        curves(camera_model, "Lcl Translation", "T", translation);
        curves(camera_model, "Lcl Rotation", "R", degrees);
    }

    Element header = element("FBXHeaderExtension");
    header.children.push_back(with_int("FBXHeaderVersion", 1003));
    header.children.push_back(with_int("FBXVersion", kVersion));
    header.children.push_back(with_string("Creator", "RGB MoCap"));

    Element settings = element("GlobalSettings");
    settings.children.push_back(with_int("Version", 1000));
    {
        Element values = empty_properties();
        values.children.push_back(int_property("UpAxis", "int", 1));
        values.children.push_back(int_property("UpAxisSign", "int", 1));
        values.children.push_back(int_property("FrontAxis", "int", 2));
        values.children.push_back(int_property("FrontAxisSign", "int", 1));
        values.children.push_back(int_property("CoordAxis", "int", 0));
        values.children.push_back(int_property("CoordAxisSign", "int", 1));
        values.children.push_back(number_property("UnitScaleFactor", "double", 100.0));
        values.children.push_back(number_property("OriginalUnitScaleFactor", "double", 100.0));
        values.children.push_back(int_property("TimeMode", "enum", 14));
        values.children.push_back(number_property("CustomFrameRate", "double", take.fps));
        values.children.push_back(time_property("TimeSpanStart", 0));
        values.children.push_back(time_property("TimeSpanStop", stop));
        settings.children.push_back(std::move(values));
    }

    Element document = element("Document");
    add_i64(document.props, 800);
    add_string(document.props, "Scene");
    add_string(document.props, "Scene");
    document.children.push_back(empty_properties());
    document.children.push_back(with_int("RootNode", 0));
    Element documents = element("Documents");
    documents.children.push_back(with_int("Count", 1));
    documents.children.push_back(std::move(document));

    Element definitions = element("Definitions");
    definitions.children.push_back(with_int("Version", 100));
    definitions.children.push_back(with_int("Count", static_cast<int64_t>(defined_objects)));

    Element objects_node = element("Objects");
    objects_node.children = std::move(objects);
    Element connections_node = element("Connections");
    connections_node.children = std::move(connections);
    Element takes_node = element("Takes");
    takes_node.children.push_back(with_string("Current", "Motion"));

    std::string out("Kaydara FBX Binary  \0\x1a\0", 23);
    put_u32(out, kVersion);
    for (const Element* section : {&header, &settings, &documents}) {
        if (!serialize(*section, out, error)) return false;
    }
    Element references = element("References");
    for (const Element* section : {&references, &definitions, &objects_node, &connections_node,
                                   &takes_node}) {
        if (!serialize(*section, out, error)) return false;
    }
    out.append(13, '\0');
    out.append(kFirstFooterMagic, 16);
    while (out.size() % 16 != 0) out.push_back('\0');
    put_u32(out, kVersion);
    out.append(120, '\0');
    out.append(kSecondFooterMagic, 16);

    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        error = "cannot open " + path;
        return false;
    }
    stream.write(out.data(), static_cast<std::streamsize>(out.size()));
    if (!stream) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

}  // namespace fbx_writer
