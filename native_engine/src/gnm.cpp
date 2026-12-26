#include "gnm.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "artifacts.h"

namespace gnm {
namespace {

using Mat3 = double[9];
using Mat4 = double[16];

constexpr double kEpsilon = 1e-8;

void identity3(Mat3 out) {
    std::memset(out, 0, sizeof(Mat3));
    out[0] = out[4] = out[8] = 1.0;
}

// Same text form as artifacts::Array::text, one UTF-32 element of a `<U<n>` list.
std::string decode_text(const uint8_t* bytes, size_t span) {
    std::string out;
    for (size_t offset = 0; offset + 4 <= span; offset += 4) {
        const uint32_t code = static_cast<uint32_t>(bytes[offset]) |
                              (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
                              (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
                              (static_cast<uint32_t>(bytes[offset + 3]) << 24);
        if (code == 0) break;
        if (code < 0x80) {
            out.push_back(static_cast<char>(code));
        } else if (code < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else if (code < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (code >> 18)));
            out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
    }
    return out;
}

std::vector<std::string> read_names(const artifacts::Array* array) {
    std::vector<std::string> names;
    if (array == nullptr || array->dtype != artifacts::Dtype::Text) return names;
    const size_t span = array->itemsize;
    const size_t count = span > 0 ? array->bytes.size() / span : 0;
    names.reserve(count);
    for (size_t index = 0; index < count; ++index)
        names.push_back(decode_text(array->bytes.data() + index * span, span));
    return names;
}

std::vector<double> to_double(const artifacts::Array& array) {
    std::vector<double> values(static_cast<size_t>(array.count()), 0.0);
    if (array.dtype == artifacts::Dtype::F64) {
        std::memcpy(values.data(), array.bytes.data(), values.size() * sizeof(double));
    } else if (array.dtype == artifacts::Dtype::F32) {
        const float* source = array.f32();
        for (size_t index = 0; index < values.size(); ++index)
            values[index] = static_cast<double>(source[index]);
    }
    return values;
}

bool is_float(const artifacts::Array* array) {
    return array != nullptr && (array->dtype == artifacts::Dtype::F32 ||
                                array->dtype == artifacts::Dtype::F64);
}

void multiply4(const Mat4 a, const Mat4 b, Mat4 out) {
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column) {
            double value = 0.0;
            for (int step = 0; step < 4; ++step) value += a[row * 4 + step] * b[step * 4 + column];
            out[row * 4 + column] = value;
        }
}

}  // namespace

bool Model::load(const std::string& path, std::string& error) {
    artifacts::Archive archive;
    if (!artifacts::load_npz(path, archive, error)) return false;
    return load(archive, error);
}

bool Model::load(const artifacts::Archive& archive, std::string& error) {
    const artifacts::Array* template_v = archive.find("template_vertex_positions");
    const artifacts::Array* template_j = archive.find("template_joint_positions");
    const artifacts::Array* id_basis = archive.find("vertex_identity_basis");
    const artifacts::Array* joint_id_basis = archive.find("joint_identity_basis");
    const artifacts::Array* expr_basis = archive.find("expression_basis");
    const artifacts::Array* weights = archive.find("skinning_weights");
    const artifacts::Array* parents = archive.find("joint_parent_indices");
    const artifacts::Array* triangles = archive.find("triangles");
    for (const artifacts::Array* array : {template_v, template_j, id_basis, joint_id_basis,
                                          expr_basis, weights})
        if (!is_float(array)) {
            error = "GNM model arrays must be float32 or float64";
            return false;
        }
    if (!parents || !triangles || template_v->shape.size() != 2 ||
        template_v->shape[1] != 3 || id_basis->shape.size() != 3 ||
        expr_basis->shape.size() != 3 || joint_id_basis->shape.size() != 3) {
        error = "GNM model arrays have an unexpected layout";
        return false;
    }
    vertices_ = static_cast<int>(template_v->shape[0]);
    identities_ = static_cast<int>(id_basis->shape[0]);
    expressions_ = static_cast<int>(expr_basis->shape[0]);
    joints_ = static_cast<int>(template_j->shape[0]);
    faces_ = static_cast<int>(triangles->shape[0]);
    if (static_cast<int>(id_basis->shape[1]) != vertices_ ||
        static_cast<int>(id_basis->shape[2]) != 3 ||
        static_cast<int>(expr_basis->shape[1]) != vertices_ ||
        static_cast<int>(expr_basis->shape[2]) != 3 ||
        static_cast<int>(weights->shape[0]) != joints_ ||
        static_cast<int>(weights->shape[1]) != vertices_ ||
        static_cast<int>(joint_id_basis->shape[0]) != identities_ ||
        static_cast<int>(joint_id_basis->shape[1]) != joints_ ||
        static_cast<int>(joint_id_basis->shape[2]) != 3 ||
        parents->count() != joints_) {
        error = "GNM model array sizes disagree";
        return false;
    }
    parents_.assign(static_cast<size_t>(joints_), -1);
    if (parents->dtype == artifacts::Dtype::I32) {
        for (int joint = 0; joint < joints_; ++joint)
            parents_[static_cast<size_t>(joint)] =
                static_cast<int>(parents->i32()[joint]);
    } else if (parents->dtype == artifacts::Dtype::I64) {
        for (int joint = 0; joint < joints_; ++joint)
            parents_[static_cast<size_t>(joint)] =
                static_cast<int>(parents->i64()[joint]);
    } else {
        error = "joint_parent_indices must be integer";
        return false;
    }
    joint_names_ = read_names(archive.find("joint_names"));
    expression_names_ = read_names(archive.find("expression_names"));
    identity_names_ = read_names(archive.find("identity_names"));
    group_names_ = read_names(archive.find("vertex_group_names"));

    template_ = to_double(*template_v);
    template_f32_.resize(template_.size());
    for (size_t index = 0; index < template_.size(); ++index)
        template_f32_[index] = static_cast<float>(template_[index]);
    template_joints_ = to_double(*template_j);
    identity_basis_ = to_double(*id_basis);
    joint_identity_basis_ = to_double(*joint_id_basis);
    expression_basis_ = to_double(*expr_basis);
    weights_ = to_double(*weights);

    pose_regressor_.clear();
    if (const artifacts::Array* regressor = archive.find("pose_correctives_regressor")) {
        if (!is_float(regressor)) {
            error = "pose correctives regressor must be float32 or float64";
            return false;
        }
        pose_regressor_ = to_double(*regressor);
    }

    triangles_.clear();
    triangles_.reserve(static_cast<size_t>(faces_) * 3);
    for (int face = 0; face < faces_; ++face)
        for (int corner = 0; corner < 3; ++corner) {
            const size_t index = static_cast<size_t>(face) * 3 + corner;
            if (triangles->dtype == artifacts::Dtype::I32)
                triangles_.push_back(triangles->i32()[index]);
            else
                triangles_.push_back(static_cast<int32_t>(triangles->i64()[index]));
        }

    groups_.assign(group_names_.size(), std::vector<float>());
    if (const artifacts::Array* groups = archive.find("vertex_groups")) {
        if (is_float(groups) && groups->shape.size() == 2) {
            const std::vector<double> values = to_double(*groups);
            for (size_t group = 0; group < group_names_.size(); ++group) {
                std::vector<float> row(static_cast<size_t>(vertices_), 0.0f);
                for (int vertex = 0; vertex < vertices_; ++vertex)
                    row[static_cast<size_t>(vertex)] = static_cast<float>(
                        values[group * static_cast<size_t>(vertices_) + vertex]);
                groups_[group] = std::move(row);
            }
        }
    }
    return true;
}

const std::vector<float>* Model::vertex_group(const std::string& name) const {
    for (size_t index = 0; index < group_names_.size(); ++index)
        if (group_names_[index] == name && !groups_[index].empty()) return &groups_[index];
    return nullptr;
}

void Model::bind_pose(const float* identity, const float* expression,
                      std::vector<double>& out) const {
    out.assign(template_.begin(), template_.end());
    const size_t stride = static_cast<size_t>(vertices_) * 3;
    if (identity != nullptr) {
        for (int basis = 0; basis < identities_; ++basis) {
            const double coefficient = static_cast<double>(identity[basis]);
            if (coefficient == 0.0) continue;
            const double* source = identity_basis_.data() + static_cast<size_t>(basis) * stride;
            for (size_t index = 0; index < stride; ++index)
                out[index] += coefficient * source[index];
        }
    }
    if (expression != nullptr) {
        for (int basis = 0; basis < expressions_; ++basis) {
            const double coefficient = static_cast<double>(expression[basis]);
            if (coefficient == 0.0) continue;
            const double* source =
                expression_basis_.data() + static_cast<size_t>(basis) * stride;
            for (size_t index = 0; index < stride; ++index)
                out[index] += coefficient * source[index];
        }
    }
}

void Model::joints_bind(const float* identity, std::vector<double>& out) const {
    out.assign(template_joints_.begin(), template_joints_.end());
    const size_t stride = static_cast<size_t>(joints_) * 3;
    if (identity != nullptr) {
        for (int basis = 0; basis < identities_; ++basis) {
            const double coefficient = static_cast<double>(identity[basis]);
            if (coefficient == 0.0) continue;
            const double* source =
                joint_identity_basis_.data() + static_cast<size_t>(basis) * stride;
            for (size_t index = 0; index < stride; ++index)
                out[index] += coefficient * source[index];
        }
    }
}

void Model::rotation_matrices(const float* rotations, std::vector<double>& out) const {
    out.assign(static_cast<size_t>(joints_) * 9, 0.0);
    for (int joint = 0; joint < joints_; ++joint) {
        const double x = rotations ? static_cast<double>(rotations[joint * 3 + 0]) : 0.0;
        const double y = rotations ? static_cast<double>(rotations[joint * 3 + 1]) : 0.0;
        const double z = rotations ? static_cast<double>(rotations[joint * 3 + 2]) : 0.0;
        const double norm2 = x * x + y * y + z * z;
        const double angle = std::sqrt(std::max(norm2, kEpsilon));
        const double ax = x / angle, ay = y / angle, az = z / angle;
        const double sine = std::sin(angle), cosine = std::cos(angle);
        const double one = 1.0 - cosine;
        // R = I + sin * K + (1 - cos) * K^2 for the skew matrix K of the axis.
        const double skew[9] = {0.0, -az, ay, az, 0.0, -ax, -ay, ax, 0.0};
        double skew2[9] = {0.0};
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                for (int step = 0; step < 3; ++step)
                    skew2[row * 3 + column] += skew[row * 3 + step] * skew[step * 3 + column];
        double* m = &out[static_cast<size_t>(joint) * 9];
        for (int cell = 0; cell < 9; ++cell)
            m[cell] = (cell % 4 == 0 ? 1.0 : 0.0) + sine * skew[cell] + one * skew2[cell];
    }
}

bool Model::forward(const float* identity, const float* expression, const float* rotations,
                    const float* translation, std::vector<float>& out,
                    std::string& error) const {
    if (vertices_ == 0 || joints_ == 0) {
        error = "GNM model is not loaded";
        return false;
    }
    std::vector<double> vertices;
    bind_pose(identity, expression, vertices);
    std::vector<double> joints;
    joints_bind(identity, joints);
    std::vector<double> rotmats;
    rotation_matrices(rotations, rotmats);

    // Pose correctives: linear in (R - I) over all joints, (J*9) -> (V*3).
    if (!pose_regressor_.empty()) {
        std::vector<double> delta(static_cast<size_t>(vertices_) * 3, 0.0);
        for (int joint = 0; joint < joints_; ++joint) {
            const double* m = &rotmats[static_cast<size_t>(joint) * 9];
            for (int cell = 0; cell < 9; ++cell) {
                const double feature = m[cell] - (cell % 4 == 0 ? 1.0 : 0.0);
                if (feature == 0.0) continue;
                const double* row = pose_regressor_.data() +
                                    (static_cast<size_t>(joint) * 9 + cell) *
                                        (static_cast<size_t>(vertices_) * 3);
                for (size_t index = 0; index < delta.size(); ++index)
                    delta[index] += feature * row[index];
            }
        }
        for (size_t index = 0; index < vertices.size(); ++index) vertices[index] += delta[index];
    }

    // Forward kinematics: world = parent @ local, in the same order as
    // joint_transforms_world_from_rotation_matrices.
    std::vector<double> world(static_cast<size_t>(joints_) * 16, 0.0);
    for (int joint = 0; joint < joints_; ++joint) {
        Mat4 local;
        std::memset(local, 0, sizeof(local));
        const double* m = &rotmats[static_cast<size_t>(joint) * 9];
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) local[row * 4 + column] = m[row * 3 + column];
        const int parent = parents_[static_cast<size_t>(joint)];
        for (int row = 0; row < 3; ++row) {
            double offset = joints[static_cast<size_t>(joint) * 3 + row];
            if (parent < 0)
                offset += translation ? translation[row] : 0.0;
            else
                offset -= joints[static_cast<size_t>(parent) * 3 + row];
            local[row * 4 + 3] = offset;
        }
        local[15] = 1.0;
        if (parent < 0) {
            std::memcpy(&world[static_cast<size_t>(joint) * 16], local, sizeof(local));
        } else {
            Mat4 product;
            multiply4(&world[static_cast<size_t>(parent) * 16], local, product);
            std::memcpy(&world[static_cast<size_t>(joint) * 16], product, sizeof(product));
        }
    }

    // Translation column shifted so the transform rotates about the bind joint:
    // t' = t_world - R_world * J (apply_linear_blend_skinning_with_transforms).
    std::vector<double> bind_offset(static_cast<size_t>(joints_) * 3, 0.0);
    for (int joint = 0; joint < joints_; ++joint) {
        const double* w = &world[static_cast<size_t>(joint) * 16];
        for (int row = 0; row < 3; ++row) {
            double transformed = 0.0;
            for (int column = 0; column < 3; ++column)
                transformed += w[row * 4 + column] * joints[static_cast<size_t>(joint) * 3 + column];
            bind_offset[static_cast<size_t>(joint) * 3 + row] = w[row * 4 + 3] - transformed;
        }
    }

    out.assign(static_cast<size_t>(vertices_) * 3, 0.0f);
    for (int vertex = 0; vertex < vertices_; ++vertex) {
        double blended_r[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        double blended_t[3] = {0, 0, 0};
        for (int joint = 0; joint < joints_; ++joint) {
            const double weight = weights_[static_cast<size_t>(joint) * vertices_ + vertex];
            if (weight == 0.0) continue;
            const double* w = &world[static_cast<size_t>(joint) * 16];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    blended_r[row * 3 + column] += weight * w[row * 4 + column];
            for (int row = 0; row < 3; ++row)
                blended_t[row] += weight * bind_offset[static_cast<size_t>(joint) * 3 + row];
        }
        const double* point = &vertices[static_cast<size_t>(vertex) * 3];
        for (int row = 0; row < 3; ++row) {
            const double value = blended_r[row * 3 + 0] * point[0] +
                                 blended_r[row * 3 + 1] * point[1] +
                                 blended_r[row * 3 + 2] * point[2] + blended_t[row];
            out[static_cast<size_t>(vertex) * 3 + row] = static_cast<float>(value);
        }
    }
    return true;
}

const double* Model::template_vertex(int vertex) const {
    return &template_[static_cast<size_t>(vertex) * 3];
}

const double* Model::template_joint(int joint) const {
    return &template_joints_[static_cast<size_t>(joint) * 3];
}

const double* Model::identity_delta(int identity, int vertex) const {
    return &identity_basis_[(static_cast<size_t>(identity) * vertices_ + vertex) * 3];
}

const double* Model::joint_identity_delta(int identity, int joint) const {
    return &joint_identity_basis_[(static_cast<size_t>(identity) * joints_ + joint) * 3];
}

const double* Model::expression_delta(int expression, int vertex) const {
    return &expression_basis_[(static_cast<size_t>(expression) * vertices_ + vertex) * 3];
}

double Model::skin_weight(int joint, int vertex) const {
    return weights_[static_cast<size_t>(joint) * vertices_ + vertex];
}

const double* Model::pose_corrective(int feature, int vertex) const {
    return &pose_regressor_[static_cast<size_t>(feature) * vertices_ * 3 +
                            static_cast<size_t>(vertex) * 3];
}

int Model::joint_parent(int joint) const { return parents_[static_cast<size_t>(joint)]; }

}  // namespace gnm
