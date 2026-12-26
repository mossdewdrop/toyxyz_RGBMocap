#include "smpl.h"

#include <cmath>
#include <cstring>

#include "artifacts.h"

namespace smpl {
namespace {

using Mat3 = double[9];
using Mat4 = double[16];

inline void identity3(Mat3 out) {
    std::memset(out, 0, sizeof(Mat3));
    out[0] = out[4] = out[8] = 1.0;
}

inline void multiply3(const Mat3 a, const Mat3 b, Mat3 out) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            out[row * 3 + column] = a[row * 3 + 0] * b[0 * 3 + column] +
                                    a[row * 3 + 1] * b[1 * 3 + column] +
                                    a[row * 3 + 2] * b[2 * 3 + column];
}

inline void multiply4(const Mat4 a, const Mat4 b, Mat4 out) {
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column) {
            double value = 0.0;
            for (int step = 0; step < 4; ++step) value += a[row * 4 + step] * b[step * 4 + column];
            out[row * 4 + column] = value;
        }
}

// The reference keeps the homogeneous joint padded with 0, so the last row stays
// [0, 0, 0, 1] and column 3 becomes (p - R * j_rest).
void rigid_transforms(const double* rotmats, const std::vector<double>& joints,
                      const std::vector<int>& parents, int frames, int count,
                      std::vector<double>& relative) {
    const int joints_count = count;
    std::vector<double> local(static_cast<size_t>(frames) * joints_count * 16, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        for (int joint = 0; joint < joints_count; ++joint) {
            double* matrix = &local[(static_cast<size_t>(frame) * joints_count + joint) * 16];
            const double* rotation = &rotmats[(static_cast<size_t>(frame) * joints_count + joint) * 9];
            const double* point = &joints[(static_cast<size_t>(frame) * joints_count + joint) * 3];
            for (int row = 0; row < 3; ++row) {
                matrix[row * 4 + 0] = rotation[row * 3 + 0];
                matrix[row * 4 + 1] = rotation[row * 3 + 1];
                matrix[row * 4 + 2] = rotation[row * 3 + 2];
                double offset = point[row];
                if (joint > 0) {
                    const double* parent =
                        &joints[(static_cast<size_t>(frame) * joints_count + parents[joint]) * 3];
                    offset -= parent[row];
                }
                matrix[row * 4 + 3] = offset;
            }
            matrix[15] = 1.0;
        }
    }
    // Chain every joint onto its parent, so descendants inherit the parent pose.
    relative.assign(local.size(), 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const size_t base = static_cast<size_t>(frame) * joints_count;
        std::memcpy(&relative[(base + 0) * 16], &local[(base + 0) * 16], sizeof(Mat4));
        for (int joint = 1; joint < joints_count; ++joint) {
            Mat4 product;
            multiply4(&relative[(base + parents[joint]) * 16], &local[(base + joint) * 16],
                      product);
            std::memcpy(&relative[(base + joint) * 16], product, sizeof(Mat4));
        }
    }
    // Subtract the transformed rest joint from the translation column.
    std::vector<double> transforms = relative;
    for (int frame = 0; frame < frames; ++frame) {
        for (int joint = 0; joint < joints_count; ++joint) {
            const size_t index = static_cast<size_t>(frame) * joints_count + joint;
            double transformed[4] = {0.0, 0.0, 0.0, 0.0};
            for (int step = 0; step < 3; ++step) {
                const double value = joints[index * 3 + step];
                for (int row = 0; row < 4; ++row)
                    transformed[row] += transforms[index * 16 + row * 4 + step] * value;
            }
            for (int row = 0; row < 4; ++row)
                relative[index * 16 + row * 4 + 3] -= transformed[row];
        }
    }
}

}  // namespace

void rodrigues(const double* axis_angle, int count, std::vector<double>& out) {
    out.assign(static_cast<size_t>(count) * 9, 0.0);
    for (int index = 0; index < count; ++index) {
        const double* vector = axis_angle + index * 3;
        const double x = vector[0] + 1e-8, y = vector[1] + 1e-8, z = vector[2] + 1e-8;
        const double angle = std::sqrt(x * x + y * y + z * z);
        const double rx = x / angle, ry = y / angle, rz = z / angle;
        const double sine = std::sin(angle), cosine = std::cos(angle);
        const double one = 1.0 - cosine;
        double* matrix = &out[static_cast<size_t>(index) * 9];
        matrix[0] = cosine + rx * rx * one;
        matrix[1] = rx * ry * one - rz * sine;
        matrix[2] = rx * rz * one + ry * sine;
        matrix[3] = ry * rx * one + rz * sine;
        matrix[4] = cosine + ry * ry * one;
        matrix[5] = ry * rz * one - rx * sine;
        matrix[6] = rz * rx * one - ry * sine;
        matrix[7] = rz * ry * one + rx * sine;
        matrix[8] = cosine + rz * rz * one;
    }
}

void rot6d_to_matrix(const float* rot6d, int count, std::vector<double>& out) {
    out.assign(static_cast<size_t>(count) * 9, 0.0);
    for (int index = 0; index < count; ++index) {
        const float* values = rot6d + index * 6;
        double first[3] = {values[0], values[2], values[4]};
        double second[3] = {values[1], values[3], values[5]};
        const auto normalize = [](double* vector) {
            const double norm = std::sqrt(vector[0] * vector[0] + vector[1] * vector[1] +
                                          vector[2] * vector[2]);
            const double scale = norm < 1e-12 ? 1e-12 : norm;
            vector[0] /= scale;
            vector[1] /= scale;
            vector[2] /= scale;
        };
        normalize(first);
        const double projection = first[0] * second[0] + first[1] * second[1] +
                                  first[2] * second[2];
        second[0] -= projection * first[0];
        second[1] -= projection * first[1];
        second[2] -= projection * first[2];
        normalize(second);
        const double third[3] = {first[1] * second[2] - first[2] * second[1],
                                 first[2] * second[0] - first[0] * second[2],
                                 first[0] * second[1] - first[1] * second[0]};
        double* matrix = &out[static_cast<size_t>(index) * 9];
        for (int row = 0; row < 3; ++row) {
            matrix[row * 3 + 0] = first[row];
            matrix[row * 3 + 1] = second[row];
            matrix[row * 3 + 2] = third[row];
        }
    }
}

void matrix_to_rot6d(const double* matrices, int count, std::vector<float>& out) {
    out.assign(static_cast<size_t>(count) * 6, 0.0f);
    for (int index = 0; index < count; ++index) {
        const double* matrix = matrices + index * 9;
        float* values = &out[static_cast<size_t>(index) * 6];
        for (int row = 0; row < 3; ++row) {
            values[row * 2 + 0] = static_cast<float>(matrix[row * 3 + 0]);
            values[row * 2 + 1] = static_cast<float>(matrix[row * 3 + 1]);
        }
    }
}

bool Model::load(const std::string& path, std::string& error) {
    artifacts::Archive archive;
    if (!artifacts::load_npz(path, archive, error)) return false;
    return load(archive, error);
}

bool Model::load(const artifacts::Archive& archive, std::string& error) {
    const artifacts::Array* v_template = archive.find("v_template");
    const artifacts::Array* shapedirs = archive.find("shapedirs");
    const artifacts::Array* posedirs = archive.find("posedirs");
    const artifacts::Array* weights = archive.find("weights");
    const artifacts::Array* regressor = archive.find("J_regressor");
    const artifacts::Array* kintree = archive.find("kintree_table");
    if (!v_template || !shapedirs || !posedirs || !weights || !regressor || !kintree) {
        error = "body model is missing required arrays";
        return false;
    }
    // Both the SMPL-H and the SMPL-X files are accepted; only the layout matters.
    const auto float_array = [](const artifacts::Array* array) {
        return array != nullptr && (array->dtype == artifacts::Dtype::F32 ||
                                    array->dtype == artifacts::Dtype::F64);
    };
    for (const artifacts::Array* array : {v_template, shapedirs, posedirs, weights, regressor})
        if (!float_array(array)) {
            error = "body model arrays must be float32 or float64";
            return false;
        }
    if (posedirs->shape.size() < 3 || shapedirs->shape.size() < 3) {
        error = "shape and pose blendshapes must be three-dimensional";
        return false;
    }
    vertices_ = static_cast<int>(v_template->shape[0]);
    shapes_ = static_cast<int>(shapedirs->shape[2]);
    pose_basis_ = static_cast<int>(posedirs->shape[2]);
    joints_ = static_cast<int>(weights->shape[1]);
    if (static_cast<int>(kintree->shape[1]) != joints_) {
        error = "kinematic tree does not match the weight count";
        return false;
    }
    const auto to_double = [](const artifacts::Array& array) {
        std::vector<double> values(static_cast<size_t>(array.count()), 0.0);
        if (array.dtype == artifacts::Dtype::F64) {
            std::memcpy(values.data(), array.bytes.data(), values.size() * sizeof(double));
        } else {
            const float* source = array.f32();
            for (size_t index = 0; index < values.size(); ++index)
                values[index] = static_cast<double>(source[index]);
        }
        return values;
    };
    v_template_ = to_double(*v_template);
    const std::vector<double> dirs = to_double(*shapedirs);
    const std::vector<double> pose = to_double(*posedirs);
    weights_ = to_double(*weights);
    const std::vector<double> reg = to_double(*regressor);
    posedirs_.assign(static_cast<size_t>(pose_basis_) * vertices_ * 3, 0.0);
    for (int vertex = 0; vertex < vertices_; ++vertex)
        for (int axis = 0; axis < 3; ++axis)
            for (int basis = 0; basis < pose_basis_; ++basis)
                posedirs_[static_cast<size_t>(basis) * vertices_ * 3 + vertex * 3 + axis] =
                    pose[(static_cast<size_t>(vertex) * 3 + axis) * pose_basis_ + basis];
    shapedirs_ = dirs;
    j_template_.assign(static_cast<size_t>(joints_) * 3, 0.0);
    j_shapedirs_.assign(static_cast<size_t>(joints_) * 3 * shapes_, 0.0);
    for (int joint = 0; joint < joints_; ++joint)
        for (int axis = 0; axis < 3; ++axis) {
            for (int vertex = 0; vertex < vertices_; ++vertex) {
                const double value = reg[static_cast<size_t>(joint) * vertices_ + vertex];
                j_template_[static_cast<size_t>(joint) * 3 + axis] += value * v_template_[static_cast<size_t>(vertex) * 3 + axis];
                for (int shape = 0; shape < shapes_; ++shape)
                    j_shapedirs_[(static_cast<size_t>(joint) * 3 + axis) * shapes_ + shape] +=
                        value * dirs[(static_cast<size_t>(vertex) * 3 + axis) * shapes_ + shape];
            }
        }
    parents_.assign(static_cast<size_t>(joints_), -1);
    const int64_t* tree = kintree->i64();
    for (int joint = 1; joint < joints_; ++joint) parents_[joint] = static_cast<int>(tree[joint]);
    return true;
}

void Model::j_shaped(const float* shapes, int batch, std::vector<float>& out) const {
    out.assign(static_cast<size_t>(batch) * joints_ * 3, 0.0f);
    for (int item = 0; item < batch; ++item)
        for (int joint = 0; joint < joints_; ++joint)
            for (int axis = 0; axis < 3; ++axis) {
                double value = j_template_[static_cast<size_t>(joint) * 3 + axis];
                for (int shape = 0; shape < shapes_; ++shape)
                    value += shapes[item * shapes_ + shape] *
                             j_shapedirs_[(static_cast<size_t>(joint) * 3 + axis) * shapes_ + shape];
                out[(static_cast<size_t>(item) * joints_ + joint) * 3 + axis] =
                    static_cast<float>(value);
            }
}

void Model::keypoints(const double* rotmats, const float* shapes, const float* trans, int frames,
                      std::vector<float>& out) const {
    std::vector<double> rest(static_cast<size_t>(frames) * joints_ * 3, 0.0);
    std::vector<float> single;
    j_shaped(shapes, 1, single);
    for (int frame = 0; frame < frames; ++frame)
        for (size_t index = 0; index < static_cast<size_t>(joints_) * 3; ++index)
            rest[static_cast<size_t>(frame) * joints_ * 3 + index] = single[index];
    std::vector<double> relative;
    rigid_transforms(rotmats, rest, parents_, frames, joints_, relative);
    out.assign(static_cast<size_t>(frames) * joints_ * 3, 0.0f);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < joints_; ++joint)
            for (int axis = 0; axis < 3; ++axis) {
                const size_t index = static_cast<size_t>(frame) * joints_ + joint;
                double value = relative[index * 16 + axis * 4 + 3] +
                               relative[index * 16 + axis * 4 + 0] * rest[index * 3 + 0] +
                               relative[index * 16 + axis * 4 + 1] * rest[index * 3 + 1] +
                               relative[index * 16 + axis * 4 + 2] * rest[index * 3 + 2];
                if (trans) value += trans[frame * 3 + axis];
                out[index * 3 + axis] = static_cast<float>(value);
            }
}

void Model::vertices(const double* rotmats, const float* shapes, const float* trans, int frames,
                     bool pose_blending, std::vector<float>& out) const {
    std::vector<double> template_shaped(static_cast<size_t>(vertices_) * 3, 0.0);
    for (int vertex = 0; vertex < vertices_; ++vertex)
        for (int axis = 0; axis < 3; ++axis) {
            double value = v_template_[static_cast<size_t>(vertex) * 3 + axis];
            for (int shape = 0; shape < shapes_; ++shape)
                value += shapes[shape] *
                         shapedirs_[(static_cast<size_t>(vertex) * 3 + axis) * shapes_ + shape];
            template_shaped[static_cast<size_t>(vertex) * 3 + axis] = value;
        }
    std::vector<double> rest(static_cast<size_t>(frames) * joints_ * 3, 0.0);
    std::vector<float> single;
    j_shaped(shapes, 1, single);
    for (int frame = 0; frame < frames; ++frame)
        for (size_t index = 0; index < static_cast<size_t>(joints_) * 3; ++index)
            rest[static_cast<size_t>(frame) * joints_ * 3 + index] = single[index];
    std::vector<double> relative;
    rigid_transforms(rotmats, rest, parents_, frames, joints_, relative);
    out.assign(static_cast<size_t>(frames) * vertices_ * 3, 0.0f);
    std::vector<double> blended(16, 0.0);
    std::vector<double> posed_shape(static_cast<size_t>(vertices_) * 3, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        posed_shape = template_shaped;
        if (pose_blending) {
            // smplx blends with (pose rotation matrices minus identity), one
            // feature per non-root joint.
            std::vector<double> feature(static_cast<size_t>(pose_basis_), 0.0);
            for (int basis = 0; basis < pose_basis_; ++basis) {
                const int joint = 1 + basis / 9;
                if (joint >= joints_) continue;
                const int cell = basis % 9;
                const double identity = cell / 3 == cell % 3 ? 1.0 : 0.0;
                feature[static_cast<size_t>(basis)] =
                    rotmats[(static_cast<size_t>(frame) * joints_ + joint) * 9 +
                            static_cast<size_t>(cell)] -
                    identity;
            }
            for (int vertex = 0; vertex < vertices_; ++vertex)
                for (int axis = 0; axis < 3; ++axis) {
                    double value = 0.0;
                    for (int basis = 0; basis < pose_basis_; ++basis)
                        value += feature[static_cast<size_t>(basis)] *
                                 posedirs_[static_cast<size_t>(basis) * vertices_ * 3 +
                                           static_cast<size_t>(vertex) * 3 +
                                           static_cast<size_t>(axis)];
                    posed_shape[static_cast<size_t>(vertex) * 3 + axis] += value;
                }
        }
        for (int vertex = 0; vertex < vertices_; ++vertex) {
            std::fill(blended.begin(), blended.end(), 0.0);
            for (int joint = 0; joint < joints_; ++joint) {
                const double weight = weights_[static_cast<size_t>(vertex) * joints_ + joint];
                if (weight == 0.0) continue;
                const double* transform =
                    &relative[(static_cast<size_t>(frame) * joints_ + joint) * 16];
                for (int cell = 0; cell < 16; ++cell) blended[cell] += weight * transform[cell];
            }
            const double point[4] = {posed_shape[static_cast<size_t>(vertex) * 3 + 0],
                                     posed_shape[static_cast<size_t>(vertex) * 3 + 1],
                                     posed_shape[static_cast<size_t>(vertex) * 3 + 2], 1.0};
            for (int axis = 0; axis < 3; ++axis) {
                double value = 0.0;
                for (int step = 0; step < 4; ++step)
                    value += blended[axis * 4 + step] * point[step];
                if (trans) value += trans[frame * 3 + axis];
                out[(static_cast<size_t>(frame) * vertices_ + vertex) * 3 + axis] =
                    static_cast<float>(value);
            }
        }
    }
}

}  // namespace smpl
