#include "sole_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "artifacts.h"
#include "smpl_pose.h"

namespace sole {
namespace {

double value_at(const artifacts::Array* array, size_t index) {
    switch (array->dtype) {
        case artifacts::Dtype::F64:
            return array->f64()[index];
        case artifacts::Dtype::I64:
            return static_cast<double>(array->i64()[index]);
        case artifacts::Dtype::I32: {
            int32_t value = 0;
            std::memcpy(&value, array->bytes.data() + index * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        }
        case artifacts::Dtype::Bool:
            return array->u8()[index] != 0 ? 1.0 : 0.0;
        default:
            return array->f32()[index];
    }
}

bool read(const artifacts::Archive& input, const char* name, std::vector<double>& out,
          std::string& error) {
    const artifacts::Array* array = input.find(name);
    if (array == nullptr) {
        error = std::string("sole: missing ") + name;
        return false;
    }
    out.resize(static_cast<size_t>(array->count()));
    for (size_t index = 0; index < out.size(); ++index) out[index] = value_at(array, index);
    return true;
}

double quantile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = fraction * static_cast<double>(values.size() - 1);
    const size_t low = static_cast<size_t>(std::floor(position));
    const size_t high = std::min(values.size() - 1, low + 1);
    return values[low] + (values[high] - values[low]) * (position - static_cast<double>(low));
}

// Indices of `ids` ordered by ascending height, keeping the first `count`.
std::vector<int> lowest_by_height(const std::vector<int>& ids, const std::vector<double>& shaped,
                                  size_t count) {
    std::vector<size_t> order(ids.size());
    for (size_t index = 0; index < order.size(); ++index) order[index] = index;
    std::stable_sort(order.begin(), order.end(), [&](size_t left, size_t right) {
        return shaped[static_cast<size_t>(ids[left]) * 3 + 1] <
               shaped[static_cast<size_t>(ids[right]) * 3 + 1];
    });
    std::vector<int> result;
    for (size_t index = 0; index < std::min(count, order.size()); ++index)
        result.push_back(ids[order[index]]);
    return result;
}

// Rotation matrix from an axis-angle vector of any length (zero is identity).
void matrix_from_rodrigues(const std::array<double, 3>& rotation, double* matrix) {
    const double angle = std::sqrt(rotation[0] * rotation[0] + rotation[1] * rotation[1] +
                                   rotation[2] * rotation[2]);
    if (!(angle > 0.0)) {
        for (int index = 0; index < 9; ++index) matrix[index] = (index % 4 == 0) ? 1.0 : 0.0;
        return;
    }
    const double x = rotation[0] / angle;
    const double y = rotation[1] / angle;
    const double z = rotation[2] / angle;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const double one = 1.0 - cosine;
    matrix[0] = one * x * x + cosine;
    matrix[1] = one * x * y - sine * z;
    matrix[2] = one * x * z + sine * y;
    matrix[3] = one * x * y + sine * z;
    matrix[4] = one * y * y + cosine;
    matrix[5] = one * y * z - sine * x;
    matrix[6] = one * x * z - sine * y;
    matrix[7] = one * y * z + sine * x;
    matrix[8] = one * z * z + cosine;
}

}  // namespace

bool Geometry::load(const std::string& path, std::string& error) {
    error.clear();
    artifacts::Archive input;
    if (!artifacts::load_any(path, input, error)) return false;
    std::vector<double> template_positions, shapedirs, posedirs, regressor, weights;
    std::vector<double> kintree, hand_left, hand_right;
    if (!read(input, "v_template", template_positions, error) ||
        !read(input, "shapedirs", shapedirs, error) ||
        !read(input, "posedirs", posedirs, error) ||
        !read(input, "J_regressor", regressor, error) || !read(input, "weights", weights, error) ||
        !read(input, "kintree_table", kintree, error))
        return false;
    // SMPL-H stores no hand mean pose; its remaining joints stay at identity.
    if (input.find("hands_meanl") != nullptr && !read(input, "hands_meanl", hand_left, error))
        return false;
    if (input.find("hands_meanr") != nullptr && !read(input, "hands_meanr", hand_right, error))
        return false;
    if (template_positions.size() % 3 != 0 || kintree.size() < 2) {
        error = "sole: malformed body model";
        return false;
    }
    vertices_ = static_cast<int>(template_positions.size() / 3);
    joints_ = static_cast<int>(regressor.size() / static_cast<size_t>(vertices_));
    if (joints_ <= 0 || weights.size() != static_cast<size_t>(vertices_) * joints_) {
        error = "sole: skinning weights do not match the joint count";
        return false;
    }
    shapes_ = static_cast<int>(shapedirs.size() /
                               (static_cast<size_t>(vertices_) * 3));
    coefficients_ = static_cast<int>(posedirs.size() /
                                     (static_cast<size_t>(vertices_) * 3));
    v_template_ = template_positions;
    shapedirs_ = shapedirs;
    posedirs_ = posedirs;
    regressor_ = regressor;
    weights_ = weights;
    parents_.assign(static_cast<size_t>(joints_), -1);
    for (int joint = 0; joint < joints_; ++joint) {
        const double value = kintree[static_cast<size_t>(joint)];
        parents_[static_cast<size_t>(joint)] =
            (value < 0.0 || value >= static_cast<double>(joints_)) ? -1
                                                                   : static_cast<int>(value);
    }
    // SMPL-X mean pose: zeros up to the wrist chain, then the stored hand means.
    mean_pose_.assign(static_cast<size_t>(joints_), std::array<double, 3>{});
    const size_t hand_joint = 25;
    for (size_t index = 0; index < static_cast<size_t>(hand_left.size()) / 3; ++index) {
        const size_t joint = hand_joint + index;
        if (joint >= mean_pose_.size()) break;
        mean_pose_[joint] = {hand_left[index * 3], hand_left[index * 3 + 1],
                             hand_left[index * 3 + 2]};
    }
    for (size_t index = 0; index < static_cast<size_t>(hand_right.size()) / 3; ++index) {
        const size_t joint = hand_joint + 15 + index;
        if (joint >= mean_pose_.size()) break;
        mean_pose_[joint] = {hand_right[index * 3], hand_right[index * 3 + 1],
                             hand_right[index * 3 + 2]};
    }
    return true;
}

bool Geometry::prepare(const float* betas, int count, std::string& error,
                       bool pose_blend) {
    error.clear();
    pose_blend_ = pose_blend;
    if (vertices_ <= 0) {
        error = "sole: the model is not loaded";
        return false;
    }
    shaped_.assign(static_cast<size_t>(vertices_) * 3, 0.0);
    for (int vertex = 0; vertex < vertices_; ++vertex)
        for (int component = 0; component < 3; ++component) {
            double value = v_template_[static_cast<size_t>(vertex) * 3 +
                                       static_cast<size_t>(component)];
            for (int shape = 0; shape < count && shape < shapes_; ++shape)
                value += shapedirs_[(static_cast<size_t>(vertex) * 3 +
                                     static_cast<size_t>(component)) *
                                        static_cast<size_t>(shapes_) +
                                    static_cast<size_t>(shape)] *
                         static_cast<double>(betas[shape]);
            shaped_[static_cast<size_t>(vertex) * 3 + static_cast<size_t>(component)] = value;
        }
    rest_.assign(static_cast<size_t>(joints_), std::array<double, 3>{});
    for (int joint = 0; joint < joints_; ++joint)
        for (int vertex = 0; vertex < vertices_; ++vertex) {
            const double weight = regressor_[static_cast<size_t>(joint) *
                                                 static_cast<size_t>(vertices_) +
                                             static_cast<size_t>(vertex)];
            if (weight == 0.0) continue;
            for (int component = 0; component < 3; ++component)
                rest_[static_cast<size_t>(joint)][static_cast<size_t>(component)] +=
                    weight * shaped_[static_cast<size_t>(vertex) * 3 +
                                     static_cast<size_t>(component)];
        }

    // Palm material offsets: the flat of each hand, measured on the shaped body.
    palm_.assign(2, std::array<double, 3>{});
    for (int hand = 0; hand < 2; ++hand) {
        const int wrist = 20 + hand;
        const double sign = (hand == 0) ? 1.0 : -1.0;
        std::vector<int> ids;
        for (int vertex = 0; vertex < vertices_; ++vertex) {
            const double weight = weights_[static_cast<size_t>(vertex) *
                                               static_cast<size_t>(joints_) +
                                           static_cast<size_t>(wrist)];
            if (!(weight > 0.7)) continue;
            const double offset = (shaped_[static_cast<size_t>(vertex) * 3] -
                                   rest_[static_cast<size_t>(wrist)][0]) *
                                  sign;
            if (offset > 0.015) ids.push_back(vertex);
        }
        if (ids.size() < 4) {
            error = "sole: registered palm surface is unavailable";
            return false;
        }
        const std::vector<int> lowest = lowest_by_height(ids, shaped_, 24);
        std::array<double, 3> mean{0.0, 0.0, 0.0};
        for (int vertex : lowest)
            for (int component = 0; component < 3; ++component)
                mean[static_cast<size_t>(component)] +=
                    shaped_[static_cast<size_t>(vertex) * 3 + static_cast<size_t>(component)];
        for (int component = 0; component < 3; ++component) {
            mean[static_cast<size_t>(component)] /= static_cast<double>(lowest.size());
            palm_[static_cast<size_t>(hand)][static_cast<size_t>(component)] =
                mean[static_cast<size_t>(component)] -
                rest_[static_cast<size_t>(wrist)][static_cast<size_t>(component)];
        }
    }

    // Four sole groups: the two halves of each foot, split by the median Z of the
    // foot's surface vertices.
    groups_.clear();
    for (int foot = 0; foot < 2; ++foot) {
        const int ankle = 7 + foot;
        const int toe = 10 + foot;
        std::vector<int> ids;
        for (int vertex = 0; vertex < vertices_; ++vertex) {
            const size_t base = static_cast<size_t>(vertex) * static_cast<size_t>(joints_);
            // The reference sums the two stored float32 weights before comparing.
            const double weight =
                static_cast<double>(static_cast<float>(weights_[base + static_cast<size_t>(ankle)] +
                                                       weights_[base + static_cast<size_t>(toe)]));
            if (weight > 0.6) ids.push_back(vertex);
        }
        if (ids.empty()) {
            error = "sole: no sole surface for a foot";
            return false;
        }
        std::vector<double> depths;
        depths.reserve(ids.size());
        for (int vertex : ids) depths.push_back(shaped_[static_cast<size_t>(vertex) * 3 + 2]);
        std::vector<double> sorted = depths;
        std::sort(sorted.begin(), sorted.end());
        const double middle = quantile(sorted, 0.5);
        const double low_share = quantile(sorted, 0.4);
        const double high_share = quantile(sorted, 0.65);
        for (int half = 0; half < 2; ++half) {
            Group group;
            std::vector<int> proxy;
            for (size_t index = 0; index < ids.size(); ++index) {
                const double depth = depths[index];
                const bool inside = (half == 0) ? (depth <= middle) : (depth >= middle);
                const bool shallow = (half == 0) ? (depth <= low_share) : (depth >= high_share);
                if (inside) group.ids.push_back(ids[index]);
                if (shallow) proxy.push_back(ids[index]);
            }
            if (group.ids.empty() || proxy.empty()) {
                error = "sole: a sole group is empty";
                return false;
            }
            for (int vertex : lowest_by_height(proxy, shaped_, 24)) {
                const auto position =
                    std::lower_bound(group.ids.begin(), group.ids.end(), vertex);
                group.lowest.push_back(static_cast<int>(position - group.ids.begin()));
            }
            groups_.push_back(std::move(group));
        }
    }

    selected_.clear();
    for (const Group& group : groups_)
        selected_.insert(selected_.end(), group.ids.begin(), group.ids.end());
    selected_shaped_.assign(selected_.size() * 3, 0.0);
    selected_weights_.assign(selected_.size() * static_cast<size_t>(joints_), 0.0);
    for (size_t index = 0; index < selected_.size(); ++index) {
        const size_t vertex = static_cast<size_t>(selected_[index]);
        for (int component = 0; component < 3; ++component)
            selected_shaped_[index * 3 + static_cast<size_t>(component)] =
                shaped_[vertex * 3 + static_cast<size_t>(component)];
        for (int joint = 0; joint < joints_; ++joint)
            selected_weights_[index * static_cast<size_t>(joints_) +
                              static_cast<size_t>(joint)] =
                weights_[vertex * static_cast<size_t>(joints_) + static_cast<size_t>(joint)];
    }
    // The reference reads `posedirs.reshape(486, -1, 3)`, which reinterprets the
    // stored (V, 3, C) array as coefficient-major; mirror that layout exactly.
    selected_posedirs_.assign(static_cast<size_t>(coefficients_) * selected_.size() * 3, 0.0);
    for (size_t index = 0; index < selected_.size(); ++index) {
        const size_t vertex = static_cast<size_t>(selected_[index]);
        for (int component = 0; component < 3; ++component)
            for (int coefficient = 0; coefficient < coefficients_; ++coefficient)
                selected_posedirs_[static_cast<size_t>(coefficient) *
                                       (selected_.size() * 3) +
                                   index * 3 + static_cast<size_t>(component)] =
                    posedirs_[(vertex * 3 + static_cast<size_t>(component)) *
                                  static_cast<size_t>(coefficients_) +
                              static_cast<size_t>(coefficient)];
    }
    return true;
}

void Geometry::palm_offsets(std::vector<std::array<double, 3>>& out) const { out = palm_; }

void Geometry::group_ids(std::vector<std::vector<int>>& out) const {
    out.clear();
    for (const Group& group : groups_) out.push_back(group.ids);
}

void Geometry::sample(const float* roots, const float* quats, int frames,
                      std::vector<std::array<double, 3>>& probes) const {
    probes.assign(static_cast<size_t>(frames) * groups_.size(), std::array<double, 3>{});
    if (frames <= 0 || selected_.empty()) return;
    const size_t count = selected_.size();
    std::vector<double> rotations(static_cast<size_t>(frames) * joints_ * 9, 0.0);
    for (int frame = 0; frame < frames; ++frame)
        for (int joint = 0; joint < joints_; ++joint) {
            double* matrix = rotations.data() +
                             (static_cast<size_t>(frame) * joints_ + static_cast<size_t>(joint)) * 9;
            if (joint < 22) {
                const size_t slot = (static_cast<size_t>(frame) * 22 +
                                     static_cast<size_t>(joint)) * 4;
                smpl_pose::rotation_of(quats[slot + 1], quats[slot + 2], quats[slot + 3],
                                       quats[slot], matrix);
            } else {
                matrix_from_rodrigues(mean_pose_[static_cast<size_t>(joint)], matrix);
            }
        }

    std::vector<double> posed(count * 3, 0.0);
    std::vector<double> joints(static_cast<size_t>(joints_) * 3, 0.0);
    std::vector<double> translations(static_cast<size_t>(joints_) * 3, 0.0);
    std::vector<double> blend(count * 9, 0.0);
    std::vector<double> vertices(count * 3, 0.0);
    for (int frame = 0; frame < frames; ++frame) {
        const double* frame_rotations =
            rotations.data() + static_cast<size_t>(frame) * joints_ * 9;
        // Pose blend shapes: coefficients are joints 1..J-1, row-major.
        for (size_t index = 0; index < count * 3; ++index)
            posed[index] = selected_shaped_[index];
        for (int joint = 1; pose_blend_ && joint < joints_; ++joint) {
            const double* matrix = frame_rotations + static_cast<size_t>(joint) * 9;
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column) {
                    const double difference =
                        matrix[row * 3 + column] - ((row == column) ? 1.0 : 0.0);
                    if (difference == 0.0) continue;
                    // The reference flattens joints 1..J-1, so the coefficient is
                    // (joint - 1) * 9 + row * 3 + column.
                    const size_t coefficient = static_cast<size_t>(joint - 1) * 9 +
                                               static_cast<size_t>(row * 3 + column);
                    if (coefficient >= static_cast<size_t>(coefficients_)) continue;
                    const double* source = selected_posedirs_.data() + coefficient * (count * 3);
                    for (size_t index = 0; index < count * 3; ++index)
                        posed[index] += difference * source[index];
                }
        }
        // Forward kinematics over the full chain.
        for (int joint = 0; joint < joints_; ++joint) {
            const double* matrix = frame_rotations + static_cast<size_t>(joint) * 9;
            if (parents_[static_cast<size_t>(joint)] < 0) {
                for (int component = 0; component < 3; ++component)
                    joints[static_cast<size_t>(component)] =
                        roots[static_cast<size_t>(frame) * 3 + static_cast<size_t>(component)];
                for (int index = 0; index < 9; ++index)
                    rotations[(static_cast<size_t>(frame) * joints_ +
                               static_cast<size_t>(joint)) * 9 + static_cast<size_t>(index)] = matrix[index];
            } else {
                const int parent = parents_[static_cast<size_t>(joint)];
                const double* parent_matrix =
                    frame_rotations + static_cast<size_t>(parent) * 9;
                for (int component = 0; component < 3; ++component) {
                    double moved = 0.0;
                    for (int inner = 0; inner < 3; ++inner)
                        moved += parent_matrix[static_cast<size_t>(component) * 3 +
                                               static_cast<size_t>(inner)] *
                                 (rest_[static_cast<size_t>(joint)][static_cast<size_t>(inner)] -
                                  rest_[static_cast<size_t>(parent)][static_cast<size_t>(inner)]);
                    joints[static_cast<size_t>(joint) * 3 + static_cast<size_t>(component)] =
                        joints[static_cast<size_t>(parent) * 3 + static_cast<size_t>(component)] +
                        moved;
                }
                // world = parent_world @ local
                double product[9];
                for (int row = 0; row < 3; ++row)
                    for (int column = 0; column < 3; ++column) {
                        double total = 0.0;
                        for (int inner = 0; inner < 3; ++inner)
                            total += parent_matrix[row * 3 + inner] * matrix[inner * 3 + column];
                        product[row * 3 + column] = total;
                    }
                double* target = rotations.data() +
                                 (static_cast<size_t>(frame) * joints_ +
                                  static_cast<size_t>(joint)) * 9;
                for (int index = 0; index < 9; ++index) target[index] = product[index];
            }
        }
        // Skinning.
        for (int joint = 0; joint < joints_; ++joint) {
            const double* matrix = rotations.data() +
                                   (static_cast<size_t>(frame) * joints_ +
                                    static_cast<size_t>(joint)) * 9;
            for (int component = 0; component < 3; ++component) {
                double total = 0.0;
                for (int inner = 0; inner < 3; ++inner)
                    total += matrix[static_cast<size_t>(component) * 3 +
                                    static_cast<size_t>(inner)] *
                             rest_[static_cast<size_t>(joint)][static_cast<size_t>(inner)];
                translations[static_cast<size_t>(joint) * 3 + static_cast<size_t>(component)] =
                    joints[static_cast<size_t>(joint) * 3 + static_cast<size_t>(component)] -
                    total;
            }
        }
        for (size_t index = 0; index < count; ++index) {
            for (int slot = 0; slot < 9; ++slot) blend[index * 9 + static_cast<size_t>(slot)] = 0.0;
            for (int joint = 0; joint < joints_; ++joint) {
                const double weight =
                    selected_weights_[index * static_cast<size_t>(joints_) +
                                      static_cast<size_t>(joint)];
                if (weight == 0.0) continue;
                const double* matrix =
                    rotations.data() + (static_cast<size_t>(frame) * joints_ +
                                        static_cast<size_t>(joint)) * 9;
                for (int slot = 0; slot < 9; ++slot)
                    blend[index * 9 + static_cast<size_t>(slot)] += weight * matrix[slot];
            }
            for (int component = 0; component < 3; ++component) {
                double total = 0.0;
                for (int inner = 0; inner < 3; ++inner)
                    total += blend[index * 9 + static_cast<size_t>(component * 3 + inner)] *
                             posed[index * 3 + static_cast<size_t>(inner)];
                for (int joint = 0; joint < joints_; ++joint)
                    total += selected_weights_[index * static_cast<size_t>(joints_) +
                                               static_cast<size_t>(joint)] *
                             translations[static_cast<size_t>(joint) * 3 +
                                          static_cast<size_t>(component)];
                vertices[index * 3 + static_cast<size_t>(component)] = total;
            }
        }
        // One probe per group: mean XZ of the 24 lowest, lowest surface height.
        size_t offset = 0;
        for (size_t group_index = 0; group_index < groups_.size(); ++group_index) {
            const Group& group = groups_[group_index];
            double mean[3] = {0.0, 0.0, 0.0};
            for (int position : group.lowest) {
                const size_t index = offset + static_cast<size_t>(position);
                for (int component = 0; component < 3; ++component)
                    mean[component] += vertices[index * 3 + static_cast<size_t>(component)];
            }
            for (int component = 0; component < 3; ++component)
                mean[component] /= static_cast<double>(group.lowest.size());
            double lowest = vertices[offset * 3 + 1];
            for (size_t index = 0; index < group.ids.size(); ++index)
                lowest = std::min(lowest, vertices[(offset + index) * 3 + 1]);
            std::array<double, 3>& probe =
                probes[static_cast<size_t>(frame) * groups_.size() + group_index];
            probe = {mean[0], lowest, mean[2]};
            offset += group.ids.size();
        }
    }
}

}  // namespace sole
