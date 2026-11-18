#include "vggt.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "image.h"

namespace vggt {
namespace {

// VGGT works on 16-pixel patches, so every input side is a multiple of it.
constexpr int kPatch = 16;

struct Quaternion {
    double x, y, z, w;
};

Quaternion from_matrix(const float* matrix) {
    // Shepperd's method: pick the largest diagonal term to stay conditioned.
    const double m00 = matrix[0], m01 = matrix[1], m02 = matrix[2];
    const double m10 = matrix[3], m11 = matrix[4], m12 = matrix[5];
    const double m20 = matrix[6], m21 = matrix[7], m22 = matrix[8];
    const double trace = m00 + m11 + m22;
    Quaternion q{0, 0, 0, 1};
    if (trace > 0.0) {
        const double scale = std::sqrt(trace + 1.0) * 2.0;
        q.w = 0.25 * scale;
        q.x = (m21 - m12) / scale;
        q.y = (m02 - m20) / scale;
        q.z = (m10 - m01) / scale;
    } else if (m00 > m11 && m00 > m22) {
        const double scale = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        q.w = (m21 - m12) / scale;
        q.x = 0.25 * scale;
        q.y = (m01 + m10) / scale;
        q.z = (m02 + m20) / scale;
    } else if (m11 > m22) {
        const double scale = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        q.w = (m02 - m20) / scale;
        q.x = (m01 + m10) / scale;
        q.y = 0.25 * scale;
        q.z = (m12 + m21) / scale;
    } else {
        const double scale = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        q.w = (m10 - m01) / scale;
        q.x = (m02 + m20) / scale;
        q.y = (m12 + m21) / scale;
        q.z = 0.25 * scale;
    }
    return q;
}

// Writes the rotation into the first three columns of a 3x4 row.
void to_matrix(const Quaternion& q, float* matrix) {
    const double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    matrix[0] = static_cast<float>(1.0 - 2.0 * (yy + zz));
    matrix[1] = static_cast<float>(2.0 * (xy - wz));
    matrix[2] = static_cast<float>(2.0 * (xz + wy));
    matrix[4] = static_cast<float>(2.0 * (xy + wz));
    matrix[5] = static_cast<float>(1.0 - 2.0 * (xx + zz));
    matrix[6] = static_cast<float>(2.0 * (yz - wx));
    matrix[8] = static_cast<float>(2.0 * (xz - wy));
    matrix[9] = static_cast<float>(2.0 * (yz + wx));
    matrix[10] = static_cast<float>(1.0 - 2.0 * (xx + yy));
}

Quaternion slerp(const Quaternion& first_in, const Quaternion& second_in, double fraction) {
    Quaternion first = first_in;
    Quaternion second = second_in;
    double dot = first.x * second.x + first.y * second.y + first.z * second.z +
                 first.w * second.w;
    // Take the shorter arc, as scipy's Slerp does.
    if (dot < 0.0) {
        second = {-second.x, -second.y, -second.z, -second.w};
        dot = -dot;
    }
    if (dot > 0.9995) {
        Quaternion result;
        result.x = first.x + fraction * (second.x - first.x);
        result.y = first.y + fraction * (second.y - first.y);
        result.z = first.z + fraction * (second.z - first.z);
        result.w = first.w + fraction * (second.w - first.w);
        const double norm = std::sqrt(result.x * result.x + result.y * result.y +
                                      result.z * result.z + result.w * result.w);
        if (norm > 0.0) {
            result.x /= norm;
            result.y /= norm;
            result.z /= norm;
            result.w /= norm;
        }
        return result;
    }
    const double angle = std::acos(std::min(1.0, dot));
    const double sine = std::sin(angle);
    const double left = std::sin((1.0 - fraction) * angle) / sine;
    const double right = std::sin(fraction * angle) / sine;
    Quaternion result;
    result.x = left * first.x + right * second.x;
    result.y = left * first.y + right * second.y;
    result.z = left * first.z + right * second.z;
    result.w = left * first.w + right * second.w;
    return result;
}

// np.interp with the sample abscissae: flat outside the range.
double interpolate_linear(const std::vector<double>& sample_x,
                          const std::vector<double>& values, double x) {
    if (x <= sample_x.front()) return values.front();
    if (x >= sample_x.back()) return values.back();
    size_t index = 1;
    while (index < sample_x.size() && sample_x[index] < x) ++index;
    const double span = sample_x[index] - sample_x[index - 1];
    if (span == 0.0) return values[index];
    const double fraction = (x - sample_x[index - 1]) / span;
    return values[index - 1] + fraction * (values[index] - values[index - 1]);
}

}  // namespace

void quat_to_matrix(const float* quat, int count, float* matrix) {
    for (int index = 0; index < count; ++index) {
        const float* values = quat + static_cast<size_t>(index) * 4;
        float* target = matrix + static_cast<size_t>(index) * 9;
        const double i = values[0], j = values[1], k = values[2], r = values[3];
        const double norm = i * i + j * j + k * k + r * r;
        const double two_s = norm > 0.0 ? 2.0 / norm : 0.0;
        // The reference builds the matrix as a flat list of nine terms.
        target[0] = static_cast<float>(1 - two_s * (j * j + k * k));
        target[1] = static_cast<float>(two_s * (i * j - k * r));
        target[2] = static_cast<float>(two_s * (i * k + j * r));
        target[3] = static_cast<float>(two_s * (i * j + k * r));
        target[4] = static_cast<float>(1 - two_s * (i * i + k * k));
        target[5] = static_cast<float>(two_s * (j * k - i * r));
        target[6] = static_cast<float>(two_s * (i * k - j * r));
        target[7] = static_cast<float>(two_s * (j * k + i * r));
        target[8] = static_cast<float>(1 - two_s * (i * i + j * j));
    }
}

bool decode(const float* pose_encoding, int frames, int height, int width,
            std::vector<float>& extrinsic, std::vector<float>& intrinsic, std::string& error) {
    if (frames <= 0) {
        error = "no views to decode";
        return false;
    }
    std::vector<float> rotations(static_cast<size_t>(frames) * 9);
    // The quaternion sits after the translation in each row.
    std::vector<float> quaternions(static_cast<size_t>(frames) * 4);
    for (int index = 0; index < frames; ++index)
        for (int axis = 0; axis < 4; ++axis)
            quaternions[static_cast<size_t>(index) * 4 + axis] =
                pose_encoding[static_cast<size_t>(index) * 9 + 3 + axis];
    quat_to_matrix(quaternions.data(), frames, rotations.data());

    extrinsic.assign(static_cast<size_t>(frames) * 12, 0.0f);
    intrinsic.assign(static_cast<size_t>(frames) * 9, 0.0f);
    for (int index = 0; index < frames; ++index) {
        const float* row = pose_encoding + static_cast<size_t>(index) * 9;
        float* rotation = extrinsic.data() + static_cast<size_t>(index) * 12;
        // 3x4 row-major: the rotation occupies the first three columns of each row.
        for (int line = 0; line < 3; ++line) {
            for (int column = 0; column < 3; ++column)
                rotation[line * 4 + column] =
                    rotations[static_cast<size_t>(index) * 9 + line * 3 + column];
            rotation[line * 4 + 3] = row[line];
        }

        float* parameters = intrinsic.data() + static_cast<size_t>(index) * 9;
        // Kept in float: the reference computes the focal lengths in float32.
        const float vertical = (height / 2.0f) / std::tan(row[7] / 2.0f);
        const float horizontal = (width / 2.0f) / std::tan(row[8] / 2.0f);
        parameters[0] = horizontal;
        parameters[4] = vertical;
        parameters[2] = static_cast<float>(width / 2.0f);
        parameters[5] = static_cast<float>(height / 2.0f);
        parameters[8] = 1.0f;
    }
    return true;
}

bool interpolate(const float* extrinsic, const float* intrinsic,
                 const std::vector<int64_t>& sample_indices, int target_len,
                 std::vector<float>& full_extrinsic, std::vector<float>& full_intrinsic,
                 std::string& error) {
    const int samples = static_cast<int>(sample_indices.size());
    if (samples == 0 || target_len <= 0) {
        error = "nothing to interpolate";
        return false;
    }
    if (samples == target_len) {
        full_extrinsic.assign(extrinsic, extrinsic + static_cast<size_t>(samples) * 12);
        full_intrinsic.assign(intrinsic, intrinsic + static_cast<size_t>(samples) * 9);
        return true;
    }
    full_extrinsic.assign(static_cast<size_t>(target_len) * 12, 0.0f);
    full_intrinsic.assign(static_cast<size_t>(target_len) * 9, 0.0f);
    if (samples == 1) {
        for (int frame = 0; frame < target_len; ++frame) {
            std::copy(extrinsic, extrinsic + 12, full_extrinsic.begin() + static_cast<size_t>(frame) * 12);
            std::copy(intrinsic, intrinsic + 9, full_intrinsic.begin() + static_cast<size_t>(frame) * 9);
        }
        return true;
    }
    std::vector<double> sample_x(samples);
    for (int index = 0; index < samples; ++index) sample_x[index] = static_cast<double>(sample_indices[index]);

    // The extrinsic rows are 3x4: rotation in the first three columns, translation last.
    std::vector<float> rotation_matrices(static_cast<size_t>(samples) * 9);
    for (int index = 0; index < samples; ++index) {
        const float* source = extrinsic + static_cast<size_t>(index) * 12;
        for (int line = 0; line < 3; ++line)
            for (int column = 0; column < 3; ++column)
                rotation_matrices[static_cast<size_t>(index) * 9 + line * 3 + column] =
                    source[line * 4 + column];
    }
    std::vector<Quaternion> rotations(samples);
    for (int index = 0; index < samples; ++index)
        rotations[index] = from_matrix(rotation_matrices.data() + static_cast<size_t>(index) * 9);

    for (int frame = 0; frame < target_len; ++frame) {
        const double x = static_cast<double>(frame);
        // Locate the bracketing pair of samples.
        int upper = 1;
        while (upper < samples && sample_x[upper] < x) ++upper;
        upper = std::min(upper, samples - 1);
        const int lower = upper - 1;
        double fraction = 0.0;
        if (x <= sample_x.front()) {
            fraction = 0.0;
        } else if (x >= sample_x.back()) {
            fraction = 1.0;
        } else {
            const double span = sample_x[upper] - sample_x[lower];
            fraction = span > 0.0 ? (x - sample_x[lower]) / span : 0.0;
        }
        float* rotation = full_extrinsic.data() + static_cast<size_t>(frame) * 12;
        if (sample_x.front() == sample_x.back()) {
            to_matrix(rotations[0], rotation);
        } else if (x <= sample_x.front()) {
            to_matrix(rotations.front(), rotation);
        } else if (x >= sample_x.back()) {
            to_matrix(rotations.back(), rotation);
        } else {
            to_matrix(slerp(rotations[lower], rotations[upper], fraction), rotation);
        }
        for (int row = 0; row < 3; ++row) {
            std::vector<double> values(samples);
            for (int index = 0; index < samples; ++index)
                values[index] = extrinsic[static_cast<size_t>(index) * 12 + row * 4 + 3];
            rotation[row * 4 + 3] = static_cast<float>(interpolate_linear(sample_x, values, x));
        }
        float* parameters = full_intrinsic.data() + static_cast<size_t>(frame) * 9;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                std::vector<double> values(samples);
                for (int index = 0; index < samples; ++index)
                    values[index] = intrinsic[static_cast<size_t>(index) * 9 + row * 3 + column];
                parameters[row * 3 + column] =
                    static_cast<float>(interpolate_linear(sample_x, values, x));
            }
        }
    }
    return true;
}

void to_yup(const float* camera_rt, int frames, std::vector<float>& out) {
    out.assign(static_cast<size_t>(frames) * 16, 0.0f);
    for (int index = 0; index < frames; ++index) {
        const float* source = camera_rt + static_cast<size_t>(index) * 16;
        float* target = out.data() + static_cast<size_t>(index) * 16;
        for (int row = 0; row < 4; ++row) {
            for (int column = 0; column < 4; ++column) {
                // Multiplying by diag(1, -1, -1, 1) flips the sign of columns 1 and 2.
                const double scale = (column == 1 || column == 2) ? -1.0 : 1.0;
                target[row * 4 + column] = static_cast<float>(source[row * 4 + column] * scale);
            }
        }
    }
}

ViewShape target_shape(int height, int width, int resolution) {
    const auto round_to_patch = [](double value) {
        const double patches = std::round(value / kPatch);
        return std::max(kPatch, static_cast<int>(patches) * kPatch);
    };
    const double aspect = static_cast<double>(height) / std::max(width, 1);
    ViewShape shape;
    if (aspect >= 1.0) {
        shape.height = resolution;
        shape.width = round_to_patch(resolution / aspect);
    } else {
        shape.height = round_to_patch(resolution * aspect);
        shape.width = resolution;
    }
    return shape;
}

bool preprocess(const uint8_t* bgr, int width, int height, const ViewShape& shape, float* planar,
                std::string& error) {
    if (width <= 0 || height <= 0 || shape.width <= 0 || shape.height <= 0) {
        error = "invalid frame or target size";
        return false;
    }
    // Extreme aspect ratios are cropped to 1:2 .. 2:1 before resizing.
    int left = 0, top = 0, cropped_width = width, cropped_height = height;
    const double aspect = static_cast<double>(height) / std::max(width, 1);
    if (aspect < 0.5) {
        cropped_width = std::min(width, std::max(1, static_cast<int>(std::lround(height / 0.5))));
        left = std::max((width - cropped_width) / 2, 0);
    } else if (aspect > 2.0) {
        cropped_height = std::min(height, std::max(1, static_cast<int>(std::lround(width * 2.0))));
        top = std::max((height - cropped_height) / 2, 0);
    }

    // The reference round-trips through JPEG first, so channels are RGB from there on.
    std::vector<uint8_t> rgb(static_cast<size_t>(cropped_width) * cropped_height * 3);
    for (int row = 0; row < cropped_height; ++row) {
        const uint8_t* source = bgr + (static_cast<size_t>(top + row) * width + left) * 3;
        uint8_t* target = rgb.data() + static_cast<size_t>(row) * cropped_width * 3;
        for (int column = 0; column < cropped_width; ++column) {
            target[column * 3 + 0] = source[column * 3 + 2];
            target[column * 3 + 1] = source[column * 3 + 1];
            target[column * 3 + 2] = source[column * 3 + 0];
        }
    }
    std::vector<uint8_t> resized(static_cast<size_t>(shape.width) * shape.height * 3);
    image::resize_bicubic(rgb.data(), cropped_width, cropped_height, resized.data(), shape.width,
                          shape.height, 3);

    const size_t plane = static_cast<size_t>(shape.width) * shape.height;
    for (size_t index = 0; index < plane; ++index) {
        planar[index] = resized[index * 3 + 0] / 255.0f;
        planar[plane + index] = resized[index * 3 + 1] / 255.0f;
        planar[2 * plane + index] = resized[index * 3 + 2] / 255.0f;
    }
    return true;
}

}  // namespace vggt
