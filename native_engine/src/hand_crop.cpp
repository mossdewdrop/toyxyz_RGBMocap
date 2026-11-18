#include "hand_crop.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace hand_crop {
namespace {

const float kPatchMean[3] = {0.485f, 0.456f, 0.406f};
const float kPatchDeviation[3] = {0.229f, 0.224f, 0.225f};

double pixel(const uint8_t* rgb, int width, int height, int x, int y, int channel) {
    if (x < 0 || y < 0 || x >= width || y >= height) return 0.0;
    return rgb[(static_cast<size_t>(y) * width + static_cast<size_t>(x)) * 3 +
               static_cast<size_t>(channel)];
}

// Bilinear tap of one channel with OpenCV's remap conventions: the sampling
// position is quantised to 1/32 pixel and the 2x2 weights are integers over 1024.
// Taps outside the image contribute nothing (BORDER_CONSTANT with black).
double sample(const uint8_t* rgb, int width, int height, double x, double y, int channel) {
    const int scaled_x = static_cast<int>(std::nearbyint(x * 32.0));
    const int scaled_y = static_cast<int>(std::nearbyint(y * 32.0));
    const int left = scaled_x >> 5;
    const int top = scaled_y >> 5;
    const int fraction_x = scaled_x & 31;
    const int fraction_y = scaled_y & 31;
    const double value =
        pixel(rgb, width, height, left, top, channel) * (32 - fraction_x) * (32 - fraction_y) +
        pixel(rgb, width, height, left + 1, top, channel) * fraction_x * (32 - fraction_y) +
        pixel(rgb, width, height, left, top + 1, channel) * (32 - fraction_x) * fraction_y +
        pixel(rgb, width, height, left + 1, top + 1, channel) * fraction_x * fraction_y;
    return value / 1024.0;
}

// Jacobi eigen decomposition of a symmetric 3x3, ascending enough for a polar
// projection: `vectors` holds the columns, `values` the eigenvalues.
void eigen_symmetric(const double* matrix, double* values, double* vectors) {
    double a[9];
    std::memcpy(a, matrix, sizeof(a));
    for (int index = 0; index < 9; ++index) vectors[index] = (index % 4 == 0) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 32; ++sweep) {
        double largest = 0.0;
        int p = 0, q = 1;
        for (int row = 0; row < 3; ++row)
            for (int column = row + 1; column < 3; ++column)
                if (std::fabs(a[row * 3 + column]) > largest) {
                    largest = std::fabs(a[row * 3 + column]);
                    p = row;
                    q = column;
                }
        if (largest < 1e-18) break;
        const double theta =
            0.5 * std::atan2(2.0 * a[p * 3 + q], a[q * 3 + q] - a[p * 3 + p]);
        const double cosine = std::cos(theta);
        const double sine = std::sin(theta);
        double rotation[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        rotation[p * 3 + p] = cosine;
        rotation[q * 3 + q] = cosine;
        rotation[p * 3 + q] = sine;
        rotation[q * 3 + p] = -sine;
        // A <- R^T A R and V <- V R.
        double temporary[9];
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                double sum = 0.0;
                for (int step = 0; step < 3; ++step)
                    sum += rotation[step * 3 + row] * a[step * 3 + column];
                temporary[row * 3 + column] = sum;
            }
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                double sum = 0.0;
                for (int step = 0; step < 3; ++step)
                    sum += temporary[row * 3 + step] * rotation[step * 3 + column];
                a[row * 3 + column] = sum;
            }
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column) {
                double sum = 0.0;
                for (int step = 0; step < 3; ++step)
                    sum += vectors[row * 3 + step] * rotation[step * 3 + column];
                temporary[row * 3 + column] = sum;
            }
        std::memcpy(vectors, temporary, sizeof(temporary));
    }
    for (int index = 0; index < 3; ++index) values[index] = a[index * 4];
}

// The rotation nearest to `matrix` in the chordal sense: M (M^T M)^(-1/2).
void project_rotation(const double* matrix, double* out) {
    double gram[9];
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int step = 0; step < 3; ++step)
                sum += matrix[step * 3 + row] * matrix[step * 3 + column];
            gram[row * 3 + column] = sum;
        }
    double values[3];
    double vectors[9];
    eigen_symmetric(gram, values, vectors);
    double inverse_root[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int index = 0; index < 3; ++index) {
        const double scale = 1.0 / std::sqrt(std::max(1e-18, values[index]));
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                inverse_root[row * 3 + column] +=
                    scale * vectors[row * 3 + index] * vectors[column * 3 + index];
    }
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int step = 0; step < 3; ++step)
                sum += matrix[row * 3 + step] * inverse_root[step * 3 + column];
            out[row * 3 + column] = sum;
        }
}

}  // namespace

void expand_to_aspect(double width, double height, double target_width, double target_height,
                      double& out_width, double& out_height) {
    if (height / width < target_height / target_width) {
        out_width = width;
        out_height = std::max(width * target_height / target_width, height);
        return;
    }
    out_width = std::max(height * target_width / target_height, width);
    out_height = height;
}

void crop(const uint8_t* rgb, int width, int height, double centre_x, double centre_y,
          double box, int patch, bool flip, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(patch) * static_cast<size_t>(patch) * 3);
    const double scale = box / static_cast<double>(patch);
    const double half = static_cast<double>(patch) * 0.5;
    for (int y = 0; y < patch; ++y) {
        const double source_y = (static_cast<double>(y) - half) * scale + centre_y;
        for (int x = 0; x < patch; ++x) {
            // The mirrored crop reads the original at the mirrored centre.
            const double offset = (static_cast<double>(x) - half) * scale;
            const double source_x = flip ? centre_x - offset : centre_x + offset;
            for (int channel = 0; channel < 3; ++channel) {
                const double value = sample(rgb, width, height, source_x, source_y, channel);
                out[(static_cast<size_t>(y) * static_cast<size_t>(patch) +
                     static_cast<size_t>(x)) * 3 + static_cast<size_t>(channel)] =
                    static_cast<uint8_t>(std::nearbyint(value));
            }
        }
    }
}

void prepare(const uint8_t* rgb, int width, int height, const double* box, int side,
             std::vector<float>& out) {
    const double size_x = box[2] - box[0];
    const double size_y = box[3] - box[1];
    const double centre_x = (box[2] + box[0]) * 0.5;
    const double centre_y = (box[3] + box[1]) * 0.5;
    double expanded_x = 0.0, expanded_y = 0.0;
    expand_to_aspect(2.0 * size_x, 2.0 * size_y, static_cast<double>(kCropAspectWidth),
                     static_cast<double>(kCropAspectHeight), expanded_x, expanded_y);
    const double scale_box = std::max(expanded_x, expanded_y);
    std::vector<uint8_t> patch;
    crop(rgb, width, height, centre_x, centre_y, scale_box, kPatchSize, side == 0, patch);
    const int kept_width = kPatchSize - 2 * kSideBars;
    out.assign(static_cast<size_t>(3) * kPatchSize * kept_width, 0.0f);
    for (int channel = 0; channel < 3; ++channel) {
        // The reference reverses the channels (RGB -> BGR) before normalising.
        const int source_channel = 2 - channel;
        const float mean = 255.0f * kPatchMean[channel];
        const float deviation = 255.0f * kPatchDeviation[channel];
        for (int y = 0; y < kPatchSize; ++y)
            for (int x = 0; x < kept_width; ++x) {
                const size_t target = (static_cast<size_t>(channel) * kPatchSize +
                                       static_cast<size_t>(y)) * kept_width +
                                      static_cast<size_t>(x);
                const size_t source = (static_cast<size_t>(y) * kPatchSize +
                                       static_cast<size_t>(x + kSideBars)) * 3 +
                                      static_cast<size_t>(source_channel);
                out[target] = (static_cast<float>(patch[source]) - mean) / deviation;
            }
    }
}

std::vector<float> gaussian_kernel(double sigma) {
    const int radius = static_cast<int>(4.0 * sigma + 0.5);
    std::vector<float> kernel(static_cast<size_t>(2 * radius + 1), 0.0f);
    double total = 0.0;
    for (int index = -radius; index <= radius; ++index) {
        const double value = std::exp(-0.5 / (sigma * sigma) * index * index);
        kernel[static_cast<size_t>(index + radius)] = static_cast<float>(value);
        total += value;
    }
    for (float& value : kernel) value = static_cast<float>(value / total);
    return kernel;
}

std::vector<float> gaussian_smooth(const std::vector<float>& values, int frames, int row_size,
                                   const std::vector<float>& kernel) {
    const int radius = static_cast<int>(kernel.size() / 2);
    std::vector<float> out(values.size(), 0.0f);
    for (int frame = 0; frame < frames; ++frame)
        for (int column = 0; column < row_size; ++column) {
            double sum = 0.0;
            for (int tap = -radius; tap <= radius; ++tap) {
                const int source = std::min(frames - 1, std::max(0, frame + tap));
                sum += static_cast<double>(values[static_cast<size_t>(source) * row_size + column]) *
                       static_cast<double>(kernel[static_cast<size_t>(tap + radius)]);
            }
            out[static_cast<size_t>(frame) * row_size + column] = static_cast<float>(sum);
        }
    return out;
}

void smooth_rotations(std::vector<float>& matrices, int frames, double sigma) {
    const std::vector<float> kernel = gaussian_kernel(sigma);
    const std::vector<float> smoothed = gaussian_smooth(matrices, frames, 9, kernel);
    for (int frame = 0; frame < frames; ++frame) {
        double matrix[9];
        for (int index = 0; index < 9; ++index)
            matrix[index] = static_cast<double>(smoothed[static_cast<size_t>(frame) * 9 + index]);
        double projected[9];
        project_rotation(matrix, projected);
        for (int index = 0; index < 9; ++index)
            matrices[static_cast<size_t>(frame) * 9 + index] =
                static_cast<float>(projected[index]);
    }
}

}  // namespace hand_crop
