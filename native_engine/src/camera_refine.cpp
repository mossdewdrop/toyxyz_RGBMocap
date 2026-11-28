#include "camera_refine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

namespace camera_refine {
namespace {

constexpr double kPi = 3.14159265358979323846;

Mat3 multiply(const Mat3& first, const Mat3& second) {
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int step = 0; step < 3; ++step)
                sum += first[static_cast<size_t>(row * 3 + step)] *
                       second[static_cast<size_t>(step * 3 + column)];
            out[static_cast<size_t>(row * 3 + column)] = sum;
        }
    return out;
}

Mat3 transpose(const Mat3& value) {
    Mat3 out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            out[static_cast<size_t>(row * 3 + column)] =
                value[static_cast<size_t>(column * 3 + row)];
    return out;
}

// The intrinsics are a matrix of the usual shape (fx, fy, cx, cy, 0, 0, 1), so a general
// adjugate inverse is fine and avoids a special case that hides a degenerate matrix.
bool invert(const Mat3& value, Mat3& out) {
    const double determinant =
        value[0] * (value[4] * value[8] - value[5] * value[7]) -
        value[1] * (value[3] * value[8] - value[5] * value[6]) +
        value[2] * (value[3] * value[7] - value[4] * value[6]);
    if (!(std::fabs(determinant) > 1e-12)) return false;
    const double scale = 1.0 / determinant;
    out[0] = (value[4] * value[8] - value[5] * value[7]) * scale;
    out[1] = (value[2] * value[7] - value[1] * value[8]) * scale;
    out[2] = (value[1] * value[5] - value[2] * value[4]) * scale;
    out[3] = (value[5] * value[6] - value[3] * value[8]) * scale;
    out[4] = (value[0] * value[8] - value[2] * value[6]) * scale;
    out[5] = (value[2] * value[3] - value[0] * value[5]) * scale;
    out[6] = (value[3] * value[7] - value[4] * value[6]) * scale;
    out[7] = (value[1] * value[6] - value[0] * value[7]) * scale;
    out[8] = (value[0] * value[4] - value[1] * value[3]) * scale;
    return true;
}

std::array<double, 3> transform(const Mat3& matrix, const std::array<double, 3>& vector) {
    return {matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
            matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2],
            matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2]};
}

// Rodrigues, the same mapping as `Rotation.from_rotvec`.
Mat3 rotation_from_vector(const std::array<double, 3>& rotation_vector) {
    const double angle = std::sqrt(rotation_vector[0] * rotation_vector[0] +
                                   rotation_vector[1] * rotation_vector[1] +
                                   rotation_vector[2] * rotation_vector[2]);
    if (!(angle > 1e-12)) {
        return Mat3{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    }
    const std::array<double, 3> axis{rotation_vector[0] / angle, rotation_vector[1] / angle,
                                     rotation_vector[2] / angle};
    const double sine = std::sin(angle);
    const double cosine = std::cos(angle);
    const double rest = 1.0 - cosine;
    const double x = axis[0];
    const double y = axis[1];
    const double z = axis[2];
    return Mat3{cosine + x * x * rest,     x * y * rest - z * sine, x * z * rest + y * sine,
                y * x * rest + z * sine, cosine + y * y * rest,     y * z * rest - x * sine,
                z * x * rest - y * sine, z * y * rest + x * sine,   cosine + z * z * rest};
}

// Square system by Gaussian elimination with partial pivoting; false when singular.
bool solve(double* matrix, double* right, int size) {
    for (int column = 0; column < size; ++column) {
        int pivot = column;
        for (int row = column + 1; row < size; ++row)
            if (std::fabs(matrix[row * size + column]) >
                std::fabs(matrix[pivot * size + column]))
                pivot = row;
        if (std::fabs(matrix[pivot * size + column]) < 1e-12) return false;
        if (pivot != column) {
            for (int step = 0; step < size; ++step)
                std::swap(matrix[column * size + step], matrix[pivot * size + step]);
            std::swap(right[column], right[pivot]);
        }
        const double diagonal = matrix[column * size + column];
        for (int row = column + 1; row < size; ++row) {
            const double factor = matrix[row * size + column] / diagonal;
            if (factor == 0.0) continue;
            for (int step = column; step < size; ++step)
                matrix[row * size + step] -= factor * matrix[column * size + step];
            right[row] -= factor * right[column];
        }
    }
    for (int row = size - 1; row >= 0; --row) {
        double sum = right[row];
        for (int column = row + 1; column < size; ++column) sum -= matrix[row * size + column] *
                                                                   right[column];
        right[row] = sum / matrix[row * size + row];
    }
    return true;
}

// The homography taking `a` to `b` through four correspondences (h33 = 1).
bool homography(const std::array<std::array<double, 2>, 4>& a,
                const std::array<std::array<double, 2>, 4>& b, Mat3& out) {
    double matrix[64] = {0.0};
    double right[8] = {0.0};
    for (int index = 0; index < 4; ++index) {
        const double u = a[static_cast<size_t>(index)][0];
        const double v = a[static_cast<size_t>(index)][1];
        const double x = b[static_cast<size_t>(index)][0];
        const double y = b[static_cast<size_t>(index)][1];
        double* first = matrix + index * 16;
        first[0] = u;
        first[1] = v;
        first[2] = 1.0;
        first[6] = -x * u;
        first[7] = -x * v;
        right[index * 2] = x;
        double* second = matrix + index * 16 + 8;
        second[3] = u;
        second[4] = v;
        second[5] = 1.0;
        second[6] = -y * u;
        second[7] = -y * v;
        right[index * 2 + 1] = y;
    }
    if (!solve(matrix, right, 8)) return false;
    out = Mat3{right[0], right[1], right[2], right[3], right[4], right[5],
               right[6], right[7], 1.0};
    return true;
}

std::array<double, 2> apply_homography(const Mat3& h, const std::array<double, 2>& point) {
    const std::array<double, 3> projected = transform(h, {point[0], point[1], 1.0});
    const double w = std::fabs(projected[2]) > 1e-12 ? projected[2] : 1e-12;
    return {projected[0] / w, projected[1] / w};
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle]
                                  : (values[middle - 1] + values[middle]) * 0.5;
}

// np.percentile's default: linear interpolation between the two nearest order statistics.
double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = fraction * static_cast<double>(values.size() - 1);
    const size_t low = static_cast<size_t>(std::floor(position));
    const size_t high = std::min(low + 1, values.size() - 1);
    const double weight = position - static_cast<double>(low);
    return values[low] * (1.0 - weight) + values[high] * weight;
}

}  // namespace

Fit fit_rotation(const std::vector<std::array<double, 2>>& a,
                 const std::vector<std::array<double, 2>>& b, const Mat3& k,
                 const Mat3& saved, int width, int height) {
    Fit out;
    if (a.size() != b.size() || a.size() < static_cast<size_t>(kMinimumMatches)) {
        out.reason = "too few background matches";
        return out;
    }
    // Consensus on the homography first: a background rotation produces one, and the
    // survivors are the only correspondences the rotation fit may see.
    const size_t count = a.size();
    std::mt19937 random(42);
    std::uniform_int_distribution<size_t> pick(0, count - 1);
    std::vector<uint8_t> best(count, 0);
    size_t best_inliers = 0;
    for (int iteration = 0; iteration < 600; ++iteration) {
        std::array<size_t, 4> chosen{};
        bool distinct = false;
        while (!distinct) {
            for (size_t& index : chosen) index = pick(random);
            distinct = chosen[0] != chosen[1] && chosen[0] != chosen[2] &&
                       chosen[0] != chosen[3] && chosen[1] != chosen[2] &&
                       chosen[1] != chosen[3] && chosen[2] != chosen[3];
        }
        std::array<std::array<double, 2>, 4> from{};
        std::array<std::array<double, 2>, 4> to{};
        for (int index = 0; index < 4; ++index) {
            from[static_cast<size_t>(index)] = a[chosen[static_cast<size_t>(index)]];
            to[static_cast<size_t>(index)] = b[chosen[static_cast<size_t>(index)]];
        }
        Mat3 h{};
        if (!homography(from, to, h)) continue;
        std::vector<uint8_t> mask(count, 0);
        size_t inliers = 0;
        for (size_t index = 0; index < count; ++index) {
            const std::array<double, 2> projected = apply_homography(h, a[index]);
            const double dx = projected[0] - b[index][0];
            const double dy = projected[1] - b[index][1];
            if (std::sqrt(dx * dx + dy * dy) <= kInlierPixels) {
                mask[index] = 1;
                ++inliers;
            }
        }
        if (inliers > best_inliers) {
            best_inliers = inliers;
            best = std::move(mask);
        }
    }
    std::vector<std::array<double, 2>> kept_a;
    std::vector<std::array<double, 2>> kept_b;
    for (size_t index = 0; index < count; ++index)
        if (best[index]) {
            kept_a.push_back(a[index]);
            kept_b.push_back(b[index]);
        }
    out.matches = static_cast<int>(kept_a.size());
    if (kept_a.size() < static_cast<size_t>(kMinimumMatches)) {
        out.reason = "too few background inliers";
        return out;
    }
    // The rotation is only observable if the matches spread over the frame; a cluster in
    // one corner fits a rotation that is wrong everywhere else.
    {
        std::vector<std::array<int, 2>> cells;
        for (const std::array<double, 2>& point : kept_a) {
            const std::array<int, 2> cell{
                static_cast<int>(std::floor(point[0] / std::max(1, width) * 4.0)),
                static_cast<int>(std::floor(point[1] / std::max(1, height) * 3.0))};
            if (std::find(cells.begin(), cells.end(), cell) == cells.end()) cells.push_back(cell);
        }
        if (static_cast<int>(cells.size()) < kMinimumCells) {
            out.reason = "insufficient background coverage";
            return out;
        }
    }
    // Train on half, judge on the other half — in the reference's fixed seed order, so the
    // same input always splits the same way.
    std::vector<size_t> order(kept_a.size());
    for (size_t index = 0; index < order.size(); ++index) order[index] = index;
    std::mt19937 shuffle(42);
    std::shuffle(order.begin(), order.end(), shuffle);
    std::vector<size_t> train;
    std::vector<size_t> test;
    for (size_t index = 0; index < order.size(); ++index)
        (index % 2 == 0 ? train : test).push_back(order[index]);

    Mat3 inverse_k{};
    if (!invert(k, inverse_k)) {
        out.reason = "degenerate intrinsics";
        return out;
    }
    std::vector<std::array<double, 3>> rays(kept_a.size());
    for (size_t index = 0; index < kept_a.size(); ++index)
        rays[index] = transform(inverse_k, {kept_a[index][0], kept_a[index][1], 1.0});

    const auto project_point = [&](const Mat3& rotation, const std::array<double, 3>& ray) {
        const std::array<double, 3> camera = transform(rotation, ray);
        std::array<double, 3> pixel = transform(k, camera);
        pixel[2] = std::max(pixel[2], 1e-8);
        return std::array<double, 2>{pixel[0] / pixel[2], pixel[1] / pixel[2]};
    };
    const auto absolute = [&](const std::array<double, 3>& rotation_vector) {
        return multiply(rotation_from_vector(rotation_vector), saved);
    };

    // Levenberg-Marquardt on the reference's robust loss (soft-L1, scale 1) so a stray
    // inlier cannot drag the answer.
    std::array<double, 3> state{0.0, 0.0, 0.0};
    const auto cost = [&](const std::array<double, 3>& candidate) {
        const Mat3 rotation = absolute(candidate);
        double total = 0.0;
        for (size_t index : train) {
            const std::array<double, 2> projected = project_point(rotation, rays[index]);
            const double dx = projected[0] - kept_b[index][0];
            const double dy = projected[1] - kept_b[index][1];
            const double squared = dx * dx + dy * dy;
            total += 2.0 * (std::sqrt(1.0 + squared) - 1.0);
        }
        return total;
    };
    double current = cost(state);
    double damping = 1e-3;
    int evaluations = 1;
    while (evaluations < 35) {
        // Numerical Jacobian of the train residuals with respect to the rotation vector.
        const size_t rows = train.size() * 2;
        std::vector<double> jacobian(rows * 3, 0.0);
        std::vector<double> residual(rows, 0.0);
        std::vector<double> weight(rows, 0.0);
        const Mat3 rotation = absolute(state);
        const double step = 1e-6;
        for (int column = 0; column < 3; ++column) {
            std::array<double, 3> moved = state;
            moved[static_cast<size_t>(column)] += step;
            const Mat3 forward = absolute(moved);
            for (size_t slot = 0; slot < train.size(); ++slot) {
                const size_t index = train[slot];
                const std::array<double, 2> base = project_point(rotation, rays[index]);
                const std::array<double, 2> shifted = project_point(forward, rays[index]);
                jacobian[(slot * 2) * 3 + static_cast<size_t>(column)] =
                    (shifted[0] - base[0]) / step;
                jacobian[(slot * 2 + 1) * 3 + static_cast<size_t>(column)] =
                    (shifted[1] - base[1]) / step;
            }
        }
        for (size_t slot = 0; slot < train.size(); ++slot) {
            const size_t index = train[slot];
            const std::array<double, 2> projected = project_point(rotation, rays[index]);
            const double first = projected[0] - kept_b[index][0];
            const double second = projected[1] - kept_b[index][1];
            residual[slot * 2] = first;
            residual[slot * 2 + 1] = second;
            weight[slot * 2] = 1.0 / std::sqrt(1.0 + first * first);
            weight[slot * 2 + 1] = 1.0 / std::sqrt(1.0 + second * second);
        }
        double normal[9] = {0.0};
        double right[3] = {0.0};
        for (size_t row = 0; row < rows; ++row)
            for (int column = 0; column < 3; ++column) {
                const double scaled = jacobian[row * 3 + static_cast<size_t>(column)] *
                                      weight[row];
                right[column] -= scaled * residual[row];
                for (int other = 0; other < 3; ++other)
                    normal[column * 3 + other] +=
                        scaled * jacobian[row * 3 + static_cast<size_t>(other)] * weight[row];
            }
        for (int diagonal = 0; diagonal < 3; ++diagonal)
            normal[diagonal * 3 + diagonal] *= 1.0 + damping;
        double delta[3] = {right[0], right[1], right[2]};
        if (!solve(normal, delta, 3)) break;
        std::array<double, 3> candidate = state;
        for (int axis = 0; axis < 3; ++axis)
            candidate[static_cast<size_t>(axis)] += delta[axis];
        ++evaluations;
        const double trial = cost(candidate);
        if (trial < current) {
            state = candidate;
            current = trial;
            damping = std::max(damping * 0.3, 1e-9);
            if (std::fabs(delta[0]) + std::fabs(delta[1]) + std::fabs(delta[2]) < 1e-10) break;
        } else {
            damping *= 10.0;
            if (damping > 1e8) break;
        }
    }

    const Mat3 fitted = absolute(state);
    std::vector<double> before;
    std::vector<double> after;
    before.reserve(test.size());
    after.reserve(test.size());
    const Mat3 kept = saved;
    for (size_t index : test) {
        const std::array<double, 2> wanted{kept_b[index][0], kept_b[index][1]};
        const std::array<double, 2> prior = project_point(kept, rays[index]);
        const std::array<double, 2> refined = project_point(fitted, rays[index]);
        before.push_back(std::hypot(prior[0] - wanted[0], prior[1] - wanted[1]));
        after.push_back(std::hypot(refined[0] - wanted[0], refined[1] - wanted[1]));
    }
    out.before_px = median(before);
    out.after_px = median(after);
    out.p90_px = percentile(after, 0.9);
    out.correction_degrees =
        std::sqrt(state[0] * state[0] + state[1] * state[1] + state[2] * state[2]) * 180.0 / kPi;
    out.rotation = fitted;
    // The reference's acceptance, threshold for threshold. A correction that improves only
    // marginally, or that has to move the camera by more than a couple of degrees to do it,
    // is parallax rather than a camera error: the saved rotation is kept.
    out.accepted = out.correction_degrees <= kAcceptCorrectionDegrees &&
                   out.after_px < kAcceptAfterPixels && out.p90_px < kAcceptP90Pixels &&
                   out.after_px < out.before_px * kAcceptImprovement &&
                   out.before_px - out.after_px > kAcceptMarginPixels;
    out.reason = out.accepted ? "accepted"
                              : "parallax, small benefit or unreliable rotation fit";
    return out;
}

std::vector<uint8_t> background_mask(const std::vector<BoxTrack>& tracks, int index,
                                     const MaskSpec& spec) {
    const size_t total = static_cast<size_t>(std::max(0, spec.width)) *
                         static_cast<size_t>(std::max(0, spec.height));
    std::vector<uint8_t> mask(total, 255);
    if (spec.width <= 0 || spec.height <= 0 || spec.source_width <= 0) return mask;
    const double scale = static_cast<double>(spec.width) / spec.source_width;
    for (const BoxTrack& track : tracks) {
        // The take's own timeline starts at `start` inside the clip the boxes describe.
        const int frame = spec.begin + index - track.start;
        if (frame < 0 || frame >= static_cast<int>(track.boxes.size())) continue;
        const std::array<double, 4>& box = track.boxes[static_cast<size_t>(frame)];
        bool finite = true;
        for (double value : box) finite = finite && std::isfinite(value);
        if (!finite) continue;
        const double x1 = box[0] * scale;
        const double y1 = box[1] * scale;
        const double x2 = box[2] * scale;
        const double y2 = box[3] * scale;
        // `max(10, 8% of the box width)` in measurement pixels, so a distant actor still
        // gets a usable band of padding around the eight-pixel body it occupies.
        const double pad = std::max(10.0, (x2 - x1) * 0.08);
        const int left = std::max(0, static_cast<int>(x1 - pad));
        const int top = std::max(0, static_cast<int>(y1 - pad));
        const int right = std::min(spec.width - 1, static_cast<int>(x2 + pad));
        const int bottom = std::min(spec.height - 1, static_cast<int>(y2 + pad));
        for (int row = top; row <= bottom; ++row)
            for (int column = left; column <= right; ++column)
                mask[static_cast<size_t>(row) * static_cast<size_t>(spec.width) +
                     static_cast<size_t>(column)] = 0;
    }
    return mask;
}

int sample_stride(double fps, int frames) {
    if (frames <= 1) return 1;
    // Python's `round` is half-to-even, which is what `std::rint` does by default.
    const int rate = fps > 0.0 ? static_cast<int>(std::rint(fps / 5.0)) : 1;
    const int capped = static_cast<int>(std::ceil(static_cast<double>(frames) / 600.0));
    return std::max({1, rate, capped});
}

namespace {

struct Plane {
    int width = 0;
    int height = 0;
    std::vector<float> pixels;

    float at(int x, int y) const {
        return pixels[static_cast<size_t>(y) * static_cast<size_t>(width) +
                      static_cast<size_t>(x)];
    }
};

// `pyrDown`: the [1 4 6 4 1]/16 kernel, separable, then every other pixel.
Plane downsample(const Plane& source) {
    Plane out;
    out.width = std::max(1, source.width / 2);
    out.height = std::max(1, source.height / 2);
    out.pixels.assign(static_cast<size_t>(out.width) * static_cast<size_t>(out.height), 0.0f);
    const double kernel[5] = {1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0};
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x) {
            double sum = 0.0;
            for (int row = -2; row <= 2; ++row) {
                const int sample_y = std::max(0, std::min(source.height - 1, y * 2 + row));
                double horizontal = 0.0;
                for (int column = -2; column <= 2; ++column) {
                    const int sample_x = std::max(0, std::min(source.width - 1, x * 2 + column));
                    horizontal += kernel[column + 2] * source.at(sample_x, sample_y);
                }
                sum += kernel[row + 2] * horizontal;
            }
            out.pixels[static_cast<size_t>(y) * static_cast<size_t>(out.width) +
                       static_cast<size_t>(x)] = static_cast<float>(sum);
        }
    return out;
}

std::vector<Plane> pyramid(const std::vector<uint8_t>& grey, int width, int height,
                           int levels) {
    std::vector<Plane> planes;
    Plane base;
    base.width = width;
    base.height = height;
    base.pixels.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (size_t index = 0; index < base.pixels.size(); ++index)
        base.pixels[index] = static_cast<float>(grey[index]);
    planes.push_back(std::move(base));
    for (int level = 0; level < levels; ++level) {
        const Plane& last = planes.back();
        // A level the window does not fit into cannot be solved — OpenCV clamps its level
        // count for exactly this reason — so the pyramid stops as soon as that happens
        // rather than failing every point at the coarsest level.
        if (last.width < 8 || last.height < 8) break;
        const Plane next = downsample(last);
        if (next.width < kFlowWindow + 4 || next.height < kFlowWindow + 4) break;
        planes.push_back(next);
    }
    return planes;
}

// Sobel 3x3, the derivative `calcOpticalFlowPyrLK` takes.
void gradients(const Plane& plane, std::vector<float>& gx, std::vector<float>& gy) {
    const size_t count = static_cast<size_t>(plane.width) * static_cast<size_t>(plane.height);
    gx.assign(count, 0.0f);
    gy.assign(count, 0.0f);
    for (int y = 1; y + 1 < plane.height; ++y)
        for (int x = 1; x + 1 < plane.width; ++x) {
            const size_t index = static_cast<size_t>(y) * plane.width + x;
            gx[index] = static_cast<float>(
                (plane.at(x + 1, y - 1) + 2.0 * plane.at(x + 1, y) + plane.at(x + 1, y + 1)) -
                (plane.at(x - 1, y - 1) + 2.0 * plane.at(x - 1, y) + plane.at(x - 1, y + 1)));
            gy[index] = static_cast<float>(
                (plane.at(x - 1, y + 1) + 2.0 * plane.at(x, y + 1) + plane.at(x + 1, y + 1)) -
                (plane.at(x - 1, y - 1) + 2.0 * plane.at(x, y - 1) + plane.at(x + 1, y - 1)));
        }
}

double bilinear(const Plane& plane, double x, double y) {
    if (x < 0.0 || y < 0.0 || x > plane.width - 1.0 || y > plane.height - 1.0) return 0.0;
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, plane.width - 1);
    const int y1 = std::min(y0 + 1, plane.height - 1);
    const double fx = x - x0;
    const double fy = y - y0;
    const double top = plane.at(x0, y0) * (1.0 - fx) + plane.at(x1, y0) * fx;
    const double bottom = plane.at(x0, y1) * (1.0 - fx) + plane.at(x1, y1) * fx;
    return top * (1.0 - fy) + bottom * fy;
}

// One point, one pyramid level: the classic Lucas-Kanade iteration with the reference's own
// gradients, which are constant for the point and so factor the 2x2 system once.
bool refine_point(const Plane& reference, const std::vector<float>& gx,
                  const std::vector<float>& gy, const Plane& target, double px, double py,
                  double& dx, double& dy) {
    const int half = kFlowWindow / 2;
    const int centre_x = static_cast<int>(std::lround(px));
    const int centre_y = static_cast<int>(std::lround(py));
    // A window that runs off the edge is clamped rather than refused — OpenCV reads its
    // borders transparently — as long as enough of it lands inside to solve for.
    const int left = std::max(1, centre_x - half);
    const int right = std::min(reference.width - 2, centre_x + half);
    const int top = std::max(1, centre_y - half);
    const int bottom = std::min(reference.height - 2, centre_y + half);
    if (right - left < 4 || bottom - top < 4) return false;
    const int window = (kFlowWindow + 1) * (kFlowWindow + 1);
    if ((right - left + 1) * (bottom - top + 1) * 2 < window) return false;
    double dxx = 0.0;
    double dxy = 0.0;
    double dyy = 0.0;
    int used = 0;
    for (int row = top; row <= bottom; ++row)
        for (int column = left; column <= right; ++column) {
            const size_t index =
                static_cast<size_t>(row) * reference.width + static_cast<size_t>(column);
            const double first = gx[index];
            const double second = gy[index];
            dxx += first * first;
            dxy += first * second;
            dyy += second * second;
            ++used;
        }
    // A window of flat pixels has no orientation to solve for.
    if (used == 0 || dxx * dyy - dxy * dxy < 1e-6) return false;
    for (int iteration = 0; iteration < kFlowIterations; ++iteration) {
        double bx = 0.0;
        double by = 0.0;
        for (int row = top; row <= bottom; ++row)
            for (int column = left; column <= right; ++column) {
                const double target_x = px + dx + (column - centre_x);
                const double target_y = py + dy + (row - centre_y);
                if (target_x < 0.0 || target_y < 0.0 || target_x > target.width - 1.0 ||
                    target_y > target.height - 1.0)
                    continue;
                const size_t index =
                    static_cast<size_t>(row) * reference.width + static_cast<size_t>(column);
                const double difference = reference.at(column, row) -
                                          bilinear(target, target_x, target_y);
                bx += gx[index] * difference;
                by += gy[index] * difference;
            }
        const double determinant = dxx * dyy - dxy * dxy;
        const double step_x = (dyy * bx - dxy * by) / determinant;
        const double step_y = (dxx * by - dxy * bx) / determinant;
        dx += step_x;
        dy += step_y;
        if (std::fabs(step_x) + std::fabs(step_y) < kFlowEpsilon) return true;
    }
    return true;
}

// Coarse to fine, doubling the estimate on the way down.
bool track_forward(const std::vector<Plane>& from, const std::vector<Plane>& to,
                   const std::vector<std::vector<float>>& from_x,
                   const std::vector<std::vector<float>>& from_y, double x, double y,
                   std::array<double, 2>& out) {
    double dx = 0.0;
    double dy = 0.0;
    const int deepest = static_cast<int>(std::min(from.size(), to.size())) - 1;
    for (int level = deepest; level >= 0; --level) {
        dx *= 2.0;
        dy *= 2.0;
        if (!refine_point(from[static_cast<size_t>(level)], from_x[static_cast<size_t>(level)],
                          from_y[static_cast<size_t>(level)], to[static_cast<size_t>(level)],
                          x / static_cast<double>(1 << level),
                          y / static_cast<double>(1 << level), dx, dy))
            return false;
    }
    out = {x + dx, y + dy};
    return true;
}

}  // namespace

Flow track(const std::vector<uint8_t>& first, const std::vector<uint8_t>& second, int width,
           int height, const std::vector<std::array<double, 2>>& points) {
    Flow flow;
    flow.to.assign(points.size(), {0.0, 0.0});
    flow.status.assign(points.size(), 0);
    if (width <= 0 || height <= 0 ||
        first.size() < static_cast<size_t>(width) * static_cast<size_t>(height) ||
        second.size() < first.size())
        return flow;
    const std::vector<Plane> forward = pyramid(first, width, height, kFlowLevels);
    const std::vector<Plane> backward = pyramid(second, width, height, kFlowLevels);
    std::vector<std::vector<float>> forward_x(forward.size());
    std::vector<std::vector<float>> forward_y(forward.size());
    std::vector<std::vector<float>> backward_x(backward.size());
    std::vector<std::vector<float>> backward_y(backward.size());
    for (size_t level = 0; level < forward.size(); ++level) {
        gradients(forward[level], forward_x[level], forward_y[level]);
        gradients(backward[level], backward_x[level], backward_y[level]);
    }
    for (size_t index = 0; index < points.size(); ++index) {
        std::array<double, 2> moved{};
        if (!track_forward(forward, backward, forward_x, forward_y, points[index][0],
                           points[index][1], moved))
            continue;
        if (moved[0] < 0.0 || moved[1] < 0.0 || moved[0] > width - 1.0 ||
            moved[1] > height - 1.0)
            continue;
        std::array<double, 2> back{};
        if (!track_forward(backward, forward, backward_x, backward_y, moved[0], moved[1],
                           back))
            continue;
        const double return_x = back[0] - points[index][0];
        const double return_y = back[1] - points[index][1];
        if (std::hypot(return_x, return_y) > kRoundTripPixels) continue;
        flow.to[index] = moved;
        flow.status[index] = 1;
    }
    return flow;
}


// Bilinear BGR -> grey at the measurement width, with the reference's own ratio kept.
void grey_preview(const std::vector<uint8_t>& bgr, int source_width, int source_height,
                  int width, std::vector<uint8_t>& grey) {
    const int height = std::max(1, static_cast<int>(std::lround(
        static_cast<double>(source_height) * width / std::max(1, source_width))));
    grey.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
    const double step_x = static_cast<double>(source_width) / width;
    const double step_y = static_cast<double>(source_height) / height;
    for (int y = 0; y < height; ++y) {
        const double source_y = std::min(source_height - 1.0, (y + 0.5) * step_y - 0.5);
        const int y0 = std::max(0, static_cast<int>(source_y));
        const int y1 = std::min(source_height - 1, y0 + 1);
        const double fy = source_y - y0;
        for (int x = 0; x < width; ++x) {
            const double source_x = std::min(source_width - 1.0, (x + 0.5) * step_x - 0.5);
            const int x0 = std::max(0, static_cast<int>(source_x));
            const int x1 = std::min(source_width - 1, x0 + 1);
            const double fx = source_x - x0;
            double channels[3] = {0.0, 0.0, 0.0};
            for (int channel = 0; channel < 3; ++channel) {
                const auto at = [&](int sample_x, int sample_y) {
                    return static_cast<double>(
                        bgr[(static_cast<size_t>(sample_y) * source_width + sample_x) * 3 +
                            channel]);
                };
                const double top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                const double bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                channels[channel] = top * (1.0 - fy) + bottom * fy;
            }
            grey[static_cast<size_t>(y) * width + static_cast<size_t>(x)] =
                static_cast<uint8_t>(std::lround(0.114 * channels[0] + 0.587 * channels[1] +
                                                 0.299 * channels[2]));
        }
    }
}

std::vector<std::array<double, 2>> background_corners(const std::vector<uint8_t>& grey,
                                                     int width, int height,
                                                     const std::vector<uint8_t>& mask,
                                                     int maximum, double quality,
                                                     double minimum_distance) {
    std::vector<std::array<double, 2>> corners;
    if (width < 5 || height < 5 ||
        grey.size() < static_cast<size_t>(width) * static_cast<size_t>(height) ||
        maximum <= 0)
        return corners;
    const auto at = [&](int x, int y) {
        return static_cast<double>(grey[static_cast<size_t>(y) * static_cast<size_t>(width) +
                                        static_cast<size_t>(x)]);
    };
    // Sobel 3x3 derivatives, then the structure tensor summed over a 3x3 window — the
    // reference's default `blockSize`, and the reason a lone bright pixel is not a corner.
    const size_t count = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<double> dx(count, 0.0);
    std::vector<double> dy(count, 0.0);
    for (int y = 1; y + 1 < height; ++y)
        for (int x = 1; x + 1 < width; ++x) {
            dx[static_cast<size_t>(y) * width + x] =
                (at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1)) -
                (at(x - 1, y - 1) + 2.0 * at(x - 1, y) + at(x - 1, y + 1));
            dy[static_cast<size_t>(y) * width + x] =
                (at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1)) -
                (at(x - 1, y - 1) + 2.0 * at(x, y - 1) + at(x + 1, y - 1));
        }
    std::vector<double> smallest(count, 0.0);
    double best = 0.0;
    for (int y = 1; y + 1 < height; ++y)
        for (int x = 1; x + 1 < width; ++x) {
            double sum_xx = 0.0;
            double sum_xy = 0.0;
            double sum_yy = 0.0;
            for (int row = -1; row <= 1; ++row)
                for (int column = -1; column <= 1; ++column) {
                    const size_t index = static_cast<size_t>(y + row) * width + (x + column);
                    sum_xx += dx[index] * dx[index];
                    sum_xy += dx[index] * dy[index];
                    sum_yy += dy[index] * dy[index];
                }
            const double half = (sum_xx - sum_yy) * 0.5;
            const double value = (sum_xx + sum_yy) * 0.5 -
                                 std::sqrt(half * half + sum_xy * sum_xy);
            const size_t index = static_cast<size_t>(y) * width + x;
            smallest[index] = value;
            best = std::max(best, value);
        }
    if (!(best > 0.0)) return corners;
    const double threshold = std::max(0.0, quality) * best;
    const int radius = std::max(0, static_cast<int>(minimum_distance));
    std::vector<std::array<double, 3>> candidates;   // response, x, y
    for (int y = 1; y + 1 < height; ++y)
        for (int x = 1; x + 1 < width; ++x) {
            const size_t index = static_cast<size_t>(y) * width + x;
            const double value = smallest[index];
            if (!(value > threshold)) continue;
            if (!mask.empty() &&
                mask[static_cast<size_t>(y) * width + static_cast<size_t>(x)] == 0)
                continue;
            // Local maximum of the response over the exclusion square. OpenCV dilates the
            // response map and keeps the pixels that survive it, which is the same set.
            bool peak = true;
            for (int row = -radius; row <= radius && peak; ++row)
                for (int column = -radius; column <= radius && peak; ++column) {
                    const int sample_x = x + column;
                    const int sample_y = y + row;
                    if (sample_x < 1 || sample_y < 1 || sample_x + 1 >= width ||
                        sample_y + 1 >= height)
                        continue;
                    const size_t other =
                        static_cast<size_t>(sample_y) * width + static_cast<size_t>(sample_x);
                    if (other != index && smallest[other] > value) peak = false;
                }
            if (peak) candidates.push_back({value, static_cast<double>(x),
                                            static_cast<double>(y)});
        }
    std::sort(candidates.begin(), candidates.end(),
              [](const std::array<double, 3>& left, const std::array<double, 3>& right) {
                  if (left[0] != right[0]) return left[0] > right[0];
                  if (left[2] != right[2]) return left[2] < right[2];
                  return left[1] < right[1];
              });
    for (const std::array<double, 3>& corner : candidates) {
        if (static_cast<int>(corners.size()) >= maximum) break;
        corners.push_back({corner[1], corner[2]});
    }
    return corners;
}

std::array<double, 3> rotation_vector(const Mat3& rotation) {
    const double cosine =
        std::max(-1.0, std::min(1.0, (rotation[0] + rotation[4] + rotation[8] - 1.0) * 0.5));
    const double angle = std::acos(cosine);
    if (angle < 1e-9) return {0.0, 0.0, 0.0};
    const double scale = 2.0 * std::sin(angle);
    if (std::fabs(scale) > 1e-6) {
        // The skew part gives the *axis*; the vector is that axis times the angle, which is
        // the factor whose absence turned a 0.2-degree interpolation into radians.
        return {angle * (rotation[7] - rotation[5]) / scale,
                angle * (rotation[2] - rotation[6]) / scale,
                angle * (rotation[3] - rotation[1]) / scale};
    }
    // A half turn: the skew part vanishes and the axis has to come from the diagonal.
    double x = std::sqrt(std::max(0.0, (rotation[0] + 1.0) * 0.5));
    double y = std::sqrt(std::max(0.0, (rotation[4] + 1.0) * 0.5));
    double z = std::sqrt(std::max(0.0, (rotation[8] + 1.0) * 0.5));
    const double big = std::max({x, y, z});
    if (big <= 0.0) return {0.0, 0.0, 0.0};
    if (x >= y && x >= z) {
        x = big;
        y = (rotation[1] + rotation[3]) / (4.0 * big);
        z = (rotation[2] + rotation[6]) / (4.0 * big);
    } else if (y >= z) {
        y = big;
        x = (rotation[1] + rotation[3]) / (4.0 * big);
        z = (rotation[5] + rotation[7]) / (4.0 * big);
    } else {
        z = big;
        x = (rotation[2] + rotation[6]) / (4.0 * big);
        y = (rotation[5] + rotation[7]) / (4.0 * big);
    }
    const double length = std::sqrt(x * x + y * y + z * z);
    if (!(length > 1e-9)) return {0.0, 0.0, 0.0};
    const std::array<double, 3> axis{x / length, y / length, z / length};
    const Mat3 turning = rotation_from_vector(
        {axis[0] * angle, axis[1] * angle, axis[2] * angle});
    double agreement = 0.0;
    for (int cell = 0; cell < 9; ++cell) agreement += turning[cell] * rotation[cell];
    const double sign = agreement < 0.0 ? -1.0 : 1.0;
    return {axis[0] * angle * sign, axis[1] * angle * sign, axis[2] * angle * sign};
}

Mat3 slerp(const Mat3& from, const Mat3& to, double fraction) {
    const double clamped = std::max(0.0, std::min(1.0, fraction));
    const std::array<double, 3> vector = rotation_vector(multiply(transpose(from), to));
    return multiply(from, rotation_from_vector({vector[0] * clamped, vector[1] * clamped,
                                                vector[2] * clamped}));
}

RefineReport refine(const RefineInput& input,
                    const std::function<bool(int, std::vector<uint8_t>&)>& frame,
                    std::vector<Mat3>& out) {
    constexpr Mat3 kIdentity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    RefineReport report;
    out = input.rotations;
    if (input.frames < 1 || input.width < 32 || input.height < 32 ||
        static_cast<int>(input.rotations.size()) != input.frames || !frame) {
        report.reason = "Invalid camera track";
        return report;
    }
    const size_t pixels = static_cast<size_t>(input.width) * static_cast<size_t>(input.height);
    std::vector<uint8_t> first;
    if (!frame(0, first) || first.size() != pixels) {
        report.reason = "Cannot decode camera reference frame";
        return report;
    }
    MaskSpec spec;
    spec.width = input.width;
    spec.height = input.height;
    spec.source_width = input.source_width > 0 ? input.source_width : input.width;
    spec.begin = input.begin;
    const std::vector<std::array<double, 2>> corners = background_corners(
        first, input.width, input.height, background_mask(input.boxes, 0, spec),
        kMaximumCorners, kCornerQuality, kCornerDistance);
    if (corners.size() < static_cast<size_t>(kMinimumMatches)) {
        report.reason = "Insufficient visible background; original camera retained";
        return report;
    }
    std::vector<int> ids;
    const int stride = sample_stride(input.fps, input.frames);
    for (int index = 0; index < input.frames; index += stride) ids.push_back(index);
    if (ids.empty() || ids.back() != input.frames - 1) ids.push_back(input.frames - 1);
    report.samples = static_cast<int>(ids.size());
    std::vector<Mat3> corrections(ids.size(), kIdentity);
    for (size_t sample = 1; sample < ids.size(); ++sample) {
        const int index = ids[sample];
        std::vector<uint8_t> grey;
        if (!frame(index, grey) || grey.size() != pixels) continue;
        const Flow flow = track(first, grey, input.width, input.height, corners);
        std::vector<std::array<double, 2>> from;
        std::vector<std::array<double, 2>> to;
        const std::vector<uint8_t> actor = background_mask(input.boxes, index, spec);
        for (size_t point = 0; point < corners.size(); ++point) {
            if (flow.status[point] == 0) continue;
            // The tracked pixel has to sit on visible background too: an actor who walked
            // over a trained corner would otherwise contribute its own motion.
            const int x = static_cast<int>(std::lround(flow.to[point][0]));
            const int y = static_cast<int>(std::lround(flow.to[point][1]));
            if (x < 0 || y < 0 || x >= input.width || y >= input.height) continue;
            if (!actor.empty() && actor[static_cast<size_t>(y) * input.width +
                                         static_cast<size_t>(x)] == 0)
                continue;
            from.push_back(corners[point]);
            to.push_back(flow.to[point]);
        }
        // The rotation the take already carries, relative to the reference frame.
        const Mat3 saved = multiply(input.rotations[static_cast<size_t>(index)],
                                    transpose(input.rotations[0]));
        const Fit fit = fit_rotation(from, to, input.intrinsics, saved, input.width,
                                     input.height);
        report.matches = fit.matches;
        report.before_px = fit.before_px;
        report.after_px = fit.after_px;
        report.correction_degrees = fit.correction_degrees;
        if (!fit.accepted) continue;   // a rejected sample keeps the saved rotation
        corrections[sample] = multiply(fit.rotation, transpose(saved));
        ++report.accepted;
    }
    if (report.accepted > 0) {
        // Interpolate the corrections across every frame — only between samples that were
        // actually validated, which is what the reference's `Slerp` over the sample ids does.
        size_t bracket = 0;
        for (int index = 0; index < input.frames; ++index) {
            while (bracket + 2 < ids.size() && ids[bracket + 1] <= index) ++bracket;
            const int left = ids[bracket];
            const int right = ids[std::min(bracket + 1, ids.size() - 1)];
            const double span = right > left ? static_cast<double>(right - left) : 1.0;
            const double fraction = right > left ? (index - left) / span : 0.0;
            const Mat3 smooth = slerp(corrections[bracket],
                                      corrections[std::min(bracket + 1, ids.size() - 1)],
                                      fraction);
            out[static_cast<size_t>(index)] =
                multiply(smooth, input.rotations[static_cast<size_t>(index)]);
        }
        report.reason = "Applied validated rotation corrections";
    } else {
        report.reason = "No reliable improvement; original camera retained";
    }
    return report;
}

}  // namespace camera_refine
