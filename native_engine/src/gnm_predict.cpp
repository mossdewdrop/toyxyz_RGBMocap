#include "gnm_predict.h"

#include <algorithm>
#include <cmath>

namespace gnm {
namespace {

double clampd(double value, double low, double high) {
    return std::max(low, std::min(high, value));
}

double read_bgr(const uint8_t* bgr, int width, int height, int x, int y, int channel,
                Border border) {
    if (border == Border::Replicate) {
        x = std::clamp(x, 0, width - 1);
        y = std::clamp(y, 0, height - 1);
    } else if (border == Border::Reflect) {
        if (width > 1)
            while (x < 0 || x >= width) x = x < 0 ? -x - 1 : 2 * width - 1 - x;
        if (height > 1)
            while (y < 0 || y >= height) y = y < 0 ? -y - 1 : 2 * height - 1 - y;
        x = std::clamp(x, 0, width - 1);
        y = std::clamp(y, 0, height - 1);
    } else if (x < 0 || x >= width || y < 0 || y >= height) {
        return 0.0;
    }
    // Source is BGR; the model wants RGB, i.e. channel 0 reads source channel 2.
    return static_cast<double>(bgr[(static_cast<size_t>(y) * width + x) * 3 + (2 - channel)]);
}

}  // namespace

Rect set_aspect_ratio(const Rect& box, double aspect) {
    const double height_from_width = box.width * (1.0 / aspect);
    const double area_width = box.width * height_from_width;
    const double width_from_height = box.height * aspect;
    const double area_height = width_from_height * box.height;
    Rect out = box;
    if (area_height < area_width) {
        out.width = box.width;
        out.height = height_from_width;
    } else {
        out.width = width_from_height;
        out.height = box.height;
    }
    out.left = box.centre_x() - out.width * 0.5;
    out.top = box.centre_y() - out.height * 0.5;
    return out;
}

Rect expand(const Rect& box, double factor) {
    return Rect{box.centre_x() - box.width * (1.0 + factor) * 0.5,
                box.centre_y() - box.height * (1.0 + factor) * 0.5,
                box.width * (1.0 + factor), box.height * (1.0 + factor)};
}

double iou(const Rect& a, const Rect& b) {
    if (a.width <= 0.0 || a.height <= 0.0 || b.width <= 0.0 || b.height <= 0.0) return 0.0;
    const double left = std::max(a.left, b.left);
    const double top = std::max(a.top, b.top);
    const double right = std::min(a.right(), b.right());
    const double bottom = std::min(a.bottom(), b.bottom());
    const double width = std::max(0.0, right - left);
    const double height = std::max(0.0, bottom - top);
    const double inter = width * height;
    const double union_area = a.area() + b.area() - inter;
    return union_area > 0.0 ? inter / union_area : 0.0;
}

Rect box_from_points(const float* xy, int count) {
    double min_x = 1e30, min_y = 1e30, max_x = -1e30, max_y = -1e30;
    for (int index = 0; index < count; ++index) {
        const double x = xy[index * 2];
        const double y = xy[index * 2 + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) continue;
        min_x = std::min(min_x, x);
        max_x = std::max(max_x, x);
        min_y = std::min(min_y, y);
        max_y = std::max(max_y, y);
    }
    if (min_x > max_x) return Rect{};
    return Rect{min_x, min_y, max_x - min_x, max_y - min_y};
}

Roi roi_from_box(const Rect& box, int dest_width, int dest_height, double expansion) {
    Rect source = set_aspect_ratio(box, static_cast<double>(dest_width) / dest_height);
    source = expand(source, expansion);
    return Roi{source, dest_width, dest_height};
}

void map_roi_points_to_source(const Roi& roi, const float* in_xy, int count, float* out_xy) {
    const double scale_x = roi.dest_width > 0 ? roi.source.width / roi.dest_width : 0.0;
    const double scale_y = roi.dest_height > 0 ? roi.source.height / roi.dest_height : 0.0;
    for (int index = 0; index < count; ++index) {
        out_xy[index * 2] =
            static_cast<float>(roi.source.left + in_xy[index * 2] * scale_x);
        out_xy[index * 2 + 1] =
            static_cast<float>(roi.source.top + in_xy[index * 2 + 1] * scale_y);
    }
}

void extract_roi(const uint8_t* bgr, int width, int height, const Roi& roi, Border border,
                 uint8_t* out_rgb) {
    const double scale_x = roi.dest_width > 0 ? roi.source.width / roi.dest_width : 1.0;
    const double scale_y = roi.dest_height > 0 ? roi.source.height / roi.dest_height : 1.0;
    for (int row = 0; row < roi.dest_height; ++row) {
        const double source_y = roi.source.top + row * scale_y;
        const int y0 = static_cast<int>(std::floor(source_y));
        const double fy = source_y - y0;
        for (int column = 0; column < roi.dest_width; ++column) {
            const double source_x = roi.source.left + column * scale_x;
            const int x0 = static_cast<int>(std::floor(source_x));
            const double fx = source_x - x0;
            for (int channel = 0; channel < 3; ++channel) {
                const double v00 = read_bgr(bgr, width, height, x0, y0, channel, border);
                const double v10 = read_bgr(bgr, width, height, x0 + 1, y0, channel, border);
                const double v01 = read_bgr(bgr, width, height, x0, y0 + 1, channel, border);
                const double v11 = read_bgr(bgr, width, height, x0 + 1, y0 + 1, channel, border);
                const double top_value = v00 * (1.0 - fx) + v10 * fx;
                const double bottom_value = v01 * (1.0 - fx) + v11 * fx;
                const double value = top_value * (1.0 - fy) + bottom_value * fy;
                out_rgb[(static_cast<size_t>(row) * roi.dest_width + column) * 3 + channel] =
                    static_cast<uint8_t>(clampd(std::floor(value + 0.5), 0.0, 255.0));
            }
        }
    }
}

void rotation_matrices_to_rotvec(const float* matrices, int joints, float* out) {
    for (int joint = 0; joint < joints; ++joint) {
        const float* m = matrices + joint * 9;
        const double m00 = m[0], m01 = m[1], m02 = m[2];
        const double m10 = m[3], m11 = m[4], m12 = m[5];
        const double m20 = m[6], m21 = m[7], m22 = m[8];
        const double trace = m00 + m11 + m22;
        double qw, qx, qy, qz;
        if (trace > 0.0) {
            const double s = std::sqrt(trace + 1.0) * 2.0;
            qw = 0.25 * s;
            qx = (m21 - m12) / s;
            qy = (m02 - m20) / s;
            qz = (m10 - m01) / s;
        } else if (m00 > m11 && m00 > m22) {
            const double s = std::sqrt(std::max(1.0 + m00 - m11 - m22, 0.0)) * 2.0;
            qw = (m21 - m12) / s;
            qx = 0.25 * s;
            qy = (m01 + m10) / s;
            qz = (m02 + m20) / s;
        } else if (m11 > m22) {
            const double s = std::sqrt(std::max(1.0 + m11 - m00 - m22, 0.0)) * 2.0;
            qw = (m02 - m20) / s;
            qx = (m01 + m10) / s;
            qy = 0.25 * s;
            qz = (m12 + m21) / s;
        } else {
            const double s = std::sqrt(std::max(1.0 + m22 - m00 - m11, 0.0)) * 2.0;
            qw = (m10 - m01) / s;
            qx = (m02 + m20) / s;
            qy = (m12 + m21) / s;
            qz = 0.25 * s;
        }
        const double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (norm > 1e-12) {
            qw /= norm;
            qx /= norm;
            qy /= norm;
            qz /= norm;
        }
        if (qw < 0.0) {
            qw = -qw;
            qx = -qx;
            qy = -qy;
            qz = -qz;
        }
        const double vector_norm = std::sqrt(qx * qx + qy * qy + qz * qz);
        double scale;
        if (vector_norm > 1e-12) {
            const double angle = 2.0 * std::atan2(vector_norm, qw);
            scale = angle / vector_norm;
        } else {
            scale = 2.0;
        }
        out[joint * 3 + 0] = static_cast<float>(qx * scale);
        out[joint * 3 + 1] = static_cast<float>(qy * scale);
        out[joint * 3 + 2] = static_cast<float>(qz * scale);
    }
}

void image_intrinsics(int width, int height, double out[9]) {
    const double focal = static_cast<double>(std::max(width, height));
    out[0] = focal;
    out[1] = 0.0;
    out[2] = width * 0.5;
    out[3] = 0.0;
    out[4] = focal;
    out[5] = height * 0.5;
    out[6] = 0.0;
    out[7] = 0.0;
    out[8] = 1.0;
}

void crop_intrinsics(const double intrinsics[9], const Roi& roi, float out[9]) {
    // source_to_roi: u_roi = (u_src - left) * dest_w / src_w.
    const double sx = roi.source.width > 0.0
                          ? static_cast<double>(roi.dest_width) / roi.source.width
                          : 0.0;
    const double sy = roi.source.height > 0.0
                          ? static_cast<double>(roi.dest_height) / roi.source.height
                          : 0.0;
    const double tx = -roi.source.left * sx;
    const double ty = -roi.source.top * sy;
    const double transform[9] = {sx, 0.0, tx, 0.0, sy, ty, 0.0, 0.0, 1.0};
    double product[9] = {0.0};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            for (int step = 0; step < 3; ++step)
                product[row * 3 + column] += transform[row * 3 + step] *
                                             intrinsics[step * 3 + column];
    for (int cell = 0; cell < 9; ++cell) out[cell] = static_cast<float>(product[cell]);
}

}  // namespace gnm
