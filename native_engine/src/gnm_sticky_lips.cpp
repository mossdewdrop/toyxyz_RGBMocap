#include "gnm_sticky_lips.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "gnm.h"
#include "gnm_sticky_lips_data.inc"

namespace gnm {
namespace {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

Vec3 subtract(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double length(const Vec3& a) { return std::sqrt(dot(a, a)); }

// safe_normalize(eps = 1e-12): zero vectors stay zero.
Vec3 normalize(const Vec3& value, double epsilon) {
    const double squared = dot(value, value);
    if (squared <= 0.0) return {};
    const double norm = std::sqrt(std::max(squared, epsilon * epsilon));
    if (norm <= 1e-12) return {};
    return {value.x / norm, value.y / norm, value.z / norm};
}

// safe_norm(eps = 1e-12): 0 for a zero vector.
double safe_norm(const Vec3& value, double epsilon) {
    const double squared = dot(value, value);
    if (squared <= 0.0) return 0.0;
    return std::sqrt(std::max(squared, epsilon * epsilon));
}

double smooth_ramp(double value, double start, double width) {
    const double relative = (value - start) / width;
    const double clipped = std::max(0.0, std::min(1.0, relative));
    return 0.5 * (1.0 - std::cos(3.14159265358979323846 * clipped));
}

double smooth_ramp_derivative(double value, double start, double width) {
    const double relative = (value - start) / width;
    if (relative <= 0.0 || relative >= 1.0) return 0.0;
    return 0.5 * 3.14159265358979323846 * std::sin(3.14159265358979323846 * relative) /
           width;
}

}  // namespace

bool StickyLips::load(const Model& model) {
    ready_ = false;
    upper_global_.assign(kUpperLipGrid, kUpperLipGrid + kGridPoints);
    lower_global_.assign(kLowerLipGrid, kLowerLipGrid + kGridPoints);
    const int vertices = model.vertices();
    std::vector<uint8_t> is_lip(static_cast<size_t>(vertices), 0);
    for (const int32_t vertex : upper_global_)
        if (vertex >= 0 && vertex < vertices) is_lip[static_cast<size_t>(vertex)] = 1;
    for (const int32_t vertex : lower_global_)
        if (vertex >= 0 && vertex < vertices) is_lip[static_cast<size_t>(vertex)] = 1;
    const std::vector<int32_t>& all_triangles = model.triangles();
    const size_t face_count = model.face_count();
    std::vector<int32_t> subset_mark(static_cast<size_t>(vertices), 0);
    std::vector<int32_t> incident_local;  // global triangle vertex indices
    for (size_t face = 0; face < face_count; ++face) {
        const int32_t a = all_triangles[face * 3 + 0];
        const int32_t b = all_triangles[face * 3 + 1];
        const int32_t c = all_triangles[face * 3 + 2];
        if (!(is_lip[static_cast<size_t>(a)] || is_lip[static_cast<size_t>(b)] ||
              is_lip[static_cast<size_t>(c)]))
            continue;
        for (const int32_t vertex : {a, b, c}) {
            if (!subset_mark[static_cast<size_t>(vertex)]) {
                subset_mark[static_cast<size_t>(vertex)] = 1;
                subset_.push_back(vertex);
            }
        }
        incident_local.push_back(a);
        incident_local.push_back(b);
        incident_local.push_back(c);
    }
    if (subset_.empty() || incident_local.empty()) return false;
    std::sort(subset_.begin(), subset_.end());
    std::vector<int32_t> local_of(static_cast<size_t>(vertices), -1);
    for (size_t index = 0; index < subset_.size(); ++index)
        local_of[static_cast<size_t>(subset_[index])] = static_cast<int32_t>(index);
    triangles_.resize(incident_local.size());
    for (size_t index = 0; index < incident_local.size(); ++index)
        triangles_[index] = local_of[static_cast<size_t>(incident_local[index])];
    upper_local_.resize(kGridPoints);
    lower_local_.resize(kGridPoints);
    for (int index = 0; index < kGridPoints; ++index) {
        upper_local_[index] = local_of[static_cast<size_t>(upper_global_[index])];
        lower_local_[index] = local_of[static_cast<size_t>(lower_global_[index])];
    }
    ready_ = true;
    return true;
}

double StickyLips::evaluate(const std::vector<double>& positions, double weight,
                            double gap_size, std::vector<double>* grad) const {
    if (!ready_) return 0.0;
    const size_t subset_size = subset_.size();
    const auto point = [&](int32_t local) {
        return Vec3{positions[static_cast<size_t>(local) * 3 + 0],
                    positions[static_cast<size_t>(local) * 3 + 1],
                    positions[static_cast<size_t>(local) * 3 + 2]};
    };
    // Angle-weighted unit vertex normals over the incident triangles.
    std::vector<Vec3> normals(subset_size);
    const size_t triangle_count = triangles_.size() / 3;
    for (size_t face = 0; face < triangle_count; ++face) {
        const int32_t i0 = triangles_[face * 3 + 0];
        const int32_t i1 = triangles_[face * 3 + 1];
        const int32_t i2 = triangles_[face * 3 + 2];
        const Vec3 v0 = point(i0), v1 = point(i1), v2 = point(i2);
        const Vec3 edge01 = subtract(v1, v0);
        const Vec3 edge02 = subtract(v2, v0);
        const Vec3 edge12 = subtract(v2, v1);
        const Vec3 face_normal = normalize(cross(edge01, edge02), 1e-12);
        const Vec3 unit01 = normalize(edge01, 1e-12);
        const Vec3 unit02 = normalize(edge02, 1e-12);
        const Vec3 unit12 = normalize(edge12, 1e-12);
        const double chord0 = safe_norm(subtract(unit01, unit02), 1e-12);
        const double chord1 =
            safe_norm(subtract(Vec3{-unit01.x, -unit01.y, -unit01.z}, unit12), 1e-12);
        const Vec3 neg02{-unit02.x, -unit02.y, -unit02.z};
        const Vec3 neg12{-unit12.x, -unit12.y, -unit12.z};
        const double chord2 = safe_norm(subtract(neg02, neg12), 1e-12);
        const double clip_max = 1.0 - 1e-7;
        const auto angle_from = [&](double chord) {
            return 2.0 * std::asin(std::max(0.0, std::min(clip_max, 0.5 * chord)));
        };
        const double angles[3] = {angle_from(chord0), angle_from(chord1), angle_from(chord2)};
        const int32_t corners[3] = {i0, i1, i2};
        for (int corner = 0; corner < 3; ++corner) {
            Vec3& target = normals[static_cast<size_t>(corners[corner])];
            target.x += angles[corner] * face_normal.x;
            target.y += angles[corner] * face_normal.y;
            target.z += angles[corner] * face_normal.z;
        }
    }
    for (size_t index = 0; index < subset_size; ++index) {
        const Vec3 value = normals[index];
        const double norm = safe_norm(value, 1e-12);
        if (norm <= 1e-12) {
            normals[index] = Vec3{1.0, 0.0, 0.0};
        } else {
            normals[index] = Vec3{value.x / std::max(norm, 1e-12),
                                  value.y / std::max(norm, 1e-12),
                                  value.z / std::max(norm, 1e-12)};
        }
    }
    const auto upper_pt = [&](int hu, int wu) { return point(upper_local_[hu * kGridWidth + wu]); };
    const auto lower_pt = [&](int hl, int wl) { return point(lower_local_[hl * kGridWidth + wl]); };
    // Correspondences (from the current positions, stop-gradient semantics).
    int peak_upper[kGridWidth];
    int peak_lower[kGridWidth];
    int closest_lower[kGridWidth];
    int closest_upper[kGridWidth];
    for (int wu = 0; wu < kGridWidth; ++wu) {
        double best = 1e300;
        int best_hu = 0;
        for (int hu = 0; hu < kGridHeight; ++hu) {
            const Vec3 p = upper_pt(hu, wu);
            double min_distance = 1e300;
            for (int hl = 0; hl < kGridHeight; ++hl)
                for (int wl = 0; wl < kGridWidth; ++wl) {
                    const Vec3 d = subtract(p, lower_pt(hl, wl));
                    min_distance = std::min(min_distance, dot(d, d));
                }
            if (min_distance < best) {
                best = min_distance;
                best_hu = hu;
            }
        }
        peak_upper[wu] = best_hu;
        const Vec3 peak = upper_pt(best_hu, wu);
        double best_point = 1e300;
        int best_index = 0;
        for (int index = 0; index < kGridPoints; ++index) {
            const Vec3 d = subtract(peak, point(lower_local_[index]));
            const double squared = dot(d, d);
            if (squared < best_point) {
                best_point = squared;
                best_index = index;
            }
        }
        closest_lower[wu] = best_index;
    }
    for (int wl = 0; wl < kGridWidth; ++wl) {
        double best = 1e300;
        int best_hl = 0;
        for (int hl = 0; hl < kGridHeight; ++hl) {
            const Vec3 p = lower_pt(hl, wl);
            double min_distance = 1e300;
            for (int hu = 0; hu < kGridHeight; ++hu)
                for (int wu = 0; wu < kGridWidth; ++wu) {
                    const Vec3 d = subtract(p, upper_pt(hu, wu));
                    min_distance = std::min(min_distance, dot(d, d));
                }
            if (min_distance < best) {
                best = min_distance;
                best_hl = hl;
            }
        }
        peak_lower[wl] = best_hl;
        const Vec3 peak = lower_pt(best_hl, wl);
        double best_point = 1e300;
        int best_index = 0;
        for (int index = 0; index < kGridPoints; ++index) {
            const Vec3 d = subtract(peak, point(upper_local_[index]));
            const double squared = dot(d, d);
            if (squared < best_point) {
                best_point = squared;
                best_index = index;
            }
        }
        closest_upper[wl] = best_index;
    }
    const double penalty_count = 2.0 * kGridWidth;  // upper + lower, one per column
    double penalty_sum = 0.0;
    const auto add_pair = [&](int32_t peak_local, int32_t closest_local, double& sum) {
        const Vec3 difference = subtract(point(peak_local), point(closest_local));
        const Vec3 normal = normals[static_cast<size_t>(closest_local)];
        const double distance = dot(difference, normal);
        sum += 2.0 * smooth_ramp(distance, 0.0, gap_size);
        if (grad != nullptr) {
            const double coefficient =
                weight * (2.0 / penalty_count) * smooth_ramp_derivative(distance, 0.0, gap_size);
            (*grad)[static_cast<size_t>(peak_local) * 3 + 0] += coefficient * normal.x;
            (*grad)[static_cast<size_t>(peak_local) * 3 + 1] += coefficient * normal.y;
            (*grad)[static_cast<size_t>(peak_local) * 3 + 2] += coefficient * normal.z;
            (*grad)[static_cast<size_t>(closest_local) * 3 + 0] -= coefficient * normal.x;
            (*grad)[static_cast<size_t>(closest_local) * 3 + 1] -= coefficient * normal.y;
            (*grad)[static_cast<size_t>(closest_local) * 3 + 2] -= coefficient * normal.z;
        }
    };
    for (int wu = 0; wu < kGridWidth; ++wu)
        add_pair(upper_local_[peak_upper[wu] * kGridWidth + wu], lower_local_[closest_lower[wu]],
                 penalty_sum);
    for (int wl = 0; wl < kGridWidth; ++wl)
        add_pair(lower_local_[peak_lower[wl] * kGridWidth + wl], upper_local_[closest_upper[wl]],
                 penalty_sum);
    return weight * penalty_sum / penalty_count;
}

}  // namespace gnm
