#include "gnm_eyeball.h"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>

#include "artifacts.h"
#include "gnm.h"

namespace gnm {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kThreshold = 1e-4;
constexpr double kContactOffset = -0.0002;
constexpr double kIntersectionOffset = 0.001;
constexpr double kNormalizeEpsilon = 1e-12;
constexpr double kMarkerStep = 1e-6;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

Vec3 subtract(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 add(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 scale(const Vec3& a, double f) { return {a.x * f, a.y * f, a.z * f}; }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double safe_norm(const Vec3& v) {
    const double squared = dot(v, v);
    if (squared <= 0.0) return 0.0;
    return std::sqrt(std::max(squared, kNormalizeEpsilon * kNormalizeEpsilon));
}
Vec3 normalize(const Vec3& v) {
    const double squared = dot(v, v);
    if (squared <= 0.0) return {};
    const double norm = std::sqrt(std::max(squared, kNormalizeEpsilon * kNormalizeEpsilon));
    if (norm <= kNormalizeEpsilon) return {};
    return scale(v, 1.0 / norm);
}
// Returns (angle, raw dot) like fitting_math.safe_angle_between_vectors.
void angle_between(const Vec3& a, const Vec3& b, double& angle, double& raw_dot) {
    raw_dot = dot(a, b);
    const Vec3 unit_a = normalize(a), unit_b = normalize(b);
    const Vec3 unit_cross = cross(unit_a, unit_b);
    const double cross_norm = safe_norm(unit_cross);
    const double unit_dot = dot(unit_a, unit_b);
    const double squared = cross_norm * cross_norm + unit_dot * unit_dot;
    if (squared <= 0.0)
        angle = 0.0;
    else
        angle = std::atan2(cross_norm, unit_dot);
}

bool load_group(const std::string& directory, const std::string& name, int vertices,
                std::vector<float>& out) {
    artifacts::Archive archive;
    std::string error;
    if (!artifacts::load_npz(directory + "/" + name + ".npz", archive, error)) {
        std::fprintf(stderr, "load_npz %s failed: %s", name.c_str(), error.c_str());
        std::fputc(10, stderr);
        return false;
    }
    const artifacts::Array* array = archive.find(name);
    if (array == nullptr) {
        std::fprintf(stderr, "group %s: array missing (%zu arrays)", name.c_str(),
                     archive.arrays.size());
        std::fputc(10, stderr);
        return false;
    }
    if (array->dtype != artifacts::Dtype::F32 ||
        static_cast<int>(array->count()) != vertices) {
        std::fprintf(stderr, "group %s: dtype %s count %lld", name.c_str(),
                     artifacts::dtype_name(array->dtype),
                     static_cast<long long>(array->count()));
        std::fputc(10, stderr);
        return false;
    }
    out.assign(array->f32(), array->f32() + vertices);
    return true;
}

}  // namespace

bool EyeballCollision::load(const Model& model, const std::string& vertex_groups_dir,
                            double contact_weight, double intersection_weight) {
    ready_ = false;
    contact_weight_ = contact_weight;
    intersection_weight_ = intersection_weight;
    const int vertices = model.vertices();
    std::vector<float> shrinkwrap, keepabove, sclera, cornea;
    if (!load_group(vertex_groups_dir, "eyelid_shrinkwrap", vertices, shrinkwrap)) {
        std::fprintf(stderr, "eyeball: eyelid_shrinkwrap\n"); return false; }
    if (!load_group(vertex_groups_dir, "eyelid_keepabove", vertices, keepabove)) {
        std::fprintf(stderr, "eyeball: eyelid_keepabove\n"); return false; }
    if (!load_group(vertex_groups_dir, "sclera_exteriors", vertices, sclera)) {
        std::fprintf(stderr, "eyeball: sclera_exteriors\n"); return false; }
    if (!load_group(vertex_groups_dir, "corneas", vertices, cornea)) {
        std::fprintf(stderr, "eyeball: corneas\n"); return false; }
    const std::vector<float>* left = model.vertex_group("left");
    const std::vector<float>* right = model.vertex_group("right");
    if (left == nullptr || right == nullptr) {
        std::fprintf(stderr, "eyeball: side groups missing\n"); return false; }
    static const int32_t kSclera[2][2] = {{17094, 17067}, {17480, 17453}};
    static const int32_t kApex[2] = {17303, 17689};
    static const int32_t kLimbus[2] = {17179, 17565};
    static const int32_t kLeft = 0, kRight = 1;
    const auto side_group = [&](int side) -> const std::vector<float>& {
        return side == kLeft ? *left : *right;
    };
    std::vector<int32_t> globals;
    std::vector<int> marker_global[2];
    std::vector<int> contact_global[2], intersection_global[2];
    for (int side = 0; side < 2; ++side) {
        marker_global[side] = {kSclera[side][0], kSclera[side][1], kApex[side], kLimbus[side]};
        for (const int32_t vertex : marker_global[side]) globals.push_back(vertex);
        // Eye interiors belong to their own component; the check groups must
        // overlap the side classification mask, exactly as
        // intersect1d(vertex_group_indices(side), vertex_group_indices(group)).
        const std::vector<float>& side_weights = side_group(side);
        for (int v = 0; v < vertices; ++v) {
            if (side_weights[static_cast<size_t>(v)] <= kThreshold) continue;
            if (shrinkwrap[static_cast<size_t>(v)] > kThreshold) {
                contact_global[side].push_back(v);
                globals.push_back(v);
            }
            if (keepabove[static_cast<size_t>(v)] > kThreshold) {
                intersection_global[side].push_back(v);
                globals.push_back(v);
            }
        }
    }
    if (contact_global[0].empty() && intersection_global[0].empty()) return false;
    std::sort(globals.begin(), globals.end());
    globals.erase(std::unique(globals.begin(), globals.end()), globals.end());
    subset_ = globals;
    std::vector<int32_t> local_of(static_cast<size_t>(vertices), -1);
    for (size_t index = 0; index < subset_.size(); ++index)
        local_of[static_cast<size_t>(subset_[index])] = static_cast<int32_t>(index);
    for (int side = 0; side < 2; ++side) {
        Eye& eye = eyes_[side];
        eye.sclera0 = local_of[static_cast<size_t>(kSclera[side][0])];
        eye.sclera1 = local_of[static_cast<size_t>(kSclera[side][1])];
        eye.apex = local_of[static_cast<size_t>(kApex[side])];
        eye.limbus = local_of[static_cast<size_t>(kLimbus[side])];
        for (const int vertex : contact_global[side])
            eye.contact.push_back(local_of[static_cast<size_t>(vertex)]);
        for (const int vertex : intersection_global[side])
            eye.intersection.push_back(local_of[static_cast<size_t>(vertex)]);
    }
    ready_ = true;
    return true;
}

double EyeballCollision::evaluate(const std::vector<double>& positions,
                                  std::vector<double>* grad) const {
    if (!ready_) return 0.0;
    const auto point = [&](int local) {
        return Vec3{positions[static_cast<size_t>(local) * 3 + 0],
                    positions[static_cast<size_t>(local) * 3 + 1],
                    positions[static_cast<size_t>(local) * 3 + 2]};
    };
    struct Surface {
        Vec3 center;
        double radius = 0.0;
        double bulge = 0.0;
        double limbus_angle = 0.0;
        double limbus_cos = 0.0;
        Vec3 axis;
    };
    Surface surfaces[2];
    const auto build_surface = [&](const Eye& eye, Surface& s) {
        const Vec3 p0 = point(eye.sclera0), p1 = point(eye.sclera1);
        s.center = scale(add(p0, p1), 0.5);
        s.radius = safe_norm(subtract(p0, p1)) * 0.5;
        const Vec3 apex = point(eye.apex);
        const Vec3 cornea_vector = subtract(apex, s.center);
        const double cornea_offset = safe_norm(cornea_vector);
        s.bulge = cornea_offset - s.radius;
        s.axis = normalize(cornea_vector);
        const Vec3 limbus_vector = subtract(point(eye.limbus), s.center);
        double raw_dot = 0.0;
        angle_between(s.axis, normalize(limbus_vector), s.limbus_angle, raw_dot);
        s.limbus_cos = raw_dot;
    };
    for (int side = 0; side < 2; ++side) build_surface(eyes_[side], surfaces[side]);
    int total_contact = 0, total_intersection = 0;
    for (int side = 0; side < 2; ++side) {
        total_contact += static_cast<int>(eyes_[side].contact.size());
        total_intersection += static_cast<int>(eyes_[side].intersection.size());
    }
    // One check vertex's raw squared error and (optionally) d(error)/dq.
    const auto check_error = [&](const Surface& s, const Vec3& q, bool intersection,
                                 double& error, Vec3& derivative) -> bool {
        const Vec3 v = subtract(q, s.center);
        const double distance = safe_norm(v);
        const Vec3 direction = normalize(v);
        double check_angle = 0.0, check_cos = 0.0;
        angle_between(direction, s.axis, check_angle, check_cos);
        const double safe_limbus = s.limbus_angle <= 0.0 ? 1.0 : s.limbus_angle;
        const double bulge_cosine = std::cos(check_angle / safe_limbus * kPi);
        const double bulge_offset =
            s.limbus_angle <= 0.0 ? 0.0 : 0.5 * (1.0 + bulge_cosine) * s.bulge;
        const bool use_bulge = s.limbus_cos < check_cos;
        const double surface = s.radius + (use_bulge ? bulge_offset : 0.0);
        const double offset = intersection ? kIntersectionOffset : kContactOffset;
        const double raw = offset + surface - distance;
        error = intersection ? std::max(raw, 0.0) : raw;
        derivative = Vec3{};
        if (distance > 0.0) {
            Vec3 de = scale(direction, -1.0);
            if (use_bulge && s.limbus_angle > 0.0) {
                const double sin_angle = std::sin(check_angle);
                if (sin_angle > 1e-9) {
                    const double d_bulge_d_cos =
                        0.5 * std::sin(check_angle / safe_limbus * kPi) *
                        (kPi / safe_limbus) * s.bulge / sin_angle;
                    const Vec3 d_cos = scale(subtract(s.axis, scale(direction, check_cos)),
                                             1.0 / distance);
                    de = add(de, scale(d_cos, d_bulge_d_cos));
                }
            }
            derivative = de;
        }
        if (intersection && raw <= 0.0) derivative = Vec3{};
        return true;
    };
    double loss = 0.0;
    // Forward + analytic check-vertex gradients.
    for (int side = 0; side < 2; ++side) {
        const Eye& eye = eyes_[side];
        const Surface& s = surfaces[side];
        for (int kind = 0; kind < 2; ++kind) {
            const bool intersection = kind == 1;
            const std::vector<int>& checks =
                intersection ? eye.intersection : eye.contact;
            if (checks.empty()) continue;
            const double weight = intersection ? intersection_weight_ : contact_weight_;
            const double count = intersection ? total_intersection : total_contact;
            if (count <= 0) continue;
            const double scale_factor = weight / count;
            for (const int local : checks) {
                double error = 0.0;
                Vec3 derivative;
                check_error(s, point(local), intersection, error, derivative);
                loss += scale_factor * error * error;
                if (grad != nullptr && error != 0.0) {
                    const double coefficient = 2.0 * scale_factor * error;
                    (*grad)[static_cast<size_t>(local) * 3 + 0] += coefficient * derivative.x;
                    (*grad)[static_cast<size_t>(local) * 3 + 1] += coefficient * derivative.y;
                    (*grad)[static_cast<size_t>(local) * 3 + 2] += coefficient * derivative.z;
                }
            }
        }
    }
    if (grad != nullptr) {
        // Marker gradients by central differences over the scalar model.
        const auto loss_only = [&](const std::vector<double>& p) {
            double value = 0.0;
            for (int side = 0; side < 2; ++side) {
                Surface s;
                const Eye& eye = eyes_[side];
                const auto at = [&](int local) {
                    return Vec3{p[static_cast<size_t>(local) * 3 + 0],
                                p[static_cast<size_t>(local) * 3 + 1],
                                p[static_cast<size_t>(local) * 3 + 2]};
                };
                const Vec3 p0 = at(eye.sclera0), p1 = at(eye.sclera1);
                s.center = scale(add(p0, p1), 0.5);
                s.radius = safe_norm(subtract(p0, p1)) * 0.5;
                const Vec3 cornea_vector = subtract(at(eye.apex), s.center);
                s.bulge = safe_norm(cornea_vector) - s.radius;
                s.axis = normalize(cornea_vector);
                double raw_dot = 0.0;
                angle_between(s.axis, normalize(subtract(at(eye.limbus), s.center)),
                              s.limbus_angle, raw_dot);
                s.limbus_cos = raw_dot;
                for (int kind = 0; kind < 2; ++kind) {
                    const bool intersection = kind == 1;
                    const std::vector<int>& checks =
                        intersection ? eye.intersection : eye.contact;
                    if (checks.empty()) continue;
                    const double weight =
                        intersection ? intersection_weight_ : contact_weight_;
                    const double count = intersection ? total_intersection : total_contact;
                    if (count <= 0) continue;
                    const double factor = weight / count;
                    for (const int local : checks) {
                        double error = 0.0;
                        Vec3 derivative;
                        check_error(s, at(local), intersection, error, derivative);
                        value += factor * error * error;
                    }
                }
            }
            return value;
        };
        std::vector<double> work = positions;
        for (int side = 0; side < 2; ++side) {
            const Eye& eye = eyes_[side];
            for (const int local : {eye.sclera0, eye.sclera1, eye.apex, eye.limbus}) {
                for (int axis = 0; axis < 3; ++axis) {
                    const size_t index = static_cast<size_t>(local) * 3 + axis;
                    const double original = work[index];
                    work[index] = original + kMarkerStep;
                    const double plus = loss_only(work);
                    work[index] = original - kMarkerStep;
                    const double minus = loss_only(work);
                    work[index] = original;
                    (*grad)[index] += (plus - minus) / (2.0 * kMarkerStep);
                }
            }
        }
    }
    return loss;
}

}  // namespace gnm
