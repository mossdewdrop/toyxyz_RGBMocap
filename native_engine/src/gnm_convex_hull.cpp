#include "gnm_convex_hull.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "artifacts.h"
#include "gnm.h"

namespace gnm {
namespace {

// JAX defaults to float32, so fitting_math.get_epsilon is the float32 machine
// epsilon and the squared-norm floor is its square.
constexpr double kMachineEpsilon = 1.1920928955078125e-07;
constexpr double kPlaneMask = -1e9;

struct V3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

V3 sub(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 add(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 mul(const V3& a, double f) { return {a.x * f, a.y * f, a.z * f}; }
double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(const V3& a, const V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// fitting_math.safe_norm: zero for a zero vector, sqrt(max(sq, eps^2)) else.
double safe_norm(const V3& v, double eps) {
    const double squared = dot(v, v);
    if (squared <= 0.0) return 0.0;
    return std::sqrt(std::max(squared, eps * eps));
}
V3 safe_normalize(const V3& v, double eps) {
    const double norm = safe_norm(v, eps);
    if (norm <= 0.0) return {};
    return mul(v, 1.0 / norm);
}

bool read_i32(const artifacts::Archive& archive, const std::string& name,
              std::vector<int32_t>& out) {
    const artifacts::Array* array = archive.find(name);
    if (array == nullptr || array->dtype != artifacts::Dtype::I32) return false;
    out.assign(array->i32(), array->i32() + array->count());
    return true;
}

}  // namespace

bool ConvexHullIntersection::load(const Model& model, const std::string& vertex_groups_dir) {
    ready_ = false;
    tests_.clear();
    subset_.clear();
    artifacts::Archive archive;
    std::string error;
    if (!artifacts::load_npz(vertex_groups_dir + "/convex_hull_tests.npz", archive, error)) {
        std::fprintf(stderr, "convex hull: %s\n", error.c_str());
        return false;
    }
    static const char* kNames[5] = {
        "lower_teeth_intersection", "upper_teeth_intersection", "tongue_tip_intersection",
        "tongue_middle_intersection", "tongue_back_intersection"};
    const artifacts::Array* weights = archive.find("weights");
    const artifacts::Array* padding = archive.find("padding");
    if (weights == nullptr || weights->dtype != artifacts::Dtype::F64 ||
        weights->count() != 5 || padding == nullptr ||
        padding->dtype != artifacts::Dtype::F64 || padding->count() != 5) {
        std::fprintf(stderr, "convex hull: weights/padding missing\n");
        return false;
    }
    const int vertices = model.vertices();
    std::vector<int32_t> globals;
    std::vector<std::vector<int32_t>> triangles(5), hull(5), query(5);
    for (int t = 0; t < 5; ++t) {
        if (!read_i32(archive, std::string(kNames[t]) + "__triangles", triangles[t]) ||
            !read_i32(archive, std::string(kNames[t]) + "__hull", hull[t]) ||
            !read_i32(archive, std::string(kNames[t]) + "__query", query[t])) {
            std::fprintf(stderr, "convex hull: test %s missing\n", kNames[t]);
            return false;
        }
        if (triangles[t].empty() || triangles[t].size() % 3 != 0 || hull[t].empty() ||
            query[t].empty()) {
            std::fprintf(stderr, "convex hull: test %s malformed\n", kNames[t]);
            return false;
        }
        for (const int32_t v : triangles[t]) {
            if (v < 0 || v >= vertices) return false;
            globals.push_back(v);
        }
        for (const int32_t v : hull[t]) {
            if (v < 0 || v >= vertices) return false;
            globals.push_back(v);
        }
        for (const int32_t v : query[t]) {
            if (v < 0 || v >= vertices) return false;
            globals.push_back(v);
        }
    }
    std::sort(globals.begin(), globals.end());
    globals.erase(std::unique(globals.begin(), globals.end()), globals.end());
    subset_ = globals;
    std::vector<int32_t> local_of(static_cast<size_t>(vertices), -1);
    for (size_t index = 0; index < subset_.size(); ++index)
        local_of[static_cast<size_t>(subset_[index])] = static_cast<int32_t>(index);
    const auto local = [&](int32_t vertex) { return static_cast<int>(local_of[vertex]); };
    tests_.resize(5);
    for (int t = 0; t < 5; ++t) {
        Test& test = tests_[t];
        test.triangles.resize(triangles[t].size());
        for (size_t i = 0; i < triangles[t].size(); ++i) test.triangles[i] = local(triangles[t][i]);
        test.hull.resize(hull[t].size());
        for (size_t i = 0; i < hull[t].size(); ++i) test.hull[i] = local(hull[t][i]);
        test.query.resize(query[t].size());
        for (size_t i = 0; i < query[t].size(); ++i) test.query[i] = local(query[t][i]);
        test.weight = weights->f64()[t];
        test.padding = padding->f64()[t];
    }
    ready_ = true;
    return true;
}

double ConvexHullIntersection::evaluate(const std::vector<double>& positions,
                                        std::vector<double>* grad) const {
    if (!ready_) return 0.0;
    const double eps = kMachineEpsilon;
    const double min_squared = eps * eps;
    const auto at = [&](int local) {
        return V3{positions[static_cast<size_t>(local) * 3 + 0],
                  positions[static_cast<size_t>(local) * 3 + 1],
                  positions[static_cast<size_t>(local) * 3 + 2]};
    };
    const auto add_grad = [&](int local, const V3& g) {
        if (grad == nullptr) return;
        (*grad)[static_cast<size_t>(local) * 3 + 0] += g.x;
        (*grad)[static_cast<size_t>(local) * 3 + 1] += g.y;
        (*grad)[static_cast<size_t>(local) * 3 + 2] += g.z;
    };
    double total = 0.0;
    for (const Test& test : tests_) {
        const int T = static_cast<int>(test.triangles.size()) / 3;
        const int U = static_cast<int>(test.hull.size());
        const int Q = static_cast<int>(test.query.size());
        V3 centroid;
        for (const int h : test.hull) centroid = add(centroid, at(h));
        centroid = mul(centroid, 1.0 / U);
        struct Plane {
            V3 n_signed;   // outward unit normal
            V3 n_unit;     // raw-normal direction (before the outward sign)
            V3 u1, u2;     // normalized triangle edges
            V3 p0, p1, p2;
            double sign = 1.0, raw_norm = 0.0, e1_len = 0.0, e2_len = 0.0;
            double support = 0.0;
            int support_local = -1;
            bool degenerate = false;
        };
        std::vector<Plane> planes(static_cast<size_t>(T));
        bool all_degenerate = true;
        for (int t = 0; t < T; ++t) {
            Plane& plane = planes[static_cast<size_t>(t)];
            plane.p0 = at(test.triangles[static_cast<size_t>(t) * 3 + 0]);
            plane.p1 = at(test.triangles[static_cast<size_t>(t) * 3 + 1]);
            plane.p2 = at(test.triangles[static_cast<size_t>(t) * 3 + 2]);
            const V3 e1 = sub(plane.p1, plane.p0);
            const V3 e2 = sub(plane.p2, plane.p0);
            const double sq1 = dot(e1, e1), sq2 = dot(e2, e2);
            plane.u1 = safe_normalize(e1, eps);
            plane.u2 = safe_normalize(e2, eps);
            const V3 raw = cross(plane.u1, plane.u2);
            const double raw_squared = dot(raw, raw);
            plane.degenerate =
                sq1 <= min_squared || sq2 <= min_squared || raw_squared <= min_squared;
            plane.n_unit = safe_normalize(raw, eps);
            plane.raw_norm = safe_norm(raw, eps);
            const double outward_dot = dot(plane.n_unit, sub(plane.p0, centroid));
            plane.sign = outward_dot < 0.0 ? -1.0 : 1.0;
            plane.n_signed = mul(plane.n_unit, plane.sign);
            plane.e1_len = safe_norm(e1, eps);
            plane.e2_len = safe_norm(e2, eps);
            double best = -1e300;
            for (const int h : test.hull) {
                const double value = dot(plane.n_signed, at(h));
                if (value > best) {
                    best = value;
                    plane.support_local = h;
                }
            }
            plane.support = best;
            if (!plane.degenerate) all_degenerate = false;
        }
        double sum_squared = 0.0;
        for (const int q_local : test.query) {
            const V3 q = at(q_local);
            double best = -1e300;
            int best_t = -1;
            for (int t = 0; t < T; ++t) {
                const Plane& plane = planes[static_cast<size_t>(t)];
                const double value = plane.degenerate
                                         ? kPlaneMask
                                         : dot(plane.n_signed, q) - plane.support;
                if (value > best) {
                    best = value;
                    best_t = t;
                }
            }
            const double signed_distance = all_degenerate ? 0.0 : best;
            const double shifted = signed_distance - test.padding;
            const double penetration = shifted < 0.0 ? shifted : 0.0;
            sum_squared += penetration * penetration;
            if (grad == nullptr || shifted >= 0.0 || all_degenerate || best_t < 0) continue;
            const Plane& plane = planes[static_cast<size_t>(best_t)];
            if (plane.degenerate) continue;
            const double lambda = test.weight / Q * 2.0 * penetration;
            const V3 normal = plane.n_signed;
            add_grad(q_local, mul(normal, lambda));
            const V3 hull_point = at(plane.support_local);
            add_grad(plane.support_local, mul(normal, -lambda));
            // Adjoint of the outward normal: d(sd) = dn_signed · (q - h_u).
            const V3 adjoint = mul(sub(q, hull_point), lambda);
            const double along = dot(plane.n_unit, adjoint);
            const V3 w = mul(sub(adjoint, mul(plane.n_unit, along)), plane.sign / plane.raw_norm);
            const V3 g_u1 = cross(plane.u2, w);
            const V3 g_u2 = cross(w, plane.u1);
            const V3 g_e1 = mul(sub(g_u1, mul(plane.u1, dot(plane.u1, g_u1))), 1.0 / plane.e1_len);
            const V3 g_e2 = mul(sub(g_u2, mul(plane.u2, dot(plane.u2, g_u2))), 1.0 / plane.e2_len);
            const int i0 = test.triangles[static_cast<size_t>(best_t) * 3 + 0];
            const int i1 = test.triangles[static_cast<size_t>(best_t) * 3 + 1];
            const int i2 = test.triangles[static_cast<size_t>(best_t) * 3 + 2];
            add_grad(i1, g_e1);
            add_grad(i2, g_e2);
            add_grad(i0, mul(add(g_e1, g_e2), -1.0));
        }
        total += test.weight * sum_squared / Q;
    }
    return total;
}

}  // namespace gnm
