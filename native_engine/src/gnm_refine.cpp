#include "gnm_refine.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>

#include "gnm.h"
#include "gnm_convex_hull.h"
#include "gnm_eyeball.h"
#include "gnm_sticky_lips.h"

namespace gnm {
namespace {

constexpr double kPi = 3.14159265358979323846;
// The reference presets' optax.adam(b1=0.95, b2=0.99) (gnm/prediction/fitter/
// scenarios/presets.py), eps optax.adam's default 1e-8.
constexpr double kAdamBeta1 = 0.95;
constexpr double kAdamBeta2 = 0.99;
constexpr double kAdamEpsilon = 1e-8;
constexpr double kPoseFiniteDifference = 1e-4;

void rodrigues(const double a[3], double m[9]) {
    const double norm2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    const double angle = std::sqrt(std::max(norm2, 1e-8));
    const double x = a[0] / angle, y = a[1] / angle, z = a[2] / angle;
    const double sine = std::sin(angle), cosine = std::cos(angle);
    const double one = 1.0 - cosine;
    const double k[9] = {0.0, -z, y, z, 0.0, -x, -y, x, 0.0};
    double k2[9] = {0.0};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            for (int step = 0; step < 3; ++step)
                k2[row * 3 + column] += k[row * 3 + step] * k[step * 3 + column];
    for (int cell = 0; cell < 9; ++cell)
        m[cell] = (cell % 4 == 0 ? 1.0 : 0.0) + sine * k[cell] + one * k2[cell];
}

void multiply3(const double a[9], const double b[9], double out[9]) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double value = 0.0;
            for (int step = 0; step < 3; ++step)
                value += a[row * 3 + step] * b[step * 3 + column];
            out[row * 3 + column] = value;
        }
}

void multiply4(const double a[16], const double b[16], double out[16]) {
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column) {
            double value = 0.0;
            for (int step = 0; step < 4; ++step)
                value += a[row * 4 + step] * b[step * 4 + column];
            out[row * 4 + column] = value;
        }
}

struct Prepared {
    int landmarks = 0;
    int expressions = 0;
    int identities = 0;
    int joints = 0;
    std::vector<int> verts;        // landmarks
    std::vector<double> base;      // landmarks * 3 (template only)
    std::vector<double> id_basis;  // identities * landmarks * 3 (parameter-major)
    std::vector<double> basis;     // expressions * landmarks * 3 (parameter-major)
    std::vector<double> skin;      // landmarks * joints
    std::vector<int> parents;      // joints
    std::vector<double> template_joints;   // joints * 3
    bool correctives = false;
};

// Reused per-call work buffers, so the 24 finite-difference probes per step do
// not allocate.
struct Scratch {
    std::vector<double> world;        // joints * 16
    std::vector<double> bind_offset;  // joints * 3
};

// Reused per-step buffers for an anatomical-term vertex subset (teeth, tongue,
// lips, ...): template base, identity and expression bases, skin weights and
// the per-step skinning matrices A, positions, gradient and back-projected h.
struct SubsetBuffers {
    int count = 0;
    std::vector<double> base, id_basis, basis, skin, vbind, A, grad, positions, h;
};

SubsetBuffers make_subset(const Model& model, const std::vector<int32_t>& subset, int I,
                          int E, int joints) {
    SubsetBuffers b;
    const int S = static_cast<int>(subset.size());
    b.count = S;
    const size_t entries = static_cast<size_t>(S) * 3;
    b.base.assign(entries, 0.0);
    b.id_basis.assign(static_cast<size_t>(I) * entries, 0.0);
    b.basis.assign(static_cast<size_t>(E) * entries, 0.0);
    b.skin.assign(static_cast<size_t>(S) * joints, 0.0);
    b.vbind.assign(entries, 0.0);
    b.A.assign(static_cast<size_t>(S) * 9, 0.0);
    b.grad.assign(entries, 0.0);
    b.positions.assign(entries, 0.0);
    b.h.assign(entries, 0.0);
    for (int s = 0; s < S; ++s) {
        const int vertex = subset[s];
        const double* t = model.template_vertex(vertex);
        b.base[s * 3 + 0] = t[0];
        b.base[s * 3 + 1] = t[1];
        b.base[s * 3 + 2] = t[2];
        for (int i = 0; i < I; ++i) {
            const double* d = model.identity_delta(i, vertex);
            double* out = &b.id_basis[(static_cast<size_t>(i) * S + s) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
        for (int e = 0; e < E; ++e) {
            const double* d = model.expression_delta(e, vertex);
            double* out = &b.basis[(static_cast<size_t>(e) * S + s) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
        for (int j = 0; j < joints; ++j) b.skin[s * joints + j] = model.skin_weight(j, vertex);
    }
    return b;
}

double evaluate_subset(SubsetBuffers& b, const Model& model, const std::vector<int32_t>& subset,
                       int I, int E, int joints, bool correctives, const double* identity,
                       const double* expression, const std::vector<double>& rotmats,
                       const Scratch& scratch, bool optimize_identity,
                       const std::function<double(const std::vector<double>&,
                                                  std::vector<double>*)>& evaluator,
                       std::vector<double>& gradient_translation,
                       std::vector<double>& joint_point_gradient,
                       std::vector<double>& gradient_expression,
                       std::vector<double>& gradient_identity) {
    const int S = b.count;
    std::memcpy(b.vbind.data(), b.base.data(), b.vbind.size() * sizeof(double));
    for (int i = 0; i < I; ++i) {
        const double coefficient = identity[i];
        if (coefficient == 0.0) continue;
        const double* row = &b.id_basis[static_cast<size_t>(i) * S * 3];
        for (size_t index = 0; index < b.vbind.size(); ++index)
            b.vbind[index] += coefficient * row[index];
    }
    for (int e = 0; e < E; ++e) {
        const double coefficient = expression[e];
        if (coefficient == 0.0) continue;
        const double* row = &b.basis[static_cast<size_t>(e) * S * 3];
        for (size_t index = 0; index < b.vbind.size(); ++index)
            b.vbind[index] += coefficient * row[index];
    }
    if (correctives) {
        double feature_local[8 * 9];
        for (int joint = 0; joint < joints; ++joint)
            for (int cell = 0; cell < 9; ++cell)
                feature_local[joint * 9 + cell] =
                    rotmats[joint * 9 + cell] - (cell % 4 == 0 ? 1.0 : 0.0);
        for (int s = 0; s < S; ++s) {
            const int vertex = subset[s];
            for (int f = 0; f < joints * 9; ++f) {
                const double weight = feature_local[f];
                if (weight == 0.0) continue;
                const double* row = model.pose_corrective(f, vertex);
                b.vbind[s * 3 + 0] += weight * row[0];
                b.vbind[s * 3 + 1] += weight * row[1];
                b.vbind[s * 3 + 2] += weight * row[2];
            }
        }
    }
    for (int s = 0; s < S; ++s) {
        double A_local[9] = {0.0};
        double b_local[3] = {0.0};
        for (int j = 0; j < joints; ++j) {
            const double weight = b.skin[s * joints + j];
            if (weight == 0.0) continue;
            const double* w = &scratch.world[j * 16];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    A_local[row * 3 + column] += weight * w[row * 4 + column];
            for (int row = 0; row < 3; ++row)
                b_local[row] += weight * scratch.bind_offset[j * 3 + row];
        }
        for (int row = 0; row < 3; ++row)
            b.positions[s * 3 + row] =
                A_local[row * 3 + 0] * b.vbind[s * 3 + 0] +
                A_local[row * 3 + 1] * b.vbind[s * 3 + 1] +
                A_local[row * 3 + 2] * b.vbind[s * 3 + 2] + b_local[row];
        std::memcpy(&b.A[s * 9], A_local, sizeof(A_local));
    }
    std::fill(b.grad.begin(), b.grad.end(), 0.0);
    const double loss = evaluator(b.positions, &b.grad);
    for (int s = 0; s < S; ++s) {
        const double* g = &b.grad[s * 3];
        const double* a = &b.A[s * 9];
        b.h[s * 3 + 0] = a[0] * g[0] + a[3] * g[1] + a[6] * g[2];
        b.h[s * 3 + 1] = a[1] * g[0] + a[4] * g[1] + a[7] * g[2];
        b.h[s * 3 + 2] = a[2] * g[0] + a[5] * g[1] + a[8] * g[2];
        gradient_translation[0] += g[0];
        gradient_translation[1] += g[1];
        gradient_translation[2] += g[2];
        for (int j = 0; j < joints; ++j) {
            const double weight = b.skin[s * joints + j];
            if (weight == 0.0) continue;
            joint_point_gradient[j * 3 + 0] += weight * g[0];
            joint_point_gradient[j * 3 + 1] += weight * g[1];
            joint_point_gradient[j * 3 + 2] += weight * g[2];
        }
    }
    for (int e = 0; e < E; ++e) {
        const double* row = &b.basis[static_cast<size_t>(e) * S * 3];
        double sum = 0.0;
        for (size_t index = 0; index < b.h.size(); ++index) sum += b.h[index] * row[index];
        gradient_expression[e] += sum;
    }
    if (optimize_identity) {
        for (int i = 0; i < I; ++i) {
            const double* row = &b.id_basis[static_cast<size_t>(i) * S * 3];
            double sum = 0.0;
            for (size_t index = 0; index < b.h.size(); ++index) sum += b.h[index] * row[index];
            gradient_identity[i] += sum;
        }
    }
    return loss;
}

void accumulate_subset_rotation(const SubsetBuffers& b, const std::vector<int32_t>& subset,
                                const Model& model, int joints, bool correctives, int joint,
                                const double* G, const std::vector<double>& d_rotation_world,
                                const std::vector<double>& d_bind_offset, double& acc) {
    const int S = b.count;
    for (int s = 0; s < S; ++s) {
        const double* g = &b.grad[s * 3];
        if (g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0) continue;
        double dA[9] = {0.0};
        double db[3] = {0.0};
        for (int j = 0; j < joints; ++j) {
            const double weight = b.skin[s * joints + j];
            if (weight == 0.0) continue;
            const double* dR = &d_rotation_world[j * 9];
            for (int cell = 0; cell < 9; ++cell) dA[cell] += weight * dR[cell];
            for (int row = 0; row < 3; ++row) db[row] += weight * d_bind_offset[j * 3 + row];
        }
        double dV[3] = {0.0, 0.0, 0.0};
        if (correctives) {
            const int vertex = subset[s];
            for (int cell = 0; cell < 9; ++cell) {
                const double weight = G[cell];
                if (weight == 0.0) continue;
                const double* row = model.pose_corrective(joint * 9 + cell, vertex);
                dV[0] += weight * row[0];
                dV[1] += weight * row[1];
                dV[2] += weight * row[2];
            }
        }
        const double* vb = &b.vbind[s * 3];
        const double* a = &b.A[s * 9];
        for (int row = 0; row < 3; ++row) {
            const double dP = dA[row * 3 + 0] * vb[0] + dA[row * 3 + 1] * vb[1] +
                              dA[row * 3 + 2] * vb[2] + a[row * 3 + 0] * dV[0] +
                              a[row * 3 + 1] * dV[1] + a[row * 3 + 2] * dV[2] + db[row];
            acc += g[row] * dP;
        }
    }
}

// Builds the per-landmark matrices A_l, b_l and projects them through the
// pinhole (focal, cx, cy). A_l maps the bind-pose vertex to the world point:
//   P_l = A_l * Vbind_l + b_l   (Vbind includes bind pose and pose correctives)
double evaluate(const Prepared& prep, const Model& model,
                const std::vector<double>& base_vertices,
                const std::vector<double>& joints_bind, const double* rotations,
                const double* translation, double focal, double cx, double cy,
                const float* targets, const std::vector<double>& landmark_weights,
                double weight_sum, double landmark_weightfactor, Scratch& scratch,
                std::vector<double>* out_A, std::vector<double>* out_b,
                std::vector<double>* out_grad_point, std::vector<double>* out_vbind) {
    const int L = prep.landmarks, J = prep.joints;
    double rotation_matrices[8 * 9];
    for (int joint = 0; joint < J; ++joint)
        rodrigues(rotations + joint * 3, rotation_matrices + joint * 9);
    double feature[8 * 9];
    for (int joint = 0; joint < J; ++joint)
        for (int cell = 0; cell < 9; ++cell)
            feature[joint * 9 + cell] =
                rotation_matrices[joint * 9 + cell] - (cell % 4 == 0 ? 1.0 : 0.0);
    scratch.world.resize(static_cast<size_t>(J) * 16);
    for (int joint = 0; joint < J; ++joint) {
        double local[16] = {0.0};
        const double* m = rotation_matrices + joint * 9;
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                local[row * 4 + column] = m[row * 3 + column];
        const int parent = prep.parents[joint];
        for (int row = 0; row < 3; ++row) {
            double offset = joints_bind[joint * 3 + row];
            if (parent < 0)
                offset += translation[row];
            else
                offset -= joints_bind[parent * 3 + row];
            local[row * 4 + 3] = offset;
        }
        local[15] = 1.0;
        if (parent < 0)
            std::memcpy(&scratch.world[joint * 16], local, sizeof(local));
        else
            multiply4(&scratch.world[parent * 16], local, &scratch.world[joint * 16]);
    }
    scratch.bind_offset.resize(static_cast<size_t>(J) * 3);
    for (int joint = 0; joint < J; ++joint) {
        const double* w = &scratch.world[joint * 16];
        for (int row = 0; row < 3; ++row) {
            double transformed = 0.0;
            for (int column = 0; column < 3; ++column)
                transformed += w[row * 4 + column] * joints_bind[joint * 3 + column];
            scratch.bind_offset[joint * 3 + row] = w[row * 4 + 3] - transformed;
        }
    }
    if (out_A) out_A->resize(static_cast<size_t>(L) * 9);
    if (out_b) out_b->resize(static_cast<size_t>(L) * 3);
    if (out_vbind) out_vbind->resize(static_cast<size_t>(L) * 3);
    if (out_grad_point) {
        out_grad_point->resize(static_cast<size_t>(L) * 3);
        std::fill(out_grad_point->begin(), out_grad_point->end(), 0.0);
    }
    // The reference LandmarkReprojectionLoss uses normalize_weights=False: the
    // weighted squared errors are averaged over the two image coordinates of each
    // valid landmark, not divided by the sum of the precision weights.
    (void)weight_sum;
    int valid_landmarks = 0;
    for (int l = 0; l < L; ++l)
        if (landmark_weights[l] > 0.0) ++valid_landmarks;
    const double coordinate_count = 2.0 * static_cast<double>(std::max(1, valid_landmarks));
    double weighted_squared = 0.0;
    for (int l = 0; l < L; ++l) {
        double vbind[3] = {base_vertices[l * 3], base_vertices[l * 3 + 1],
                           base_vertices[l * 3 + 2]};
        if (prep.correctives) {
            const int vertex = prep.verts[l];
            for (int f = 0; f < J * 9; ++f) {
                const double weight = feature[f];
                if (weight == 0.0) continue;
                const double* row = model.pose_corrective(f, vertex);
                vbind[0] += weight * row[0];
                vbind[1] += weight * row[1];
                vbind[2] += weight * row[2];
            }
        }
        if (out_vbind)
            std::memcpy(&(*out_vbind)[l * 3], vbind, 3 * sizeof(double));
        double A[9] = {0.0};
        double b[3] = {0.0};
        for (int joint = 0; joint < J; ++joint) {
            const double weight = prep.skin[l * J + joint];
            if (weight == 0.0) continue;
            const double* w = &scratch.world[joint * 16];
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    A[row * 3 + column] += weight * w[row * 4 + column];
            for (int row = 0; row < 3; ++row)
                b[row] += weight * scratch.bind_offset[joint * 3 + row];
        }
        double point[3];
        for (int row = 0; row < 3; ++row)
            point[row] = A[row * 3 + 0] * vbind[0] + A[row * 3 + 1] * vbind[1] +
                         A[row * 3 + 2] * vbind[2] + b[row];
        if (out_A) std::memcpy(&(*out_A)[l * 9], A, sizeof(A));
        if (out_b) std::memcpy(&(*out_b)[l * 3], b, sizeof(b));
        const double weight = landmark_weights[l];
        if (weight <= 0.0) continue;
        const double inv_z = 1.0 / point[2];
        const double px = focal * point[0] * inv_z + cx;
        const double py = focal * point[1] * inv_z + cy;
        const double rx = px - targets[l * 2 + 0];
        const double ry = py - targets[l * 2 + 1];
        weighted_squared += weight * (rx * rx + ry * ry);
        if (out_grad_point) {
            const double factor = landmark_weightfactor * weight / coordinate_count;
            const double gx = factor * rx;
            const double gy = factor * ry;
            const double scale = focal * inv_z;
            const double state[3] = {scale * gx, scale * gy,
                                     -focal * (point[0] * gx + point[1] * gy) * inv_z * inv_z};
            std::memcpy(&(*out_grad_point)[l * 3], state, sizeof(state));
        }
    }
    return landmark_weightfactor * weighted_squared / coordinate_count;
}

double total_loss(const Prepared& prep, const Model& model,
                  const std::vector<double>& base_vertices,
                  const std::vector<double>& joints_bind, const double* rotations,
                  const double* translation, double focal, double cx, double cy,
                  const float* targets, const std::vector<double>& landmark_weights,
                  double weight_sum, const RefineOptions& options, const double* identity,
                  const double* expression, Scratch& scratch) {
    double landmark = evaluate(prep, model, base_vertices, joints_bind, rotations,
                               translation, focal, cx, cy, targets, landmark_weights,
                               weight_sum, options.landmark_weight, scratch, nullptr,
                               nullptr, nullptr, nullptr);
    double prior = 0.0;
    for (int e = 0; e < prep.expressions; ++e)
        prior += expression[e] * expression[e];
    prior = options.expression_prior * prior / prep.expressions;
    if (options.optimize_identity) {
        double identity_sum = 0.0;
        for (int i = 0; i < prep.identities; ++i) identity_sum += identity[i] * identity[i];
        prior += options.identity_prior * identity_sum / prep.identities;
    }
    if (prep.joints > 1) {
        double head = 0.0;
        for (int axis = 0; axis < 3; ++axis) head += rotations[3 + axis] * rotations[3 + axis];
        prior += options.pose_prior * head / 3.0;
    }
    return landmark + prior;
}

double schedule_value(int steps, double start, double peak, double end, int step) {
    if (steps <= 1) return start;
    const int warmup = std::max(1, static_cast<int>(std::llround(steps * 0.05)));
    if (step < warmup) {
        const double t = static_cast<double>(step + 1) / warmup;
        return start + (peak - start) * t;
    }
    const double progress =
        std::min(1.0, static_cast<double>(step - warmup) / std::max(1, steps - 1 - warmup));
    return end + 0.5 * (peak - end) * (1.0 + std::cos(kPi * progress));
}

double schedule(const RefineOptions& options, int step) {
    return schedule_value(options.steps, options.learning_rate_start,
                          options.learning_rate_peak, options.learning_rate_end, step);
}

}  // namespace

bool refine_pose_pnp(const PnpOptions& options, std::string& error) {
    const Model* model = options.model;
    if (model == nullptr || options.count <= 0 ||
        static_cast<int>(options.landmark_indices.size()) != options.count)
        return false;
    if (options.identity == nullptr || options.expression == nullptr ||
        options.rotations == nullptr || options.translation == nullptr ||
        options.targets == nullptr)
        return false;
    const int L = options.count;
    const int joints = model->joints();
    const int vertices = model->vertices();
    for (int l = 0; l < L; ++l) {
        const int vertex = options.landmark_indices[l];
        if (vertex < 0 || vertex >= vertices) return false;
    }
    const double focal =
        options.focal > 0.0
            ? options.focal
            : static_cast<double>(std::max(options.image_width, options.image_height));
    if (!(focal > 0.0)) return false;
    const double cx = options.image_width * 0.5, cy = options.image_height * 0.5;
    // Neutral landmarks: root rotation and translation zero, identity, expression
    // and the non-root joint rotations kept (reference GNMPnPInitializer).
    std::vector<float> neutral_rotations(options.rotations, options.rotations + joints * 3);
    neutral_rotations[0] = neutral_rotations[1] = neutral_rotations[2] = 0.0f;
    const float zero_translation[3] = {0.0f, 0.0f, 0.0f};
    std::vector<float> posed;
    if (!model->forward(options.identity, options.expression, neutral_rotations.data(),
                        zero_translation, posed, error))
        return false;
    std::vector<double> points(static_cast<size_t>(L) * 3);
    std::vector<int> valid;
    for (int l = 0; l < L; ++l) {
        const int vertex = options.landmark_indices[l];
        for (int k = 0; k < 3; ++k)
            points[static_cast<size_t>(l) * 3 + k] =
                posed[static_cast<size_t>(vertex) * 3 + k];
        const double weight = options.weights != nullptr ? options.weights[l] : 1.0;
        const double x = options.targets[l * 2], y = options.targets[l * 2 + 1];
        if (!(weight > 0.0) || !std::isfinite(x) || !std::isfinite(y)) continue;
        if (x < 0.0 || x >= options.image_width || y < 0.0 ||
            y >= options.image_height)
            continue;
        valid.push_back(l);
    }
    if (static_cast<int>(valid.size()) < 4) return false;
    std::vector<double> joints_bind;
    model->joints_bind(options.identity, joints_bind);
    const double pivot[3] = {joints_bind[0], joints_bind[1], joints_bind[2]};
    const double init_rotation[3] = {options.rotations[0], options.rotations[1],
                                     options.rotations[2]};
    double R[9];
    rodrigues(init_rotation, R);
    std::array<double, 6> state{};
    for (int k = 0; k < 3; ++k) state[k] = options.rotations[k];
    for (int k = 0; k < 3; ++k) {
        double rotated = 0.0;
        for (int j = 0; j < 3; ++j) rotated += R[k * 3 + j] * pivot[j];
        state[3 + k] = options.translation[k] + pivot[k] - rotated;
    }
    const auto project = [&](const std::array<double, 6>& s, const std::vector<int>& set,
                             std::vector<double>& uv) -> bool {
        double matrix[9];
        rodrigues(s.data(), matrix);
        uv.resize(set.size() * 2);
        for (size_t i = 0; i < set.size(); ++i) {
            const double* p = &points[static_cast<size_t>(set[i]) * 3];
            double x[3];
            for (int row = 0; row < 3; ++row)
                x[row] = matrix[row * 3] * p[0] + matrix[row * 3 + 1] * p[1] +
                         matrix[row * 3 + 2] * p[2] + s[3 + row];
            if (!(x[2] > 1e-6)) return false;
            uv[i * 2] = focal * x[0] / x[2] + cx;
            uv[i * 2 + 1] = focal * x[1] / x[2] + cy;
        }
        return true;
    };
    const auto solve6 = [](double A[6][6], double b[6], double out[6]) -> bool {
        for (int col = 0; col < 6; ++col) {
            int pivot_row = col;
            for (int row = col + 1; row < 6; ++row)
                if (std::fabs(A[row][col]) > std::fabs(A[pivot_row][col])) pivot_row = row;
            if (std::fabs(A[pivot_row][col]) < 1e-18) return false;
            if (pivot_row != col) {
                for (int k = 0; k < 6; ++k) std::swap(A[col][k], A[pivot_row][k]);
                std::swap(b[col], b[pivot_row]);
            }
            for (int row = col + 1; row < 6; ++row) {
                const double factor = A[row][col] / A[col][col];
                for (int k = col; k < 6; ++k) A[row][k] -= factor * A[col][k];
                b[row] -= factor * b[col];
            }
        }
        for (int row = 5; row >= 0; --row) {
            double sum = b[row];
            for (int k = row + 1; k < 6; ++k) sum -= A[row][k] * out[k];
            out[row] = sum / A[row][row];
        }
        return true;
    };
    const double kInlierPixels = 8.0;
    std::vector<int> inliers(valid);
    for (int outer = 0; outer < 5; ++outer) {
        for (int iteration = 0; iteration < 12; ++iteration) {
            std::vector<double> uv;
            if (!project(state, inliers, uv)) break;
            const size_t n = inliers.size();
            std::vector<double> J(n * 2 * 6, 0.0);
            for (int k = 0; k < 6; ++k) {
                if (k < 3 && !options.optimize_rotation) continue;
                if (k >= 3 && !options.optimize_translation) continue;
                std::array<double, 6> perturbed = state;
                perturbed[static_cast<size_t>(k)] += 1e-6;
                std::vector<double> uv2;
                if (!project(perturbed, inliers, uv2)) continue;
                for (size_t i = 0; i < n * 2; ++i)
                    J[i * 6 + static_cast<size_t>(k)] = (uv2[i] - uv[i]) / 1e-6;
            }
            double A[6][6] = {{0.0}};
            double b[6] = {0.0};
            for (size_t i = 0; i < n; ++i) {
                const int l = inliers[i];
                const double rx = uv[i * 2] - options.targets[l * 2];
                const double ry = uv[i * 2 + 1] - options.targets[l * 2 + 1];
                for (int a = 0; a < 6; ++a) {
                    const double jxa = J[(i * 2) * 6 + static_cast<size_t>(a)];
                    const double jya = J[(i * 2 + 1) * 6 + static_cast<size_t>(a)];
                    b[a] -= jxa * rx + jya * ry;
                    for (int c = 0; c < 6; ++c)
                        A[a][c] += jxa * J[(i * 2) * 6 + static_cast<size_t>(c)] +
                                   jya * J[(i * 2 + 1) * 6 + static_cast<size_t>(c)];
                }
            }
            for (int a = 0; a < 6; ++a) A[a][a] *= 1.0 + 1e-4;
            double delta[6];
            if (!solve6(A, b, delta)) break;
            double step = 0.0;
            for (int k = 0; k < 6; ++k) {
                state[static_cast<size_t>(k)] += delta[k];
                step += delta[k] * delta[k];
            }
            if (step < 1e-18) break;
        }
        std::vector<double> uv;
        if (!project(state, valid, uv)) break;
        std::vector<int> next;
        for (size_t i = 0; i < valid.size(); ++i) {
            const int l = valid[i];
            const double dx = uv[i * 2] - options.targets[l * 2];
            const double dy = uv[i * 2 + 1] - options.targets[l * 2 + 1];
            if (dx * dx + dy * dy <= kInlierPixels * kInlierPixels) next.push_back(l);
        }
        if (static_cast<int>(next.size()) < 4) break;
        if (next == inliers) break;
        inliers = next;
    }
    std::vector<double> check;
    if (!project(state, inliers, check)) return false;
    double rotation[9];
    rodrigues(state.data(), rotation);
    if (options.optimize_rotation) {
        for (int k = 0; k < 3; ++k)
            options.rotations[k] = static_cast<float>(state[static_cast<size_t>(k)]);
    }
    if (options.optimize_translation) {
        for (int k = 0; k < 3; ++k) {
            double rotated = 0.0;
            for (int j = 0; j < 3; ++j) rotated += rotation[k * 3 + j] * pivot[j];
            options.translation[k] =
                static_cast<float>(state[3 + static_cast<size_t>(k)] + rotated - pivot[k]);
        }
    }
    return true;
}

bool refine_landmarks(const RefineOptions& options, double* identity, double* expression,
                      double* rotations, double* translation, double* focal,
                      std::string& error) {
    const Model* model = options.model;
    if (model == nullptr || options.count <= 0 || options.steps <= 0) {
        error = "refine_landmarks needs a model, landmarks and steps";
        return false;
    }
    if (static_cast<int>(options.landmark_indices.size()) != options.count) {
        error = "landmark index count does not match the target count";
        return false;
    }
    if (options.targets == nullptr || options.image_width <= 0 ||
        options.image_height <= 0 || identity == nullptr) {
        error = "refine_landmarks needs targets, the image size and an identity vector";
        return false;
    }
    Prepared prep;
    prep.landmarks = options.count;
    prep.expressions = model->expression_dim();
    prep.identities = model->identity_dim();
    prep.joints = model->joints();
    const int vertices = model->vertices();
    prep.verts.resize(static_cast<size_t>(prep.landmarks));
    for (int l = 0; l < prep.landmarks; ++l) {
        const int vertex = options.landmark_indices[l];
        if (vertex < 0 || vertex >= vertices) {
            error = "landmark vertex index out of range";
            return false;
        }
        prep.verts[l] = vertex;
    }
    const int L = prep.landmarks, E = prep.expressions, I = prep.identities;
    const int joints = prep.joints;
    prep.base.assign(static_cast<size_t>(L) * 3, 0.0);
    prep.id_basis.assign(static_cast<size_t>(I) * L * 3, 0.0);
    prep.basis.assign(static_cast<size_t>(E) * L * 3, 0.0);
    for (int l = 0; l < L; ++l) {
        const int vertex = prep.verts[l];
        const double* t = model->template_vertex(vertex);
        prep.base[l * 3 + 0] = t[0];
        prep.base[l * 3 + 1] = t[1];
        prep.base[l * 3 + 2] = t[2];
        for (int i = 0; i < I; ++i) {
            const double* d = model->identity_delta(i, vertex);
            double* out = &prep.id_basis[(static_cast<size_t>(i) * L + l) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
        for (int e = 0; e < E; ++e) {
            const double* d = model->expression_delta(e, vertex);
            double* out = &prep.basis[(static_cast<size_t>(e) * L + l) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
    }
    prep.skin.assign(static_cast<size_t>(L) * joints, 0.0);
    for (int l = 0; l < L; ++l)
        for (int j = 0; j < joints; ++j)
            prep.skin[l * joints + j] = model->skin_weight(j, prep.verts[l]);
    prep.parents.resize(static_cast<size_t>(joints));
    for (int j = 0; j < joints; ++j) prep.parents[j] = model->joint_parent(j);
    prep.template_joints.assign(static_cast<size_t>(joints) * 3, 0.0);
    for (int j = 0; j < joints; ++j) {
        const double* t = model->template_joint(j);
        prep.template_joints[j * 3 + 0] = t[0];
        prep.template_joints[j * 3 + 1] = t[1];
        prep.template_joints[j * 3 + 2] = t[2];
    }
    prep.correctives = model->has_pose_correctives();
    // The reference identity prior weights the 80 teeth components 100x
    // (region_weights {"teeth": 100.0}).
    std::vector<double> identity_prior_weight(static_cast<size_t>(I), 1.0);
    {
        const std::vector<std::string>& identity_names = model->identity_names();
        if (static_cast<int>(identity_names.size()) == I)
            for (int i = 0; i < I; ++i)
                if (identity_names[i].rfind("teeth", 0) == 0) identity_prior_weight[i] = 100.0;
    }

    StickyLips sticky;
    int sticky_count = 0;
    const bool sticky_on = options.sticky_lips && options.sticky_lips_weight > 0.0 &&
                           sticky.load(*model);
    std::vector<double> sticky_base, sticky_id_basis, sticky_basis, sticky_skin,
        sticky_vbind, sticky_A, sticky_grad, sticky_positions, sticky_h;
    if (sticky_on) {
        const int S = static_cast<int>(sticky.subset().size());
        sticky_count = S;
        sticky_base.assign(static_cast<size_t>(S) * 3, 0.0);
        sticky_id_basis.assign(static_cast<size_t>(I) * S * 3, 0.0);
        sticky_basis.assign(static_cast<size_t>(E) * S * 3, 0.0);
        sticky_skin.assign(static_cast<size_t>(S) * joints, 0.0);
        sticky_vbind.assign(static_cast<size_t>(S) * 3, 0.0);
        sticky_A.assign(static_cast<size_t>(S) * 9, 0.0);
        sticky_grad.assign(static_cast<size_t>(S) * 3, 0.0);
        sticky_positions.assign(static_cast<size_t>(S) * 3, 0.0);
        sticky_h.assign(static_cast<size_t>(S) * 3, 0.0);
        for (int s = 0; s < S; ++s) {
            const int vertex = sticky.subset()[s];
            const double* t = model->template_vertex(vertex);
            sticky_base[s * 3 + 0] = t[0];
            sticky_base[s * 3 + 1] = t[1];
            sticky_base[s * 3 + 2] = t[2];
            for (int i = 0; i < I; ++i) {
                const double* d = model->identity_delta(i, vertex);
                double* out = &sticky_id_basis[(static_cast<size_t>(i) * S + s) * 3];
                out[0] = d[0];
                out[1] = d[1];
                out[2] = d[2];
            }
            for (int e = 0; e < E; ++e) {
                const double* d = model->expression_delta(e, vertex);
                double* out = &sticky_basis[(static_cast<size_t>(e) * S + s) * 3];
                out[0] = d[0];
                out[1] = d[1];
                out[2] = d[2];
            }
            for (int j = 0; j < joints; ++j)
                sticky_skin[s * joints + j] = model->skin_weight(j, vertex);
        }
    }

    EyeballCollision eyeball;
    int eyeball_count = 0;
    const bool eyeball_on = options.eyeball_collision && !options.vertex_groups_dir.empty() &&
                            eyeball.load(*model, options.vertex_groups_dir,
                                         options.eyeball_contact_weight,
                                         options.eyeball_intersection_weight);
    std::vector<double> eye_base, eye_id_basis, eye_basis, eye_skin, eye_vbind, eye_A,
        eye_grad, eye_positions, eye_h;
    if (eyeball_on) {
        const int S = static_cast<int>(eyeball.subset().size());
        eyeball_count = S;
        eye_base.assign(static_cast<size_t>(S) * 3, 0.0);
        eye_id_basis.assign(static_cast<size_t>(I) * S * 3, 0.0);
        eye_basis.assign(static_cast<size_t>(E) * S * 3, 0.0);
        eye_skin.assign(static_cast<size_t>(S) * joints, 0.0);
        eye_vbind.assign(static_cast<size_t>(S) * 3, 0.0);
        eye_A.assign(static_cast<size_t>(S) * 9, 0.0);
        eye_grad.assign(static_cast<size_t>(S) * 3, 0.0);
        eye_positions.assign(static_cast<size_t>(S) * 3, 0.0);
        eye_h.assign(static_cast<size_t>(S) * 3, 0.0);
        for (int s = 0; s < S; ++s) {
            const int vertex = eyeball.subset()[s];
            const double* t = model->template_vertex(vertex);
            eye_base[s * 3 + 0] = t[0];
            eye_base[s * 3 + 1] = t[1];
            eye_base[s * 3 + 2] = t[2];
            for (int i = 0; i < I; ++i) {
                const double* d = model->identity_delta(i, vertex);
                double* out = &eye_id_basis[(static_cast<size_t>(i) * S + s) * 3];
                out[0] = d[0];
                out[1] = d[1];
                out[2] = d[2];
            }
            for (int e = 0; e < E; ++e) {
                const double* d = model->expression_delta(e, vertex);
                double* out = &eye_basis[(static_cast<size_t>(e) * S + s) * 3];
                out[0] = d[0];
                out[1] = d[1];
                out[2] = d[2];
            }
            for (int j = 0; j < joints; ++j)
                eye_skin[s * joints + j] = model->skin_weight(j, vertex);
        }
    }

    ConvexHullIntersection convex_hull;
    SubsetBuffers hull_buffers;
    const bool hull_on = options.convex_hull && !options.vertex_groups_dir.empty() &&
                         convex_hull.load(*model, options.vertex_groups_dir);
    if (hull_on) hull_buffers = make_subset(*model, convex_hull.subset(), I, E, joints);

    std::vector<double> landmark_weights(static_cast<size_t>(L), 0.0);
    std::vector<uint8_t> active(static_cast<size_t>(L), 0);
    double weight_sum = 0.0;
    for (int l = 0; l < L; ++l) {
        const float tx = options.targets[l * 2 + 0];
        const float ty = options.targets[l * 2 + 1];
        const bool in_frame = std::isfinite(tx) && std::isfinite(ty) && tx >= 0.0f &&
                              tx < static_cast<float>(options.image_width) &&
                              ty >= 0.0f && ty < static_cast<float>(options.image_height);
        double weight = options.weights != nullptr ? static_cast<double>(options.weights[l]) : 1.0;
        if (!in_frame || !std::isfinite(weight) || weight <= 0.0) weight = 0.0;
        landmark_weights[l] = weight;
        active[l] = weight > 0.0 ? 1 : 0;
        weight_sum += weight;
    }
    if (weight_sum <= 0.0) {
        error = "no landmark lies inside the image";
        return false;
    }
    const double default_focal =
        static_cast<double>(std::max(options.image_width, options.image_height));
    double focal_value = focal != nullptr && *focal > 0.0 ? *focal : default_focal;
    const double focal_initial = focal_value;
    const bool focal_optimized = options.optimize_focal && focal != nullptr;
    const double cx = options.image_width * 0.5;
    const double cy = options.image_height * 0.5;

    std::vector<double> m_expression(E, 0.0), v_expression(E, 0.0);
    std::vector<double> m_identity(I, 0.0), v_identity(I, 0.0);
    std::vector<double> m_rotation(joints * 3, 0.0), v_rotation(joints * 3, 0.0);
    std::vector<double> m_translation(3, 0.0), v_translation(3, 0.0);
    std::vector<double> m_focal(1, 0.0), v_focal(1, 0.0);
    std::vector<double> base_vertices(static_cast<size_t>(L) * 3, 0.0);
    std::vector<double> joints_bind(static_cast<size_t>(joints) * 3, 0.0);
    std::vector<double> gradient_expression(E, 0.0);
    std::vector<double> gradient_identity(I, 0.0);
    std::vector<double> gradient_rotation(joints * 3, 0.0);
    std::vector<double> gradient_translation(3, 0.0);
    std::vector<double> A, b, gradient_point, hgrad(static_cast<size_t>(L) * 3, 0.0);
    std::vector<double> rotation_world(joints * 9), rotmats(joints * 9);
    std::vector<double> vbind_storage(static_cast<size_t>(L) * 3, 0.0);
    std::vector<double> d_rotation_world(joints * 9), d_translation_world(joints * 3),
        d_bind_offset(joints * 3), d_offset(joints * 3);
    std::vector<double> joint_point_gradient(static_cast<size_t>(joints) * 3, 0.0);
    Scratch scratch;

    for (int step = 0; step < options.steps; ++step) {
        // Bind pose of the landmark vertices: template + identity basis +
        // expression basis, each pass a contiguous (parameter-major) sweep.
        std::memcpy(base_vertices.data(), prep.base.data(),
                    base_vertices.size() * sizeof(double));
        for (int i = 0; i < I; ++i) {
            const double coefficient = identity[i];
            if (coefficient == 0.0) continue;
            const double* row = &prep.id_basis[static_cast<size_t>(i) * L * 3];
            for (size_t index = 0; index < base_vertices.size(); ++index)
                base_vertices[index] += coefficient * row[index];
        }
        for (int e = 0; e < E; ++e) {
            const double coefficient = expression[e];
            if (coefficient == 0.0) continue;
            const double* row = &prep.basis[static_cast<size_t>(e) * L * 3];
            for (size_t index = 0; index < base_vertices.size(); ++index)
                base_vertices[index] += coefficient * row[index];
        }
        for (int j = 0; j < joints; ++j) {
            double value[3] = {prep.template_joints[j * 3], prep.template_joints[j * 3 + 1],
                               prep.template_joints[j * 3 + 2]};
            for (int i = 0; i < I; ++i) {
                const double coefficient = identity[i];
                if (coefficient == 0.0) continue;
                const double* d = model->joint_identity_delta(i, j);
                value[0] += coefficient * d[0];
                value[1] += coefficient * d[1];
                value[2] += coefficient * d[2];
            }
            std::memcpy(&joints_bind[j * 3], value, sizeof(value));
        }
        evaluate(prep, *model, base_vertices, joints_bind, rotations, translation,
                 focal_value, cx, cy, options.targets, landmark_weights, weight_sum,
                 options.landmark_weight, scratch, &A, &b, &gradient_point,
                 &vbind_storage);
        // h_l = A_l^T gP_l feeds the expression / identity gradients.
        for (int l = 0; l < L; ++l) {
            const double* g = &gradient_point[l * 3];
            const double* a = &A[static_cast<size_t>(l) * 9];
            hgrad[l * 3 + 0] = a[0] * g[0] + a[3] * g[1] + a[6] * g[2];
            hgrad[l * 3 + 1] = a[1] * g[0] + a[4] * g[1] + a[7] * g[2];
            hgrad[l * 3 + 2] = a[2] * g[0] + a[5] * g[1] + a[8] * g[2];
        }
        for (int e = 0; e < E; ++e) {
            const double* row = &prep.basis[static_cast<size_t>(e) * L * 3];
            double sum = 0.0;
            for (size_t index = 0; index < hgrad.size(); ++index)
                sum += hgrad[index] * row[index];
            gradient_expression[e] =
                sum + 2.0 * options.expression_prior * expression[e] / E;
        }
        std::fill(gradient_translation.begin(), gradient_translation.end(), 0.0);
        std::fill(gradient_identity.begin(), gradient_identity.end(), 0.0);
        std::fill(joint_point_gradient.begin(), joint_point_gradient.end(), 0.0);
        for (int l = 0; l < L; ++l) {
            if (!active[l]) continue;
            const double g0 = gradient_point[l * 3 + 0];
            const double g1 = gradient_point[l * 3 + 1];
            const double g2 = gradient_point[l * 3 + 2];
            gradient_translation[0] += g0;
            gradient_translation[1] += g1;
            gradient_translation[2] += g2;
            for (int j = 0; j < joints; ++j) {
                const double weight = prep.skin[l * joints + j];
                if (weight == 0.0) continue;
                joint_point_gradient[j * 3 + 0] += weight * g0;
                joint_point_gradient[j * 3 + 1] += weight * g1;
                joint_point_gradient[j * 3 + 2] += weight * g2;
            }
        }
        for (int j = 0; j < joints; ++j) rodrigues(rotations + j * 3, &rotmats[j * 9]);
        for (int j = 0; j < joints; ++j) {
            const int parent = prep.parents[j];
            if (parent < 0)
                std::memcpy(&rotation_world[j * 9], &rotmats[j * 9], 9 * sizeof(double));
            else
                multiply3(&rotation_world[parent * 9], &rotmats[j * 9],
                          &rotation_world[j * 9]);
        }
        if (sticky_on) {
            const int S = sticky_count;
            std::memcpy(sticky_vbind.data(), sticky_base.data(),
                        sticky_vbind.size() * sizeof(double));
            for (int i = 0; i < I; ++i) {
                const double coefficient = identity[i];
                if (coefficient == 0.0) continue;
                const double* row = &sticky_id_basis[static_cast<size_t>(i) * S * 3];
                for (size_t index = 0; index < sticky_vbind.size(); ++index)
                    sticky_vbind[index] += coefficient * row[index];
            }
            for (int e = 0; e < E; ++e) {
                const double coefficient = expression[e];
                if (coefficient == 0.0) continue;
                const double* row = &sticky_basis[static_cast<size_t>(e) * S * 3];
                for (size_t index = 0; index < sticky_vbind.size(); ++index)
                    sticky_vbind[index] += coefficient * row[index];
            }
            if (prep.correctives) {
                double feature_local[8 * 9];
                for (int joint = 0; joint < joints; ++joint)
                    for (int cell = 0; cell < 9; ++cell)
                        feature_local[joint * 9 + cell] =
                            rotmats[joint * 9 + cell] - (cell % 4 == 0 ? 1.0 : 0.0);
                for (int s = 0; s < S; ++s) {
                    const int vertex = sticky.subset()[s];
                    for (int f = 0; f < joints * 9; ++f) {
                        const double weight = feature_local[f];
                        if (weight == 0.0) continue;
                        const double* row = model->pose_corrective(f, vertex);
                        sticky_vbind[s * 3 + 0] += weight * row[0];
                        sticky_vbind[s * 3 + 1] += weight * row[1];
                        sticky_vbind[s * 3 + 2] += weight * row[2];
                    }
                }
            }
            for (int s = 0; s < S; ++s) {
                double A_local[9] = {0.0};
                double b_local[3] = {0.0};
                for (int j = 0; j < joints; ++j) {
                    const double weight = sticky_skin[s * joints + j];
                    if (weight == 0.0) continue;
                    const double* w = &scratch.world[j * 16];
                    for (int row = 0; row < 3; ++row)
                        for (int column = 0; column < 3; ++column)
                            A_local[row * 3 + column] += weight * w[row * 4 + column];
                    for (int row = 0; row < 3; ++row)
                        b_local[row] += weight * scratch.bind_offset[j * 3 + row];
                }
                for (int row = 0; row < 3; ++row)
                    sticky_positions[s * 3 + row] =
                        A_local[row * 3 + 0] * sticky_vbind[s * 3 + 0] +
                        A_local[row * 3 + 1] * sticky_vbind[s * 3 + 1] +
                        A_local[row * 3 + 2] * sticky_vbind[s * 3 + 2] + b_local[row];
                std::memcpy(&sticky_A[s * 9], A_local, sizeof(A_local));
            }
            std::fill(sticky_grad.begin(), sticky_grad.end(), 0.0);
            sticky.evaluate(sticky_positions, options.sticky_lips_weight,
                            options.sticky_lips_gap, &sticky_grad);
            for (int s = 0; s < S; ++s) {
                const double* g = &sticky_grad[s * 3];
                const double* a = &sticky_A[s * 9];
                sticky_h[s * 3 + 0] = a[0] * g[0] + a[3] * g[1] + a[6] * g[2];
                sticky_h[s * 3 + 1] = a[1] * g[0] + a[4] * g[1] + a[7] * g[2];
                sticky_h[s * 3 + 2] = a[2] * g[0] + a[5] * g[1] + a[8] * g[2];
                gradient_translation[0] += g[0];
                gradient_translation[1] += g[1];
                gradient_translation[2] += g[2];
                for (int j = 0; j < joints; ++j) {
                    const double weight = sticky_skin[s * joints + j];
                    if (weight == 0.0) continue;
                    joint_point_gradient[j * 3 + 0] += weight * g[0];
                    joint_point_gradient[j * 3 + 1] += weight * g[1];
                    joint_point_gradient[j * 3 + 2] += weight * g[2];
                }
            }
            for (int e = 0; e < E; ++e) {
                const double* row = &sticky_basis[static_cast<size_t>(e) * S * 3];
                double sum = 0.0;
                for (size_t index = 0; index < sticky_h.size(); ++index)
                    sum += sticky_h[index] * row[index];
                gradient_expression[e] += sum;
            }
            if (options.optimize_identity) {
                for (int i = 0; i < I; ++i) {
                    const double* row = &sticky_id_basis[static_cast<size_t>(i) * S * 3];
                    double sum = 0.0;
                    for (size_t index = 0; index < sticky_h.size(); ++index)
                        sum += sticky_h[index] * row[index];
                    gradient_identity[i] += sum;
                }
            }
        }
        if (eyeball_on) {
            const int S = eyeball_count;
            std::memcpy(eye_vbind.data(), eye_base.data(),
                        eye_vbind.size() * sizeof(double));
            for (int i = 0; i < I; ++i) {
                const double coefficient = identity[i];
                if (coefficient == 0.0) continue;
                const double* row = &eye_id_basis[static_cast<size_t>(i) * S * 3];
                for (size_t index = 0; index < eye_vbind.size(); ++index)
                    eye_vbind[index] += coefficient * row[index];
            }
            for (int e = 0; e < E; ++e) {
                const double coefficient = expression[e];
                if (coefficient == 0.0) continue;
                const double* row = &eye_basis[static_cast<size_t>(e) * S * 3];
                for (size_t index = 0; index < eye_vbind.size(); ++index)
                    eye_vbind[index] += coefficient * row[index];
            }
            if (prep.correctives) {
                double feature_local[8 * 9];
                for (int joint = 0; joint < joints; ++joint)
                    for (int cell = 0; cell < 9; ++cell)
                        feature_local[joint * 9 + cell] =
                            rotmats[joint * 9 + cell] - (cell % 4 == 0 ? 1.0 : 0.0);
                for (int s = 0; s < S; ++s) {
                    const int vertex = eyeball.subset()[s];
                    for (int f = 0; f < joints * 9; ++f) {
                        const double weight = feature_local[f];
                        if (weight == 0.0) continue;
                        const double* row = model->pose_corrective(f, vertex);
                        eye_vbind[s * 3 + 0] += weight * row[0];
                        eye_vbind[s * 3 + 1] += weight * row[1];
                        eye_vbind[s * 3 + 2] += weight * row[2];
                    }
                }
            }
            for (int s = 0; s < S; ++s) {
                double A_local[9] = {0.0};
                double b_local[3] = {0.0};
                for (int j = 0; j < joints; ++j) {
                    const double weight = eye_skin[s * joints + j];
                    if (weight == 0.0) continue;
                    const double* w = &scratch.world[j * 16];
                    for (int row = 0; row < 3; ++row)
                        for (int column = 0; column < 3; ++column)
                            A_local[row * 3 + column] += weight * w[row * 4 + column];
                    for (int row = 0; row < 3; ++row)
                        b_local[row] += weight * scratch.bind_offset[j * 3 + row];
                }
                for (int row = 0; row < 3; ++row)
                    eye_positions[s * 3 + row] =
                        A_local[row * 3 + 0] * eye_vbind[s * 3 + 0] +
                        A_local[row * 3 + 1] * eye_vbind[s * 3 + 1] +
                        A_local[row * 3 + 2] * eye_vbind[s * 3 + 2] + b_local[row];
                std::memcpy(&eye_A[s * 9], A_local, sizeof(A_local));
            }
            std::fill(eye_grad.begin(), eye_grad.end(), 0.0);
            eyeball.evaluate(eye_positions, &eye_grad);
            for (int s = 0; s < S; ++s) {
                const double* g = &eye_grad[s * 3];
                const double* a = &eye_A[s * 9];
                eye_h[s * 3 + 0] = a[0] * g[0] + a[3] * g[1] + a[6] * g[2];
                eye_h[s * 3 + 1] = a[1] * g[0] + a[4] * g[1] + a[7] * g[2];
                eye_h[s * 3 + 2] = a[2] * g[0] + a[5] * g[1] + a[8] * g[2];
                gradient_translation[0] += g[0];
                gradient_translation[1] += g[1];
                gradient_translation[2] += g[2];
                for (int j = 0; j < joints; ++j) {
                    const double weight = eye_skin[s * joints + j];
                    if (weight == 0.0) continue;
                    joint_point_gradient[j * 3 + 0] += weight * g[0];
                    joint_point_gradient[j * 3 + 1] += weight * g[1];
                    joint_point_gradient[j * 3 + 2] += weight * g[2];
                }
            }
            for (int e = 0; e < E; ++e) {
                const double* row = &eye_basis[static_cast<size_t>(e) * S * 3];
                double sum = 0.0;
                for (size_t index = 0; index < eye_h.size(); ++index)
                    sum += eye_h[index] * row[index];
                gradient_expression[e] += sum;
            }
            if (options.optimize_identity) {
                for (int i = 0; i < I; ++i) {
                    const double* row = &eye_id_basis[static_cast<size_t>(i) * S * 3];
                    double sum = 0.0;
                    for (size_t index = 0; index < eye_h.size(); ++index)
                        sum += eye_h[index] * row[index];
                    gradient_identity[i] += sum;
                }
            }
        }
        if (hull_on) {
            evaluate_subset(hull_buffers, *model, convex_hull.subset(), I, E, joints,
                            prep.correctives, identity, expression, rotmats, scratch,
                            options.optimize_identity,
                            [&](const std::vector<double>& positions,
                                std::vector<double>* grad) {
                                return convex_hull.evaluate(positions, grad);
                            },
                            gradient_translation, joint_point_gradient,
                            gradient_expression, gradient_identity);
        }
        if (options.optimize_identity) {
            for (int i = 0; i < I; ++i) {
                const double* row = &prep.id_basis[static_cast<size_t>(i) * L * 3];
                double sum = 0.0;
                for (size_t index = 0; index < hgrad.size(); ++index)
                    sum += hgrad[index] * row[index];
                gradient_identity[i] += sum;
            }
            std::vector<double> delta_joints(static_cast<size_t>(joints) * 3, 0.0);
            std::vector<double> delta_translation(static_cast<size_t>(joints) * 3, 0.0);
            for (int i = 0; i < I; ++i) {
                for (int j = 0; j < joints; ++j) {
                    const double* d = model->joint_identity_delta(i, j);
                    std::memcpy(&delta_joints[j * 3], d, 3 * sizeof(double));
                }
                std::memcpy(&delta_translation[0], &delta_joints[0], 3 * sizeof(double));
                for (int j = 1; j < joints; ++j) {
                    const int parent = prep.parents[j];
                    for (int row = 0; row < 3; ++row) {
                        double rotated = 0.0;
                        for (int column = 0; column < 3; ++column)
                            rotated += rotation_world[parent * 9 + row * 3 + column] *
                                       (delta_joints[j * 3 + column] -
                                        delta_joints[parent * 3 + column]);
                        delta_translation[j * 3 + row] =
                            delta_translation[parent * 3 + row] + rotated;
                    }
                }
                for (int j = 0; j < joints; ++j) {
                    for (int row = 0; row < 3; ++row) {
                        double rotated = 0.0;
                        for (int column = 0; column < 3; ++column)
                            rotated += rotation_world[j * 9 + row * 3 + column] *
                                       delta_joints[j * 3 + column];
                        gradient_identity[i] += joint_point_gradient[j * 3 + row] *
                                                (delta_translation[j * 3 + row] - rotated);
                    }
                }
                gradient_identity[i] +=
                    2.0 * options.identity_prior * identity_prior_weight[i] * identity[i] / I;
            }
        }
        // Analytic rotation gradients: chain through the world rotations, the
        // joint translation columns, the LBS pivots and the pose correctives.
        for (int j = 0; j < joints; ++j) {
            const int parent = prep.parents[j];
            if (parent < 0)
                std::memcpy(&d_offset[j * 3], &joints_bind[j * 3], 3 * sizeof(double));
            else
                for (int row = 0; row < 3; ++row)
                    d_offset[j * 3 + row] =
                        joints_bind[j * 3 + row] - joints_bind[parent * 3 + row];
        }
        for (int c = 0; c < joints; ++c) {
            for (int k = 0; k < 3; ++k) {
                // d R_c / d rot_c[k] by central differences on the 3x3 matrix.
                double plus_rot[3] = {rotations[c * 3 + 0], rotations[c * 3 + 1],
                                      rotations[c * 3 + 2]};
                double minus_rot[3] = {plus_rot[0], plus_rot[1], plus_rot[2]};
                plus_rot[k] += kPoseFiniteDifference;
                minus_rot[k] -= kPoseFiniteDifference;
                double matrix_plus[9], matrix_minus[9];
                rodrigues(plus_rot, matrix_plus);
                rodrigues(minus_rot, matrix_minus);
                double G[9];
                for (int cell = 0; cell < 9; ++cell)
                    G[cell] = (matrix_plus[cell] - matrix_minus[cell]) /
                              (2.0 * kPoseFiniteDifference);
                std::fill(d_rotation_world.begin(), d_rotation_world.end(), 0.0);
                for (int j = 0; j < joints; ++j) {
                    const int parent = prep.parents[j];
                    double* current = &d_rotation_world[j * 9];
                    if (parent < 0) {
                        if (j == c) std::memcpy(current, G, 9 * sizeof(double));
                    } else {
                        multiply3(&d_rotation_world[parent * 9], &rotmats[j * 9], current);
                        if (j == c) {
                            double extra[9];
                            multiply3(&rotation_world[parent * 9], G, extra);
                            for (int cell = 0; cell < 9; ++cell) current[cell] += extra[cell];
                        }
                    }
                }
                std::fill(d_translation_world.begin(), d_translation_world.end(), 0.0);
                for (int j = 1; j < joints; ++j) {
                    const int parent = prep.parents[j];
                    for (int row = 0; row < 3; ++row) {
                        double rotated = 0.0;
                        for (int column = 0; column < 3; ++column)
                            rotated += d_rotation_world[parent * 9 + row * 3 + column] *
                                       d_offset[j * 3 + column];
                        d_translation_world[j * 3 + row] =
                            d_translation_world[parent * 3 + row] + rotated;
                    }
                }
                for (int j = 0; j < joints; ++j) {
                    for (int row = 0; row < 3; ++row) {
                        double rotated = 0.0;
                        for (int column = 0; column < 3; ++column)
                            rotated += d_rotation_world[j * 9 + row * 3 + column] *
                                       joints_bind[j * 3 + column];
                        d_bind_offset[j * 3 + row] =
                            d_translation_world[j * 3 + row] - rotated;
                    }
                }
                double acc = 0.0;
                for (int l = 0; l < L; ++l) {
                    if (!active[l]) continue;
                    const double* g = &gradient_point[l * 3];
                    double dA[9] = {0.0};
                    double db[3] = {0.0};
                    for (int j = 0; j < joints; ++j) {
                        const double weight = prep.skin[l * joints + j];
                        if (weight == 0.0) continue;
                        const double* dR = &d_rotation_world[j * 9];
                        for (int cell = 0; cell < 9; ++cell) dA[cell] += weight * dR[cell];
                        for (int row = 0; row < 3; ++row)
                            db[row] += weight * d_bind_offset[j * 3 + row];
                    }
                    double dV[3] = {0.0, 0.0, 0.0};
                    if (prep.correctives) {
                        const int vertex = prep.verts[l];
                        for (int cell = 0; cell < 9; ++cell) {
                            const double weight = G[cell];
                            if (weight == 0.0) continue;
                            const double* row = model->pose_corrective(c * 9 + cell, vertex);
                            dV[0] += weight * row[0];
                            dV[1] += weight * row[1];
                            dV[2] += weight * row[2];
                        }
                    }
                    const double* vb = &vbind_storage[l * 3];
                    const double* a = &A[static_cast<size_t>(l) * 9];
                    for (int row = 0; row < 3; ++row) {
                        const double dP =
                            dA[row * 3 + 0] * vb[0] + dA[row * 3 + 1] * vb[1] +
                            dA[row * 3 + 2] * vb[2] +
                            a[row * 3 + 0] * dV[0] + a[row * 3 + 1] * dV[1] +
                            a[row * 3 + 2] * dV[2] + db[row];
                        acc += g[row] * dP;
                    }
                }
                if (sticky_on) {
                    const int S = sticky_count;
                    for (int s = 0; s < S; ++s) {
                        const double* g = &sticky_grad[s * 3];
                        if (g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0) continue;
                        double dA[9] = {0.0};
                        double db[3] = {0.0};
                        for (int j = 0; j < joints; ++j) {
                            const double weight = sticky_skin[s * joints + j];
                            if (weight == 0.0) continue;
                            const double* dR = &d_rotation_world[j * 9];
                            for (int cell = 0; cell < 9; ++cell)
                                dA[cell] += weight * dR[cell];
                            for (int row = 0; row < 3; ++row)
                                db[row] += weight * d_bind_offset[j * 3 + row];
                        }
                        double dV[3] = {0.0, 0.0, 0.0};
                        if (prep.correctives) {
                            const int vertex = sticky.subset()[s];
                            for (int cell = 0; cell < 9; ++cell) {
                                const double weight = G[cell];
                                if (weight == 0.0) continue;
                                const double* row =
                                    model->pose_corrective(c * 9 + cell, vertex);
                                dV[0] += weight * row[0];
                                dV[1] += weight * row[1];
                                dV[2] += weight * row[2];
                            }
                        }
                        const double* vb = &sticky_vbind[s * 3];
                        const double* a = &sticky_A[s * 9];
                        for (int row = 0; row < 3; ++row) {
                            const double dP =
                                dA[row * 3 + 0] * vb[0] + dA[row * 3 + 1] * vb[1] +
                                dA[row * 3 + 2] * vb[2] +
                                a[row * 3 + 0] * dV[0] + a[row * 3 + 1] * dV[1] +
                                a[row * 3 + 2] * dV[2] + db[row];
                            acc += g[row] * dP;
                        }
                    }
                }
                if (eyeball_on) {
                    const int S = eyeball_count;
                    for (int s = 0; s < S; ++s) {
                        const double* g = &eye_grad[s * 3];
                        if (g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0) continue;
                        double dA[9] = {0.0};
                        double db[3] = {0.0};
                        for (int j = 0; j < joints; ++j) {
                            const double weight = eye_skin[s * joints + j];
                            if (weight == 0.0) continue;
                            const double* dR = &d_rotation_world[j * 9];
                            for (int cell = 0; cell < 9; ++cell)
                                dA[cell] += weight * dR[cell];
                            for (int row = 0; row < 3; ++row)
                                db[row] += weight * d_bind_offset[j * 3 + row];
                        }
                        double dV[3] = {0.0, 0.0, 0.0};
                        if (prep.correctives) {
                            const int vertex = eyeball.subset()[s];
                            for (int cell = 0; cell < 9; ++cell) {
                                const double weight = G[cell];
                                if (weight == 0.0) continue;
                                const double* row =
                                    model->pose_corrective(c * 9 + cell, vertex);
                                dV[0] += weight * row[0];
                                dV[1] += weight * row[1];
                                dV[2] += weight * row[2];
                            }
                        }
                        const double* vb = &eye_vbind[s * 3];
                        const double* a = &eye_A[s * 9];
                        for (int row = 0; row < 3; ++row) {
                            const double dP =
                                dA[row * 3 + 0] * vb[0] + dA[row * 3 + 1] * vb[1] +
                                dA[row * 3 + 2] * vb[2] +
                                a[row * 3 + 0] * dV[0] + a[row * 3 + 1] * dV[1] +
                                a[row * 3 + 2] * dV[2] + db[row];
                            acc += g[row] * dP;
                        }
                    }
                }
                if (hull_on)
                    accumulate_subset_rotation(hull_buffers, convex_hull.subset(), *model, joints,
                                               prep.correctives, c, G, d_rotation_world,
                                               d_bind_offset, acc);
                // The pose prior regularises the head joint (index 1) only.
                if (c == 1) acc += 2.0 * options.pose_prior * rotations[3 + k] / 3.0;
                gradient_rotation[c * 3 + k] = acc;
            }
        }
        double gradient_focal_u = 0.0;
        if (focal_optimized) {
            // Relative parameter u = focal / focal_initial keeps the Adam step
            // scale comparable with the other parameters.
            const double h = std::max(1e-2, 1e-3 * focal_value);
            const double plus = total_loss(prep, *model, base_vertices, joints_bind,
                                           rotations, translation, focal_value + h, cx, cy,
                                           options.targets, landmark_weights, weight_sum,
                                           options, identity, expression, scratch);
            const double minus = total_loss(prep, *model, base_vertices, joints_bind,
                                            rotations, translation, focal_value - h, cx,
                                            cy, options.targets, landmark_weights,
                                            weight_sum, options, identity, expression,
                                            scratch);
            const double gradient_focal = (plus - minus) / (2.0 * h);
            gradient_focal_u = gradient_focal * focal_initial;
        }
        const double learning_rate = schedule(options, step);
        const int t = step + 1;
        const double bias1 = 1.0 - std::pow(kAdamBeta1, t);
        const double bias2 = 1.0 - std::pow(kAdamBeta2, t);
        const auto update = [&](double* parameter, const std::vector<double>& gradient,
                                std::vector<double>& m, std::vector<double>& v, int count) {
            for (int i = 0; i < count; ++i) {
                const double g = gradient[i];
                m[i] = kAdamBeta1 * m[i] + (1.0 - kAdamBeta1) * g;
                v[i] = kAdamBeta2 * v[i] + (1.0 - kAdamBeta2) * g * g;
                const double mhat = m[i] / bias1;
                const double vhat = v[i] / bias2;
                parameter[i] -= learning_rate * mhat / (std::sqrt(vhat) + kAdamEpsilon);
            }
        };
        update(expression, gradient_expression, m_expression, v_expression, E);
        update(rotations, gradient_rotation, m_rotation, v_rotation, joints * 3);
        update(translation, gradient_translation, m_translation, v_translation, 3);
        if (options.optimize_identity)
            update(identity, gradient_identity, m_identity, v_identity, I);
        if (focal_optimized) {
            std::vector<double> u = {focal_value / focal_initial};
            const std::vector<double> gradient = {gradient_focal_u};
            update(u.data(), gradient, m_focal, v_focal, 1);
            focal_value = focal_initial * u[0];
        }
    }
    if (focal != nullptr) *focal = focal_value;
    return true;
}

namespace {

struct TemporalWork {
    Scratch scratch;
    SubsetBuffers sticky_b, eye_b, hull_b;
    std::vector<double> base_vertices, joints_bind, A, b, gradient_point, hgrad,
        vbind_storage, rotation_world, rotmats, d_rotation_world, d_translation_world,
        d_bind_offset, d_offset, joint_point_gradient;
    std::vector<double> grad_expression, grad_identity, grad_rotation, grad_translation;
};

TemporalWork make_temporal_work(const SubsetBuffers& sticky, const SubsetBuffers& eye,
                                const SubsetBuffers& hull) {
    TemporalWork w;
    w.sticky_b = sticky;
    w.eye_b = eye;
    w.hull_b = hull;
    return w;
}

struct FrameLossConfig {
    const Model* model = nullptr;
    double landmark_weight = 2.0;
    double expression_prior = 5e-2;
    double pose_prior = 1e-1;
};

// One frame's gradient of the single-image loss (landmark reprojection +
// priors + anatomical terms) with respect to expression, rotations and
// translation; with `with_identity` it also computes the identity gradient
// (for the joint calibration stage).
void frame_gradient(const FrameLossConfig& config, const Prepared& prep,
                    const StickyLips& sticky, bool sticky_on, const EyeballCollision& eyeball,
                    bool eyeball_on, const ConvexHullIntersection& hull, bool hull_on,
                    const float* targets, const std::vector<double>& landmark_weights,
                    double weight_sum, const double* identity, const double* expression,
                    const double* rotations, const double* translation, double focal,
                    double cx, double cy, bool with_identity, TemporalWork& w,
                    double* out_loss = nullptr) {
    const Model& model = *config.model;
    const int L = prep.landmarks, E = prep.expressions, I = prep.identities,
              joints = prep.joints;
    w.grad_expression.assign(static_cast<size_t>(E), 0.0);
    w.grad_identity.assign(static_cast<size_t>(I), 0.0);
    w.grad_rotation.assign(static_cast<size_t>(joints) * 3, 0.0);
    w.grad_translation.assign(3, 0.0);
    w.base_vertices.resize(static_cast<size_t>(L) * 3);
    std::memcpy(w.base_vertices.data(), prep.base.data(),
                w.base_vertices.size() * sizeof(double));
    for (int i = 0; i < I; ++i) {
        const double coefficient = identity[i];
        if (coefficient == 0.0) continue;
        const double* row = &prep.id_basis[static_cast<size_t>(i) * L * 3];
        for (size_t index = 0; index < w.base_vertices.size(); ++index)
            w.base_vertices[index] += coefficient * row[index];
    }
    for (int e = 0; e < E; ++e) {
        const double coefficient = expression[e];
        if (coefficient == 0.0) continue;
        const double* row = &prep.basis[static_cast<size_t>(e) * L * 3];
        for (size_t index = 0; index < w.base_vertices.size(); ++index)
            w.base_vertices[index] += coefficient * row[index];
    }
    w.joints_bind.resize(static_cast<size_t>(joints) * 3);
    for (int j = 0; j < joints; ++j) {
        double value[3] = {prep.template_joints[j * 3], prep.template_joints[j * 3 + 1],
                           prep.template_joints[j * 3 + 2]};
        for (int i = 0; i < I; ++i) {
            const double coefficient = identity[i];
            if (coefficient == 0.0) continue;
            const double* d = model.joint_identity_delta(i, j);
            value[0] += coefficient * d[0];
            value[1] += coefficient * d[1];
            value[2] += coefficient * d[2];
        }
        std::memcpy(&w.joints_bind[j * 3], value, sizeof(value));
    }
    const double landmark_loss =
        evaluate(prep, model, w.base_vertices, w.joints_bind, rotations, translation, focal,
                 cx, cy, targets, landmark_weights, weight_sum, config.landmark_weight,
                 w.scratch, &w.A, &w.b, &w.gradient_point, &w.vbind_storage);
    w.hgrad.resize(static_cast<size_t>(L) * 3);
    for (int l = 0; l < L; ++l) {
        const double* g = &w.gradient_point[static_cast<size_t>(l) * 3];
        const double* a = &w.A[static_cast<size_t>(l) * 9];
        w.hgrad[l * 3 + 0] = a[0] * g[0] + a[3] * g[1] + a[6] * g[2];
        w.hgrad[l * 3 + 1] = a[1] * g[0] + a[4] * g[1] + a[7] * g[2];
        w.hgrad[l * 3 + 2] = a[2] * g[0] + a[5] * g[1] + a[8] * g[2];
    }
    for (int e = 0; e < E; ++e) {
        const double* row = &prep.basis[static_cast<size_t>(e) * L * 3];
        double sum = 0.0;
        for (size_t index = 0; index < w.hgrad.size(); ++index)
            sum += w.hgrad[index] * row[index];
        w.grad_expression[e] = sum + 2.0 * config.expression_prior * expression[e] / E;
    }
    w.joint_point_gradient.assign(static_cast<size_t>(joints) * 3, 0.0);
    for (int l = 0; l < L; ++l) {
        const double g0 = w.gradient_point[static_cast<size_t>(l) * 3 + 0];
        const double g1 = w.gradient_point[static_cast<size_t>(l) * 3 + 1];
        const double g2 = w.gradient_point[static_cast<size_t>(l) * 3 + 2];
        w.grad_translation[0] += g0;
        w.grad_translation[1] += g1;
        w.grad_translation[2] += g2;
        for (int j = 0; j < joints; ++j) {
            const double weight = prep.skin[static_cast<size_t>(l) * joints + j];
            if (weight == 0.0) continue;
            w.joint_point_gradient[j * 3 + 0] += weight * g0;
            w.joint_point_gradient[j * 3 + 1] += weight * g1;
            w.joint_point_gradient[j * 3 + 2] += weight * g2;
        }
    }
    w.rotmats.resize(static_cast<size_t>(joints) * 9);
    w.rotation_world.resize(static_cast<size_t>(joints) * 9);
    for (int j = 0; j < joints; ++j) rodrigues(rotations + j * 3, &w.rotmats[j * 9]);
    for (int j = 0; j < joints; ++j) {
        const int parent = prep.parents[j];
        if (parent < 0)
            std::memcpy(&w.rotation_world[j * 9], &w.rotmats[j * 9], 9 * sizeof(double));
        else
            multiply3(&w.rotation_world[parent * 9], &w.rotmats[j * 9],
                      &w.rotation_world[j * 9]);
    }
    const bool correctives = prep.correctives;
    double anatomy_loss = 0.0;
    if (sticky_on)
        anatomy_loss += evaluate_subset(
                        w.sticky_b, model, sticky.subset(), I, E, joints, correctives, identity,
                        expression, w.rotmats, w.scratch, with_identity,
                        [&](const std::vector<double>& positions, std::vector<double>* grad) {
                            return sticky.evaluate(positions, 1e-3, 0.0015, grad);
                        },
                        w.grad_translation, w.joint_point_gradient, w.grad_expression,
                        w.grad_identity);
    if (eyeball_on)
        anatomy_loss += evaluate_subset(
                        w.eye_b, model, eyeball.subset(), I, E, joints, correctives, identity,
                        expression, w.rotmats, w.scratch, with_identity,
                        [&](const std::vector<double>& positions, std::vector<double>* grad) {
                            return eyeball.evaluate(positions, grad);
                        },
                        w.grad_translation, w.joint_point_gradient, w.grad_expression,
                        w.grad_identity);
    if (hull_on)
        anatomy_loss += evaluate_subset(
                        w.hull_b, model, hull.subset(), I, E, joints, correctives, identity,
                        expression, w.rotmats, w.scratch, with_identity,
                        [&](const std::vector<double>& positions, std::vector<double>* grad) {
                            return hull.evaluate(positions, grad);
                        },
                        w.grad_translation, w.joint_point_gradient, w.grad_expression,
                        w.grad_identity);
    w.d_rotation_world.assign(static_cast<size_t>(joints) * 9, 0.0);
    w.d_translation_world.assign(static_cast<size_t>(joints) * 3, 0.0);
    w.d_bind_offset.assign(static_cast<size_t>(joints) * 3, 0.0);
    w.d_offset.assign(static_cast<size_t>(joints) * 3, 0.0);
    for (int j = 0; j < joints; ++j) {
        const int parent = prep.parents[j];
        if (parent < 0)
            std::memcpy(&w.d_offset[j * 3], &w.joints_bind[j * 3], 3 * sizeof(double));
        else
            for (int row = 0; row < 3; ++row)
                w.d_offset[j * 3 + row] =
                    w.joints_bind[j * 3 + row] - w.joints_bind[parent * 3 + row];
    }
    for (int c = 0; c < joints; ++c) {
        for (int k = 0; k < 3; ++k) {
            double plus_rot[3] = {rotations[c * 3 + 0], rotations[c * 3 + 1],
                                  rotations[c * 3 + 2]};
            double minus_rot[3] = {plus_rot[0], plus_rot[1], plus_rot[2]};
            plus_rot[k] += kPoseFiniteDifference;
            minus_rot[k] -= kPoseFiniteDifference;
            double matrix_plus[9], matrix_minus[9];
            rodrigues(plus_rot, matrix_plus);
            rodrigues(minus_rot, matrix_minus);
            double G[9];
            for (int cell = 0; cell < 9; ++cell)
                G[cell] = (matrix_plus[cell] - matrix_minus[cell]) /
                          (2.0 * kPoseFiniteDifference);
            std::fill(w.d_rotation_world.begin(), w.d_rotation_world.end(), 0.0);
            for (int j = 0; j < joints; ++j) {
                const int parent = prep.parents[j];
                double* current = &w.d_rotation_world[j * 9];
                if (parent < 0) {
                    if (j == c) std::memcpy(current, G, 9 * sizeof(double));
                } else {
                    multiply3(&w.d_rotation_world[parent * 9], &w.rotmats[j * 9], current);
                    if (j == c) {
                        double extra[9];
                        multiply3(&w.rotation_world[parent * 9], G, extra);
                        for (int cell = 0; cell < 9; ++cell) current[cell] += extra[cell];
                    }
                }
            }
            std::fill(w.d_translation_world.begin(), w.d_translation_world.end(), 0.0);
            for (int j = 1; j < joints; ++j) {
                const int parent = prep.parents[j];
                for (int row = 0; row < 3; ++row) {
                    double rotated = 0.0;
                    for (int column = 0; column < 3; ++column)
                        rotated += w.d_rotation_world[parent * 9 + row * 3 + column] *
                                   w.d_offset[j * 3 + column];
                    w.d_translation_world[j * 3 + row] =
                        w.d_translation_world[parent * 3 + row] + rotated;
                }
            }
            for (int j = 0; j < joints; ++j) {
                for (int row = 0; row < 3; ++row) {
                    double rotated = 0.0;
                    for (int column = 0; column < 3; ++column)
                        rotated += w.d_rotation_world[j * 9 + row * 3 + column] *
                                   w.joints_bind[j * 3 + column];
                    w.d_bind_offset[j * 3 + row] =
                        w.d_translation_world[j * 3 + row] - rotated;
                }
            }
            double acc = 0.0;
            for (int l = 0; l < L; ++l) {
                const double* g = &w.gradient_point[static_cast<size_t>(l) * 3];
                if (g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0) continue;
                double dA[9] = {0.0};
                double db[3] = {0.0};
                for (int j = 0; j < joints; ++j) {
                    const double weight = prep.skin[static_cast<size_t>(l) * joints + j];
                    if (weight == 0.0) continue;
                    const double* dR = &w.d_rotation_world[j * 9];
                    for (int cell = 0; cell < 9; ++cell) dA[cell] += weight * dR[cell];
                    for (int row = 0; row < 3; ++row)
                        db[row] += weight * w.d_bind_offset[j * 3 + row];
                }
                double dV[3] = {0.0, 0.0, 0.0};
                if (correctives) {
                    const int vertex = prep.verts[l];
                    for (int cell = 0; cell < 9; ++cell) {
                        const double weight = G[cell];
                        if (weight == 0.0) continue;
                        const double* row = model.pose_corrective(c * 9 + cell, vertex);
                        dV[0] += weight * row[0];
                        dV[1] += weight * row[1];
                        dV[2] += weight * row[2];
                    }
                }
                const double* vb = &w.vbind_storage[static_cast<size_t>(l) * 3];
                const double* a = &w.A[static_cast<size_t>(l) * 9];
                for (int row = 0; row < 3; ++row) {
                    const double dP = dA[row * 3 + 0] * vb[0] + dA[row * 3 + 1] * vb[1] +
                                      dA[row * 3 + 2] * vb[2] + a[row * 3 + 0] * dV[0] +
                                      a[row * 3 + 1] * dV[1] + a[row * 3 + 2] * dV[2] +
                                      db[row];
                    acc += g[row] * dP;
                }
            }
            if (sticky_on)
                accumulate_subset_rotation(w.sticky_b, sticky.subset(), model, joints,
                                           correctives, c, G, w.d_rotation_world,
                                           w.d_bind_offset, acc);
            if (eyeball_on)
                accumulate_subset_rotation(w.eye_b, eyeball.subset(), model, joints,
                                           correctives, c, G, w.d_rotation_world,
                                           w.d_bind_offset, acc);
            if (hull_on)
                accumulate_subset_rotation(w.hull_b, hull.subset(), model, joints, correctives,
                                           c, G, w.d_rotation_world, w.d_bind_offset, acc);
            if (c == 1) acc += 2.0 * config.pose_prior * rotations[3 + k] / 3.0;
            w.grad_rotation[c * 3 + k] = acc;
        }
    }
    if (with_identity) {
        for (int i = 0; i < I; ++i) {
            const double* row = &prep.id_basis[static_cast<size_t>(i) * L * 3];
            double sum = 0.0;
            for (size_t index = 0; index < w.hgrad.size(); ++index)
                sum += w.hgrad[index] * row[index];
            w.grad_identity[static_cast<size_t>(i)] += sum;
        }
        std::vector<double> delta_joints(static_cast<size_t>(joints) * 3, 0.0);
        std::vector<double> delta_translation(static_cast<size_t>(joints) * 3, 0.0);
        for (int i = 0; i < I; ++i) {
            for (int j = 0; j < joints; ++j) {
                const double* d = model.joint_identity_delta(i, j);
                std::memcpy(&delta_joints[static_cast<size_t>(j) * 3], d, 3 * sizeof(double));
            }
            std::memcpy(&delta_translation[0], &delta_joints[0], 3 * sizeof(double));
            for (int j = 1; j < joints; ++j) {
                const int parent = prep.parents[j];
                for (int row = 0; row < 3; ++row) {
                    double rotated = 0.0;
                    for (int column = 0; column < 3; ++column)
                        rotated += w.rotation_world[static_cast<size_t>(parent) * 9 + row * 3 +
                                                    column] *
                                   (delta_joints[static_cast<size_t>(j) * 3 + column] -
                                    delta_joints[static_cast<size_t>(parent) * 3 + column]);
                    delta_translation[static_cast<size_t>(j) * 3 + row] =
                        delta_translation[static_cast<size_t>(parent) * 3 + row] + rotated;
                }
            }
            for (int j = 0; j < joints; ++j) {
                for (int row = 0; row < 3; ++row) {
                    double rotated = 0.0;
                    for (int column = 0; column < 3; ++column)
                        rotated += w.rotation_world[static_cast<size_t>(j) * 9 + row * 3 +
                                                    column] *
                                   delta_joints[static_cast<size_t>(j) * 3 + column];
                    w.grad_identity[static_cast<size_t>(i)] +=
                        w.joint_point_gradient[static_cast<size_t>(j) * 3 + row] *
                        (delta_translation[static_cast<size_t>(j) * 3 + row] - rotated);
                }
            }
        }
    }
    if (out_loss != nullptr) {
        double prior = 0.0;
        for (int e = 0; e < E; ++e) prior += expression[e] * expression[e];
        prior = config.expression_prior * prior / E;
        if (joints > 1) {
            double head = 0.0;
            for (int k = 0; k < 3; ++k) head += rotations[3 + k] * rotations[3 + k];
            prior += config.pose_prior * head / 3.0;
        }
        *out_loss = landmark_loss + anatomy_loss + prior;
    }
}

}  // namespace

bool refine_temporal(const TemporalOptions& options, std::string& error) {
    const Model* model = options.model;
    if (model == nullptr || options.frames <= 0 || options.steps_per_chunk <= 0 ||
        options.count <= 0) {
        error = "refine_temporal needs a model, frames, landmarks and steps";
        return false;
    }
    if (static_cast<int>(options.landmark_indices.size()) != options.count) {
        error = "landmark index count does not match the target count";
        return false;
    }
    if (options.targets == nullptr || options.identity == nullptr ||
        options.expression == nullptr || options.rotations == nullptr ||
        options.translation == nullptr) {
        error = "refine_temporal needs targets, identity and the frame parameter arrays";
        return false;
    }
    if (options.expression_gram == nullptr || options.expression_components <= 0) {
        error = "refine_temporal needs the expression Gram matrix";
        return false;
    }
    if (options.chunk_size <= 0 || options.overlap < 0 || options.overlap >= options.chunk_size) {
        error = "invalid chunk layout";
        return false;
    }
    const int frames = options.frames;
    const int I = model->identity_dim(), E = model->expression_dim(), joints = model->joints();
    const int vertices = model->vertices();
    const int L = options.count;
    Prepared prep;
    prep.landmarks = L;
    prep.expressions = E;
    prep.identities = I;
    prep.joints = joints;
    prep.verts.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const int vertex = options.landmark_indices[l];
        if (vertex < 0 || vertex >= vertices) {
            error = "landmark vertex index out of range";
            return false;
        }
        prep.verts[l] = vertex;
    }
    prep.base.assign(static_cast<size_t>(L) * 3, 0.0);
    prep.id_basis.assign(static_cast<size_t>(I) * L * 3, 0.0);
    prep.basis.assign(static_cast<size_t>(E) * L * 3, 0.0);
    for (int l = 0; l < L; ++l) {
        const int vertex = prep.verts[l];
        const double* t = model->template_vertex(vertex);
        prep.base[l * 3 + 0] = t[0];
        prep.base[l * 3 + 1] = t[1];
        prep.base[l * 3 + 2] = t[2];
        for (int i = 0; i < I; ++i) {
            const double* d = model->identity_delta(i, vertex);
            double* out = &prep.id_basis[(static_cast<size_t>(i) * L + l) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
        for (int e = 0; e < E; ++e) {
            const double* d = model->expression_delta(e, vertex);
            double* out = &prep.basis[(static_cast<size_t>(e) * L + l) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
    }
    prep.skin.assign(static_cast<size_t>(L) * joints, 0.0);
    for (int l = 0; l < L; ++l)
        for (int j = 0; j < joints; ++j)
            prep.skin[l * joints + j] = model->skin_weight(j, prep.verts[l]);
    prep.parents.resize(static_cast<size_t>(joints));
    for (int j = 0; j < joints; ++j) prep.parents[j] = model->joint_parent(j);
    prep.template_joints.assign(static_cast<size_t>(joints) * 3, 0.0);
    for (int j = 0; j < joints; ++j) {
        const double* t = model->template_joint(j);
        prep.template_joints[j * 3 + 0] = t[0];
        prep.template_joints[j * 3 + 1] = t[1];
        prep.template_joints[j * 3 + 2] = t[2];
    }
    prep.correctives = model->has_pose_correctives();
    std::vector<std::vector<double>> frame_weights(static_cast<size_t>(frames));
    std::vector<double> weight_sum(static_cast<size_t>(frames), 0.0);
    for (int f = 0; f < frames; ++f) {
        frame_weights[static_cast<size_t>(f)].assign(static_cast<size_t>(L), 0.0);
        for (int l = 0; l < L; ++l) {
            const float tx = options.targets[(static_cast<size_t>(f) * L + l) * 2 + 0];
            const float ty = options.targets[(static_cast<size_t>(f) * L + l) * 2 + 1];
            const bool in_frame = std::isfinite(tx) && std::isfinite(ty) && tx >= 0.0f &&
                                  tx < static_cast<float>(options.image_width) && ty >= 0.0f &&
                                  ty < static_cast<float>(options.image_height);
            double weight =
                options.weights != nullptr
                    ? static_cast<double>(options.weights[static_cast<size_t>(f) * L + l])
                    : 1.0;
            if (!in_frame || !std::isfinite(weight) || weight <= 0.0) weight = 0.0;
            frame_weights[static_cast<size_t>(f)][static_cast<size_t>(l)] = weight;
            weight_sum[static_cast<size_t>(f)] += weight;
        }
    }
    const double default_focal =
        static_cast<double>(std::max(options.image_width, options.image_height));
    const double focal = options.focal > 0.0 ? options.focal : default_focal;
    const double cx = options.image_width * 0.5, cy = options.image_height * 0.5;

    StickyLips sticky;
    const bool sticky_on = options.anatomical && sticky.load(*model);
    EyeballCollision eyeball;
    const bool eyeball_on = options.anatomical && !options.vertex_groups_dir.empty() &&
                            eyeball.load(*model, options.vertex_groups_dir);
    ConvexHullIntersection hull;
    const bool hull_on = options.anatomical && !options.vertex_groups_dir.empty() &&
                         hull.load(*model, options.vertex_groups_dir);
    SubsetBuffers sticky_geom, eye_geom, hull_geom;
    if (sticky_on) sticky_geom = make_subset(*model, sticky.subset(), I, E, joints);
    if (eyeball_on) eye_geom = make_subset(*model, eyeball.subset(), I, E, joints);
    if (hull_on) hull_geom = make_subset(*model, hull.subset(), I, E, joints);
    std::vector<double> joint_weights(static_cast<size_t>(joints), 10.0);
    {
        const std::vector<std::string>& names = model->joint_names();
        for (int j = 0; j < joints && j < static_cast<int>(names.size()); ++j) {
            std::string lower = names[static_cast<size_t>(j)];
            for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (lower.find("eye") != std::string::npos)
                joint_weights[static_cast<size_t>(j)] = 0.1;
            else if (lower.find("jaw") != std::string::npos)
                joint_weights[static_cast<size_t>(j)] = 1.0;
            else
                joint_weights[static_cast<size_t>(j)] = 10.0;
        }
    }
    int thread_count = options.threads > 0
                           ? options.threads
                           : static_cast<int>(std::thread::hardware_concurrency());
    if (thread_count < 1) thread_count = 1;
    if (thread_count > 16) thread_count = 16;
    std::vector<TemporalWork> works;
    works.reserve(static_cast<size_t>(thread_count));
    for (int t = 0; t < thread_count; ++t)
        works.push_back(make_temporal_work(sticky_geom, eye_geom, hull_geom));

    struct Chunk {
        std::vector<int> frames;
        std::vector<uint8_t> trainable;
    };
    std::vector<Chunk> chunks;
    {
        const auto valid_at = [&](int f) {
            return options.valid == nullptr || options.valid[f] != 0;
        };
        const int stride = options.chunk_size - options.overlap;
        int f = 0;
        while (f < frames) {
            if (!valid_at(f)) {
                ++f;
                continue;
            }
            const int begin = f;
            while (f < frames && valid_at(f)) ++f;
            const int n = f - begin;
            for (int start = 0; start < std::max(n - options.overlap, 1); start += stride) {
                Chunk chunk;
                if (n >= options.chunk_size && start + options.chunk_size >= n) {
                    const int chunk_start = std::max(0, n - options.chunk_size);
                    for (int i = 0; i < options.chunk_size; ++i)
                        chunk.frames.push_back(begin + chunk_start + i);
                    for (int i = 0; i < options.chunk_size; ++i) {
                        const bool trainable =
                            !(start > 0 && options.overlap > 0) ||
                            (chunk_start + i) >= start + options.overlap;
                        chunk.trainable.push_back(trainable ? 1 : 0);
                    }
                    chunks.push_back(chunk);
                    break;
                }
                if (n < options.chunk_size) {
                    for (int i = 0; i < n; ++i) {
                        chunk.frames.push_back(begin + i);
                        chunk.trainable.push_back(1);
                    }
                    chunks.push_back(chunk);
                    break;
                }
                for (int i = 0; i < options.chunk_size; ++i)
                    chunk.frames.push_back(begin + start + i);
                for (int i = 0; i < options.chunk_size; ++i) {
                    const bool trainable =
                        !(start > 0 && options.overlap > 0) ||
                        (start + i) >= start + options.overlap;
                    chunk.trainable.push_back(trainable ? 1 : 0);
                }
                chunks.push_back(chunk);
            }
        }
    }
    const int R = joints * 3;
    const double components = static_cast<double>(options.expression_components);
    const int gram_dim = E;
    int chunk_index = 0;
    for (const Chunk& chunk : chunks) {
        const int m = static_cast<int>(chunk.frames.size());
        std::vector<double> expr(static_cast<size_t>(m) * E);
        std::vector<double> rot(static_cast<size_t>(m) * R);
        std::vector<double> trans(static_cast<size_t>(m) * 3);
        for (int j = 0; j < m; ++j) {
            const int f = chunk.frames[j];
            std::memcpy(&expr[static_cast<size_t>(j) * E],
                        options.expression + static_cast<size_t>(f) * E, E * sizeof(double));
            std::memcpy(&rot[static_cast<size_t>(j) * R],
                        options.rotations + static_cast<size_t>(f) * R, R * sizeof(double));
            std::memcpy(&trans[static_cast<size_t>(j) * 3],
                        options.translation + static_cast<size_t>(f) * 3, 3 * sizeof(double));
        }
        if (chunk_index == 0 && options.reported_temporal_terms != nullptr) {
            double terms[4] = {0.0, 0.0, 0.0, 0.0};
            if (m > 1) {
                const double D1 = static_cast<double>(m - 1);
                if (options.translation_temporal_weight > 0.0) {
                    double sum = 0.0;
                    for (int t = 0; t + 1 < m; ++t)
                        for (int k = 0; k < 3; ++k) {
                            const double delta = trans[static_cast<size_t>(t + 1) * 3 + k] -
                                                 trans[static_cast<size_t>(t) * 3 + k];
                            sum += delta * delta;
                        }
                    terms[1] = options.translation_temporal_weight * sum / (D1 * 3.0);
                }
                if (options.pose_temporal_weight > 0.0) {
                    std::vector<double> mats(static_cast<size_t>(m) * joints * 9);
                    for (int j = 0; j < m; ++j)
                        for (int joint = 0; joint < joints; ++joint)
                            rodrigues(&rot[(static_cast<size_t>(j) * joints + joint) * 3],
                                      &mats[(static_cast<size_t>(j) * joints + joint) * 9]);
                    double sum = 0.0;
                    for (int t = 0; t + 1 < m; ++t)
                        for (int joint = 0; joint < joints; ++joint) {
                            const double* a =
                                &mats[(static_cast<size_t>(t) * joints + joint) * 9];
                            const double* b =
                                &mats[(static_cast<size_t>(t + 1) * joints + joint) * 9];
                            double cell_sum = 0.0;
                            for (int cell = 0; cell < 9; ++cell) {
                                const double delta = b[cell] - a[cell];
                                cell_sum += delta * delta;
                            }
                            sum += joint_weights[static_cast<size_t>(joint)] * cell_sum / 9.0;
                        }
                    terms[0] = options.pose_temporal_weight * sum / (D1 * joints);
                }
                if (options.vertex_temporal_weight > 0.0) {
                    double sum = 0.0;
                    for (int t = 0; t + 1 < m; ++t) {
                        for (int row = 0; row < gram_dim; ++row) {
                            const double* gram_row =
                                options.expression_gram + static_cast<size_t>(row) * gram_dim;
                            double delta_row = 0.0;
                            for (int col = 0; col < E; ++col)
                                delta_row += gram_row[col] *
                                             (expr[static_cast<size_t>(t + 1) * E + col] -
                                              expr[static_cast<size_t>(t) * E + col]);
                            sum += delta_row *
                                   (expr[static_cast<size_t>(t + 1) * E + row] -
                                    expr[static_cast<size_t>(t) * E + row]);
                        }
                    }
                    terms[2] = options.vertex_temporal_weight * sum / (D1 * components);
                    if (m > 2) {
                        const double D2 = static_cast<double>(m - 2);
                        double sum2 = 0.0;
                        for (int t = 0; t + 2 < m; ++t) {
                            for (int row = 0; row < gram_dim; ++row) {
                                const double* gram_row =
                                    options.expression_gram + static_cast<size_t>(row) * gram_dim;
                                double delta_row = 0.0;
                                for (int col = 0; col < E; ++col)
                                    delta_row +=
                                        gram_row[col] *
                                        (expr[static_cast<size_t>(t + 2) * E + col] -
                                         2.0 * expr[static_cast<size_t>(t + 1) * E + col] +
                                         expr[static_cast<size_t>(t) * E + col]);
                                sum2 += delta_row *
                                        (expr[static_cast<size_t>(t + 2) * E + row] -
                                         2.0 * expr[static_cast<size_t>(t + 1) * E + row] +
                                         expr[static_cast<size_t>(t) * E + row]);
                            }
                        }
                        terms[3] = options.vertex_temporal_weight * sum2 / (D2 * components);
                    }
                }
            }
            for (int k = 0; k < 4; ++k) options.reported_temporal_terms[k] = terms[k];
        }
        ++chunk_index;
        std::vector<double> grad_expr(expr.size(), 0.0), grad_rot(rot.size(), 0.0),
            grad_trans(trans.size(), 0.0);
        std::vector<double> m_expr(expr.size(), 0.0), v_expr(expr.size(), 0.0),
            m_rot(rot.size(), 0.0), v_rot(rot.size(), 0.0), m_trans(trans.size(), 0.0),
            v_trans(trans.size(), 0.0);
        std::vector<int> tasks;
        for (int j = 0; j < m; ++j)
            if (chunk.trainable[j]) tasks.push_back(j);
        if (tasks.empty()) continue;
        std::vector<double> matrices(static_cast<size_t>(m) * joints * 9);
        std::vector<double> grad_matrices(static_cast<size_t>(m) * joints * 9);
        std::vector<double> u(static_cast<size_t>(E));
        for (int step = 0; step < options.steps_per_chunk; ++step) {
            std::fill(grad_expr.begin(), grad_expr.end(), 0.0);
            std::fill(grad_rot.begin(), grad_rot.end(), 0.0);
            std::fill(grad_trans.begin(), grad_trans.end(), 0.0);
            const auto run_frames = [&](int thread_index) {
                TemporalWork& w = works[static_cast<size_t>(thread_index)];
                for (size_t t = static_cast<size_t>(thread_index); t < tasks.size();
                     t += static_cast<size_t>(thread_count)) {
                    const int j = tasks[t];
                    const int f = chunk.frames[j];
                    const FrameLossConfig config{options.model, options.landmark_weight,
                                                 options.expression_prior, options.pose_prior};
                    frame_gradient(config, prep, sticky, sticky_on, eyeball, eyeball_on, hull,
                                   hull_on,
                                   options.targets + static_cast<size_t>(f) * L * 2,
                                   frame_weights[static_cast<size_t>(f)],
                                   weight_sum[static_cast<size_t>(f)], options.identity,
                                   &expr[static_cast<size_t>(j) * E],
                                   &rot[static_cast<size_t>(j) * R],
                                   &trans[static_cast<size_t>(j) * 3], focal, cx, cy, false, w);
                    std::memcpy(&grad_expr[static_cast<size_t>(j) * E],
                                w.grad_expression.data(), E * sizeof(double));
                    std::memcpy(&grad_rot[static_cast<size_t>(j) * R],
                                w.grad_rotation.data(), R * sizeof(double));
                    std::memcpy(&grad_trans[static_cast<size_t>(j) * 3],
                                w.grad_translation.data(), 3 * sizeof(double));
                }
            };
            if (thread_count > 1 && tasks.size() > 1) {
                std::vector<std::thread> pool;
                pool.reserve(static_cast<size_t>(thread_count));
                for (int t = 0; t < thread_count; ++t) pool.emplace_back(run_frames, t);
                for (std::thread& worker : pool) worker.join();
            } else {
                run_frames(0);
            }
            // The reference loss is a mean over the chunk's frames for the per-frame
            // terms plus the temporal terms (means over time). Our per-frame gradients
            // are summed, so the temporal terms take the factor m to keep the same
            // relative weight as in the reference.
            const double batch_scale = static_cast<double>(m);
            if (m > 1 && options.translation_temporal_weight > 0.0) {
                const double D1 = static_cast<double>(m - 1);
                const double c =
                    batch_scale * 2.0 * options.translation_temporal_weight / (D1 * 3.0);
                for (int t = 0; t + 1 < m; ++t)
                    for (int k = 0; k < 3; ++k) {
                        const double delta =
                            trans[static_cast<size_t>(t + 1) * 3 + k] - trans[static_cast<size_t>(t) * 3 + k];
                        grad_trans[static_cast<size_t>(t) * 3 + k] -= c * delta;
                        grad_trans[static_cast<size_t>(t + 1) * 3 + k] += c * delta;
                    }
            }
            if (m > 1 && options.pose_temporal_weight > 0.0) {
                for (int j = 0; j < m; ++j)
                    for (int joint = 0; joint < joints; ++joint)
                        rodrigues(&rot[(static_cast<size_t>(j) * joints + joint) * 3],
                                  &matrices[(static_cast<size_t>(j) * joints + joint) * 9]);
                std::fill(grad_matrices.begin(), grad_matrices.end(), 0.0);
                const double D1 = static_cast<double>(m - 1);
                const double base = batch_scale * 2.0 * options.pose_temporal_weight /
                                    (D1 * joints * 9.0);
                for (int t = 0; t + 1 < m; ++t)
                    for (int joint = 0; joint < joints; ++joint) {
                        const double* a =
                            &matrices[(static_cast<size_t>(t) * joints + joint) * 9];
                        const double* b =
                            &matrices[(static_cast<size_t>(t + 1) * joints + joint) * 9];
                        const double c = base * joint_weights[static_cast<size_t>(joint)];
                        for (int cell = 0; cell < 9; ++cell) {
                            const double delta = b[cell] - a[cell];
                            grad_matrices[(static_cast<size_t>(t) * joints + joint) * 9 + cell] -=
                                c * delta;
                            grad_matrices[(static_cast<size_t>(t + 1) * joints + joint) * 9 +
                                          cell] += c * delta;
                        }
                    }
                for (int j = 0; j < m; ++j)
                    for (int joint = 0; joint < joints; ++joint) {
                        const double* gm =
                            &grad_matrices[(static_cast<size_t>(j) * joints + joint) * 9];
                        bool any = false;
                        for (int cell = 0; cell < 9; ++cell)
                            if (gm[cell] != 0.0) any = true;
                        if (!any) continue;
                        for (int k = 0; k < 3; ++k) {
                            double plus_rot[3] = {rot[(static_cast<size_t>(j) * joints + joint) * 3 + 0],
                                                  rot[(static_cast<size_t>(j) * joints + joint) * 3 + 1],
                                                  rot[(static_cast<size_t>(j) * joints + joint) * 3 + 2]};
                            double minus_rot[3] = {plus_rot[0], plus_rot[1], plus_rot[2]};
                            plus_rot[k] += kPoseFiniteDifference;
                            minus_rot[k] -= kPoseFiniteDifference;
                            double matrix_plus[9], matrix_minus[9];
                            rodrigues(plus_rot, matrix_plus);
                            rodrigues(minus_rot, matrix_minus);
                            double acc = 0.0;
                            for (int cell = 0; cell < 9; ++cell)
                                acc += gm[cell] * (matrix_plus[cell] - matrix_minus[cell]) /
                                       (2.0 * kPoseFiniteDifference);
                            grad_rot[(static_cast<size_t>(j) * joints + joint) * 3 + k] += acc;
                        }
                    }
            }
            if (m > 1 && options.vertex_temporal_weight > 0.0) {
                const double D1 = static_cast<double>(m - 1);
                const double c =
                    batch_scale * 2.0 * options.vertex_temporal_weight / (D1 * components);
                for (int t = 0; t + 1 < m; ++t) {
                    for (int row = 0; row < gram_dim; ++row) {
                        const double* gram_row = options.expression_gram +
                                                 static_cast<size_t>(row) * gram_dim;
                        double sum = 0.0;
                        for (int col = 0; col < E; ++col)
                            sum += gram_row[col] *
                                   (expr[static_cast<size_t>(t + 1) * E + col] -
                                    expr[static_cast<size_t>(t) * E + col]);
                        u[static_cast<size_t>(row)] = sum;
                    }
                    for (int row = 0; row < E; ++row) {
                        grad_expr[static_cast<size_t>(t) * E + row] -=
                            c * u[static_cast<size_t>(row)];
                        grad_expr[static_cast<size_t>(t + 1) * E + row] +=
                            c * u[static_cast<size_t>(row)];
                    }
                }
                if (m > 2) {
                    const double D2 = static_cast<double>(m - 2);
                    const double c2 =
                        batch_scale * 2.0 * options.vertex_temporal_weight / (D2 * components);
                    for (int t = 0; t + 2 < m; ++t) {
                        for (int row = 0; row < gram_dim; ++row) {
                            const double* gram_row = options.expression_gram +
                                                     static_cast<size_t>(row) * gram_dim;
                            double sum = 0.0;
                            for (int col = 0; col < E; ++col)
                                sum += gram_row[col] *
                                       (expr[static_cast<size_t>(t + 2) * E + col] -
                                        2.0 * expr[static_cast<size_t>(t + 1) * E + col] +
                                        expr[static_cast<size_t>(t) * E + col]);
                            u[static_cast<size_t>(row)] = sum;
                        }
                        for (int row = 0; row < E; ++row) {
                            grad_expr[static_cast<size_t>(t) * E + row] +=
                                c2 * u[static_cast<size_t>(row)];
                            grad_expr[static_cast<size_t>(t + 1) * E + row] -=
                                2.0 * c2 * u[static_cast<size_t>(row)];
                            grad_expr[static_cast<size_t>(t + 2) * E + row] +=
                                c2 * u[static_cast<size_t>(row)];
                        }
                    }
                }
            }
            const double learning_rate =
                schedule_value(options.steps_per_chunk, 1e-3, 3e-2, 6e-4, step);
            const int t = step + 1;
            const double bias1 = 1.0 - std::pow(kAdamBeta1, t);
            const double bias2 = 1.0 - std::pow(kAdamBeta2, t);
            const auto update = [&](double* parameter, const double* gradient,
                                    std::vector<double>& m, std::vector<double>& v,
                                    size_t offset, int count) {
                for (int i = 0; i < count; ++i) {
                    const size_t index = offset + static_cast<size_t>(i);
                    const double g = gradient[index];
                    m[index] = kAdamBeta1 * m[index] + (1.0 - kAdamBeta1) * g;
                    v[index] = kAdamBeta2 * v[index] + (1.0 - kAdamBeta2) * g * g;
                    const double mhat = m[index] / bias1;
                    const double vhat = v[index] / bias2;
                    parameter[index] -= learning_rate * mhat / (std::sqrt(vhat) + kAdamEpsilon);
                }
            };
            for (const int j : tasks) {
                update(expr.data(), grad_expr.data(), m_expr, v_expr,
                       static_cast<size_t>(j) * E, E);
                update(rot.data(), grad_rot.data(), m_rot, v_rot,
                       static_cast<size_t>(j) * R, R);
                update(trans.data(), grad_trans.data(), m_trans, v_trans,
                       static_cast<size_t>(j) * 3, 3);
            }
        }
        for (int j = 0; j < m; ++j) {
            const int f = chunk.frames[j];
            std::memcpy(options.expression + static_cast<size_t>(f) * E,
                        &expr[static_cast<size_t>(j) * E], E * sizeof(double));
            std::memcpy(options.rotations + static_cast<size_t>(f) * R,
                        &rot[static_cast<size_t>(j) * R], R * sizeof(double));
            std::memcpy(options.translation + static_cast<size_t>(f) * 3,
                        &trans[static_cast<size_t>(j) * 3], 3 * sizeof(double));
        }
    }
    return true;
}

bool refine_calibration(const CalibrationOptions& options, std::string& error) {
    const Model* model = options.model;
    if (model == nullptr || options.frames <= 0 || options.steps <= 0 || options.count <= 0) {
        error = "refine_calibration needs a model, frames, landmarks and steps";
        return false;
    }
    if (static_cast<int>(options.landmark_indices.size()) != options.count) {
        error = "landmark index count does not match the target count";
        return false;
    }
    if (options.targets == nullptr || options.identity == nullptr ||
        options.expression == nullptr || options.rotations == nullptr ||
        options.translation == nullptr) {
        error = "refine_calibration needs targets, identity and the frame parameter arrays";
        return false;
    }
    const int frames = options.frames;
    const int I = model->identity_dim(), E = model->expression_dim(), joints = model->joints();
    const int vertices = model->vertices();
    const int L = options.count;
    const int R = joints * 3;
    Prepared prep;
    prep.landmarks = L;
    prep.expressions = E;
    prep.identities = I;
    prep.joints = joints;
    prep.verts.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const int vertex = options.landmark_indices[l];
        if (vertex < 0 || vertex >= vertices) {
            error = "landmark vertex index out of range";
            return false;
        }
        prep.verts[l] = vertex;
    }
    prep.base.assign(static_cast<size_t>(L) * 3, 0.0);
    prep.id_basis.assign(static_cast<size_t>(I) * L * 3, 0.0);
    prep.basis.assign(static_cast<size_t>(E) * L * 3, 0.0);
    for (int l = 0; l < L; ++l) {
        const int vertex = prep.verts[l];
        const double* t = model->template_vertex(vertex);
        prep.base[l * 3 + 0] = t[0];
        prep.base[l * 3 + 1] = t[1];
        prep.base[l * 3 + 2] = t[2];
        for (int i = 0; i < I; ++i) {
            const double* d = model->identity_delta(i, vertex);
            double* out = &prep.id_basis[(static_cast<size_t>(i) * L + l) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
        for (int e = 0; e < E; ++e) {
            const double* d = model->expression_delta(e, vertex);
            double* out = &prep.basis[(static_cast<size_t>(e) * L + l) * 3];
            out[0] = d[0];
            out[1] = d[1];
            out[2] = d[2];
        }
    }
    prep.skin.assign(static_cast<size_t>(L) * joints, 0.0);
    for (int l = 0; l < L; ++l)
        for (int j = 0; j < joints; ++j)
            prep.skin[l * joints + j] = model->skin_weight(j, prep.verts[l]);
    prep.parents.resize(static_cast<size_t>(joints));
    for (int j = 0; j < joints; ++j) prep.parents[j] = model->joint_parent(j);
    prep.template_joints.assign(static_cast<size_t>(joints) * 3, 0.0);
    for (int j = 0; j < joints; ++j) {
        const double* t = model->template_joint(j);
        prep.template_joints[j * 3 + 0] = t[0];
        prep.template_joints[j * 3 + 1] = t[1];
        prep.template_joints[j * 3 + 2] = t[2];
    }
    prep.correctives = model->has_pose_correctives();
    std::vector<std::vector<double>> frame_weights(static_cast<size_t>(frames));
    std::vector<double> weight_sum(static_cast<size_t>(frames), 0.0);
    for (int f = 0; f < frames; ++f) {
        frame_weights[static_cast<size_t>(f)].assign(static_cast<size_t>(L), 0.0);
        for (int l = 0; l < L; ++l) {
            const float tx = options.targets[(static_cast<size_t>(f) * L + l) * 2 + 0];
            const float ty = options.targets[(static_cast<size_t>(f) * L + l) * 2 + 1];
            const bool in_frame = std::isfinite(tx) && std::isfinite(ty) && tx >= 0.0f &&
                                  tx < static_cast<float>(options.image_width) && ty >= 0.0f &&
                                  ty < static_cast<float>(options.image_height);
            double weight =
                options.weights != nullptr
                    ? static_cast<double>(options.weights[static_cast<size_t>(f) * L + l])
                    : 1.0;
            if (!in_frame || !std::isfinite(weight) || weight <= 0.0) weight = 0.0;
            frame_weights[static_cast<size_t>(f)][static_cast<size_t>(l)] = weight;
            weight_sum[static_cast<size_t>(f)] += weight;
        }
    }
    const double default_focal =
        static_cast<double>(std::max(options.image_width, options.image_height));
    const double focal = options.focal > 0.0 ? options.focal : default_focal;
    const double cx = options.image_width * 0.5, cy = options.image_height * 0.5;
    StickyLips sticky;
    const bool sticky_on = options.anatomical && sticky.load(*model);
    EyeballCollision eyeball;
    const bool eyeball_on = options.anatomical && !options.vertex_groups_dir.empty() &&
                            eyeball.load(*model, options.vertex_groups_dir);
    ConvexHullIntersection hull;
    const bool hull_on = options.anatomical && !options.vertex_groups_dir.empty() &&
                         hull.load(*model, options.vertex_groups_dir);
    SubsetBuffers sticky_geom, eye_geom, hull_geom;
    if (sticky_on) sticky_geom = make_subset(*model, sticky.subset(), I, E, joints);
    if (eyeball_on) eye_geom = make_subset(*model, eyeball.subset(), I, E, joints);
    if (hull_on) hull_geom = make_subset(*model, hull.subset(), I, E, joints);
    std::vector<double> identity_prior_weight(static_cast<size_t>(I), 1.0);
    {
        const std::vector<std::string>& names = model->identity_names();
        if (static_cast<int>(names.size()) == I)
            for (int i = 0; i < I; ++i)
                if (names[static_cast<size_t>(i)].rfind("teeth", 0) == 0)
                    identity_prior_weight[static_cast<size_t>(i)] = 100.0;
    }
    int thread_count = options.threads > 0
                           ? options.threads
                           : static_cast<int>(std::thread::hardware_concurrency());
    if (thread_count < 1) thread_count = 1;
    if (thread_count > 16) thread_count = 16;
    std::vector<TemporalWork> works;
    works.reserve(static_cast<size_t>(thread_count));
    for (int t = 0; t < thread_count; ++t)
        works.push_back(make_temporal_work(sticky_geom, eye_geom, hull_geom));
    std::vector<int> valid_frames;
    for (int f = 0; f < frames; ++f)
        if (options.valid == nullptr || options.valid[f] != 0) valid_frames.push_back(f);
    if (valid_frames.empty()) {
        error = "no valid frames for calibration";
        return false;
    }
    const int max_frames = std::max(1, options.max_frames);
    std::vector<int> keyframes;
    if (static_cast<int>(valid_frames.size()) <= max_frames) {
        keyframes = valid_frames;
    } else {
        const int n = static_cast<int>(valid_frames.size());
        std::vector<int> picked;
        for (int i = 0; i < max_frames; ++i) {
            const double t = max_frames > 1
                                 ? static_cast<double>(i) * (n - 1) / (max_frames - 1)
                                 : 0.0;
            picked.push_back(valid_frames[static_cast<size_t>(static_cast<int>(t))]);
        }
        std::sort(picked.begin(), picked.end());
        picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
        keyframes = picked;
    }
    const int K = static_cast<int>(keyframes.size());
    const FrameLossConfig config{model, options.landmark_weight, options.expression_prior,
                                 options.pose_prior};
    std::vector<double> id(options.identity, options.identity + I);
    std::vector<double> expr(static_cast<size_t>(K) * E);
    std::vector<double> rot(static_cast<size_t>(K) * R);
    std::vector<double> trans(static_cast<size_t>(K) * 3);
    for (int k = 0; k < K; ++k) {
        const int f = keyframes[k];
        std::memcpy(&expr[static_cast<size_t>(k) * E],
                    options.expression + static_cast<size_t>(f) * E, E * sizeof(double));
        std::memcpy(&rot[static_cast<size_t>(k) * R],
                    options.rotations + static_cast<size_t>(f) * R, R * sizeof(double));
        std::memcpy(&trans[static_cast<size_t>(k) * 3],
                    options.translation + static_cast<size_t>(f) * 3, 3 * sizeof(double));
    }
    std::vector<double> grad_expr(expr.size(), 0.0), grad_rot(rot.size(), 0.0),
        grad_trans(trans.size(), 0.0), grad_id_frames(static_cast<size_t>(K) * I, 0.0),
        grad_id(static_cast<size_t>(I), 0.0);
    std::vector<double> m_expr(expr.size(), 0.0), v_expr(expr.size(), 0.0),
        m_rot(rot.size(), 0.0), v_rot(rot.size(), 0.0), m_trans(trans.size(), 0.0),
        v_trans(trans.size(), 0.0), m_id(static_cast<size_t>(I), 0.0),
        v_id(static_cast<size_t>(I), 0.0);
    if (std::getenv("GNM_CALIB_GRAD_CHECK") != nullptr) {
        // Directional derivative check of the joint calibration objective.
        const auto evaluate_loss = [&](const std::vector<double>& id_v,
                                       const std::vector<double>& expr_v,
                                       const std::vector<double>& rot_v,
                                       const std::vector<double>& trans_v,
                                       std::vector<double>& ge, std::vector<double>& gr,
                                       std::vector<double>& gt, std::vector<double>& gi) {
            ge.assign(expr_v.size(), 0.0);
            gr.assign(rot_v.size(), 0.0);
            gt.assign(trans_v.size(), 0.0);
            gi.assign(static_cast<size_t>(I), 0.0);
            TemporalWork& w = works[0];
            double total = 0.0;
            for (int k = 0; k < K; ++k) {
                const int f = keyframes[k];
                double frame_loss = 0.0;
                frame_gradient(config, prep, sticky, sticky_on, eyeball, eyeball_on, hull,
                               hull_on, options.targets + static_cast<size_t>(f) * L * 2,
                               frame_weights[static_cast<size_t>(f)],
                               weight_sum[static_cast<size_t>(f)], id_v.data(),
                               &expr_v[static_cast<size_t>(k) * E],
                               &rot_v[static_cast<size_t>(k) * R],
                               &trans_v[static_cast<size_t>(k) * 3], focal, cx, cy, true, w,
                               &frame_loss);
                total += frame_loss;
                for (int e2 = 0; e2 < E; ++e2)
                    ge[static_cast<size_t>(k) * E + e2] += w.grad_expression[static_cast<size_t>(e2)];
                for (int q = 0; q < R; ++q)
                    gr[static_cast<size_t>(k) * R + q] += w.grad_rotation[static_cast<size_t>(q)];
                for (int q = 0; q < 3; ++q)
                    gt[static_cast<size_t>(k) * 3 + q] += w.grad_translation[static_cast<size_t>(q)];
                for (int i = 0; i < I; ++i)
                    gi[static_cast<size_t>(i)] += w.grad_identity[static_cast<size_t>(i)];
            }
            // The reference calibration loss is a mean over the K keyframes of the
            // per-frame terms plus the shared identity prior once; with the frame
            // gradients summed here the identity prior takes the factor K.
            const double keyframe_scale = static_cast<double>(K);
            for (int i = 0; i < I; ++i) {
                total += keyframe_scale * options.identity_prior *
                         identity_prior_weight[static_cast<size_t>(i)] *
                         id_v[static_cast<size_t>(i)] * id_v[static_cast<size_t>(i)] / I;
                gi[static_cast<size_t>(i)] +=
                    keyframe_scale * 2.0 * options.identity_prior *
                    identity_prior_weight[static_cast<size_t>(i)] *
                    id_v[static_cast<size_t>(i)] / I;
            }
            return total;
        };
        const size_t dims = static_cast<size_t>(I) + expr.size() + rot.size() + trans.size();
        std::mt19937 gen(5);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<double> direction(dims);
        for (double& value : direction) value = normal(gen);
        std::vector<double> ge, gr, gt, gi;
        const double l0 = evaluate_loss(id, expr, rot, trans, ge, gr, gt, gi);
        double analytic = 0.0;
        for (int i = 0; i < I; ++i)
            analytic += gi[static_cast<size_t>(i)] * direction[static_cast<size_t>(i)];
        size_t offset = static_cast<size_t>(I);
        for (size_t x = 0; x < expr.size(); ++x) analytic += ge[x] * direction[offset + x];
        offset += expr.size();
        for (size_t x = 0; x < rot.size(); ++x) analytic += gr[x] * direction[offset + x];
        offset += rot.size();
        for (size_t x = 0; x < trans.size(); ++x) analytic += gt[x] * direction[offset + x];
        const double eps = 1e-6;
        std::vector<double> id1 = id, e1 = expr, r1 = rot, t1 = trans;
        offset = 0;
        for (int i = 0; i < I; ++i) id1[static_cast<size_t>(i)] += eps * direction[offset++];
        for (size_t x = 0; x < e1.size(); ++x) e1[x] += eps * direction[offset++];
        for (size_t x = 0; x < r1.size(); ++x) r1[x] += eps * direction[offset++];
        for (size_t x = 0; x < t1.size(); ++x) t1[x] += eps * direction[offset++];
        const double l1 = evaluate_loss(id1, e1, r1, t1, ge, gr, gt, gi);
        const double finite = (l1 - l0) / eps;
        std::fprintf(stderr,
                     "calib grad check: loss %.6e analytic %.6e finite %.6e rel %.3e\n", l0,
                     analytic, finite,
                     std::fabs(analytic - finite) / std::max(1.0, std::fabs(finite)));
    }
    for (int step = 0; step < options.steps; ++step) {
        std::fill(grad_expr.begin(), grad_expr.end(), 0.0);
        std::fill(grad_rot.begin(), grad_rot.end(), 0.0);
        std::fill(grad_trans.begin(), grad_trans.end(), 0.0);
        const auto run_frames = [&](int thread_index) {
            TemporalWork& w = works[static_cast<size_t>(thread_index)];
            for (int k = thread_index; k < K; k += thread_count) {
                const int f = keyframes[k];
                frame_gradient(config, prep, sticky, sticky_on, eyeball, eyeball_on, hull,
                               hull_on, options.targets + static_cast<size_t>(f) * L * 2,
                               frame_weights[static_cast<size_t>(f)],
                               weight_sum[static_cast<size_t>(f)], id.data(),
                               &expr[static_cast<size_t>(k) * E],
                               &rot[static_cast<size_t>(k) * R],
                               &trans[static_cast<size_t>(k) * 3], focal, cx, cy, true, w);
                std::memcpy(&grad_expr[static_cast<size_t>(k) * E], w.grad_expression.data(),
                            E * sizeof(double));
                std::memcpy(&grad_rot[static_cast<size_t>(k) * R], w.grad_rotation.data(),
                            R * sizeof(double));
                std::memcpy(&grad_trans[static_cast<size_t>(k) * 3],
                            w.grad_translation.data(), 3 * sizeof(double));
                std::memcpy(&grad_id_frames[static_cast<size_t>(k) * I],
                            w.grad_identity.data(), I * sizeof(double));
            }
        };
        if (thread_count > 1 && K > 1) {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(thread_count));
            for (int t = 0; t < thread_count; ++t) pool.emplace_back(run_frames, t);
            for (std::thread& worker : pool) worker.join();
        } else {
            run_frames(0);
        }
        std::fill(grad_id.begin(), grad_id.end(), 0.0);
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < I; ++i)
                grad_id[static_cast<size_t>(i)] +=
                    grad_id_frames[static_cast<size_t>(k) * I + i];
        // Mean over keyframes + identity prior once (reference) -> summed per-frame
        // gradients + identity prior x K.
        for (int i = 0; i < I; ++i)
            grad_id[static_cast<size_t>(i)] +=
                static_cast<double>(K) * 2.0 * options.identity_prior *
                identity_prior_weight[static_cast<size_t>(i)] *
                id[static_cast<size_t>(i)] / I;
        const double learning_rate =
            schedule_value(options.steps, 1e-3, 3e-2, 6e-4, step);
        const int t = step + 1;
        const double bias1 = 1.0 - std::pow(kAdamBeta1, t);
        const double bias2 = 1.0 - std::pow(kAdamBeta2, t);
        const auto update = [&](double* parameter, const double* gradient, std::vector<double>& m,
                                std::vector<double>& v, size_t offset, int count) {
            for (int i = 0; i < count; ++i) {
                const size_t index = offset + static_cast<size_t>(i);
                const double g = gradient[index];
                m[index] = kAdamBeta1 * m[index] + (1.0 - kAdamBeta1) * g;
                v[index] = kAdamBeta2 * v[index] + (1.0 - kAdamBeta2) * g * g;
                const double mhat = m[index] / bias1;
                const double vhat = v[index] / bias2;
                parameter[index] -= learning_rate * mhat / (std::sqrt(vhat) + kAdamEpsilon);
            }
        };
        update(id.data(), grad_id.data(), m_id, v_id, 0, I);
        for (int k = 0; k < K; ++k) {
            update(expr.data(), grad_expr.data(), m_expr, v_expr, static_cast<size_t>(k) * E, E);
            update(rot.data(), grad_rot.data(), m_rot, v_rot, static_cast<size_t>(k) * R, R);
            update(trans.data(), grad_trans.data(), m_trans, v_trans,
                   static_cast<size_t>(k) * 3, 3);
        }
    }
    std::memcpy(options.identity, id.data(), I * sizeof(double));
    for (int k = 0; k < K; ++k) {
        const int f = keyframes[k];
        std::memcpy(options.expression + static_cast<size_t>(f) * E,
                    &expr[static_cast<size_t>(k) * E], E * sizeof(double));
        std::memcpy(options.rotations + static_cast<size_t>(f) * R,
                    &rot[static_cast<size_t>(k) * R], R * sizeof(double));
        std::memcpy(options.translation + static_cast<size_t>(f) * 3,
                    &trans[static_cast<size_t>(k) * 3], 3 * sizeof(double));
    }
    return true;
}

}  // namespace gnm
