// MHR body model in C++ (port of native_engine/proto/mhr_numpy.py).
//
// mhr_test <params.bin> <case.bin>  loads exported parameters and one
// verification case, runs the forward pass and prints the error against the
// TorchScript reference stored in the case file.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kJoints = 127;
constexpr int kParamsPerJoint = 7;
constexpr int kJointDims = kJoints * kParamsPerJoint;  // 889
constexpr int kModelParams = 204;
constexpr int kIdentity = 45;
constexpr int kExpr = 72;
constexpr int kCoeffs = kModelParams + kIdentity;  // 249
constexpr int kVertices = 18439;
constexpr int kEntries = 51337;
constexpr int kCorrectionHidden = 3000;
constexpr int kCorrectionInput = 750;
constexpr float kLn2 = 0.69314718246459961f;

struct Tensor {
    std::vector<float> data;
    size_t size() const { return data.size(); }
    float* at(size_t i) { return data.data() + i; }
    const float* at(size_t i) const { return data.data() + i; }
};

struct Params {
    Tensor parameter_transform;      // 889 x 249
    Tensor joint_translation_offsets;  // 127 x 3
    Tensor joint_prerotations;       // 127 x 4
    Tensor joint_parents;            // 127
    Tensor inverse_bind_pose;        // 127 x 8
    Tensor skin_indices;             // 51337
    Tensor skin_weights;             // 51337
    Tensor vert_indices;             // 51337
    Tensor blend_vectors;            // 45 x V x 3
    Tensor base_shape;               // V x 3
    Tensor face_vectors;             // 72 x V x 3
    Tensor correction_projection;    // 3000 x 750
    Tensor correction_weight;        // 55317 x 3000
};

bool read_block(std::FILE* stream, Tensor& tensor) {
    int32_t count = 0;
    if (std::fread(&count, sizeof(count), 1, stream) != 1) return false;
    tensor.data.resize(static_cast<size_t>(count));
    return std::fread(tensor.data.data(), sizeof(float), tensor.data.size(), stream) == tensor.data.size();
}

void quat_from_euler(const float* e, float* q) {
    const float x = e[0] * 0.5f, y = e[1] * 0.5f, z = e[2] * 0.5f;
    const float sx = std::sin(x), cx = std::cos(x);
    const float sy = std::sin(y), cy = std::cos(y);
    const float sz = std::sin(z), cz = std::cos(z);
    q[0] = sx * cy * cz - cx * sy * sz;
    q[1] = cx * sy * cz + sx * cy * sz;
    q[2] = cx * cy * sz - sx * sy * cz;
    q[3] = cx * cy * cz + sx * sy * sz;
}

void quat_mul(const float* a, const float* b, float* out) {
    out[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    out[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    out[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    out[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}

void quat_to_matrix(const float* q, float* m) {
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    m[0] = 1 - 2 * (yy + zz); m[1] = 2 * (xy - wz);     m[2] = 2 * (xz + wy);
    m[3] = 2 * (xy + wz);     m[4] = 1 - 2 * (xx + zz); m[5] = 2 * (yz - wx);
    m[6] = 2 * (xz - wy);     m[7] = 2 * (yz + wx);     m[8] = 1 - 2 * (xx + yy);
}

void rotate(const float* m, const float* v, float* out) {
    out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
    out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

struct Buffer {
    std::vector<float> data;
    explicit Buffer(size_t n) : data(n, 0.0f) {}
    float* at(size_t i) { return data.data() + i; }
};

void forward(const Params& p, int batch, const float* identity, const float* model_parameters,
             const float* expr, bool correctives, std::vector<float>& verts, std::vector<float>& skel) {
    // joint parameters = transform @ [model_parameters, zeros(identity)]
    Buffer joint(static_cast<size_t>(batch) * kJointDims);
    std::vector<float> coeffs(kCoeffs, 0.0f);
    for (int b = 0; b < batch; ++b) {
        std::copy(model_parameters + b * kModelParams, model_parameters + (b + 1) * kModelParams, coeffs.begin());
        std::fill(coeffs.begin() + kModelParams, coeffs.end(), 0.0f);
        for (int d = 0; d < kJointDims; ++d) {
            const float* row = p.parameter_transform.at(static_cast<size_t>(d) * kCoeffs);
            float sum = 0.0f;
            for (int n = 0; n < kCoeffs; ++n) sum += row[n] * coeffs[n];
            joint.at(static_cast<size_t>(b) * kJointDims + d)[0] = sum;
        }
    }

    // skeleton state: translation, quaternion, scale per joint in world space
    Buffer world(static_cast<size_t>(batch) * kJoints * 8);
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < kJoints; ++j) {
            const float* jp = joint.at(static_cast<size_t>(b) * kJointDims + j * kParamsPerJoint);
            const int parent = static_cast<int>(p.joint_parents.data[j]);
            float* out = world.at((static_cast<size_t>(b) * kJoints + j) * 8);
            float local_t[3] = {jp[0] + p.joint_translation_offsets.data[j * 3 + 0],
                                jp[1] + p.joint_translation_offsets.data[j * 3 + 1],
                                jp[2] + p.joint_translation_offsets.data[j * 3 + 2]};
            float euler_q[4], local_q[4];
            quat_from_euler(jp + 3, euler_q);
            quat_mul(p.joint_prerotations.data.data() + j * 4, euler_q, local_q);
            const float local_s = std::exp(jp[6] * kLn2);
            if (parent < 0 || parent == j) {
                std::memcpy(out, local_t, sizeof(local_t));
                std::memcpy(out + 3, local_q, sizeof(local_q));
                out[7] = local_s;
                continue;
            }
            const float* pt = world.at((static_cast<size_t>(b) * kJoints + parent) * 8);
            float rotation[9], rotated[3];
            quat_to_matrix(pt + 3, rotation);
            rotate(rotation, local_t, rotated);
            for (int k = 0; k < 3; ++k) out[k] = pt[k] + pt[7] * rotated[k];
            quat_mul(pt + 3, local_q, out + 3);
            out[7] = pt[7] * local_s;
        }
    }

    // unposed mesh = blend(identity) + face(expr) [+ correctives]
    Buffer unposed(static_cast<size_t>(batch) * kVertices * 3);
    for (int b = 0; b < batch; ++b) {
        for (int v = 0; v < kVertices; ++v) {
            for (int c = 0; c < 3; ++c) {
                float sum = p.base_shape.data[v * 3 + c];
                const size_t offset = static_cast<size_t>(v) * 3 + c;
                for (int n = 0; n < kIdentity; ++n)
                    sum += p.blend_vectors.data[static_cast<size_t>(n) * kVertices * 3 + offset] *
                           identity[b * kIdentity + n];
                for (int n = 0; n < kExpr; ++n)
                    sum += p.face_vectors.data[static_cast<size_t>(n) * kVertices * 3 + offset] *
                           expr[b * kExpr + n];
                unposed.at((static_cast<size_t>(b) * kVertices + v) * 3 + c)[0] = sum;
            }
        }
    }

    if (correctives) {
        std::vector<float> features(kCorrectionInput);
        std::vector<float> hidden(kCorrectionHidden);
        for (int b = 0; b < batch; ++b) {
            const float* jp = joint.at(static_cast<size_t>(b) * kJointDims);
            for (int j = 2; j < kJoints; ++j) {
                float q[4], m[9];
                quat_from_euler(jp + j * kParamsPerJoint + 3, q);
                quat_to_matrix(q, m);
                float* f = features.data() + (j - 2) * 6;
                f[0] = m[0] - 1.0f; f[1] = m[3]; f[2] = m[6];
                f[3] = m[1];        f[4] = m[4] - 1.0f; f[5] = m[7];
            }
            for (int r = 0; r < kCorrectionHidden; ++r) {
                const float* row = p.correction_projection.at(static_cast<size_t>(r) * kCorrectionInput);
                float sum = 0.0f;
                for (int n = 0; n < kCorrectionInput; ++n) sum += row[n] * features[n];
                hidden[r] = sum > 0.0f ? sum : 0.0f;
            }
            for (int v = 0; v < kVertices * 3; ++v) {
                const float* row = p.correction_weight.at(static_cast<size_t>(v) * kCorrectionHidden);
                float sum = 0.0f;
                for (int n = 0; n < kCorrectionHidden; ++n) sum += row[n] * hidden[n];
                unposed.at(static_cast<size_t>(b) * kVertices * 3 + v)[0] += sum;
            }
        }
    }

    // linear blend skinning
    verts.assign(static_cast<size_t>(batch) * kVertices * 3, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int e = 0; e < kEntries; ++e) {
            const int j = static_cast<int>(p.skin_indices.data[e]);
            const int v = static_cast<int>(p.vert_indices.data[e]);
            const float w = p.skin_weights.data[e];
            const float* wt = world.at((static_cast<size_t>(b) * kJoints + j) * 8);
            const float* bind = p.inverse_bind_pose.data.data() + j * 8;
            float dq[4], dm[9], pv[3], rotated[3];
            quat_mul(wt + 3, bind + 3, dq);
            quat_to_matrix(dq, dm);
            const float* u = unposed.at(static_cast<size_t>(b) * kVertices * 3 + static_cast<size_t>(v) * 3);
            rotate(dm, u, rotated);
            float wm[9], wtb[3];
            quat_to_matrix(wt + 3, wm);
            rotate(wm, bind, wtb);
            const float ds = wt[7] * bind[7];
            float* dst = verts.data() + (static_cast<size_t>(b) * kVertices + v) * 3;
            for (int k = 0; k < 3; ++k)
                dst[k] += w * (ds * rotated[k] + wt[k] + wt[7] * wtb[k]);
            (void)pv;
        }
    }
    skel.assign(world.data.begin(), world.data.end());
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float worst = 0.0f;
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: mhr_test <mhr_params.bin> <mhr_case.bin>\n");
        return 2;
    }
    Params p;
    std::FILE* stream = std::fopen(argv[1], "rb");
    if (!stream) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    Tensor* order[] = {&p.parameter_transform, &p.joint_translation_offsets, &p.joint_prerotations,
                       &p.joint_parents, &p.inverse_bind_pose, &p.skin_indices, &p.skin_weights,
                       &p.vert_indices, &p.blend_vectors, &p.base_shape, &p.face_vectors,
                       &p.correction_projection, &p.correction_weight};
    for (Tensor* tensor : order) {
        if (!read_block(stream, *tensor)) {
            std::fprintf(stderr, "short parameter read\n");
            return 1;
        }
    }
    std::fclose(stream);

    stream = std::fopen(argv[2], "rb");
    if (!stream) {
        std::fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    Tensor identity, model_params, expr, expected_verts, expected_skel;
    for (Tensor* tensor : {&identity, &model_params, &expr, &expected_verts, &expected_skel}) {
        if (!read_block(stream, *tensor)) {
            std::fprintf(stderr, "short case read\n");
            return 1;
        }
    }
    std::fclose(stream);

    const int batch = static_cast<int>(identity.size() / kIdentity);
    std::vector<float> verts, skel;
    forward(p, batch, identity.data.data(), model_params.data.data(), expr.data.data(), true, verts, skel);
    std::printf("batch %d verts %zu skel %zu\n", batch, verts.size(), skel.size());
    std::printf("verts max_abs_diff %.6g\n", max_abs_diff(verts, expected_verts.data));
    std::printf("skel  max_abs_diff %.6g\n", max_abs_diff(skel, expected_skel.data));
    return 0;
}
