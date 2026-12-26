#include "flame.h"

#include <cstring>

#include "artifacts.h"

namespace flame {
namespace {

std::vector<double> as_doubles(const artifacts::Array& array) {
    std::vector<double> values(static_cast<size_t>(array.count()), 0.0);
    if (array.dtype == artifacts::Dtype::F64) {
        std::memcpy(values.data(), array.bytes.data(), values.size() * sizeof(double));
    } else {
        const float* source = array.f32();
        for (size_t index = 0; index < values.size(); ++index)
            values[index] = static_cast<double>(source[index]);
    }
    return values;
}

std::vector<int64_t> as_int64(const artifacts::Array& array) {
    std::vector<int64_t> values(static_cast<size_t>(array.count()), 0);
    if (array.dtype == artifacts::Dtype::I64) {
        std::memcpy(values.data(), array.bytes.data(), values.size() * sizeof(int64_t));
    } else if (array.dtype == artifacts::Dtype::I32) {
        const int32_t* source = array.i32();
        for (size_t index = 0; index < values.size(); ++index)
            values[index] = source[index];
    } else {
        const uint32_t* source = array.u32();
        for (size_t index = 0; index < values.size(); ++index)
            values[index] = static_cast<int64_t>(source[index]);
    }
    return values;
}

}  // namespace

bool Model::load(const std::string& path, std::string& error) {
    artifacts::Archive archive;
    if (!artifacts::load_npz(path, archive, error)) return false;
    if (!body_.load(archive, error)) return false;
    vertices_ = body_.vertex_count();
    joints_ = body_.joints();
    shapes_ = body_.shape_count();

    const artifacts::Array* l_eyelid = archive.find("l_eyelid");
    const artifacts::Array* r_eyelid = archive.find("r_eyelid");
    const artifacts::Array* faces = archive.find("faces");
    const artifacts::Array* lmk_face = archive.find("lmk_face_idx");
    const artifacts::Array* lmk_bary = archive.find("lmk_b_coords");
    if (!l_eyelid || !r_eyelid || !faces || !lmk_face || !lmk_bary) {
        error = "FLAME model is missing eyelid, face or landmark arrays";
        return false;
    }
    if (static_cast<int>(l_eyelid->count()) != vertices_ * 3 ||
        static_cast<int>(r_eyelid->count()) != vertices_ * 3) {
        error = "eyelid arrays do not match the vertex count";
        return false;
    }
    if (static_cast<int>(faces->count()) % 3 != 0) {
        error = "face list is not a triangle list";
        return false;
    }
    l_eyelid_ = as_doubles(*l_eyelid);
    r_eyelid_ = as_doubles(*r_eyelid);
    faces_flat_ = as_int64(*faces);
    faces_ = static_cast<int>(faces_flat_.size()) / 3;
    lmk_face_ = as_int64(*lmk_face);
    lmk_bary_ = as_doubles(*lmk_bary);
    landmarks_ = static_cast<int>(lmk_face_.size());
    if (static_cast<int>(lmk_bary_.size()) != landmarks_ * 3) {
        error = "landmark embedding is inconsistent";
        return false;
    }
    return true;
}

bool Model::forward(const float* betas, const float* pose, const float* trans, const float* eyelid,
                    int frames, std::vector<float>& vertices, std::vector<float>& landmarks,
                    std::string& error) const {
    if (frames < 0) {
        error = "negative frame count";
        return false;
    }
    if (frames > 0 && (!betas || !pose)) {
        error = "betas and pose are required";
        return false;
    }
    vertices.assign(static_cast<size_t>(frames) * vertices_ * 3, 0.0f);
    landmarks.assign(static_cast<size_t>(frames) * landmarks_ * 3, 0.0f);
    if (frames == 0) return true;

    std::vector<double> pose_double(static_cast<size_t>(frames) * joints_ * 3, 0.0);
    for (size_t index = 0; index < pose_double.size(); ++index)
        pose_double[index] = static_cast<double>(pose[index]);

    std::vector<double> rotmats;
    std::vector<float> skinned;
    for (int frame = 0; frame < frames; ++frame) {
        smpl::rodrigues(&pose_double[static_cast<size_t>(frame) * joints_ * 3], joints_, rotmats);
        body_.vertices(rotmats.data(), betas + static_cast<size_t>(frame) * shapes_,
                       trans ? trans + static_cast<size_t>(frame) * 3 : nullptr, 1, true, skinned);
        // The eyelid blend is added to the skinned surface, not the template, so
        // the lids still follow the jaw and neck rotation.
        const double left = eyelid ? static_cast<double>(eyelid[frame * 2 + 0]) : 0.0;
        const double right = eyelid ? static_cast<double>(eyelid[frame * 2 + 1]) : 0.0;
        float* out = &vertices[static_cast<size_t>(frame) * vertices_ * 3];
        for (size_t index = 0; index < static_cast<size_t>(vertices_) * 3; ++index) {
            double value = skinned[index];
            if (eyelid) value += l_eyelid_[index] * left + r_eyelid_[index] * right;
            out[index] = static_cast<float>(value);
        }
        // MediaPipe landmarks are barycentric samples of a fixed triangle of the
        // deformed surface, so a contour point tracks the mesh it was fitted to.
        float* points = &landmarks[static_cast<size_t>(frame) * landmarks_ * 3];
        for (int landmark = 0; landmark < landmarks_; ++landmark) {
            const int64_t* triangle = &faces_flat_[static_cast<size_t>(lmk_face_[landmark]) * 3];
            const double* bary = &lmk_bary_[static_cast<size_t>(landmark) * 3];
            for (int axis = 0; axis < 3; ++axis) {
                double value = 0.0;
                for (int corner = 0; corner < 3; ++corner)
                    value += bary[corner] * out[static_cast<size_t>(triangle[corner]) * 3 + axis];
                points[landmark * 3 + axis] = static_cast<float>(value);
            }
        }
    }
    return true;
}

}  // namespace flame
