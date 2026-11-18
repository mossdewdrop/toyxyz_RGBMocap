#include "source_surface.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "artifacts.h"

namespace source_surface {
namespace {

// Eight patches (knee, elbow pairs and the torso patches), four groups each:
// front, back, side_a and side_b.
const int kPatches[8][4][5] = {
    {{3674, 3661, 3641, 3662, 3800},
     {3680, 3681, 3635, 3694, 3629},
     {3781, 3650, 3647, 3687, 4155},
     {3636, 3637, 3638, 3630, 3639}},
    {{6434, 6423, 6435, 6436, 6410},
     {6391, 6396, 6441, 6440, 6387},
     {6397, 6398, 6399, 6441, 6401},
     {6404, 6405, 6538, 6411, 6386}},
    {{4276, 4277, 4275, 4268, 4278},
     {4518, 4383, 4290, 4341, 4384},
     {4319, 4363, 5628, 4263, 4296},
     {4339, 4524, 4340, 4338, 4337}},
    {{7026, 7037, 7025, 7068, 7038},
     {7034, 7076, 7259, 7078, 7032},
     {6992, 7112, 7029, 7126, 6989},
     {7057, 7099, 8322, 7007, 7036}},
    {{3774, 3775, 3997, 3995, 3998},
     {4096, 3592, 4093, 3533, 3530},
     {3595, 3596, 3598, 3597, 4089},
     {3587, 3502, 3535, 3504, 3479}},
    {{6745, 6743, 6338, 6337, 6298},
     {6840, 6353, 6837, 6294, 6291},
     {6362, 6363, 6365, 6295, 6364},
     {6356, 6357, 6359, 6358, 6833}},
    {{4040, 5397, 4029, 3258, 4028},
     {5476, 5573, 5578, 3899, 5576},
     {3411, 4043, 3410, 4042, 3425},
     {4172, 4171, 5400, 4008, 4023}},
    {{8132, 6783, 6022, 6181, 6021},
     {8209, 8210, 8285, 8289, 6646},
     {6786, 8133, 6695, 6699, 6883},
     {6172, 6789, 6171, 6788, 6186}},
};

// The same eight patches on the SMPL-H topology.
const int kPatchesNative[8][4][5] = {
    {{1043, 1046, 1044, 1048, 1020},
     {1049, 1051, 1064, 1065, 999},
     {1148, 1018, 1058, 1015, 1019},
     {1010, 1052, 1053, 1004, 1044}},
    {{4529, 4530, 4532, 4534, 4504},
     {4536, 4537, 4491, 4550, 4485},
     {4495, 4539, 4538, 4492, 4532},
     {4543, 4544, 4500, 4635, 4548}},
    {{1664, 1650, 1665, 1663, 1565},
     {1657, 1643, 1660, 1900, 1703},
     {1725, 1723, 1661, 3013, 1630},
     {1613, 1616, 1614, 1655, 1653}},
    {{5121, 5132, 5120, 5163, 5133},
     {5129, 5172, 5361, 5173, 5127},
     {5090, 5171, 5370, 5088, 5166},
     {5117, 5116, 5194, 5152, 5133}},
    {{946, 907, 945, 1365, 906},
     {1460, 1462, 1459, 1461, 1458},
     {950, 951, 949, 956, 952},
     {973, 905, 959, 904, 903}},
    {{4434, 4393, 4431, 4841, 4392},
     {4931, 4473, 4932, 4935, 4933},
     {4447, 4391, 4446, 4443, 4390},
     {4437, 4436, 4440, 4439, 4630}},
    {{789, 1311, 788, 2819, 1310},
     {1258, 1904, 2899, 1260, 1414},
     {1380, 1383, 1381, 1382, 1385},
     {1542, 2897, 2898, 2896, 1394}},
    {{4277, 4791, 4276, 6281, 4790},
     {4741, 5365, 6358, 4743, 6360},
     {5011, 6356, 6357, 4850, 4865},
     {4853, 4854, 4856, 4855, 4859}},
};

constexpr int kNativeVertices = 6890;

constexpr int kShapeFeatures = 20;
constexpr int kPoseFeatures = 486;
constexpr int kJoints = 55;
constexpr int kFrameFloats = 1389;

}  // namespace

void layout(Topology topology, std::vector<int>& ids,
            std::vector<std::array<int, 5>>& lookup) {
    const bool native_topology = topology == Topology::Smplh;
    ids.clear();
    for (int patch = 0; patch < 8; ++patch)
        for (int group = 0; group < 4; ++group)
            for (int index = 0; index < 5; ++index)
                ids.push_back(native_topology ? kPatchesNative[patch][group][index]
                                              : kPatches[patch][group][index]);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    lookup.clear();
    for (int patch = 0; patch < 8; ++patch)
        for (int group = 0; group < 4; ++group) {
            std::array<int, 5> positions{};
            for (int index = 0; index < 5; ++index) {
                const int vertex = native_topology ? kPatchesNative[patch][group][index]
                                                   : kPatches[patch][group][index];
                positions[static_cast<size_t>(index)] = static_cast<int>(
                    std::lower_bound(ids.begin(), ids.end(), vertex) - ids.begin());
            }
            lookup.push_back(positions);
        }
}

bool sample(const float* packed, size_t packed_values, int vertex_count, const float* frames,
            int count, std::vector<std::array<double, 3>>& out, std::string& error) {
    const int n = vertex_count;
    if (count <= 0 || n <= 0) {
        error = "invalid surface sample count";
        return false;
    }
    const size_t expected = static_cast<size_t>(n) * (3 + kShapeFeatures * 3 +
                                                      static_cast<size_t>(kPoseFeatures) * 3 +
                                                      kJoints);
    if (packed_values < expected) {
        error = "the registered surface asset is truncated";
        return false;
    }
    std::vector<int> ids;
    std::vector<std::array<int, 5>> lookup;
    layout(Topology::Smplx, ids, lookup);
    const size_t selected = ids.size();

    // Only the selected vertices are ever touched, as in the reference.
    const size_t template_offset = 0;
    const size_t shape_offset = static_cast<size_t>(n) * 3;
    const size_t pose_offset = shape_offset + static_cast<size_t>(kShapeFeatures) * n * 3;
    const size_t weight_offset = pose_offset + static_cast<size_t>(kPoseFeatures) * n * 3;
    std::vector<std::array<double, 3>> base(selected);
    std::vector<std::vector<std::array<double, 3>>> shapes(
        kShapeFeatures, std::vector<std::array<double, 3>>(selected));
    std::vector<std::vector<std::array<double, 3>>> poses(
        kPoseFeatures, std::vector<std::array<double, 3>>(selected));
    std::vector<std::array<double, kJoints>> weights(selected);
    for (size_t index = 0; index < selected; ++index) {
        const size_t vertex = static_cast<size_t>(ids[index]);
        for (int axis = 0; axis < 3; ++axis)
            base[index][static_cast<size_t>(axis)] =
                packed[template_offset + vertex * 3 + static_cast<size_t>(axis)];
        for (int feature = 0; feature < kShapeFeatures; ++feature)
            for (int axis = 0; axis < 3; ++axis)
                shapes[static_cast<size_t>(feature)][index][static_cast<size_t>(axis)] =
                    packed[shape_offset + (static_cast<size_t>(feature) * n + vertex) * 3 +
                           static_cast<size_t>(axis)];
        for (int feature = 0; feature < kPoseFeatures; ++feature)
            for (int axis = 0; axis < 3; ++axis)
                poses[static_cast<size_t>(feature)][index][static_cast<size_t>(axis)] =
                    packed[pose_offset + (static_cast<size_t>(feature) * n + vertex) * 3 +
                           static_cast<size_t>(axis)];
        for (int joint = 0; joint < kJoints; ++joint)
            weights[index][static_cast<size_t>(joint)] =
                packed[weight_offset + vertex * kJoints + static_cast<size_t>(joint)];
    }

    out.assign(static_cast<size_t>(count) * 32, std::array<double, 3>{0.0, 0.0, 0.0});
    std::vector<std::array<double, 3>> vertices(selected);
    for (int frame = 0; frame < count; ++frame) {
        const float* row = frames + static_cast<size_t>(frame) * kFrameFloats;
        const float* transform = row;
        const float* pose_features = row + kJoints * 16;
        const float* shape_features = pose_features + kPoseFeatures;
        const double translation[3] = {shape_features[kShapeFeatures],
                                       shape_features[kShapeFeatures + 1],
                                       shape_features[kShapeFeatures + 2]};
        for (size_t index = 0; index < selected; ++index) {
            std::array<double, 3> posed = base[index];
            for (int feature = 0; feature < kShapeFeatures; ++feature) {
                const double weight = shape_features[feature];
                for (int axis = 0; axis < 3; ++axis)
                    posed[static_cast<size_t>(axis)] +=
                        weight * shapes[static_cast<size_t>(feature)][index]
                                      [static_cast<size_t>(axis)];
            }
            for (int feature = 0; feature < kPoseFeatures; ++feature) {
                const double weight = pose_features[feature];
                for (int axis = 0; axis < 3; ++axis)
                    posed[static_cast<size_t>(axis)] +=
                        weight * poses[static_cast<size_t>(feature)][index]
                                      [static_cast<size_t>(axis)];
            }
            double matrix[16] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int joint = 0; joint < kJoints; ++joint) {
                const double weight = weights[index][static_cast<size_t>(joint)];
                const float* source = transform + static_cast<size_t>(joint) * 16;
                for (int value = 0; value < 16; ++value)
                    matrix[value] += weight * static_cast<double>(source[value]);
            }
            for (int axis = 0; axis < 3; ++axis)
                vertices[index][static_cast<size_t>(axis)] =
                    matrix[axis * 4] * posed[0] + matrix[axis * 4 + 1] * posed[1] +
                    matrix[axis * 4 + 2] * posed[2] + matrix[axis * 4 + 3] + translation[axis];
        }
        for (size_t patch = 0; patch < lookup.size(); ++patch) {
            const std::array<int, 5>& group = lookup[patch];
            std::array<double, 3> total{0.0, 0.0, 0.0};
            for (const int position : group)
                for (int axis = 0; axis < 3; ++axis)
                    total[static_cast<size_t>(axis)] +=
                        vertices[static_cast<size_t>(position)][static_cast<size_t>(axis)];
            for (int axis = 0; axis < 3; ++axis)
                out[static_cast<size_t>(frame) * 32 + patch][static_cast<size_t>(axis)] =
                    total[static_cast<size_t>(axis)] / 5.0;
        }
    }
    for (const std::array<double, 3>& value : out)
        for (const double component : value)
            if (!std::isfinite(component)) {
                error = "non-finite selected source surface";
                return false;
            }
    return true;
}

bool native_endpoints(const float* surface, int frames, std::vector<std::array<double, 3>>& out,
                      std::string& error) {
    if (frames <= 0 || surface == nullptr) {
        error = "invalid surface frame count";
        return false;
    }
    std::vector<int> ids;
    std::vector<std::array<int, 5>> lookup;
    layout(Topology::Smplh, ids, lookup);
    out.assign(static_cast<size_t>(frames) * 32, std::array<double, 3>{0.0, 0.0, 0.0});
    for (int frame = 0; frame < frames; ++frame) {
        const float* vertices = surface + static_cast<size_t>(frame) * kNativeVertices * 3;
        for (size_t patch = 0; patch < lookup.size(); ++patch) {
            std::array<double, 3> total{0.0, 0.0, 0.0};
            for (const int position : lookup[patch]) {
                const size_t vertex = static_cast<size_t>(ids[static_cast<size_t>(position)]);
                for (int axis = 0; axis < 3; ++axis)
                    total[static_cast<size_t>(axis)] +=
                        vertices[vertex * 3 + static_cast<size_t>(axis)];
            }
            for (int axis = 0; axis < 3; ++axis)
                out[static_cast<size_t>(frame) * 32 + patch][static_cast<size_t>(axis)] =
                    total[static_cast<size_t>(axis)] / 5.0;
        }
    }
    for (const std::array<double, 3>& value : out)
        for (const double component : value)
            if (!std::isfinite(component)) {
                error = "non-finite selected source surface";
                return false;
            }
    return true;
}

bool smplx_endpoints(const std::string& asset_path, const std::string& frames_path, int count,
                     std::vector<std::array<double, 3>>& out, std::string& error) {
    artifacts::Archive asset;
    if (!artifacts::load_any(asset_path, asset, error)) return false;
    const artifacts::Array* vertex_count = asset.find("vertex_count");
    const artifacts::Array* packed = asset.find("packed");
    if (vertex_count == nullptr || packed == nullptr) {
        error = "the registered surface asset is missing vertex_count or packed";
        return false;
    }
    const int n = static_cast<int>(vertex_count->i64()[0]);
    if (n != 10475) {
        error = "expected registered SMPL-X topology";
        return false;
    }
    if (packed->dtype != artifacts::Dtype::F32) {
        error = "the registered surface asset must be float32";
        return false;
    }
    std::vector<artifacts::Array> frames;
    if (!artifacts::load_npy(frames_path, frames, error)) return false;
    if (frames.empty() || frames[0].dtype != artifacts::Dtype::F32 || frames[0].shape.size() != 2 ||
        frames[0].shape[0] != count || frames[0].shape[1] != kFrameFloats) {
        error = "selected source surface frame count mismatch";
        return false;
    }
    return sample(packed->f32(), static_cast<size_t>(packed->count()), n, frames[0].f32(), count,
                  out, error);
}

}  // namespace source_surface
