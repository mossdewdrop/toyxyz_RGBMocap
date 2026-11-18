#include "placement.h"

#include <algorithm>
#include <cmath>

namespace placement {
namespace {

constexpr double kOrthonormalTolerance = 2e-4;
constexpr double kDegenerateHeading = 1e-5;

void multiply(const double first[9], const double second[9], double out[9]) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int index = 0; index < 3; ++index)
                sum += first[row * 3 + index] * second[index * 3 + column];
            out[row * 3 + column] = sum;
        }
}

void transpose(const double matrix[9], double out[9]) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column) out[row * 3 + column] = matrix[column * 3 + row];
}

void apply(const double matrix[9], const double vector[3], double out[3]) {
    for (int row = 0; row < 3; ++row)
        out[row] = matrix[row * 3 + 0] * vector[0] + matrix[row * 3 + 1] * vector[1] +
                   matrix[row * 3 + 2] * vector[2];
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) return values[middle];
    return (values[middle - 1] + values[middle]) * 0.5;
}

bool finite(const double* values, int count) {
    for (int index = 0; index < count; ++index)
        if (!std::isfinite(values[index])) return false;
    return true;
}

bool finite(const float* values, int count) {
    for (int index = 0; index < count; ++index)
        if (!std::isfinite(values[index])) return false;
    return true;
}

}  // namespace

bool wv_basis(const double rotation[9], double basis[9], std::string& error) {
    if (!finite(rotation, 9)) {
        error = "invalid FlowHMR camera rotation";
        return false;
    }
    double transposed[9];
    transpose(rotation, transposed);
    double product[9];
    multiply(transposed, rotation, product);
    const double identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int index = 0; index < 9; ++index)
        if (std::abs(product[index] - identity[index]) > kOrthonormalTolerance) {
            error = "invalid FlowHMR camera rotation";
            return false;
        }
    const double determinant = rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7]) -
                               rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6]) +
                               rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]);
    if (std::abs(determinant - 1.0) > kOrthonormalTolerance) {
        error = "invalid FlowHMR camera rotation";
        return false;
    }
    // The camera's forward axis is its third row: R transposed applied to the
    // camera's own Z. The heading is the upright frame that looks along it.
    const double forward[3] = {rotation[6], rotation[7], rotation[8]};
    double right[3] = {forward[2], 0.0, -forward[0]};  // cross(world up, forward)
    const double length = std::sqrt(right[0] * right[0] + right[2] * right[2]);
    if (length < kDegenerateHeading) {
        error = "the FlowHMR ground heading is undefined for a vertical camera; "
                "use a different take";
        return false;
    }
    right[0] /= length;
    right[2] /= length;
    const double heading[3] = {-right[2], 0.0, right[0]};  // cross(right, world up)
    for (int axis = 0; axis < 3; ++axis) {
        basis[axis] = right[axis];
        basis[3 + axis] = axis == 1 ? 1.0 : 0.0;
        basis[6 + axis] = heading[axis];
    }
    return true;
}

bool fit(const std::vector<double>& pelvis, const std::vector<float>& cameras,
         const std::vector<float>& anchors, const double scene_first[9], Fit& out,
         std::string& error) {
    const size_t frames = pelvis.size() / 3;
    if (frames == 0 || pelvis.size() != frames * 3 || cameras.size() != frames * 16 ||
        !finite(pelvis.data(), static_cast<int>(pelvis.size()))) {
        error = "invalid FlowHMR placement frames";
        return false;
    }
    const size_t count = anchors.size() / 4;
    if (anchors.size() != count * 4 || count == 0 || count > kAnchorFrames ||
        !finite(anchors.data(), static_cast<int>(anchors.size()))) {
        error = "no valid SAM placement anchors; reconstruct body features before "
                "preparing the preview";
        return false;
    }
    // Anchor rows are [frame, x, y, z]: whole frame numbers, unique, inside the
    // head of the clip, and in front of the camera.
    const size_t limit = std::min<size_t>(frames, static_cast<size_t>(kAnchorFrames));
    std::vector<double> ids;
    for (size_t index = 0; index < count; ++index) {
        const double frame = anchors[index * 4];
        if (!std::isfinite(frame) || frame != std::round(frame) || frame < 0.0 ||
            static_cast<double>(limit) <= frame || anchors[index * 4 + 3] <= kMinimumDepth) {
            error = "invalid SAM placement anchor indices or depth";
            return false;
        }
        ids.push_back(frame);
    }
    std::vector<double> sorted(ids);
    std::sort(sorted.begin(), sorted.end());
    for (size_t index = 1; index < sorted.size(); ++index)
        if (sorted[index] == sorted[index - 1]) {
            error = "invalid SAM placement anchor indices or depth";
            return false;
        }

    double scene_basis[9];
    if (!wv_basis(scene_first, scene_basis, error)) return false;
    double local[9];
    const double first[9] = {cameras[0], cameras[1], cameras[2],
                             cameras[4], cameras[5], cameras[6],
                             cameras[8], cameras[9], cameras[10]};
    if (!wv_basis(first, local, error)) return false;
    // Transport this take's heading into the scene heading.
    double transposed_local[9];
    transpose(local, transposed_local);
    double rotation[9];
    multiply(scene_basis, transposed_local, rotation);

    // The camera rotation expressed in the scene basis, for every frame.
    double transposed_scene[9];
    transpose(scene_basis, transposed_scene);
    std::vector<double> scene_cameras(frames * 9, 0.0);
    for (size_t frame = 0; frame < frames; ++frame) {
        double take[9];
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                take[row * 3 + column] =
                    cameras[frame * 16 + row * 4 + column];
        multiply(take, transposed_scene, &scene_cameras[frame * 9]);
    }
    for (const double id : ids) {
        // The reference validates the take's own rotation here, not the one it
        // derives: a rotation that is not rigid cannot have a heading.
        double take[9];
        const size_t frame = static_cast<size_t>(id);
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                take[row * 3 + column] = cameras[frame * 16 + row * 4 + column];
        double checked[9];
        if (!wv_basis(take, checked, error)) return false;
    }

    // Per anchor: the scene-frame position that projects onto it, minus the
    // rotated pelvis there. The offset is the median, so one bad anchor cannot
    // drag the actor across the scene.
    std::vector<double> difference_x, difference_y, difference_z;
    for (size_t index = 0; index < count; ++index) {
        const size_t frame = static_cast<size_t>(ids[index]);
        const double anchor[3] = {anchors[index * 4 + 1], anchors[index * 4 + 2],
                                  anchors[index * 4 + 3]};
        double rotated[3];
        const double pelvis_frame[3] = {pelvis[frame * 3], pelvis[frame * 3 + 1],
                                        pelvis[frame * 3 + 2]};
        apply(rotation, pelvis_frame, rotated);
        // Re-projected point: camera transposed applied to the anchor.
        double reprojected[3];
        const double* camera = &scene_cameras[frame * 9];
        for (int axis = 0; axis < 3; ++axis)
            reprojected[axis] = camera[0 * 3 + axis] * anchor[0] +
                                camera[1 * 3 + axis] * anchor[1] +
                                camera[2 * 3 + axis] * anchor[2];
        difference_x.push_back(reprojected[0] - rotated[0]);
        difference_y.push_back(reprojected[1] - rotated[1]);
        difference_z.push_back(reprojected[2] - rotated[2]);
    }
    double offset[3] = {median(difference_x), median(difference_y), median(difference_z)};
    const double height = -offset[1];
    offset[1] = 0.0;

    double residual_total = 0.0, residual_worst = 0.0;
    for (size_t index = 0; index < count; ++index) {
        const size_t frame = static_cast<size_t>(ids[index]);
        double rotated[3];
        const double pelvis_frame[3] = {pelvis[frame * 3], pelvis[frame * 3 + 1],
                                        pelvis[frame * 3 + 2]};
        apply(rotation, pelvis_frame, rotated);
        const double shifted[3] = {rotated[0] + offset[0], rotated[1] - height,
                                   rotated[2] + offset[2]};
        double projected[3];
        apply(&scene_cameras[frame * 9], shifted, projected);
        const double dx = projected[0] - anchors[index * 4 + 1];
        const double dy = projected[1] - anchors[index * 4 + 2];
        const double dz = projected[2] - anchors[index * 4 + 3];
        const double norm = std::sqrt(dx * dx + dy * dy + dz * dz);
        residual_total += norm;
        residual_worst = std::max(residual_worst, norm);
    }

    for (int index = 0; index < 9; ++index) {
        out.rotation[index] = rotation[index];
        out.scene_basis[index] = scene_basis[index];
    }
    for (int axis = 0; axis < 3; ++axis) out.offset[axis] = offset[axis];
    out.camera_height = height;
    out.residual_mean = residual_total / static_cast<double>(count);
    out.residual_max = residual_worst;
    return true;
}

void place_translation(const Fit& fit, const double rest[3], int frames, const float* trans,
                       std::vector<float>& out) {
    out.assign(static_cast<size_t>(frames) * 3, 0.0f);
    for (int frame = 0; frame < frames; ++frame) {
        const double pelvis[3] = {static_cast<double>(trans[frame * 3]) + rest[0],
                                  static_cast<double>(trans[frame * 3 + 1]) + rest[1],
                                  static_cast<double>(trans[frame * 3 + 2]) + rest[2]};
        double rotated[3];
        apply(fit.rotation, pelvis, rotated);
        for (int axis = 0; axis < 3; ++axis)
            out[static_cast<size_t>(frame) * 3 + axis] = static_cast<float>(
                rotated[axis] - rest[axis] + fit.offset[axis]);
    }
}

bool scene_camera(const double rotation[9], double camera_height, double out[16],
                  std::string& error) {
    double basis[9];
    if (!wv_basis(rotation, basis, error)) return false;
    double transposed[9];
    transpose(basis, transposed);
    double view[9];
    multiply(rotation, transposed, view);
    // The camera stands at the camera height above the shared floor.
    const double eye[3] = {0.0, camera_height, 0.0};
    double shifted[3];
    apply(view, eye, shifted);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column)
            out[row * 4 + column] = view[row * 3 + column];
        out[row * 4 + 3] = -shifted[row];
        out[12 + row] = 0.0;
    }
    out[15] = 1.0;
    return true;
}

}  // namespace placement
