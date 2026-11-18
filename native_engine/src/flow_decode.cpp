#include "flow_decode.h"

#include <cstring>

namespace flow {
namespace {

constexpr int kJoints = 52;
constexpr int kShapes = 16;
constexpr int kContacts = 4;
constexpr int kLatentDim = 491;

// Statistics are stored as flat float arrays; take exactly what the block needs.
bool fetch(const artifacts::Archive& stats, const char* name, size_t count,
           std::vector<float>& out, std::string& error) {
    const artifacts::Array* array = stats.find(name);
    if (array == nullptr) {
        error = std::string("decode statistics are missing ") + name;
        return false;
    }
    if (array->dtype != artifacts::Dtype::F32) {
        error = std::string(name) + " must be float32";
        return false;
    }
    const size_t available = array->bytes.size() / sizeof(float);
    if (available < count) {
        error = std::string(name) + " is shorter than expected";
        return false;
    }
    out.assign(array->f32(), array->f32() + count);
    return true;
}

}  // namespace

bool decode(const float* latent, int frames, const artifacts::Archive& stats, float fps,
            Motion& motion, std::string& error) {
    std::vector<float> vel_mean, vel_std, pos_mean, pos_std;
    std::vector<float> joints_mean, joints_std, rot_mean, rot_std;
    std::vector<float> shape_mean, shape_std, contact_mean, contact_std;
    std::vector<float> j_template, j_shapedirs;
    if (!fetch(stats, "smooth_root_vel_mean", 3, vel_mean, error) ||
        !fetch(stats, "smooth_root_vel_std", 3, vel_std, error) ||
        !fetch(stats, "smooth_root_pos_mean", 3, pos_mean, error) ||
        !fetch(stats, "smooth_root_pos_std", 3, pos_std, error) ||
        !fetch(stats, "local_joints_positions_mean", kJoints * 3, joints_mean, error) ||
        !fetch(stats, "local_joints_positions_std", kJoints * 3, joints_std, error) ||
        !fetch(stats, "local_rot_data_mean", kJoints * 6, rot_mean, error) ||
        !fetch(stats, "local_rot_data_std", kJoints * 6, rot_std, error) ||
        !fetch(stats, "rep_shapes_mean", kShapes, shape_mean, error) ||
        !fetch(stats, "rep_shapes_std", kShapes, shape_std, error) ||
        !fetch(stats, "rep_foot_contacts_mean", kContacts, contact_mean, error) ||
        !fetch(stats, "rep_foot_contacts_std", kContacts, contact_std, error) ||
        !fetch(stats, "j_shapedirs", kJoints * 3 * kShapes, j_shapedirs, error))
        return false;
    const artifacts::Array* template_array = stats.find("j_template");
    if (template_array == nullptr || template_array->count() < kJoints * 3) {
        error = "decode statistics are missing j_template";
        return false;
    }
    const float* unit = template_array->f32();
    const float scale = fps > 0.0f ? fps : 30.0f;

    motion.frames = frames;
    motion.rot6d.assign(static_cast<size_t>(frames) * kJoints * 6, 0.0f);
    motion.shapes.assign(kShapes, 0.0f);
    motion.trans.assign(static_cast<size_t>(frames) * 3, 0.0f);
    motion.root_rot6d.assign(static_cast<size_t>(frames) * 6, 0.0f);
    motion.body_rot6d.assign(static_cast<size_t>(frames) * (kJoints - 1) * 6, 0.0f);
    motion.local_joints_positions.assign(static_cast<size_t>(frames) * kJoints * 3, 0.0f);
    motion.foot_contacts.assign(static_cast<size_t>(frames) * kContacts, 0.0f);
    motion.smooth_root_pos.assign(static_cast<size_t>(frames) * 3, 0.0f);
    motion.pelvis_world.assign(static_cast<size_t>(frames) * 3, 0.0f);

    // Root velocity (x, z) and height (y) are integrated into a trajectory.
    double root_x = 0.0, root_z = 0.0;
    for (int frame = 0; frame < frames; ++frame) {
        const float* values = latent + static_cast<size_t>(frame) * kLatentDim;
        if (frame > 0) {
            const double velocity_x = values[0] * vel_std[0] + vel_mean[0];
            const double velocity_z = values[1] * vel_std[2] + vel_mean[2];
            root_x += velocity_x / scale;
            root_z += velocity_z / scale;
        }
        float* position = &motion.smooth_root_pos[static_cast<size_t>(frame) * 3];
        position[0] = static_cast<float>(root_x);
        position[1] = values[2] * pos_std[1] + pos_mean[1];
        position[2] = static_cast<float>(root_z);
    }

    for (int frame = 0; frame < frames; ++frame) {
        const float* values = latent + static_cast<size_t>(frame) * kLatentDim;
        for (int joint = 0; joint < kJoints; ++joint) {
            float* point = &motion.local_joints_positions[
                (static_cast<size_t>(frame) * kJoints + joint) * 3];
            for (int axis = 0; axis < 3; ++axis) {
                const size_t index = static_cast<size_t>(joint) * 3 + axis;
                point[axis] = values[3 + index] * joints_std[index] + joints_mean[index];
            }
            float* rotation = &motion.rot6d[(static_cast<size_t>(frame) * kJoints + joint) * 6];
            for (int axis = 0; axis < 6; ++axis) {
                const size_t index = static_cast<size_t>(joint) * 6 + axis;
                rotation[axis] = values[159 + index] * rot_std[index] + rot_mean[index];
            }
        }
        // Shapes are repeated per frame; the decode keeps their temporal mean.
        for (int axis = 0; axis < kShapes; ++axis)
            motion.shapes[axis] += (values[471 + axis] * shape_std[axis] + shape_mean[axis]) /
                                   static_cast<float>(frames);
        for (int index = 0; index < kContacts; ++index)
            motion.foot_contacts[static_cast<size_t>(frame) * kContacts + index] =
                values[487 + index] * contact_std[index] + contact_mean[index];
    }

    // Pelvis: local joint 0 shifted by the integrated horizontal trajectory.
    for (int frame = 0; frame < frames; ++frame) {
        const float* joint = &motion.local_joints_positions[static_cast<size_t>(frame) * kJoints * 3];
        const float* position = &motion.smooth_root_pos[static_cast<size_t>(frame) * 3];
        float* pelvis = &motion.pelvis_world[static_cast<size_t>(frame) * 3];
        pelvis[0] = joint[0] + position[0];
        pelvis[1] = joint[1];
        pelvis[2] = joint[2] + position[2];
    }

    // Rest pelvis for this shape, so trans is pelvis_world minus the rest joint.
    double rest[3] = {unit[0], unit[1], unit[2]};
    for (int axis = 0; axis < 3; ++axis)
        for (int shape = 0; shape < kShapes; ++shape)
            rest[axis] += motion.shapes[shape] *
                          j_shapedirs[static_cast<size_t>(axis) * kShapes + shape];
    for (int frame = 0; frame < frames; ++frame) {
        const float* pelvis = &motion.pelvis_world[static_cast<size_t>(frame) * 3];
        for (int axis = 0; axis < 3; ++axis)
            motion.trans[static_cast<size_t>(frame) * 3 + axis] =
                static_cast<float>(pelvis[axis] - rest[axis]);
        std::memcpy(&motion.root_rot6d[static_cast<size_t>(frame) * 6],
                    &motion.rot6d[static_cast<size_t>(frame) * kJoints * 6], sizeof(float) * 6);
        for (int joint = 1; joint < kJoints; ++joint)
            std::memcpy(&motion.body_rot6d[(static_cast<size_t>(frame) * (kJoints - 1) +
                                            (joint - 1)) * 6],
                        &motion.rot6d[(static_cast<size_t>(frame) * kJoints + joint) * 6],
                        sizeof(float) * 6);
    }
    return true;
}

}  // namespace flow
