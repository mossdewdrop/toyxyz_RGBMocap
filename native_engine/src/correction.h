// Motion correction: the contact layer that decides what the solver may lock.
//
// The Kimodo solver itself is reused as-is; everything here is the glue that
// reads the inferred sole probes and turns them into stance intervals, flight
// airs and per-frame contact strength. Mirrors `mocap/correction.py`.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace correction {

// Locking presets, shared with the GUI and the worker.
struct Preset {
    double confidence = 0.65;   // entry threshold for a stance
    double release = 0.65;      // threshold that may keep a stance alive
    double minimum = 0.06;      // shortest stance, in seconds
    double ramp = 0.1;          // release ramp, in seconds
    double anchor_drift = 0.12; // anchor travel before a handoff, in metres
    double strength = 1.0;      // how much of the target the solver holds
    double gap = 0.0;           // longest grounded dropout that may be bridged
};

// Returns false for an unknown name.
bool preset(const std::string& name, Preset& out);

// Half-open frame runs of `mask`, in order.
std::vector<std::array<int, 2>> intervals(const std::vector<bool>& mask);

// Per-frame contact strength for the solved segments (start, end, foot).
void contact_strength(const std::vector<std::array<int, 3>>& segments, int frames,
                      const Preset& settings, std::vector<double>& out);

// Which frames each foot may be locked on: confident, near the floor, moving
// slowly, long enough to be a stance and never inside a flight arc. `floor` is
// ignored when `has_floor` is false, in which case it is inferred from the data.
// `probabilities` holds frames * 4 contact probabilities (two per foot).
void stance(const std::vector<std::array<double, 3>>& probes,
            const std::vector<double>& probabilities, int frames, double fps,
            const Preset& settings, bool has_floor, double floor,
            std::vector<std::array<bool, 2>>& active);

// One contact interval: a stance split wherever the source travels further than
// the preset's anchor drift, so a walking actor gets a fresh pin per step.
struct Segment {
    int foot = 0;
    int start = 0;
    int end = 0;
    std::array<double, 3> anchor{0.0, 0.0, 0.0};
    std::array<double, 3> anchor_end{0.0, 0.0, 0.0};
    double continuity_adjustment = 0.0;  // metres, explicit-timing coupling only
    bool has_handoff = false;            // automatic travel handoff window
    std::array<int, 2> handoff{0, 0};
};

// Everything the solver needs, resolved once before windowing.
struct Plan {
    std::vector<std::array<bool, 2>> active;
    std::vector<std::array<std::array<double, 3>, 2>> anchors;
    std::vector<std::array<std::array<double, 3>, 2>> support;
    std::vector<std::array<double, 3>> shift;
    std::vector<Segment> segments;
    // Per-frame support weights (frames * 2), for the published diagnosis.
    std::vector<std::array<double, 2>> weights;
    double floor = 0.0;
};

// Contact phases, anchored sole trajectories, the physical floor and the root
// shift that grounds them. Mirrors `prepare_contacts(..., mode='flat')`. When
// `ranges` is supplied the user's timing replaces the detected stances and each
// interval keeps one anchor.
bool prepare(const std::vector<std::array<double, 3>>& probes,
             const std::vector<double>& probabilities, int frames, double fps,
             const Preset& settings, bool has_floor, double floor, Plan& out,
             const std::array<std::vector<std::array<int, 2>>, 2>* ranges = nullptr);

// Rejects bounded flight only when its raised arc holds no stable stance, so an
// up/down staircase is not read as airborne. `active` is frames * 2.
void flight_mask(const std::vector<std::array<double, 3>>& probes, int frames, double fps,
                 const std::vector<std::array<bool, 2>>& active, std::vector<bool>& flight);

// Source-relative 3D stances: each stance keeps its own height, there is no
// global floor and the root is not shifted. Mirrors
// `multilevel_contacts.prepare`.
bool prepare_levels(const std::vector<std::array<double, 3>>& probes,
                    const std::vector<double>& probabilities, int frames, double fps,
                    const Preset& settings, Plan& out);

// Cubic Hermite interior samples matching endpoint values and velocities.
void hermite(const std::array<double, 3>& left, const std::array<double, 3>& left_velocity,
             const std::array<double, 3>& right, const std::array<double, 3>& right_velocity,
             int count, std::vector<std::array<double, 3>>& out);

// Couples neighbouring stance pins across a very short release gap. Only
// constant XZ translations are allowed, each bounded to 12 cm.
void couple_anchors(std::vector<std::array<std::array<double, 3>, 2>>& anchors,
                    const std::vector<std::array<std::array<double, 3>, 2>>& support,
                    std::vector<Segment>& segments, double fps);

// Frames an automatic travel handoff covers, as `prepare` marks them.
void handoff_mask(const std::vector<Segment>& segments, int frames,
                  std::vector<std::array<bool, 2>>& mask);

// Interpolates the translation of an automatically chosen anchor so a drift
// limit reset does not teleport the pin.
void smooth_auto_handoffs(std::vector<std::array<std::array<double, 3>, 2>>& anchors,
                          const std::vector<std::array<double, 3>>& probes,
                          const std::vector<std::array<double, 2>>& weights,
                          std::vector<Segment>& segments, int frames, double fps);

// Carries the stance correction into the neighbouring swing frames without
// inventing a new contact.
void contact_offsets(const std::vector<std::array<double, 3>>& probes,
                     const std::vector<std::array<bool, 2>>& active,
                     const std::vector<std::array<std::array<double, 3>, 2>>& anchors,
                     const std::vector<std::array<std::array<double, 3>, 2>>& support,
                     const std::vector<std::array<double, 3>>& shift,
                     const std::vector<Segment>& segments, int frames, double fps,
                     const std::vector<double>& strength, const std::vector<bool>& flight,
                     std::vector<std::array<std::array<double, 3>, 2>>& offsets,
                     std::vector<std::array<bool, 2>>& transition);

// Finite C1 blend back to the observed free trajectory outside contact.
void free_follow_weights(const std::vector<std::array<bool, 2>>& active,
                         const std::vector<std::array<bool, 2>>& transition, int frames,
                         std::vector<std::array<double, 2>>& out);

// XZ speed of the same weighted material during each contact edge.
struct Slip {
    bool has_speed = false;
    double maximum = 0.0;
    double p95 = 0.0;
};
void material_slip(const std::vector<std::array<double, 3>>& before,
                   const std::vector<std::array<double, 3>>& after,
                   const std::vector<std::array<bool, 2>>& active,
                   const std::vector<std::array<double, 2>>& weights, int frames, double fps,
                   Slip& before_slip, Slip& after_slip);

// Heel/forefoot material weights from geometry alone: 0.5 is a flat foot, and a
// small deadband keeps skin noise from reading as a pressure transfer. Smoothing
// happens inside each stance, never across an airborne gap.
void support_weights(const std::vector<std::array<double, 3>>& probes,
                     const std::vector<std::array<bool, 2>>& active, int frames, double fps,
                     std::vector<std::array<double, 2>>& weights);

// Contact point per foot: the weighted material point, whose height is the lower
// sole rather than the ankle joint.
void support_points(const std::vector<std::array<double, 3>>& probes,
                    const std::vector<std::array<double, 2>>& weights, int frames,
                    std::vector<std::array<std::array<double, 3>, 2>>& points);

// Continuous no-slip roll path for one foot over one stance. `patches` holds the
// two sole samples per frame. With fixed weights this is a world anchor; while
// the foot rolls the contact location moves but the planted material does not.
void rolling_anchor(const std::vector<std::array<std::array<double, 3>, 2>>& patches,
                    const std::vector<double>& weights, double floor,
                    std::vector<std::array<double, 3>>& path);

// True while both feet are in a bounded flight arc: an observed rise and a
// landing afterwards, filtered locally so slow height drift is not a jump.
// `probes` is frames * 4 sole samples (two per foot).
void airborne_excursions(const std::vector<std::array<double, 3>>& probes, int frames, double fps,
                         std::vector<bool>& flight);

}  // namespace correction
