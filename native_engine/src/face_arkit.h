// The face stage's 24 channels as ARKit blendshape weights.
//
// The stage reports motion in its own terms (a blink, a squint, a gaze direction); a blendshape
// head — the ARKit 52 set every face-capture asset uses — speaks in named weights. This is the
// mapping between them, kept in one place so the export, the checks and any future viewer agree.
//
// Three of the stage's channels are not blendshapes: head yaw, pitch and roll are a pose. They are
// reported as such rather than folded into a weight that would pretend to rotate a head.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "artifacts.h"

namespace face_arkit {

// One destination weight: the ARKit blendshape name, the source channel and a scale. A channel that
// drives two weights (a wide mouth, a gaze that moves both eyes in opposite directions) appears
// twice; a side pair keeps its own weight.
struct Weight {
    const char* name;
    int channel;
    double scale;
};

const std::vector<Weight>& weights();

// Head pose channels the mapping cannot express, by name.
const std::vector<std::string>& pose_channels();

// `values` is frames * 24, channels in `face::names()` order. Returns frames * weights().size(),
// clamped to 0..1, in `weights()` order.
std::vector<float> compute(const std::vector<float>& values, int64_t frames);

// Names the model does not have, in weights() order — a weight the head cannot show is skipped
// rather than written as if it existed.
std::vector<std::string> missing(const std::vector<std::string>& model_names);

}  // namespace face_arkit
