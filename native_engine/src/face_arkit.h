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

// The whole ARKit 1.0 blendshape set in Apple's own order. `weights()` drives 28 of the 52;
// a consumer expects the complete set, so the export writes every name and leaves a zero where
// this stage has no channel for it.
const std::vector<std::string>& canonical();

// The side-aware comparison key: case, underscores and the two spellings of a side — `_L`/`L`
// (Blender, Unreal) and `Left` (Apple's API) — collapse to one form, so a head or a target
// vocabulary named either way meets the mapping. Two names with the same key are one weight.
std::string key(const std::string& name);

// Head pose channels the mapping cannot express, by name.
const std::vector<std::string>& pose_channels();

// The MMD morph aliases: the Japanese morph names a PMX ships, and the ARKit weights that
// drive each. A pair takes the larger of the two, so a one-sided blink still shows.
// vmd_export writes its VMD morph keys from this, and face_arkit_export --mmd-morphs fills
// a PMX rig's own vocabulary from it, so both sinks share one table.
struct MmdMorph {
    const char* morph;   // the PMX morph name
    const char* first;   // an ARKit weight name
    const char* second;  // the pair's other side, or nullptr
};

const std::vector<MmdMorph>& mmd_morphs();

// `values` is frames * 24, channels in `face::names()` order. Returns frames * weights().size(),
// clamped to 0..1, in `weights()` order.
std::vector<float> compute(const std::vector<float>& values, int64_t frames);

// Names the model does not have, in weights() order — a weight the head cannot show is skipped
// rather than written as if it existed.
std::vector<std::string> missing(const std::vector<std::string>& model_names);

}  // namespace face_arkit
