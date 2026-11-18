// What this run may put on the card, and what the FlowHMR chain should load.
//
// A service holds its models for the whole life of its process, and the stages
// are separate processes, so residency is already task-scoped: a stage that ends
// takes its service down with it. The one place that was not respected is the
// FlowHMR stage, which used to start SAM early so its ten seconds of graph loading
// overlapped the camera solve. On a card that cannot hold both services at once
// that overlap is what failed the run, so the order is decided here from the
// measured footprint of each service instead of being fixed in the code.
#pragma once

#include <string>

namespace vram {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

struct Budget {
    // 0 means the card is unknown: no plan is imposed and nothing is refused.
    unsigned long long bytes = 0;
    std::string source;  // the variable or probe the number came from, for the log
};

// `MOCAP_VRAM_BUDGET` (decimal bytes, as `RGB_MOCAP_GPU_MEM_LIMIT` is) overrides
// everything, then the arena cap the server applied, then the whole card.
Budget budget();

// Device memory a loaded service holds, in GiB. Measured where noted in vram.cpp;
// the numbers are only used to choose an order, never as a hard admission test.
struct Footprints {
    double sam_split;
    double sam_fused;
    double vggt;
    double denoise;
    double hamer;
    double people;
};
const Footprints& footprints();

enum class SamLayout { Auto, Fused, Split };
// The value `sam_service --layout` takes.
const char* layout_name(SamLayout layout);
// The same choice as a person would name it, for the log.
const char* layout_label(SamLayout layout);

struct Plan {
    SamLayout sam_layout = SamLayout::Auto;
    // True when SAM may load while the camera solves. False means SAM is started
    // only after VGGT has been stopped, which costs its load time but halves the peak.
    bool overlap_sam_with_camera = true;
    double peak_gib = 0.0;
    // False when even the largest single service does not fit: the stage must not
    // start a model, and `text` says how much it needs and how much there is.
    bool fits = true;
    std::string text;  // one line, meant to be printed as it is
};

// Chooses the SAM graph set and the loading order for `sam_models`.
Plan flowhmr_plan(const std::string& sam_models);

// Sampled camera views a budget holds at once: the model has a fixed footprint
// and every view adds an activation set.
int view_budget(unsigned long long bytes);

}  // namespace vram
