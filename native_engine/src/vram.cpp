#include "vram.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <vector>

#include "gpu.h"
#include "gpu_limit.h"

namespace vram {
namespace {

namespace fs = std::filesystem;

// Where the numbers came from. Everything except the fused layout was measured on
// the reference box (RTX 3070 Laptop, 8 GiB, CUDA provider, 2026-11-18) as the
// difference between the per-stage `vram: <stage> peak` line and the idle reading
// beside it; nothing here is derived from the weight sizes, because the arena
// holds activations on top of them. The fused layout is not in this store, so it
// is scaled from the roadmap's ratio between the two.
//
// They decide an order, never an admission test: a run is only refused when even
// the largest single service does not fit, and then the message quotes these
// figures so a wrong one is visible instead of mysterious.
const Footprints kFootprints = {
    5.3,  // sam_split: fourteen split graphs, the layout this store ships
    6.3,  // sam_fused: body_loop + hand_loop (tools/merge_sam_graphs.py)
    5.7,  // vggt: fp32 by design, fp16 returns NaN on the CUDA EP; 12 views
    1.7,  // denoise: one Euler step, twenty times (never the stage peak so far)
    3.1,  // hamer: the finger pass, a separate stage
    0.9,  // people: detector + reid together
};

bool regular(const fs::path& path) {
    std::error_code code;
    return fs::is_regular_file(path, code);
}

}  // namespace

const Footprints& footprints() { return kFootprints; }

const char* layout_name(SamLayout layout) {
    switch (layout) {
        case SamLayout::Fused: return "fused";
        case SamLayout::Split: return "split";
        case SamLayout::Auto: break;
    }
    return "auto";
}

const char* layout_label(SamLayout layout) {
    switch (layout) {
        case SamLayout::Fused: return "fused loops";
        case SamLayout::Split: return "per-iteration";
        case SamLayout::Auto: break;
    }
    return "whatever is on disk";
}

Budget budget() {
    Budget result;
    const char* hand = std::getenv("MOCAP_VRAM_BUDGET");
    if (hand != nullptr && *hand != '\0') {
        const unsigned long long bytes = std::strtoull(hand, nullptr, 10);
        if (bytes != 0) {
            result.bytes = bytes;
            result.source = "MOCAP_VRAM_BUDGET";
            return result;
        }
    }
    const size_t capped = gpu_limit::from_environment();
    if (capped != std::numeric_limits<size_t>::max() && capped != 0) {
        result.bytes = static_cast<unsigned long long>(capped);
        result.source = "RGB_MOCAP_GPU_MEM_LIMIT";
        return result;
    }
    const gpu::Info info = gpu::query();
    if (!info.available || info.devices.empty()) return result;
    result.bytes = info.devices[0].total_bytes;
    result.source = "nvml";
    return result;
}

Plan flowhmr_plan(const std::string& sam_models) {
    const Footprints& figures = footprints();
    const fs::path models(sam_models);
    const Budget limit = budget();
    const double allowed =
        limit.bytes == 0 ? 0.0 : static_cast<double>(limit.bytes) / kGiB;
    const auto fits = [allowed](double need) { return allowed <= 0.0 || need <= allowed; };

    // Fastest first: the fused loops run one graph per refinement block, the split
    // layout runs forty-one sessions. Both are only offered when their graphs are
    // on disk.
    struct Choice {
        SamLayout layout;
        double need;
    };
    std::vector<Choice> choices;
    if (regular(models / "body_loop.onnx") && regular(models / "hand_loop.onnx"))
        choices.push_back({SamLayout::Fused, figures.sam_fused});
    if (regular(models / "decoder_layer0.onnx"))
        choices.push_back({SamLayout::Split, figures.sam_split});
    // Neither set is present: let the service decide from what it finds, which is
    // what the stage did before this planner existed. The estimate is the larger
    // of the two layouts, because guessing low is what fails a run.
    if (choices.empty()) choices.push_back({SamLayout::Auto, figures.sam_fused});

    Plan plan;
    const Choice* picked = nullptr;
    for (const Choice& choice : choices) {
        if (fits(choice.need + figures.vggt)) {
            picked = &choice;
            plan.overlap_sam_with_camera = true;
            break;
        }
    }
    if (picked == nullptr) {
        for (const Choice& choice : choices) {
            if (fits(choice.need)) {
                picked = &choice;
                plan.overlap_sam_with_camera = false;
                break;
            }
        }
    }
    char line[320];
    if (picked == nullptr) {
        // What the stage cannot do without: its largest single service.
        double smallest = 0.0;
        for (const Choice& choice : choices)
            smallest = smallest == 0.0 ? std::max(choice.need, figures.vggt)
                                       : std::min(smallest, std::max(choice.need, figures.vggt));
        std::snprintf(line, sizeof(line),
                      "vram: FlowHMR needs at least %.1f GiB on the card and the budget is "
                      "%.1f GiB (%s); not starting any model",
                      smallest, allowed, limit.source.c_str());
        plan.sam_layout = choices.front().layout;
        plan.fits = false;
        plan.peak_gib = smallest;
        plan.text = line;
        return plan;
    }
    plan.sam_layout = picked->layout;
    plan.peak_gib = plan.overlap_sam_with_camera ? picked->need + figures.vggt : picked->need;
    if (allowed <= 0.0) {
        std::snprintf(line, sizeof(line),
                      "vram: the card size is unknown; loading SAM (%s, %.1f GiB) while the "
                      "camera solves",
                      layout_label(picked->layout), picked->need);
    } else if (plan.overlap_sam_with_camera) {
        std::snprintf(line, sizeof(line),
                      "vram: SAM (%s, %.1f GiB) and VGGT (%.1f GiB) fit the %.1f GiB budget "
                      "(%s); loading SAM while the camera solves",
                      layout_label(picked->layout), picked->need, figures.vggt, allowed,
                      limit.source.c_str());
    } else {
        std::snprintf(line, sizeof(line),
                      "vram: SAM (%s, %.1f GiB) and VGGT (%.1f GiB) do not both fit the "
                      "%.1f GiB budget (%s); loading them one after the other",
                      layout_label(picked->layout), picked->need, figures.vggt, allowed,
                      limit.source.c_str());
    }
    plan.text = line;
    return plan;
}

int view_budget(unsigned long long bytes) {
    if (bytes == 0) return 127;
    const double gib = static_cast<double>(bytes) / kGiB;
    return std::max(8, std::min(127, static_cast<int>((gib - 5.6) / 0.15)));
}

}  // namespace vram
