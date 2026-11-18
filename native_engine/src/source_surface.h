// Selected-source surface sampling for the export stages.
//
// Eight anatomy patches, four sample groups each, are averaged from a registered
// SMPL-X surface: the export roll pass reads those directions instead of guessing
// a limb plane. Mirrors `mocap/source_surface.py`; the patch table is the same
// landmark selection, transcribed for SMPL-X topology.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace source_surface {

// The two registered topologies the patch tables cover.
enum class Topology { Smplx, Smplh };

// The unique vertex indices the patches reference, plus the position of each
// patch group's five vertices inside that list.
void layout(Topology topology, std::vector<int>& ids,
            std::vector<std::array<int, 5>>& lookup);

// Averages the selected surface samples into (frames, 8, 4, 3) directions.
// `packed` is the registered surface basis: template, shape blend, pose blend and
// the 55 skinning weights; `frames` is frames * 1389 (55 blended 4x4 transforms,
// 486 pose features, 20 shape features and one translation). Mirrors
// `smplx_endpoints`, minus the project bookkeeping.
bool sample(const float* packed, size_t packed_values, int vertex_count, const float* frames,
            int count, std::vector<std::array<double, 3>>& out, std::string& error);

// Averages an already-evaluated SMPL-H surface (frames, 6890, 3) into the eight
// patch directions. Mirrors `native_endpoints`, which needs no packed asset.
bool native_endpoints(const float* surface, int frames, std::vector<std::array<double, 3>>& out,
                      std::string& error);

// Reads the packed asset and frame array from disk and samples them.
bool smplx_endpoints(const std::string& asset_path, const std::string& frames_path, int count,
                     std::vector<std::array<double, 3>>& out, std::string& error);

}  // namespace source_surface
