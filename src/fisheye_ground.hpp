#pragma once

#include "fisheye_floor_selection.hpp"

#include <filesystem>
#include <iosfwd>
#include <optional>
#include <vector>

namespace panorama::fisheye_cli {

struct FloorRequest {
    using Path = std::filesystem::path;
    Path run, output;
    std::vector<Path> originals;
    std::optional<Path> base_seams; // Absent selects retained seams when available.
    std::optional<Path> chosen_rig;
    bool request_preview_guide = false;
    bool measure_orientation = false;
};

// Writes per-frame evidence under output and the auto-floor JSON to report.
// A preview guide alone never selects a frame or permits publication.
FloorSelection select_floor(const FloorRequest &request, std::ostream &report);

// Persist the same report as auto-floor.json in the prepared output directory.
FloorSelection select_floor_and_save(const FloorRequest &request);

} // namespace panorama::fisheye_cli
