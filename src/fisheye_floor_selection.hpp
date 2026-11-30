#pragma once

#include "panorama/fisheye_floor_preview.hpp"
#include <array>
#include <cstddef>
#include <optional>

namespace panorama::fisheye_cli {
struct RingOrientationEstimate {
    Direction3d down;
    std::array<std::size_t,2> near_samples,far_samples;
    std::array<double,2> near_height,far_height;
    std::size_t chart_width=512;
    int chart_half_field_degrees=33;
    bool used_exposure_witness=false;
};

struct FloorSelection {
    std::size_t attempts = 0;
    std::size_t proven_candidates = 0;
    std::optional<std::size_t> selected_frame;
    std::optional<Direction3d> down;
    std::optional<FloorPreviewGuide> preview_guide;
    std::optional<RingOrientationEstimate> ring_orientation;
};
} // namespace panorama::fisheye_cli
