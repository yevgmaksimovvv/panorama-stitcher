#pragma once

#include "fisheye_seam_neighbourhood.hpp"

namespace panorama::fisheye_cli {

// Each confirmed query is evaluated at its original chart coordinate.
SeamNeighbourhoodReview replay_wide_factory_seams(const std::filesystem::path& directory,
    std::span<const std::uint8_t> selected_png,const RgbImage& owners,
    std::span<const RgbImage* const> sources,const SeamSourceProjection& project,
    SeamNeighbourhoodGrid grid,std::span<const SeamLandmark> fixed);
} // namespace panorama::fisheye_cli
