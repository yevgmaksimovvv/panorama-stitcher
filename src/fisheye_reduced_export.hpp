#pragma once

#include "fisheye_nadir_view.hpp"

#include <filesystem>
#include <span>
#include <string_view>

namespace panorama::fisheye_cli {

// Publish the half-size preview of a full, already verified original-floor
// result. The full-resolution verification assets remain in their own grid.
void write_reduced_registered_floor(const std::filesystem::path &reference,
    const std::filesystem::path &output,std::string_view selected,std::size_t width,
    std::size_t source_frame,const std::optional<VerifiedHorizon> &horizon,
    std::span<const RegisteredFloorGradientRange> reference_ranges);

} // namespace panorama::fisheye_cli
