#pragma once

#include "panorama/fisheye_plane.hpp"

namespace panorama {
struct FloorGainSample {
    Point2d fixed_position, moved_position;
    FloorRgb fixed, moved;
};
struct FisheyeFloorGain {
    FloorRgb multiplier{1, 1, 1};
    std::size_t training = 0, validation = 0, prior_pass = 0, corrected_pass = 0;
};

// Deterministic angular neighbourhood of the connected gap, restricted to
// sphere cells with an original owner. Any seed in the same gap gives the
// same sequence. The caller supplies the measured plane/optical support.
std::vector<std::size_t> fisheye_floor_gain_overlap(const RgbImage &owners, std::size_t seed);
// Both native tap sets must lie wholly within the same training or checking
// partition. Only training observations contribute to the robust gain.
std::optional<FisheyeFloorGain> fit_fisheye_floor_gain(std::span<const FloorGainSample> samples);
std::optional<FloorRgb> apply_fisheye_floor_gain(FloorRgb raw, const FloorRgb &gain);
} // namespace panorama
