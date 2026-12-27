#pragma once
#include "panorama/filters.hpp"
#include "panorama/harris.hpp"

namespace panorama::detail {
// Descriptors use sigma 1 even when Harris has different pre-smoothing.
struct OrientedHarrisLevel {
    FloatImage response;
    FloatImage smoothed;
    SobelResult gradients;
};
OrientedHarrisLevel oriented_harris_level(const FloatImage &linear_luminance, const HarrisConfig &config = {});
} // namespace panorama::detail
