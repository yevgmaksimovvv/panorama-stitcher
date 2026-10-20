#pragma once
#include "panorama/geometry.hpp"
#include "panorama/image.hpp"
#include <functional>

namespace panorama {
struct RegistrationViews {
    RgbImage checkerboard, overlay, difference, coverage;
    FloatImage linear_luminance_difference;
    std::size_t overlap_pixels = 0;
};
// Target canvas, inverse mapping, linear-RGB bilinear sampling. Missing pixels
// remain explicit in coverage. No exposure correction or seam smoothing.
RegistrationViews registration_views(const RgbImage &source, const RgbImage &target,
                                     const Homography &source_to_target);
// Diagnostic native-target registration, not a full-union compositor. Missing
// or ambiguous inverse coordinates remain absent in coverage; no branch search.
RegistrationViews registration_views_mapping(const RgbImage &source, const RgbImage &target,
                                             const std::function<std::optional<Point2d>(Point2d)> &target_to_source);
} // namespace panorama
