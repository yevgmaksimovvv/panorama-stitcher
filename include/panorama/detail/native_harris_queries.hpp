#pragma once
#include "panorama/native_image_geometry.hpp"

namespace panorama::detail {
// Strongest source Harris maximum in every audit cell. The detector and NMS
// use the complete acquired neighbourhood, including across tile boundaries.
std::vector<std::optional<Point2d>> native_harris_queries(
    const RgbImage &image, const NativeImageGeometryConfig &config);
}
