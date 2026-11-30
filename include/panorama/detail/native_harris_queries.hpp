#pragma once
#include "panorama/native_image_geometry.hpp"

namespace panorama::detail {
// Strongest source Harris maximum in every audit cell. The detector and NMS
// use the complete acquired neighbourhood, including across tile boundaries.
// An explicit fitting-only eligibility mask is applied after NMS. The audit
// uses the default and keeps its source-only centres.
std::vector<std::optional<Point2d>> native_harris_queries(
    const RgbImage &image, const NativeImageGeometryConfig &config,
    const std::function<bool(Point2d)> &eligible = {});
// Independent witness planning for a fixed projected surface. Each group
// receives its strongest original Harris corner. Groups without acquired
// source evidence retain an empty slot.
std::vector<std::optional<Point2d>> native_grouped_harris_queries(
    const RgbImage &image, const NativeImageGeometryConfig &config, std::size_t groups,
    const std::function<std::optional<std::size_t>(Point2d)> &group);
// One scan of the original for several acquired overlap masks. Each target
// independently keeps its strongest eligible corner in each native cell.
std::vector<std::vector<std::optional<Point2d>>> native_overlap_harris_queries(
    const RgbImage &image,const NativeImageGeometryConfig &config,
    std::span<const std::function<bool(Point2d)>> eligible);
}
