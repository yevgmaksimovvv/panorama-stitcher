#pragma once
#include "panorama/series_graph.hpp"
namespace panorama::detail {
struct SeriesPlanarGauge {
    std::size_t reference = 0;
    double normalized_footprint_area = 0;
    std::vector<Homography> poses;
};
// Coordinate charts only: no point fitting, evidence filtering or gate changes.
// All original image corners must remain finite and on one side of a horizon.
std::vector<SeriesPlanarGauge> finite_series_planar_gauges(std::span<const SeriesFrame> frames,
                                                           std::span<const Homography> poses);
} // namespace panorama::detail
