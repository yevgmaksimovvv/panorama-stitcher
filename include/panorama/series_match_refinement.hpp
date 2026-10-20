#pragma once
#include "panorama/series_refinement.hpp"
namespace panorama {
struct SeriesMatchRefinement {
    std::vector<SeriesFitMatch> proposed;
    std::vector<double> distance_before, distance_after, displacement;
    std::size_t measured = 0, changed = 0;
};
// Fitting correspondences only. The original common audit pools and fixed
// image-validation locations must remain unchanged and independent of this step.
SeriesMatchRefinement refine_series_match_centres(std::span<const RgbImage> images,
                                                  std::span<const Homography> to_reference,
                                                  std::span<const SeriesFitMatch> matches,
                                                  double maximum_displacement = 4, const GuidedConfig &config = {});
} // namespace panorama
