#pragma once
#include "panorama/series_match_refinement.hpp"
namespace panorama {
struct SeriesGridConfig {
    std::size_t columns = 17, rows = 13;
    double maximum_displacement = 4, maximum_distance = .45, maximum_roundtrip = .75, minimum_tensor_ratio = .02;
    GuidedConfig patches;
    bool check_pair_geometry = false;
    GeometryConfig geometry;
};
struct SeriesGridObservation {
    std::size_t edge = 0, source = 0, target = 0, location = 0;
    Point2d original, predicted, matched;
    double tensor_ratio = -1, distance = -1, backward_distance = -1, roundtrip = -1, displacement = 0;
    bool image_accepted = false, accepted = false;
    std::string_view decision = "not_processed";
};
struct SeriesGridMatches {
    std::vector<SeriesGridObservation> observations;
    std::vector<SeriesFitMatch> matches;
    std::vector<GeometryResult> geometry;
};
// Image-derived fitting proposals, NOT independent validation or permission to
// publish a panorama. Fixed pre-RANSAC pools and validation grids stay unchanged.
SeriesGridMatches match_series_grid(std::span<const RgbImage> images, std::span<const Homography> to_reference,
                                    std::span<const SeriesEdge> edges, std::span<const std::uint8_t> eligible,
                                    const SeriesGridConfig &config = {});
} // namespace panorama
