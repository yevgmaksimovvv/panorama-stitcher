#pragma once
#include "panorama/local_deformation.hpp"
#include "panorama/series_graph.hpp"
namespace panorama {
struct SeriesEdgeImageEvidence {
    std::vector<double> errors;
    std::size_t measured = 0;
    double median = -1, p95 = -1;
};
struct SeriesImageEvidence {
    std::size_t columns = 12, rows = 9;
    std::vector<std::vector<SeriesEdgeImageEvidence>> hypotheses;
};
// The image locations/contrast floor are fixed before examining any pose.
// No evaluation homography or feature-centre shift enters this check.
SeriesImageEvidence evaluate_series_images(std::span<const RgbImage> images,
                                           std::span<const SeriesEdge> edges, const SeriesGraph &graph,
                                           const AlignmentConfig &config = {}, std::size_t columns = 12,
                                           std::size_t rows = 9,
                                           std::span<const std::optional<LocalDeformation>> fields = {});
// Optional fields are hypothesis-major, exactly hypotheses * original frames.
} // namespace panorama
