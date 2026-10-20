#pragma once
#include "panorama/series_direct_refinement.hpp"
#include "panorama/series_grid_matching.hpp"
#include "panorama/series_update_guard.hpp"
namespace panorama {
struct SeriesPipelineConfig {
    AdaptiveAlignmentConfig pairs = default_series_pair_config();
    SeriesGraphConfig graph;
    SeriesUpdateConfig update;
    std::size_t maximum_refinement_attempts = 3, grid_rounds = 3;
    bool enable_experimental_direct = false;
};
struct SeriesPipelineAttempt {
    std::string_view strategy = "not_processed", decision = "not_processed";
    bool adopted = false, fitting_gain = false;
    std::size_t starting_revision = 0; // 0: origin; otherwise producing attempt index + 1.
    std::vector<SeriesRefinement> fits;
    std::vector<SeriesGridMatches> grids;
    SeriesDirectRefinement direct;
    std::vector<Homography> proposed;
    SeriesUpdateGuard against_origin, against_selected;
};
struct SeriesPipelineProgress {
    std::string_view phase, strategy, status;
    std::size_t completed = 0, total = 0, source = 0, target = 0;
};
using SeriesPipelineCallback = std::function<void(const SeriesPipelineProgress &)>;
struct SeriesPipelineResult {
    // Geometry-stage support only. Global reliability, composition, spherical
    // coverage and final panorama permission are NOT implied by this flag.
    bool geometry_supported = false;
    std::string_view status = "not_processed";
    SeriesAlignment initial;
    SeriesUpdateGuard baseline_guard;
    std::vector<std::uint8_t> protected_edges;
    std::vector<Homography> origin_poses, diagnostic_poses;
    std::vector<SeriesPipelineAttempt> attempts;
    std::optional<std::size_t> selected_attempt;
    std::vector<std::string_view> rejection_reasons, warnings;
};
void validate_series_pipeline_config(const SeriesPipelineConfig &config);
bool may_adopt_series_update(const SeriesUpdateGuard &origin, const SeriesUpdateGuard &current);
// Resumes our in-memory result for the SAME RGB images. No file-based poses or
// evaluation matrices are read. The argument is owned by the returned result.
SeriesPipelineResult refine_series_alignment(std::span<const RgbImage> images, SeriesAlignment initial,
                                             const SeriesPipelineConfig &config = {},
                                             const SeriesPipelineCallback &progress = {});
// Ordinary application entry: RGB-only matching/graph, bounded refinement and
// both cumulative and incremental guards. This remains a geometry stage.
SeriesPipelineResult align_series(std::span<const RgbImage> images, const SeriesPipelineConfig &config = {},
                                  const SeriesPipelineCallback &progress = {});
} // namespace panorama
