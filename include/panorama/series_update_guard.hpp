#pragma once
#include "panorama/series_validation.hpp"
namespace panorama {
struct SeriesUpdateConfig {
    std::size_t minimum_support = 8, minimum_patches = 8;
    std::size_t local_support_minimum = 3, regression_cluster_minimum = 3, lost_cluster_minimum = 2;
    double inlier_threshold = 2.5, support_loss_fraction = .05, hull_retention = .9;
    double minimum_hull_fraction = .01;
    double claim_tail_floor = 1, claim_tail_ratio = 1.25, maximum_model_drift = 4;
    double patch_loss_fraction = .02, patch_median_ratio = 1.05, patch_median_slack = .01;
    double patch_tail_ratio = 1.25, patch_tail_slack = .02;
    double local_patch_slack = .1, local_patch_relative = .25;
    double minimum_patch_median_gain = 1e-4;
};
void validate_series_update_config(const SeriesUpdateConfig &config);
enum class SeriesPatchChange : std::uint8_t {
    unavailable,
    newly_observed,
    stable,
    improved,
    regressed,
    lost
};
struct SeriesUpdateEdgeAudit {
    AlignmentAudit before, after;
    std::size_t patches_before = 0, patches_after = 0, paired_patches = 0, lost_patches = 0;
    std::size_t largest_regression_cluster = 0, largest_lost_cluster = 0;
    double old_support_p95_before = -1, old_support_p95_after = -1, model_drift_p95 = -1;
    double patch_median_before = -1, patch_median_after = -1, patch_p95_before = -1, patch_p95_after = -1;
    std::vector<std::size_t> local_support_before, local_support_after;
    std::vector<SeriesPatchChange> patch_changes;
    std::vector<Point2d> new_conflict_centres;
    std::vector<std::string_view> rejection_reasons;
    bool material_gain = false;
};
struct SeriesUpdateGuard {
    // An incremental update guard, NOT absolute series reliability or permission
    // to publish a final panorama. It never consumes evaluation homographies.
    bool safe_update = false, material_gain = false, adoptable_update = false;
    std::string_view status = "not_processed";
    std::size_t columns = 0, rows = 0;
    std::vector<SeriesUpdateEdgeAudit> edges;
    std::vector<std::string_view> rejection_reasons;
};
// Pure decision layer: evidence must have exactly [baseline, proposal], using
// identical fixed image locations. Cached medians/counts are not trusted.
SeriesUpdateGuard assess_series_update(std::span<const SeriesFrame> frames, std::span<const SeriesEdge> edges,
                                       std::span<const std::uint8_t> eligible,
                                       std::span<const std::uint8_t> protected_edges,
                                       std::span<const Homography> baseline,
                                       std::span<const Homography> proposal,
                                       const SeriesImageEvidence &pixels, std::size_t reference = 0,
                                       const SeriesUpdateConfig &config = {},
                                       std::span<const std::optional<LocalDeformation>> baseline_fields = {},
                                       std::span<const std::optional<LocalDeformation>> proposal_fields = {});
// Image wrapper fixes the validation grid before assessing either pose set.
SeriesUpdateGuard
guard_series_update(std::span<const RgbImage> images, std::span<const SeriesEdge> edges,
                    std::span<const std::uint8_t> eligible, std::span<const std::uint8_t> protected_edges,
                    std::span<const Homography> baseline, std::span<const Homography> proposal,
                    std::size_t reference = 0, const SeriesUpdateConfig &config = {},
                    const AlignmentConfig &patches = {}, std::size_t columns = 12, std::size_t rows = 9,
                    std::span<const std::optional<LocalDeformation>> baseline_fields = {},
                    std::span<const std::optional<LocalDeformation>> proposal_fields = {});
} // namespace panorama
