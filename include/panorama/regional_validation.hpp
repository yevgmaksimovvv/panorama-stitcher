#pragma once
#include "panorama/regional_geometry.hpp"
#include "panorama/series_update_guard.hpp"
namespace panorama {
struct RegionalMotionMap {
    std::array<Homography, 2> forward, inverse;
    bool target_partition = false;
    SpatialOmission omission = SpatialOmission::row;
    std::size_t partition = 0, columns = 4, rows = 4, source_width = 0, source_height = 0, target_width = 0,
                target_height = 0;
};
std::optional<RegionalMotionMap> make_regional_motion(const RegionalGeometrySplit &split, std::size_t aw,
                                                      std::size_t ah, std::size_t bw, std::size_t bh,
                                                      std::size_t columns = 4, std::size_t rows = 4);
// Ambiguous inverse branches stay unavailable. No best-photometric branch or
// observed target coordinate is used to choose a component.
std::optional<Point2d> map_regional_point(const RegionalMotionMap &model, Point2d point, bool reverse = false);
// Classify only within the declared source/target domain frame. Shares the
// stabilized half-open predicate with map_regional_point; never extends bands
// into an unobserved domain frame or moves the input coordinate.
std::optional<std::size_t> regional_domain_component(const RegionalMotionMap &model, Point2d domain_point);
struct RegionalUpdateAudit {
    bool safe_update = false, material_gain = false, adoptable_update = false;
    std::string_view status = "not_processed";
    AlignmentAudit common_before, common_after;
    AlignmentPatchEvidence pixels_before, pixels_after;
    std::vector<SeriesPatchChange> patch_changes;
    std::size_t columns = 0, rows = 0, paired_patches = 0, lost_patches = 0, largest_regression_cluster = 0,
                largest_lost_cluster = 0;
    double median_before = -1, median_after = -1, p95_before = -1, p95_after = -1, old_support_p95_before = -1,
           old_support_p95_after = -1, model_drift_p95 = -1;
    std::vector<std::string_view> reasons;
};
// Relative common-pool and fixed native-image evidence only. The caller must
// additionally require the regional crossfit, native candidate geometry and
// original alignment hard gates. This is not final panorama permission.
RegionalUpdateAudit guard_regional_update(const RgbImage &a, const RgbImage &b,
                                          std::span<const AlignmentAuditPoint> common, const Homography &baseline,
                                          const RegionalMotionMap &proposal, const AlignmentConfig &patches = {},
                                          const SeriesUpdateConfig &config = {}, std::size_t columns = 12,
                                          std::size_t rows = 9);
} // namespace panorama
