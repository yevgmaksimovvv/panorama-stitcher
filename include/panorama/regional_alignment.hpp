#pragma once
#include "panorama/regional_validation.hpp"
#include "panorama/registration.hpp"
namespace panorama {
struct RegionalPairConfig {
    RegionalGeometryConfig comparison;
    SpatialGeometryConfig spatial;
    SeriesUpdateConfig update;
    // Separate from the <=3 global feature profiles. The fixed default 4x4
    // partition family has 48 members and can contain many valid aliases.
    std::size_t maximum_candidates = 48, validation_columns = 12, validation_rows = 9;
};
struct RegionalPairCandidate {
    std::size_t split = 0, primary_region = 0;
    GeometryResult primary_geometry;
    std::optional<RegionalMotionMap> motion;
    std::optional<RegionalUpdateAudit> update;
    bool supported = false;
    std::string_view decision = "not_processed";
};
struct RegionalPairAlignment {
    PairAlignment baseline;
    AlignmentConfig baseline_config;
    std::vector<AlignmentAuditPoint> common;
    std::vector<PointPair> points;
    std::vector<std::uint8_t> original_support;
    SpatialGeometryAudit spatial;
    RegionalGeometryAudit comparison;
    std::vector<std::size_t> triggers;
    std::vector<RegionalPairCandidate> candidates;
    std::optional<std::size_t> selected_candidate;
    bool geometry_supported = false;
    std::size_t ranked_candidates = 0, native_secondary_samples = 0;
    std::string_view status = "not_processed";
    std::vector<std::string_view> warnings;
};
void validate_regional_pair_config(const RegionalPairConfig &config, const AlignmentConfig &baseline = {});
// Refines an ordinary image-derived alignment, preserving it and both local
// models. Additional profile claims join (never replace) the initial raw pool.
// No reference matrices, semantic labels or publication permission are inputs.
RegionalPairAlignment refine_pair_regional(const RgbImage &a, const RgbImage &b, PairAlignment baseline,
                                           const AlignmentConfig &baseline_config = {},
                                           const RegionalPairConfig &config = {},
                                           std::span<const AlignmentAuditPoint> additional_common = {});
RegionalPairAlignment align_pair_regional(const RgbImage &a, const RgbImage &b, const AlignmentConfig &baseline = {},
                                          const RegionalPairConfig &config = {});
// A multiple-motion result cannot escape as a single accepted H. Use the typed
// motion for registration; an H-only compositor must explicitly refuse it.
const RegionalMotionMap &accepted_regional_motion(const RegionalPairAlignment &result);
const Homography &accepted_regional_global(const RegionalPairAlignment &result);
RegistrationViews regional_registration_views(const RgbImage &a, const RgbImage &b,
                                              const RegionalPairAlignment &result);
} // namespace panorama
