#pragma once
#include "panorama/spatial_geometry.hpp"
namespace panorama {
enum class RegionalPointPolicy { strict_observation, geometry_and_spatial };
struct RegionalGeometryConfig {
    std::size_t columns = 4, rows = 4, cv_columns = 8, cv_rows = 8, maximum_partitions = 64, maximum_fits = 512,
                maximum_points = 3000;
    std::size_t minimum_training = 8, minimum_validation = 8;
    std::size_t maximum_selected_points = 1000;
    std::size_t regression_cluster_minimum = 3;
    double minimum_hull = .01, huber_pixels = 1.5;
    double minimum_relative_gain = .2, minimum_cost_gain = .02;
    double median_slack = .02, tail_slack = .05, cost_slack = .01;
    double maximum_stat_ratio = 1.05, local_error_floor = 1, local_error_slack = .25, local_error_ratio = 1.25;
    double count_dominance = 2, hull_dominance = 1.5;
    double geometric_error_threshold = 2.5;
    RegionalPointPolicy point_policy = RegionalPointPolicy::strict_observation;
};
struct RegionalErrorStats {
    std::size_t samples = 0;
    double median = -1, p95 = -1, mean_huber_cost = -1;
};
struct RegionalCrossfit {
    bool measured = false, safe = false;
    bool target_checkerboard = false;
    std::size_t test_phase = 0;
    std::string_view status = "not_processed";
    std::array<std::vector<std::size_t>, 2> training, validation;
    std::array<std::optional<Homography>, 2> models;
    std::array<RegionalErrorStats, 2> global_stats, regional_stats;
    std::array<std::vector<double>, 2> global_errors, regional_errors;
    std::array<std::size_t, 2> large_point_regressions{};
    std::array<std::size_t, 2> critical_point_regressions{};
    std::size_t largest_regression_cluster = 0;
    std::array<bool, 2> material_gain{};
};
struct RegionalGeometrySplit {
    bool target_partition = false, measured = false, conditional_gain = false;
    SpatialOmission omission = SpatialOmission::row;
    std::size_t partition = 0;
    std::string_view status = "not_processed";
    // Region 0 is the complement; region 1 is the omitted row/column/cell.
    std::array<std::vector<std::size_t>, 2> members;
    std::array<std::optional<Homography>, 2> full_models;
    std::array<double, 2> full_source_hull{-1, -1}, full_target_hull{-1, -1};
    std::array<bool, 2> full_footprint_supported{};
    std::array<RegionalCrossfit, 4> crossfit;
    // Descriptive support dominance only: not a background/object label or an
    // adopted pose. Unknown when counts and spatial coverage do not agree.
    std::optional<std::size_t> dominant_region;
};
struct RegionalGeometryAudit {
    bool measured = false;
    std::string_view status = "not_processed";
    std::size_t selected_points = 0, fit_attempts = 0, planned_partitions = 0, measured_partitions = 0,
                conditional_gains = 0;
    std::optional<Homography> full_model;
    std::array<std::optional<Homography>, 4> global_cv_models;
    std::array<std::vector<std::size_t>, 4> global_training, global_validation;
    std::vector<RegionalGeometrySplit> splits;
    RegionalPointPolicy point_policy = RegionalPointPolicy::strict_observation;
};
// Conditional two-fold comparison at BOTH fixed source/target checkerboards and fixed
// source/target spatial partitions. The original support mask is never changed.
// Individual regions/phases cannot compensate for a regression elsewhere.
// No ground truth input, semantic/plane label, unbiased accuracy estimate,
// automatic model adoption or final panorama permission is provided here.
RegionalGeometryAudit audit_regional_geometry(std::span<const PointPair> points, std::span<const std::uint8_t> support,
                                              std::size_t source_width, std::size_t source_height,
                                              std::size_t target_width, std::size_t target_height,
                                              const RegionalGeometryConfig &config = {});
} // namespace panorama
