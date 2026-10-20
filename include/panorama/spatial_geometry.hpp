#pragma once
#include "panorama/geometry.hpp"
namespace panorama {
struct SpatialGeometryConfig {
    std::size_t columns = 4, rows = 4, maximum_fits = 64, maximum_points = 3000;
    std::size_t minimum_training = 8, minimum_heldout = 4;
    std::size_t maximum_selected_points = 1000;
    double minimum_training_hull = .01;
};
enum class SpatialOmission { row, column, cell };
struct SpatialGeometryFold {
    bool target_partition = false, measured = false;
    SpatialOmission omission = SpatialOmission::row;
    std::size_t partition = 0;
    std::string_view status = "not_processed";
    std::vector<std::size_t> training_indices, heldout_indices;
    std::optional<Homography> model;
    double training_hull_source = -1, training_hull_target = -1;
    double training_p95 = -1, heldout_full_p95 = -1, heldout_fit_p95 = -1, drift_p95 = -1;
    std::vector<double> heldout_full_error, heldout_fit_error, heldout_model_drift;
    // Outside either training axis-aligned box implies extrapolation. Being
    // inside these boxes does NOT prove interpolation inside the convex hull.
    std::vector<std::uint8_t> outside_training_bbox;
};
struct SpatialGeometryAudit {
    bool measured = false;
    std::string_view status = "not_processed";
    std::size_t selected_points = 0, measured_fits = 0;
    std::optional<Homography> full_model;
    double full_fit_p95 = -1, worst_heldout_drift_p95 = -1;
    std::vector<SpatialGeometryFold> folds;
    std::vector<double> point_maximum_drift; // -1 unavailable, never a zero-quality claim
    std::vector<std::size_t> point_measurements;
};
// Fixed row/column/cell omissions in BOTH coordinate systems. The supplied
// support mask is never modified. All fits use our unweighted normalized DLT.
// This measures sensitivity to spatially blocked support, not independent
// accuracy, object identity, plane membership or panorama publication safety.
SpatialGeometryAudit audit_spatial_geometry(std::span<const PointPair> points, std::span<const std::uint8_t> support,
                                            std::size_t source_width, std::size_t source_height,
                                            std::size_t target_width, std::size_t target_height,
                                            const SpatialGeometryConfig &config = {});
} // namespace panorama
