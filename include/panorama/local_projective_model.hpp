#pragma once
#include "panorama/coupled_deformation.hpp"
#include "panorama/moving_dlt.hpp"

namespace panorama {
struct LocalProjectiveConfig {
    double minimum_bandwidth_pixels = 10, weight_floor = .01;
    std::size_t nearest_neighbors = 8;
    CoupledDeformationConfig optimization{.huber_native_threshold = GeometryConfig{}.inlier_threshold};
};
struct LocalProjectiveEstimate {
    bool available = false;
    std::string_view status = "not_processed";
    Point2d query{};
    double bandwidth_pixels = 0, weighted_squared_error = 0, unweighted_squared_error = 0;
    std::size_t iterations = 0;
    std::vector<Homography> poses; // ORIGINAL source -> native reference-image chart.
};
struct LocalProjectivePair {
    bool available = false;
    std::string_view status = "not_processed";
    Point2d reference_point{}, target_point{};
    LocalProjectiveEstimate local;
    double numerical_update = 0;
    std::size_t iterations = 0;
    std::size_t damped_updates = 0;
};
// Spatially weighted multi-view projective refinement, following the LOCAL
// locality idea of bundled Moving DLT. This pair-observation
// variant retains all positive-weight observations and uses symmetric native
// reprojection. Locations and density bandwidth use the common reference
// chart. Native Huber fitting uses the existing RANSAC 2.5px scale; all raw
// residuals remain exported and quality acceptance gates are unchanged.
// No evaluation correspondences or RGB test masks are arguments.
// Estimates are proposals. Convergence of one query does not prove that the
// resulting whole-image field has a unique inverse or safe final seams.
class LocalProjectiveModel {
  public:
    LocalProjectiveModel(std::span<const CoupledDeformationFrame> frames,
                         std::span<const CoupledDeformationObservation> observations, std::size_t reference,
                         const LocalProjectiveConfig &config = {});
    [[nodiscard]] LocalProjectiveEstimate estimate(Point2d reference_query) const;
    [[nodiscard]] LocalProjectivePair map_pair(std::size_t source, std::size_t target, Point2d point,
                                               std::size_t maximum_iterations = 16,
                                               double tolerance_pixels = 1e-4,
                                               std::optional<Point2d> initial_reference = {},
                                               bool damp_oscillation = true) const;
    [[nodiscard]] std::span<const CoupledDeformationFrame> frames() const { return frames_; }
    [[nodiscard]] std::span<const Point2d> observation_locations() const { return locations_; }
    [[nodiscard]] std::size_t reference() const { return reference_; }

  private:
    std::vector<CoupledDeformationFrame> frames_;
    std::vector<CoupledDeformationObservation> observations_;
    std::vector<Point2d> locations_;
    std::size_t reference_;
    LocalProjectiveConfig config_;
};
} // namespace panorama
