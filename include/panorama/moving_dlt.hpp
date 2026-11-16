#pragma once
#include "panorama/geometry.hpp"

namespace panorama {
struct MovingDltConfig {
    // Fixed method defaults, not selected from a scene's validation errors.
    double sigma_pixels = 10, weight_floor = .01;
    std::size_t maximum_sweeps = 64;
    // Optional density adaptation, distinct from the fixed-bandwidth APAP
    // baseline: sigma=max(sigma_pixels, distance to kth fitting neighbour).
    // It reads fitting LOCATIONS only. Zero retains the published formulation.
    // Nearest-neighbour bandwidths follow local regression; the Gaussian MDLT
    // combination here is our extension, not Cleveland's LOWESS estimator:
    // https://sites.stat.washington.edu/courses/stat527/s13/readings/Cleveland_JASA_1979.pdf
    std::size_t nearest_neighbors = 0;
};
struct MovingDltEstimate {
    bool available = false;
    std::string_view status = "not_processed";
    std::optional<Homography> homography;
    std::optional<Point2d> mapped;
    std::array<double, 3> singular_values{}; // Smallest, next-smallest, largest.
    std::size_t sweeps = 0;
    double bandwidth_pixels = 0;
};
// Own APAP / Moving DLT, Zaragoza et al., CVPR 2013, section 2.2:
// https://cs.adelaide.edu.au/~tjchin/apap/files/mdlt.pdf
// Hartley conditioning is fixed for the complete fitting cohort. Each query
// scales both DLT rows by max(exp(-distance^2/sigma^2), gamma), then our direct
// one-sided Jacobi SVD finds the least right singular vector. No A^T A solve,
// query-dependent reconditioning, reference H, validation points or image IO.
// A query result is an estimated map, NOT a no-fold/image accuracy certificate.
class MovingDlt {
  public:
    explicit MovingDlt(std::span<const PointPair> fitting);
    [[nodiscard]] MovingDltEstimate estimate(Point2d query, const MovingDltConfig &config = {}) const;
    [[nodiscard]] std::size_t observations() const { return points_.size(); }

  private:
    std::vector<PointPair> points_;
    std::vector<std::array<double, 9>> rows_;
    std::array<double, 3> source_{}, target_{}; // centroid x/y, isotropic scale
};
} // namespace panorama
