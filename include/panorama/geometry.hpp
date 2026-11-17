#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace panorama {
struct Point2d {
    double x = 0, y = 0;
};
struct PointPair {
    Point2d left, right;
};
using Homography = std::array<double, 9>;
inline constexpr Homography identity_homography{1, 0, 0, 0, 1, 0, 0, 0, 1};
inline constexpr double projective_relative_projection_limit = 1e-12;

std::optional<Point2d> project(const Homography &h, Point2d point);
std::optional<Homography> invert_homography(const Homography &h);
// Normalized homogeneous DLT: own symmetric Jacobi eigensolver, no fixed h33.
// Rank-deficient data returns nullopt; invalid/non-finite inputs throw.
std::optional<Homography> fit_homography(std::span<const PointPair> points);
// Weighted normalized DLT for estimation only. All original observations must
// still be scored by the unweighted acceptance gates. Weights are finite [0,1].
std::optional<Homography> fit_weighted_homography(std::span<const PointPair> points,
                                                std::span<const double> weights);
double symmetric_transfer_error(const Homography &h, const Homography &inverse, const PointPair &pair);

struct GeometryConfig {
    bool operator==(const GeometryConfig &) const = default;
    double inlier_threshold = 2.5;
    std::size_t minimum_inliers = 8;
    double minimum_inlier_ratio = 0.35;
    double minimum_hull_fraction = 0.01;
    std::size_t maximum_iterations = 5000;
    double confidence = 0.999;
    std::uint64_t seed = 0x70616e6f72616d61ULL;
    std::size_t stability_trials = 16;
    double maximum_support_drift = 4;
    bool check_competing_models = true;
    double competing_inlier_fraction = .6;
};
struct GeometryResult {
    // A diagnostic candidate may exist even when a mandatory gate rejects it.
    // Callers MUST check accepted before using it to build an image.
    std::optional<Homography> candidate;
    bool accepted = false;
    std::vector<std::uint8_t> inliers;
    std::vector<double> errors;
    std::vector<std::string_view> rejection_reasons;
    std::size_t iterations = 0, valid_hypotheses = 0, inlier_count = 0, valid_stability_trials = 0;
    std::size_t secondary_inliers = 0;
    double inlier_ratio = 0, hull_fraction_left = 0, hull_fraction_right = 0;
    double median_error = 0, p95_error = 0, support_drift_p95 = 0, corner_drift_p95 = 0;
    std::string_view sampling_mode = "none";
    std::size_t uniform_trials = 0, ranked_trials = 0, largest_ranked_pool = 0;
    std::optional<std::size_t> uniform_stop_target, first_minimum_consensus_iteration;
    bool uniform_stop_quota_met = false;
    std::size_t secondary_iterations = 0;
};
void validate_geometry_config(const GeometryConfig &config);
// Assess an image-derived proposal with exactly the same unweighted support,
// coverage, plausibility, subset stability and competing-model gates as RANSAC.
// Does not refit or replace the supplied H. No sampling trials are invented.
GeometryResult assess_pair_geometry_candidate(std::span<const PointPair> points, const Homography &candidate,
                                              std::size_t left_width, std::size_t left_height, std::size_t right_width,
                                              std::size_t right_height, const GeometryConfig &config = {});
GeometryResult estimate_pair_geometry(std::span<const PointPair> points, std::size_t left_width,
                                      std::size_t left_height, std::size_t right_width, std::size_t right_height,
                                      const GeometryConfig &config = {});
// Priorities affect sampling only. All correspondences still participate in
// the unweighted score and mandatory gates; zero priority does not remove data.
GeometryResult estimate_pair_geometry_ranked(std::span<const PointPair> points, std::span<const double> priorities,
                                             std::size_t left_width, std::size_t left_height, std::size_t right_width,
                                             std::size_t right_height, const GeometryConfig &config = {});
} // namespace panorama
