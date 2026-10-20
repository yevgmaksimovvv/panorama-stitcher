#pragma once
#include "panorama/alignment.hpp"
#include <array>

namespace panorama {
enum class ReliabilityLevel : std::uint8_t { Unknown = 0, Low = 1, Medium = 2, High = 3 };
std::string_view reliability_name(ReliabilityLevel level);
struct ReliabilityConfig {
    std::size_t cell_size = 32, bootstrap_trials = 16, minimum_bootstrap_models = 8;
    std::size_t minimum_local_support = 4, high_local_support = 6;
    double support_radius_fraction = .10, high_error_px = 1.5, high_drift_px = .75, maximum_drift_px = 3;
    double high_index = .8, medium_index = .55;
    std::uint64_t seed = 0x72656c6961626c65ULL;
};
struct ReliabilityPoint {
    PointPair points;
    double error = 0;
    bool inlier = false;
};
struct LocalReliability {
    Point2d query;
    std::size_t overlap_pixels = 0, inliers = 0, outliers = 0;
    double drift_p95 = -1, residual_p95 = -1, spread = 0, index = -1;
    bool inside_support = false, coherent_conflict = false;
    ReliabilityLevel level = ReliabilityLevel::Unknown;
};
struct PairReliability {
    ReliabilityLevel level = ReliabilityLevel::Unknown;
    bool mandatory_gates_passed = false, critical_local_conflict = false;
    std::optional<double> geometric_index;
    std::array<double, 6> metrics{};
    std::array<double, 6> weights{.15, .20, .20, .20, .20, .05};
    std::vector<std::string_view> reasons;
    std::size_t width = 0, height = 0, columns = 0, rows = 0, cell_size = 0, overlap_pixels = 0;
    std::array<std::size_t, 4> level_pixels{};
    double support_radius = 0;
    std::optional<Homography> model;
    std::vector<Homography> bootstrap_models;
    std::vector<Point2d> support_hull;
    std::vector<ReliabilityPoint> points;
    std::vector<LocalReliability> cells;
    std::vector<std::uint8_t> overlap_mask;
};
// Geometric evidence only. Does not certify image quality, every scene depth,
// unseen areas, or graph cycles. The index is NOT a probability.
PairReliability assess_pair_reliability(const PairAlignment &alignment, std::size_t source_width,
                                        std::size_t source_height, std::size_t target_width, std::size_t target_height,
                                        const AlignmentConfig &alignment_config = {},
                                        const ReliabilityConfig &config = {});
} // namespace panorama
