#pragma once
#include "panorama/geometry.hpp"

namespace panorama {
struct PlanarMotionDiscoveryConfig {
    bool operator==(const PlanarMotionDiscoveryConfig &) const = default;
    std::size_t hypotheses = 4096, maximum_points = 1000;
    std::size_t maximum_heap_entries = 2'000'000;
    double inlier_threshold = GeometryConfig{}.inlier_threshold;
    // Fixed 1:1 uniform/non-uniform MSS sampling (the latter follows
    // Toldo/Fusiello, ECCV 2008, Eq.1). Uniform draws prevent locality from
    // starving spatially interleaved motions; no image selects this mixture.
    // Fixed scale in the joint source/target coordinates normalized by sensor
    // diagonals. This is our image-coordinate policy, not a fitted noise scale.
    double sampling_sigma = .1;
    // Optional IMAGE-FITTED lens context, fixed before discovering motions.
    // DLT uses rectified coordinates; preference/refit errors remain in the
    // original acquired pixels with the same threshold. Zero is exact old H.
    double source_division_coefficient = 0, target_division_coefficient = 0;
    std::uint64_t seed = 0x6a6c696e6b616765ULL;
};
struct PreferenceMerge {
    bool operator==(const PreferenceMerge &) const = default;
    std::size_t first = 0, second = 0;
    std::size_t intersection = 0, union_size = 0;
};
struct PreferenceClustering {
    bool operator==(const PreferenceClustering &) const = default;
    bool completed = false, budget_limited = false;
    std::vector<std::vector<std::size_t>> clusters;
    std::vector<std::vector<std::uint64_t>> cluster_preferences;
    std::vector<PreferenceMerge> merges;
    std::size_t peak_heap_entries = 0;
};
// Exact J-linkage: smallest Jaccard distance, AND preference update, stop at
// distance 1. Rational comparisons and canonical ties make the result stable.
// Empty preference sets remain singleton unknowns. Every input row is retained.
PreferenceClustering cluster_model_preferences(std::span<const std::vector<std::uint64_t>> preferences,
                                                std::size_t maximum_heap_entries = 2'000'000);
struct PlanarMotionCluster {
    bool operator==(const PlanarMotionCluster &) const = default;
    std::vector<std::size_t> members;
    std::vector<std::size_t> shared_hypotheses;
    std::optional<Homography> least_squares_model;
    double median_error = -1, p95_error = -1, maximum_error = -1;
    // Descriptive refit only. No held-out/native-RGB/panorama acceptance claim.
    bool refit_retains_all_members = false;
};
struct PlanarMotionSample {
    bool operator==(const PlanarMotionSample &) const = default;
    std::array<std::size_t, 4> rows{};
    bool uniform = false;
    std::optional<std::size_t> hypothesis;
};
struct PlanarMotionDiscovery {
    bool operator==(const PlanarMotionDiscovery &) const = default;
    bool completed = false, budget_limited = false;
    std::string_view status = "not_processed";
    std::size_t samples_drawn = 0;
    std::size_t uniform_samples = 0, local_samples = 0;
    std::vector<PlanarMotionSample> samples;
    std::vector<Homography> hypotheses;
    std::vector<std::vector<std::uint64_t>> preferences;
    PreferenceClustering clustering;
    std::vector<PlanarMotionCluster> clusters;
    PlanarMotionDiscoveryConfig configuration;
};
struct PlanarMotionPairDiscovery {
    std::size_t source = 0, target = 0;
    std::vector<PointPair> raw_matches;
    PlanarMotionDiscovery discovery;
};
// Image-matching observations only; do not supply validation/audit queries or
// reference geometry. No source image/observation is discarded as a secondary
// plane. Clusters are proposals, NOT objects, visibility masks or accepted maps.
PlanarMotionDiscovery discover_planar_motions(std::span<const PointPair> points,
                                               std::size_t source_width, std::size_t source_height,
                                               std::size_t target_width, std::size_t target_height,
                                               const PlanarMotionDiscoveryConfig &config = {});
} // namespace panorama
