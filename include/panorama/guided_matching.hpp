#pragma once
#include "panorama/geometry.hpp"
#include "panorama/oriented_matching.hpp"
#include <functional>

namespace panorama {
struct GuidedConfig {
    double search_radius = 24;
    double maximum_distance = .55;
    double singleton_distance = .35;
    double ratio = .8;
    std::size_t patch_radius = 12;
    double minimum_stddev = .01;
    double maximum_refinement = 2; // per-axis distance from the observed target feature, not H(p)
    double maximum_roundtrip = .75;
    // Explicit A/B control; ordinary matching uses continuous image-based
    // refinement after bounded lattice search in BOTH directions.
    bool continuous_refinement = true;
};
struct GuidedMatch {
    std::size_t left_group = 0, right_group = 0;
    PointPair points;
    double distance = 0;
    double backward_distance = -1, roundtrip = -1;
    Point2d returned;
};
void validate_guided_config(const GuidedConfig &config);
// Right-image samples follow the ESTIMATED homography, shifted to an observed
// target feature. No reference matrix is accepted by the image pipeline.
std::optional<CanonicalPatch> sample_projective_patch(const FloatImage &target, const Homography &estimated,
                                                      Point2d source_centre, Point2d target_centre,
                                                      std::size_t radius = 12, double minimum_stddev = .01);
// Same fixed 9x9 quadrature and normalization, with an explicit nonlinear
// coordinate map. Does not approximate a nonlinear warp by a centre-only H.
std::optional<CanonicalPatch>
sample_mapped_patch(const FloatImage &target, const std::function<std::optional<Point2d>(Point2d)> &mapping,
                    Point2d source_centre, Point2d target_centre, std::size_t radius = 12,
                    double minimum_stddev = .01);
std::vector<GuidedMatch> guided_patch_matches(const FloatImage &left, const FloatImage &right,
                                              std::span<const PhysicalFeature> left_groups,
                                              std::span<const PhysicalFeature> right_groups,
                                              const Homography &estimated, const GuidedConfig &config = {});
} // namespace panorama
