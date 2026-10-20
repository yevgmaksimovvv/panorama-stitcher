#pragma once
#include "panorama/filters.hpp"
#include "panorama/matching.hpp"
#include <optional>

namespace panorama {
struct OrientedConfig {
    std::vector<double> scales{1, 1.4142135623730951, 2};
    std::size_t maximum_detections = 600;
    std::size_t patch_radius = 12;
    double minimum_stddev = 0.01;
    double grouping_radius = 3;
    bool normalize_orientation = true;
    std::size_t maximum_orientations = 2;
};
struct CanonicalPatch {
    std::array<float, 81> values{};
    double mean = 0, stddev = 0;
};
struct OrientedDetection {
    std::size_t group = 0, level = 0, level_x = 0, level_y = 0;
    double x = 0, y = 0, scale = 1;
    float response = 0;
};
struct PhysicalFeature {
    double x = 0, y = 0, scale = 1;
    float response = 0;
};
struct OrientedPatch {
    std::size_t group = 0, detection = 0;
    double x = 0, y = 0, scale = 1, angle = 0;
    CanonicalPatch patch;
};
struct VariantRejection {
    std::size_t detection;
    double angle;
    std::string_view reason;
};
struct PyramidStats {
    double scale;
    std::size_t width, height, detections = 0, descriptors = 0;
};
struct OrientedFeatures {
    std::vector<PhysicalFeature> groups;
    std::vector<OrientedDetection> detections;
    std::vector<OrientedPatch> descriptors;
    std::vector<VariantRejection> rejected;
    std::vector<PyramidStats> pyramid;
};
void validate_oriented_config(const OrientedConfig &config);
// Pixel centres: original=(level+0.5)*scale-0.5. Antialiasing is explicit.
FloatImage oriented_pyramid_level(const FloatImage &image, double scale);
std::vector<double> dominant_patch_orientations(const SobelResult &gradients, std::size_t x, std::size_t y,
                                                std::size_t radius = 12, std::size_t maximum = 2);
std::optional<CanonicalPatch> sample_canonical_patch(const FloatImage &smoothed, double x, double y, double angle,
                                                     std::size_t radius = 12, double minimum_stddev = 0.01);
OrientedFeatures extract_oriented_features(const FloatImage &linear_luminance, const OrientedConfig &config = {});
struct OrientedProposal {
    std::size_t query_group = 0, train_group = 0, left_descriptor = 0, right_descriptor = 0;
    double distance = 0, second_distance = 0, ratio = 0;
    MatchDecision decision = MatchDecision::NoTarget;
};
struct OrientedMatches {
    std::vector<OrientedProposal> proposals, matches;
};
// Second neighbour is a DIFFERENT physical feature, not another scale/orientation of the same point.
OrientedMatches match_oriented_features(const OrientedFeatures &left, const OrientedFeatures &right,
                                        const MatchConfig &config = {});
} // namespace panorama
