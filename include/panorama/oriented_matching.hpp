#pragma once
#include "panorama/filters.hpp"
#include "panorama/matching.hpp"
#include <memory>
#include <optional>
#include <string>

namespace panorama {
enum class OrientedDescriptor { intensity_patch, gradient_histogram };
enum class OrientedSelection { strongest_response, adaptive_spatial };
struct OrientedConfig {
    std::vector<double> scales{1, 1.4142135623730951, 2};
    std::size_t maximum_detections = 600;
    std::size_t patch_radius = 12;
    double minimum_stddev = 0.01;
    double grouping_radius = 3;
    bool normalize_orientation = true;
    std::size_t maximum_orientations = 2;
    OrientedDescriptor descriptor = OrientedDescriptor::intensity_patch;
    OrientedSelection selection = OrientedSelection::strongest_response;
    bool operator==(const OrientedConfig &) const = default;
};
struct CanonicalPatch {
    std::array<float, 81> values{};
    double mean = 0, stddev = 0;
};
struct GradientDescriptor {
    std::array<float, 128> values{};
};
// Own 4x4 spatial cells x 8 circular gradient directions. Sixteen by sixteen
// canonical samples, Gaussian sigma=half window width, trilinear binning,
// L2 normalization, fixed 0.2 clipping and renormalization (Lowe 2004).
// Gradients are supplied at the selected pyramid level; no pose is an input.
std::optional<GradientDescriptor> sample_gradient_descriptor(const SobelResult &gradients, double x, double y,
                                                             double angle, std::size_t radius = 12);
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
    GradientDescriptor gradient;
};
struct VariantRejection {
    static constexpr std::string_view no_orientation = "no_orientation";
    static constexpr std::string_view no_gradient = "unobservable_gradient_descriptor";
    static constexpr std::string_view low_contrast = "low_contrast_or_boundary";

    std::size_t detection;
    double angle;
    std::string_view reason;

    VariantRejection(std::size_t id = 0, double direction = 0, std::string_view text = {})
        : detection(id), angle(direction) {
        // Built-in codes have static storage. Keep any imported text alive
        // even in a detached copy of one rejection or its enclosing vector.
        for (auto code : {no_orientation, no_gradient, low_contrast})
            if (text == code) {
                reason = code;
                return;
            }
        if (!text.empty()) {
            storage_ = std::make_shared<const std::string>(text);
            reason = *storage_;
        }
    }
    VariantRejection(const VariantRejection &) = default;
    VariantRejection &operator=(const VariantRejection &) = default;

private:
    std::shared_ptr<const std::string> storage_;
};
struct PyramidStats {
    double scale;
    std::size_t width, height, detections = 0, descriptors = 0;
    std::size_t candidates = 0, local_maxima = 0, selection_node_visits = 0;
    double positive_peak = 0, selection_threshold = 0;
};
struct OrientedFeatures {
    std::vector<PhysicalFeature> groups;
    std::vector<OrientedDetection> detections;
    std::vector<OrientedPatch> descriptors;
    std::vector<VariantRejection> rejected;
    std::vector<PyramidStats> pyramid;
    OrientedDescriptor descriptor = OrientedDescriptor::intensity_patch;
    OrientedSelection selection = OrientedSelection::strongest_response;
};
void validate_oriented_config(const OrientedConfig &config);
// Pixel centres: original=(level+0.5)*scale-0.5. Antialiasing is explicit.
FloatImage oriented_pyramid_level(const FloatImage &image, double scale);
std::vector<double> dominant_patch_orientations(const SobelResult &gradients, std::size_t x, std::size_t y,
                                                std::size_t radius = 12, std::size_t maximum = 2);
std::optional<CanonicalPatch> sample_canonical_patch(const FloatImage &smoothed, double x, double y,
                                                     double angle, std::size_t radius = 12,
                                                     double minimum_stddev = 0.01);
OrientedFeatures extract_oriented_features(const FloatImage &linear_luminance,
                                           const OrientedConfig &config = {});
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
