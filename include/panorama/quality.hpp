#pragma once

#include "panorama/image.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace panorama {
struct QualityConfig {
    std::size_t radius = 7;        // Clipped, not padded, neighbourhood: up to 15x15 pixels.
    double contrast_floor = 0.015; // Linear-light standard deviation, not sRGB code values.
    double variance_regularizer = 1e-6;
    double maximum_clipped_fraction = 0.5;
    std::uint8_t shadow_threshold = 8;         // All RGB channels <= threshold.
    std::uint8_t white_threshold = 247;        // All RGB channels >= threshold.
    std::uint8_t channel_clip_threshold = 250; // At least one channel >= threshold.
};
inline constexpr std::size_t quality_pixel_budget = 8'000'000;

// Diagnostics, not probabilities of blur/noise or reliability of a future stitch.
struct QualityMaps {
    FloatImage mean_luminance;
    FloatImage local_contrast;
    FloatImage gradient_energy;
    FloatImage laplacian_variance;
    FloatImage focus_response;
    FloatImage focus_valid; // 0 = unknown; focus_response's zero is then only a placeholder.
    FloatImage shadow_fraction;
    FloatImage white_fraction;
    FloatImage channel_clip_fraction;
    FloatImage high_frequency_rms; // Gaussian residual: contains texture AND noise.
};
inline constexpr std::array<std::string_view, 10> quality_names{
    "mean_luminance", "local_contrast",  "gradient_energy", "laplacian_variance",    "focus_response",
    "focus_valid",    "shadow_fraction", "white_fraction",  "channel_clip_fraction", "high_frequency_rms"};
std::array<const FloatImage *, 10> quality_fields(const QualityMaps &maps);
void validate_quality_config(const QualityConfig &config);
QualityMaps analyze_quality(const RgbImage &input, const QualityConfig &config = {});

struct SourceQualityConfig {
    std::size_t radius = 7, noise_block = 16;
    double smoothing_sigma = 1.2, minimum_structure = .001;
    double contrast_regularizer = .005;
};
// Compared on the same registered canvas, not in differently scaled native
// image coordinates. Noise is an HH-MAD/covariance proxy, not a texture/noise classifier.
struct SourceQualityMaps {
    // noise_sigma=-1 where too few observed/unclipped HH coefficients or patches exist;
    // valid means the measurement window is observed, not "good image".
    // score=0 is only a placeholder when valid=0; flat observed windows may
    // legitimately have zero structure and score.
    FloatImage score, structure, noise_sigma, valid, clipped_fraction;
    double gradient_noise_gain = 0;
};
void validate_source_quality_config(const SourceQualityConfig &config);
SourceQualityMaps analyze_source_quality(const FloatImage &linear_luminance, std::span<const std::uint8_t> observed,
                                         std::span<const std::uint8_t> clipped, const SourceQualityConfig &config = {});
struct SourceQualityWindow {
    double minimum = 0, maximum = 1;
};
// One COMMON window for all compared sources. No pre-measurement clipping of
// calibrated values. Returned structure/noise are in the original input units;
// score and thresholds retain their meaning under the temporary normalization.
// The window contains [0,1]; native low-information masks are supplied separately.
SourceQualityMaps analyze_source_quality_windowed(const FloatImage &canonical_luminance,
                                                  std::span<const std::uint8_t> observed,
                                                  std::span<const std::uint8_t> native_clipped,
                                                  const SourceQualityWindow &window,
                                                  const SourceQualityConfig &config = {});
// Correlation of locally smoothed registered observations. -2 = unavailable;
// high correlation is compatible with blur/exposure differences, not proof of geometry.
struct SourcePairQuality {
    FloatImage shape_correlation, blur_preference;
    struct Residuals {
        // Noise-debiased MSE of G*a-b and a-G*b. These are proxies,
        // NOT measured errors against an unavailable sharp ground truth.
        FloatImage reblur_a, reblur_b; // -1 when unmeasured.
    };
    std::optional<Residuals> residuals;
};
// Optional extra sigmas are propagated numerical-uncertainty proxies. Raw noise
// fields are not modified and unknown-noise windows remain unavailable.
SourcePairQuality compare_source_quality(const FloatImage &a, const FloatImage &b,
                                         std::span<const std::uint8_t> observed, const SourceQualityMaps &quality_a,
                                         const SourceQualityMaps &quality_b, const SourceQualityConfig &config = {},
                                         double additional_sigma_a = 0, double additional_sigma_b = 0,
                                         bool record_residuals = false);
} // namespace panorama
