#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace panorama::radiometry {
struct ColourMap {
    std::array<double, 3> gain{1, 1, 1}, bias{};
};
struct Sample {
    double source = 0, target = 0;
    bool validation = false;
};
struct AffineRelation {
    bool supported = false, fitted_source_to_target = true;
    bool candidate_available = false;
    double proposed_gain = 1, proposed_bias = 0;
    std::string_view reason = "not_evaluated";
    std::size_t training = 0, validation = 0;
    double gain = 1, bias = 0, source_range = 0, target_range = 0;
    double correlation = 0, validation_correlation = 0;
    double source_quantization_sigma = 0, target_quantization_sigma = 0;
    double training_residual_scale = 0, validation_median_limit = 0, validation_p95_limit = 0;
    double validation_median_source = -1, validation_p95_source = -1;
    double validation_median_target = -1, validation_p95_target = -1;
    // Every observation is retained. -1 means unavailable, not a perfect fit.
    std::vector<double> source_residuals, target_residuals;
};
struct FitConfig {
    std::size_t minimum_training = 128, minimum_validation = 32, iterations = 8;
    double maximum_gain = 64, minimum_correlation = .94;
};
// Fits the wider-range channel as the independent variable, then exports the
// relation in source->target coordinates. Inversion is algebraic, not a second
// biased regression. No parameter is silently clamped to a feasible boundary.
AffineRelation fit_relation(std::span<const Sample> samples, const FitConfig &config = {});
struct ColourSample {
    std::size_t pixel = 0;
    std::array<float, 3> source{}, target{};
    bool validation = false;
    std::uint8_t valid_channels = 7; // Native window eligibility; actual RGB is retained for every channel.
    std::uint8_t range_channels = 7;
    std::array<float, 3> shape_correlation{-2, -2, -2}; // -2 = not measured.
};
struct NativeQualitySummary {
    std::size_t measured = 0;
    double structure = -1, signal_to_noise = -1, clipped_fraction = -1;
};
struct ObservationAttempt {
    std::size_t pixel = 0;
    bool validation = false;
    std::string_view status = "not_processed";
};
struct PairEvidence {
    bool examined = false, allow_render = true, quantization_propagated = false;
    std::string_view status = "bounded_target_reference", reference = "target";
    std::string_view clipping_policy = "per_channel";
    bool local_shape_checked = false;
    std::size_t grid_step = 4;
    std::array<AffineRelation, 3> channels;
    std::vector<ColourSample> observations;
    std::size_t observation_radius = 0;
    std::vector<ColourSample> raw_observations, all_raw_observations;
    std::array<AffineRelation, 3> raw_channels;
    std::vector<ObservationAttempt> sampling_attempts;
    std::array<NativeQualitySummary, 2> raw_quality;
    double source_quantization_floor = 0, target_quantization_floor = 0;
};
} // namespace panorama::radiometry
