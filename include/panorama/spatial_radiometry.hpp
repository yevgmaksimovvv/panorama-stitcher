#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace panorama {
using SpatialColourBasis = std::array<double, 6>; // 1,u,v,u*u,u*v,v*v; original pixel centres in [-1,1].
using SpatialColourField = std::array<SpatialColourBasis, 3>;
SpatialColourBasis spatial_colour_basis(double u, double v);
double spatial_colour_value(const SpatialColourBasis &coefficients, const SpatialColourBasis &basis);
// Exact extrema of a quadratic on the CLOSED native square, not just corners.
double maximum_spatial_colour_correction(const SpatialColourBasis &coefficients);
struct SpatialColourObservation {
    std::size_t first = 0, second = 0, sample = 0;
    SpatialColourBasis first_basis{},
        second_basis{}; // Mean of basis at ORIGINAL bilinear taps, not basis(mean).
    std::array<double, 3> first_colour{}, second_colour{};
    std::uint8_t eligible_channels = 7;
    bool validation = false;
};
struct SpatialColourConfig {
    std::size_t minimum_training_per_pair = 128, minimum_validation_per_pair = 32, iterations = 8;
    double huber = .01, maximum_correction = .06;
};
struct SpatialColourPairCheck {
    std::size_t first = 0, second = 0, channel = 0, training = 0, validation = 0;
    double mse_before = -1, mse_after = -1, p95_before = -1, p95_after = -1;
    bool supported = false;
};
struct SpatialColourResult {
    bool candidate_available = false, supported = false, bounded = false;
    std::string_view status = "not_processed";
    std::size_t frames = 0, reference = 0;
    std::array<std::size_t, 3> training{}, rank{};
    std::vector<SpatialColourField> fields;
    std::vector<SpatialColourPairCheck> checks;
    std::vector<std::array<double, 3>> residuals; // ALL original observations; -1 = channel ineligible.
    std::vector<std::array<double, 3>> maximum_corrections;
};
// Fixed additive quadratic model; affine maps and geometry stay immutable.
// Own column-pivoted Householder QR, no normal equations/ridge/rank from priors.
// IRLS reads TRAINING only. Every eligible held-out mean remains in its pair's
// MSE/p95 gate; no filtering/reweighting held-out data. Reference field is exactly
// zero. Supported requires unregularized full rank, bounded whole-frame fields,
// and NON-INCREASE of BOTH held-out MSE and p95 in EVERY measured pair/channel.
SpatialColourResult fit_spatial_colour(std::span<const SpatialColourObservation> observations,
                                       std::size_t frames, std::size_t reference,
                                       const SpatialColourConfig &config = {});
} // namespace panorama
