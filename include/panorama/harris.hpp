#pragma once
#include "panorama/filters.hpp"

#include <array>
#include <string_view>

namespace panorama {
inline constexpr std::size_t harris_pixel_budget = 8'000'000;
struct HarrisConfig {
    double pre_sigma = 1.0; // Zero disables pre-smoothing.
    double tensor_sigma = 1.6;
    double k = 0.04;
};
struct HarrisMaps {
    FloatImage smoothed;
    FloatImage tensor_xx;
    FloatImage tensor_xy;
    FloatImage tensor_yy;
    FloatImage response; // Signed det(M)-k*trace(M)^2; not clipped or normalized.
};
inline constexpr std::array<std::string_view, 5> harris_names{"smoothed", "tensor_xx", "tensor_xy", "tensor_yy",
                                                              "response"};
std::array<const FloatImage *, 5> harris_fields(const HarrisMaps &maps);
void validate_harris_config(const HarrisConfig &config);
std::size_t harris_support_border(const HarrisConfig &config);
HarrisMaps harris_response(const FloatImage &linear_luminance, const HarrisConfig &config = {});

namespace detail {
// Descriptors use sigma 1 even when Harris has different pre-smoothing.
struct OrientedHarrisLevel {
    FloatImage response;
    FloatImage smoothed;
    SobelResult gradients;
};
OrientedHarrisLevel oriented_harris_level(const FloatImage &linear_luminance, const HarrisConfig &config = {});
} // namespace detail

struct Keypoint {
    std::size_t x, y;
    float response;
    bool operator==(const Keypoint &) const = default;
};
struct NmsConfig {
    std::size_t radius = 5; // Square neighbourhood, Chebyshev distance.
    std::size_t border = 9; // Excluded BEFORE threshold and maximum calculation.
    double relative_threshold = 0.01;
    double absolute_threshold = 1e-12;
    std::size_t maximum_points = 400;
};
struct NmsResult {
    FloatImage candidates;
    FloatImage local_maxima;      // Binary mask before top-N cap; response values live in HarrisMaps.
    std::vector<Keypoint> points; // Response descending, then (y,x) ascending.
    std::size_t candidate_count = 0;
    std::size_t local_maximum_count = 0;
    double positive_peak = 0;
    double threshold = 0;
};
void validate_nms_config(const NmsConfig &config);
NmsResult suppress_nonmaxima(const FloatImage &response, const NmsConfig &config = {});
} // namespace panorama
