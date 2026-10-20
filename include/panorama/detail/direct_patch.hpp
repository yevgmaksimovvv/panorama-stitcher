#pragma once
#include "panorama/guided_matching.hpp"
namespace panorama::detail {
struct DirectPatchLinearization {
    bool observed = false;
    double squared_distance = -1, target_stddev = -1;
    std::array<double, 81> residuals{};
    std::array<std::array<double, 8>, 81> jacobian{};
};
// Target and mapping use normalized image coordinates [-1,1]. Source values
// are fixed zero-mean/unit-L2 samples. Derivative matrices must have the SAME
// projective scale as mapping. This is a fitting kernel, not an accept gate.
DirectPatchLinearization linearize_direct_patch(
    const FloatImage &target, const CanonicalPatch &source, const std::array<Point2d, 81> &source_normalized,
    const Homography &mapping, const std::array<Homography, 8> &derivatives, bool need_jacobian = true,
    double minimum_stddev = .01, double border_margin = 0, std::size_t maximum_target_pixels = 8'000'000);
// Nine positive binomial quadrature samples per canonical value. Offsets live
// in SOURCE normalized coordinates and are projected individually; derivatives
// include the warp of every support sample, not just its centre.
DirectPatchLinearization
linearize_footprint_direct_patch(const FloatImage &target, const CanonicalPatch &source,
                                 const std::array<Point2d, 81> &source_normalized, Point2d normalized_step,
                                 const Homography &mapping, const std::array<Homography, 8> &derivatives,
                                 bool need_jacobian = true, double minimum_stddev = .01,
                                 double border_margin = 0, std::size_t maximum_target_pixels = 8'000'000);
Point2d direct_footprint_step(std::size_t source_width, std::size_t source_height);
// Source is already smoothed at sigma=1 in ORIGINAL image pixels. The extra
// target-pixel footprint is pulled through the INITIAL local inverse Jacobian
// at each canonical location. It is frozen before fitting, never GT-derived.
// This is a local Gaussian-PSF approximation, not camera/PSF calibration.
std::optional<CanonicalPatch> sample_footprint_direct_source(const FloatImage &source, Point2d centre,
                                                             const Homography &initial_pixel_mapping,
                                                             std::size_t radius = 12,
                                                             double minimum_stddev = .01);
} // namespace panorama::detail
