#pragma once
#include "panorama/geometry.hpp"

namespace panorama {
// Fitzgibbon, CVPR 2001, section 3, equation 2:
// https://www.robots.ox.ac.uk/~vgg/publications/2001/Fitzgibbon01b/fitzgibbon01b.pdf
// Offsets are measured in sensor pixels about the declared optical centre.
// beta is normalized to the squared radius of the farthest aperture corner:
// ideal = native / (1 + beta * ||native||^2 / radius_squared).
// |beta|<1 guarantees a positive tangential AND radial derivative on that disk.
struct DivisionLensProjection {
    Point2d offset{};
    std::array<std::array<double, 2>, 2> jacobian{};
    Point2d coefficient_derivative{};
};
void validate_division_lens(double radius_squared, double beta);
bool division_lens_domain_supported(double radius_squared, double beta) noexcept;
std::optional<Point2d> division_ideal_offset(Point2d native, double radius_squared, double beta);
// Analytic inverse on the monotone branch connected to the optical axis.
// A negative discriminant/unbounded derivative is unknown, never a clamped ray.
// This mathematical projection does not grant acquired-aperture membership.
std::optional<DivisionLensProjection> division_native_offset(Point2d ideal, double radius_squared,
                                                             double beta);
} // namespace panorama
