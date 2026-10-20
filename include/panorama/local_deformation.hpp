#pragma once
#include "panorama/geometry.hpp"

namespace panorama {
struct LocalDisplacement {
    // Pixel-edge-normalized source coordinates: ((x+.5)/width, (y+.5)/height).
    Point2d point, displacement;
};
struct LocalDeformation {
    double radius = 0, lipschitz_bound = 0;
    Point2d displacement_bound{};
    std::vector<Point2d> centres, coefficients;
};
struct LocalDeformationFit {
    bool available = false;
    std::string_view status = "not_processed";
    LocalDeformation proposed;
    std::vector<double> fitting_residuals; // Unit-square distances, EVERY fitting observation.
};
// Own compact radial interpolation, phi(r)=(1-r)^4(4r+1), with a strictly
// positive diagonal regularizer. This estimates a proposal, NOT its image
// accuracy. Every observation remains in the fit and residual export.
// A global analytic ||D displacement|| bound <1 certifies no folds and a
// unique inverse; it is not a substitute for frozen image validation.
LocalDeformationFit fit_local_deformation(std::span<const LocalDisplacement> points, double radius,
                                          double regularization = 1e-4);
// Overdetermined smooth proposal: centres are fixed BEFORE reading residuals.
// Own streaming Givens QR uses EVERY observation with identical weight; no
// interpolation through noisy dense points, and no validation-driven selection.
LocalDeformationFit fit_local_deformation_basis(std::span<const LocalDisplacement> points,
                                                std::span<const Point2d> centres, double radius,
                                                double regularization = 1e-4);
// Trust-region interpolation of two certified geometric maps, NOT RGB blending.
// Preserves the original control coordinates; endpoint amounts are bit-exact.
LocalDeformation interpolate_local_deformations(const LocalDeformation &baseline,
                                                const LocalDeformation &proposal, double amount);
Point2d local_displacement(const LocalDeformation &deformation, Point2d source);
Point2d deform_local_point(const LocalDeformation &deformation, Point2d source);
// A posteriori inverse-position bound <= tolerance. No clipping or last-iterate
// success on budget exhaustion; outside all compact supports the map is identity.
std::optional<Point2d> invert_local_point(const LocalDeformation &deformation, Point2d target,
                                          double tolerance = 1e-10, std::size_t maximum_iterations = 64);
Point2d deform_image_coordinate(const LocalDeformation *deformation, std::size_t width, std::size_t height,
                                Point2d source);
std::optional<Point2d> undeform_image_coordinate(const LocalDeformation *deformation, std::size_t width,
                                                 std::size_t height, Point2d mapped);
struct DeformedImageMap {
    std::size_t width = 0, height = 0;
    const LocalDeformation *deformation = nullptr;
};
// Source original pixels -> deformed source -> relative H -> inverse target
// field -> target original pixels. Borrowed fields must remain alive.
std::optional<Point2d> map_deformed_pair(const Homography &relative, DeformedImageMap source,
                                         DeformedImageMap target, Point2d point);
} // namespace panorama
