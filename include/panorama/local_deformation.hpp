#pragma once
#include "panorama/geometry.hpp"

namespace panorama {
struct LocalDisplacement {
    // Pixel-edge-normalized source coordinates: ((x+.5)/width, (y+.5)/height).
    Point2d point, displacement;
};
struct LocalDeformation {
    // ||D displacement|| bound, NOT a demand that it be <1. Larger bounds
    // require the independent global-regularity criterion in validation.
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
// Recompute bounds from geometry only, without moving/refitting any coefficient.
// Disconnected compact-support components cannot attain derivative maxima at
// the same point. Their maximum, not their sum, bounds the entire plane.
// Nearby opposing kernels also admit a global Hessian cancellation bound.
// The final bounded cell proof includes the Hessian remainder between samples.
// False means no certificate; this does not prove that an actual fold exists.
bool certify_local_deformation(LocalDeformation &deformation);
double local_inverse_lipschitz_bound(const LocalDeformation &deformation);
// Own compact radial interpolation, phi(r)=(1-r)^4(4r+1), with a strictly
// positive diagonal regularizer. This estimates a proposal, NOT its image
// accuracy. Every observation remains in the fit and residual export.
// A contraction certificate or a global positive-regularity certificate
// proves no folds and a unique inverse; neither substitutes for image validation.
LocalDeformationFit fit_local_deformation(std::span<const LocalDisplacement> points, double radius,
                                          double regularization = 1e-4);
// Regularized smooth proposal: centres are fixed BEFORE reading residuals.
// Own streaming Givens QR uses EVERY observation with identical weight; no
// interpolation through noisy dense points, and no validation-driven selection.
// Native kernel norm c^T K c agrees with the interpolation solver's model.
LocalDeformationFit fit_local_deformation_basis(std::span<const LocalDisplacement> points,
                                                std::span<const Point2d> centres, double radius,
                                                double regularization = 1e-4);
struct LocalDeformationRefinement {
    bool available = false;
    std::string_view status = "not_processed";
    double amount = 0, initial_squared_error = 0, final_squared_error = 0;
    std::size_t added_centres = 0;
    LocalDeformation proposed;
    // Diagnostic values of the unscaled fit; these are NOT a certified map.
    std::vector<Point2d> full_step_coefficients;
    double full_step_derivative_bound = 0;
    std::vector<double> fitting_residuals;
};
// Fit a coefficient increment in the EXISTING basis. No centre/radius is moved
// or selected from validation. The prior is the Tikhonov centre; every fitting
// observation has equal weight. A bounded dyadic step is selected using ONLY
// the analytic no-fold certificate, before any image/held-out assessment.
LocalDeformationRefinement
refine_local_deformation_basis(const LocalDeformation &baseline,
                               std::span<const LocalDisplacement> absolute_observations,
                               double regularization = 1e-4);
// Retain the prior basis, then append zero-valued kernels at centres of occupied
// cells of a fixed 32x24 unit-image grid. Only fitting LOCATIONS determine new
// cells; no residual, RGB value or held-out point selects a centre. Same radius,
// regularization and no-fold step as the fixed-basis increment; never truncate.
LocalDeformationRefinement
refine_local_deformation_observed_grid(const LocalDeformation &baseline,
                                       std::span<const LocalDisplacement> absolute_observations,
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
                                                 std::size_t height, Point2d mapped,
                                                 std::size_t maximum_iterations = 64);
struct DeformedImageMap {
    std::size_t width = 0, height = 0;
    const LocalDeformation *deformation = nullptr;
    std::size_t maximum_inverse_iterations = 64;
};
// Source original pixels -> deformed source -> relative H -> inverse target
// field -> target original pixels. Borrowed fields must remain alive.
std::optional<Point2d> map_deformed_pair(const Homography &relative, DeformedImageMap source,
                                         DeformedImageMap target, Point2d point);
} // namespace panorama
