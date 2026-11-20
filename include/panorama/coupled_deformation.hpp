#pragma once
#include "panorama/local_deformation.hpp"
#include "panorama/rotation_camera.hpp"

namespace panorama {
struct CoupledDeformationFrame {
    std::size_t width = 0, height = 0;
    Homography pose = identity_homography;
    std::optional<LocalDeformation> prior;
    bool field_fixed = false;
    double division_coefficient = 0;
};
struct CoupledDeformationObservation {
    std::size_t source = 0, target = 0;
    Point2d source_point{}, target_point{}; // Original pixel centres; fitting cohort ONLY.
};
enum class CoupledFittingError { symmetric_transfer, geometric_reprojection };
struct CoupledDeformationConfig {
    double new_field_radius = .25, regularization = 1e-4;
    bool refine_global_poses = false;
    bool refine_local_fields = true;
    std::size_t maximum_iterations = 8; // Outer sweeps; <=2*frame_count solves with global poses enabled.
    // Zero retains exact least-squares arithmetic. Positive values use a
    // vector Huber loss on symmetric native-pixel RMS, with all rows retained.
    double huber_native_threshold = 0;
    CoupledFittingError fitting_error = CoupledFittingError::symmetric_transfer;
};
struct CoupledDeformationStep {
    double amount = 0, squared_error = 0, objective = 0, maximum_lipschitz_bound = 0;
    std::size_t sweep = 0;
    std::uint16_t frozen_frames = 0;
    std::uint16_t frozen_pose_frames = 0;
};
struct CoupledDeformationRefinement {
    bool available = false;
    std::string_view status = "not_processed";
    std::string_view optimization_status = "not_started";
    std::size_t iterations = 0, unknowns = 0;
    std::size_t sweeps = 0, linear_solves = 0;
    double initial_squared_error = 0, final_squared_error = 0;
    double initial_unweighted_squared_error = 0, final_unweighted_squared_error = 0;
    double initial_objective = 0, final_objective = 0;
    double initial_robust_data_loss = 0, final_robust_data_loss = 0;
    std::vector<std::optional<LocalDeformation>> proposed;
    std::vector<Homography> proposed_poses;
    std::vector<std::array<std::size_t, 2>> basis_grids;
    std::vector<CoupledDeformationStep> steps;
    // Diagnostic ONLY: last UNRESTRICTED full QR step, before certification.
    // Same fixed centres as proposed; these coefficients must NEVER be rendered.
    std::vector<std::vector<Point2d>> last_joint_unproved_coefficients;
    // Transfer RMS, or sqrt(2)*optimal pair correction norm, divided by
    // sqrt(reference pixel area). Both modes agree for an identity map.
    std::vector<double> fitting_residuals;
    // Latent fitting coordinates, NOT new RGB measurements or audit targets.
    std::vector<PointPair> corrected_fitting_points;
    double maximum_correction_objective_resolution = 0;
};
// Joint Gauss-Newton on SYMMETRIC ORIGINAL-pixel reprojection, invariant to the
// common projective chart. Own streaming Givens QR; exact projective and
// implicit field-inverse derivatives; Tikhonov centre is the immutable prior.
// Local increments use their kernel-native space norm, independent of
// duplicating a basis function. Camera increments retain the identity prior.
// Retain old kernels and start with the fixed 32x24 dictionary using only
// fitting locations on BOTH sides. Coarsen the dictionary by halves ONLY when
// required by the fixed 128-kernel/frame and 768-unknown QR work budgets, before
// evaluating any residual. The reference field and pose stay fixed. Optional
// global pose corrections use eight additive homography parameters in each
// ORIGINAL image's unit square; their identity is the regularization centre.
// Every dyadic step requires every field's global no-fold certificate and
// descent of the FITTING objective. Within each sweep, fields whose full update
// has no certificate are held at their CURRENT values for a conditional solve
// of the remaining variables. Every observation remains in that solve/score.
// No image, holdout or quality gate chooses a
// basis, radius, regularizer or step. This returns a proposal, never adoption.
// Optional positive row multipliers affect fitting ONLY, as in Moving DLT's
// spatially weighted bundle adjustment. The data objective uses weight^2;
// every observation still has an UNWEIGHTED exported residual. Empty is the
// original arithmetic. No zero weight can silently erase a correspondence.
// geometric_reprojection is available for fixed global poses: each measured
// pair retains both original coordinates and adds a latent corrected pair.
// Own local Gauss-Newton point correction and orthogonal QR elimination avoid
// the perspective-dependent weighting of symmetric transfer error. Numeric
// stationarity is bounded by coordinate-inverse accuracy; a failed correction
// refuses the complete proposal, rather than deleting that observation.
// With owned physical cameras, pair transfers use positive-depth relative
// rotation. All newly added kernel support stays inside the sensor aperture.
CoupledDeformationRefinement
refine_coupled_deformations(std::span<const CoupledDeformationFrame> frames,
                            std::span<const CoupledDeformationObservation> fitting, std::size_t reference,
                            const CoupledDeformationConfig &config = {},
                            std::span<const double> row_weights = {},
                            std::span<const RotationCamera> physical_cameras = {});
// Exact native -> bounded local deformation -> division lens -> projective
// source chart. These numerical coordinates never extend acquired RGB support.
// Certificate checks the entire displaced source enclosure, not fit points only.
bool certify_coupled_source_chart(const CoupledDeformationFrame &frame, const LocalDeformation *field);
std::optional<Point2d> coupled_source_coordinate(const CoupledDeformationFrame &frame,
                                                 const LocalDeformation *field, Point2d original);
} // namespace panorama
