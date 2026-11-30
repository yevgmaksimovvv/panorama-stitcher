#pragma once
#include "panorama/rotation_camera.hpp"
#include "panorama/series_refinement.hpp"

namespace panorama {
struct RotationCameraResidual {
    bool valid = false;
    std::array<double, 4> residual{}; // forward x/y, backward x/y, ORIGINAL pixel units
    // Left/world rotation increments: source xyz, target xyz; source/target log focal.
    // Columns 8/9 are the source/target normalized division coefficients.
    std::array<std::array<double, 10>, 4> jacobian{};
};
RotationCameraResidual rotation_camera_residual(const RotationCamera &source, const RotationCamera &target,
                                                const PointPair &points);
// Actual left SO(3) increment and a common fx/fy logarithmic scale. Sensor
// dimensions/principal point/aspect stay owned; numerical orthogonality is restored.
RotationCamera increment_rotation_camera(const RotationCamera &camera, Direction3d rotation,
                                         double log_focal, double division_increment = 0);
Homography increment_world_rotation(const Homography &camera_to_world,Direction3d rotation);
std::vector<Homography> rotation_camera_pose_matrices(std::span<const RotationCamera> cameras,
                                                      std::size_t reference);
struct RotationCameraBundleConfig {
    std::size_t maximum_iterations = 100, maximum_damping_trials = 8, maximum_matches = 100000;
    double huber_pixels = 1.5, initial_damping = 1e-3;
    double maximum_rotation_increment = .1, maximum_log_focal_increment = .1;
    double minimum_focal_ratio = .05, maximum_focal_ratio = 20;
    bool shared_normalized_focal = false; // Explicit ablation; independent source focals by default.
    bool refine_division_lenses = false;
    double maximum_division_increment = .05; // Numerical step budget; |beta|<1 is the no-fold domain.
    bool shared_division_coefficient = false;
    bool operator==(const RotationCameraBundleConfig &) const = default;
};
struct RotationCameraBundleStep {
    std::size_t iteration = 0, trial = 0;
    double damping = 0, cost = -1, maximum_increment = 0;
    bool accepted = false;
    std::string_view status = "not_processed";
};
void validate_rotation_camera_bundle_config(const RotationCameraBundleConfig &configuration);
struct RotationCameraBundle {
    bool improved_fit = false, converged = false;
    // Tiny damped steps at a search boundary are NOT stationary calibration.
    bool focal_domain_limited = false, numerically_stalled = false;
    bool lens_domain_limited = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0, parameters = 0, accepted_steps = 0, numerical_rank = 0;
    std::size_t focal_domain_rejections = 0;
    std::size_t lens_domain_rejections = 0;
    double initial_cost = -1, final_cost = -1, minimum_scaled_pivot = -1;
    RotationCameraBundleConfig configuration;
    std::vector<RotationCamera> initial, proposed;
    std::vector<Homography> proposed_poses;
    std::vector<SeriesFitMatch> matches; // ALL supplied fitting observations/weights, never audit inliers.
    std::vector<RotationCameraBundleStep> steps;
};
// Own sparse-Jacobian/dense-normal LM with an undamped numerical rank check,
// robust symmetric PIXEL reprojection and positive depth in both directions.
// This only proposes parameters. Fresh original-RGB evidence grants adoption.
RotationCameraBundle refine_rotation_cameras(std::span<const RotationCamera> initial,
                                             std::span<const SeriesFitMatch> matches, std::size_t reference,
                                             const RotationCameraBundleConfig &configuration = {});
} // namespace panorama
