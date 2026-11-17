#pragma once
#include "panorama/rotation_focal.hpp"
#include <cstdint>

namespace panorama {
// Camera homography/ray convention: Shum & Szeliski, ICCV 1998, section 2.2:
// https://szeliski.org/papers/Shum_PanoramicAlignment_ICCV98.pdf
// Newton polar iteration: Higham, SIAM J. Sci. Stat. Comput. 7(4), 1986, section 3:
// https://eprints.maths.manchester.ac.uk/694/1/high86p.pdf
// Implementation, focal profiling and all validation here are our own C++.
struct Direction3d {
    double x = 0, y = 0, z = 1;
};
struct PinholeIntrinsics {
    std::size_t width = 0, height = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;
    bool operator==(const PinholeIntrinsics &) const = default;
};
// Right-handed world axes follow the reference sensor: x right, y down,
// z forward. This numerical camera model is NOT an image-registration certificate.
class RotationCamera {
  public:
    RotationCamera(PinholeIntrinsics intrinsics, const Homography &camera_to_world,
                   double division_coefficient = 0);
    const PinholeIntrinsics &intrinsics() const { return intrinsics_; }
    const Homography &camera_to_world() const { return rotation_; }
    double division_coefficient() const { return division_coefficient_; }
    double aperture_radius_squared() const { return aperture_radius_squared_; }
    // Native acquired aperture is [-.5,w-.5] x [-.5,h-.5]. No extrapolation.
    std::optional<Direction3d> original_direction(Point2d native) const;
    // Positive camera depth is mandatory. Antipodal/behind-camera rays are absent.
    std::optional<Point2d> original_coordinate(Direction3d world) const;
    Direction3d optical_axis() const;
    bool operator==(const RotationCamera &) const = default;

  private:
    PinholeIntrinsics intrinsics_;
    Homography rotation_;
    double division_coefficient_ = 0, aperture_radius_squared_ = 0;
};
// Deterministic binding of the complete owned sensor map, including lens terms.
// Not an authentication or geometric-accuracy certificate.
std::uint64_t rotation_camera_fingerprint(const RotationCamera &camera);
// Checks H_i ~ C R_i K_i^-1 for ONE common chart C, including arbitrary
// homogeneous signs/scales. With a division lens these H describe the IDEAL
// sensor chart, not the nonlinear native-pixel map. The owned camera rays must
// be used for every native observation. This checks chart provenance only.
bool rotation_camera_pose_context_matches(std::span<const RotationCamera> cameras,
                                          std::span<const Homography> chart_poses);
enum class RotationCameraIntrinsics { independent_focal, shared_normalized_focal };
struct RotationCameraConfig {
    RotationFocalConfig focal;
    RotationCameraIntrinsics intrinsics = RotationCameraIntrinsics::independent_focal;
    std::size_t maximum_polar_iterations = 32; // Numerical work, not an acceptance limit.
    bool operator==(const RotationCameraConfig &) const = default;
};
void validate_rotation_camera_config(const RotationCameraConfig &config);
struct RotationCameraFrameFit {
    double orthogonality_error = -1, polar_residual = -1;
    double maximum_reference_chart_displacement = -1;
    std::size_t polar_iterations = 0, chart_samples = 0, unprojectable_chart_samples = 0;
};
struct RotationCameraHypothesis {
    bool available = false, rotation_compatible = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0;
    RotationFocalFit focal;
    RotationCameraConfig configuration;
    std::vector<double> focal_pixels; // Each source owns its focal; focal.focal_ratio refers to reference.
    std::vector<Homography> original_poses, relative_poses, camera_poses;
    // A rigid candidate is retained for DIAGNOSTICS even when the original
    // homographies contradict it. It must be rechecked on original RGB before use.
    std::vector<RotationCamera> cameras;
    std::vector<RotationCameraFrameFit> frames;
};
// H_i maps original i into an arbitrary working chart; the reference camera is
// the world gauge. K_ref^-1 H_ref^-1 H_i K_i is projected onto SO(3) by our
// Newton polar iteration after determinant-gauge normalization. Centred
// principal points and square pixels are explicit assumptions. By default each
// image has its own focal (zoom is allowed); shared normalized focal is an ablation.
RotationCameraHypothesis estimate_rotation_cameras(std::span<const SeriesFrame> frames,
                                                   std::span<const Homography> poses,
                                                   std::size_t reference = 0,
                                                   const RotationCameraConfig &config = {});

// Longitude in [-pi,pi), latitude in [-pi/2,pi/2], +latitude points upwards.
// At either pole longitude is canonically zero. These functions map DIRECTIONS,
// not a planar stitched bitmap. The equirectangular aperture is width:height=2:1.
Point2d direction_angles(Direction3d direction);
Direction3d angles_direction(Point2d longitude_latitude);
Point2d equirectangular_coordinate(Direction3d direction, std::size_t width, std::size_t height);
Direction3d equirectangular_direction(Point2d native, std::size_t width, std::size_t height);
} // namespace panorama
