#pragma once
#include <string_view>

#include "panorama/rotation_camera.hpp"
#include "panorama/series_refinement.hpp"

namespace panorama {
enum class FisheyeProjection { equidistant, equisolid, rectilinear };
// Maximum of the radial and tangential projection derivatives, in focal
// lengths per radian, inside a front-facing cone of the given half-angle.
std::optional<double> rectilinear_derivative_scale(double maximum_angle);
inline constexpr double maximum_fisheye_radial_bend = .25;
// Bounds the derivative variation of u(1 + k3*u^2 + k5*u^4), 0 <= u <= 1.
bool valid_fisheye_radial_shape(double radial_bend,double outer_bend);

// Radius in sensor pixels is u*(p0 + p1*u + p2*u^2 + p3*u^3),
// where u is the ray angle divided by the calibrated angle limit.
struct FisheyeRadialProfile {
    double angle_limit;
    std::array<double,4> coefficients;
    double derivative_upper_bound() const;
};

// A radial camera on an acquired rectangular sensor. Fisheye lenses may see
// behind the optical plane. A rectilinear lens accepts only front-facing rays.
class FisheyeSensor {
  public:
    FisheyeSensor(SeriesFrame frame,double focal_pixels,FisheyeProjection projection,
                  double radial_bend = 0,Point2d centre_shift_pixels = {},double outer_bend = 0);
    FisheyeSensor(SeriesFrame frame,FisheyeRadialProfile profile,Point2d centre_shift_pixels = {});
    // Measured odd angular polynomial r=f*t*(1+k1*t^2+k2*t^4). Unlike a search prior,
    // monotonicity on [0,pi] is verified analytically for these supplied coefficients.
    static FisheyeSensor calibrated_equidistant(SeriesFrame frame,double focal_pixels,
        Point2d centre_shift_pixels,double k1,double k2);
    std::optional<Direction3d> direction(Point2d pixel) const;
    std::optional<Point2d> coordinate(Direction3d ray) const;
    // Continuous lens prediction for residuals. It may lie outside the
    // sensor and must never be used to acquire or certify an RGB sample.
    std::optional<Point2d> model_coordinate(Direction3d ray) const;

  private:
    SeriesFrame frame_;
    Point2d centre_;
    double focal_,radial_bend_,outer_bend_;
    FisheyeProjection projection_;
    std::optional<FisheyeRadialProfile> profile_;
};

struct FisheyePairSupport {
    std::string_view status = "no_rotation";
    std::size_t inliers = 0;
    double first_hull_fraction = -1,second_hull_fraction = -1;
    bool accepted() const { return status=="supported"; }
};
struct FisheyePairEvidence {
    std::size_t first = 0, second = 0;
    std::size_t training = 0, training_inliers = 0, held_out = 0;
    std::size_t pair_holdout_inliers = 0, tree_holdout_inliers = 0, global_holdout_inliers = 0;
    double global_holdout_inlier_p95 = -1;
    bool used_for_initialization = false, global_holdout_supported = false;
    FisheyePairSupport training_support,local_holdout_support;
    bool support_before_reference_refit = false;
};
struct FisheyeClaimEvidence {
    bool held_out = false, training_inlier = false;
    double pair_error = -1, global_error = -1;
};
struct FisheyeRotationBundleEvidence {
    std::string_view status = "not_processed";
    std::size_t training = 0, held_out = 0;
    std::size_t inliers_before = 0, inliers_after = 0;
    double focal_before = -1, focal_after = -1;
    double capped_error_before = -1, capped_error_after = -1;
    bool adopted = false;
};
struct FisheyeRotationReview {
    FisheyeProjection projection = FisheyeProjection::equidistant;
    double focal_per_short_side = 0;
    std::size_t reference_sensor = 0;
    std::vector<std::optional<Homography>> optical_to_reference;
    std::vector<FisheyePairEvidence> pairs;
    std::vector<FisheyeClaimEvidence> claims;
    bool training_graph_connected = false, heldout_graph_connected = false;
    bool reference_component_refit = false;
    std::optional<FisheyeRotationBundleEvidence> bundle;
};

// Image-derived correspondences only. The two fixed optical families share
// one normalized focal length across the sequence. Spatially aliased tracks
// stay wholly in training or held-out data. Optical selection, pair fitting
// and tree construction see training only. The largest supported component
// supplies the reference sensor. If views stay unlocated, rebuild the evidence
// split and fit inside that component. A held-out
// descriptor graph is diagnostic and does not certify original RGB, seams or
// spherical coverage.
FisheyeRotationReview review_fisheye_rotations(std::span<const SeriesFrame> frames,
                                              std::span<const SeriesFitMatch> claims);
// The explicit rectilinear mode estimates a shared ideal pinhole lens.
FisheyeRotationReview review_fisheye_rotations(std::span<const SeriesFrame> frames,
                                              std::span<const SeriesFitMatch> claims,
                                              bool rectilinear_only,
                                              bool try_rotation_bundle = false);
} // namespace panorama
