#pragma once
#include "panorama/division_lens.hpp"
#include "panorama/series_graph.hpp"
namespace panorama {
struct ProjectiveLensCertificate {
    bool injective = false, pole_free = false, reverses_orientation = false;
    double numerator_lower = 0, numerator_upper = 0, minimum_lens_denominator = 0;
    std::string_view status = "not_processed";
};
struct ProjectiveLensBounds {
    double left = 0, top = 0, right = 0, bottom = 0;
};
// A 2D source-surface map, NOT a calibrated rotation/360 camera.
// source native -> division-undistorted ideal pixel -> H -> reference chart.
// Its complete-source no-pole certificate bounds the denominator quadratic
// over the WHOLE acquired rectangle (including interior stationary points),
// using outward-rounded intervals. No bilinear four-corner surrogate is used.
class ProjectiveLensSource {
  public:
    ProjectiveLensSource(SeriesFrame frame, const Homography &ideal_to_reference, double beta = 0);
    std::size_t width() const { return frame_.width; }
    std::size_t height() const { return frame_.height; }
    Point2d centre() const { return centre_; }
    double radius_squared() const { return radius_squared_; }
    double division_coefficient() const { return beta_; }
    const Homography &homography() const { return h_; }
    const Homography &inverse_homography() const { return inverse_; }
    const ProjectiveLensCertificate &certificate() const { return certificate_; }
    // Numerical source chart expanded by nonnegative native-pixel padding.
    // Used for certified local deformations BEFORE lens undistortion; this
    // never extends acquired RGB support or authorizes sampling outside it.
    ProjectiveLensCertificate certificate_with_native_padding(Point2d padding) const;
    std::optional<Point2d> original_to_reference(Point2d native) const;
    std::optional<Point2d> reference_to_original(Point2d reference) const;
    ProjectiveLensBounds reference_bounds(std::size_t edge_intervals = 32) const;

  private:
    SeriesFrame frame_;
    Point2d centre_;
    double radius_squared_ = 0, beta_ = 0;
    Homography h_, inverse_;
    ProjectiveLensCertificate certificate_;
};
std::uint64_t projective_lens_fingerprint(const ProjectiveLensSource &source);
class ProjectiveLensPair {
  public:
    ProjectiveLensPair(const ProjectiveLensSource &first, const ProjectiveLensSource &second);
    std::optional<Point2d> forward(Point2d native) const;
    std::optional<Point2d> backward(Point2d native) const;

  private:
    ProjectiveLensSource first_, second_;
    Homography forward_, backward_;
};
std::optional<Point2d> map_projective_lens_pair(const ProjectiveLensSource &source,
                                                const ProjectiveLensSource &target, Point2d native);
} // namespace panorama
