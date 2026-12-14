#pragma once

#include "panorama/geometry.hpp"
#include "panorama/image.hpp"

namespace panorama {
inline constexpr int fisheye_rim_black_level_limit=8;
inline constexpr double relative_rim_exterior_steps = 16.;
inline constexpr double border_fisheye_margin_steps = 2*relative_rim_exterior_steps;
struct CircularFisheyeAperture {
    Point2d centre;
    double measured_radius = 0;
    double usable_radius = 0;
    bool contains_interpolation_taps(Point2d native) const;
    // All bilinear taps reachable within the native coordinate bound must be
    // inside the measured circle, with bright original pixels connecting any
    // taps outside the conservative circle to its interior.
    bool observed_rim_contains_taps(const RgbImage &original,Point2d native,
                                    double displacement,std::uint8_t black_level) const;
};
inline constexpr std::size_t maximum_rectangular_aperture_regions = 3*3+7*7;
struct FisheyeApertureRegion {
    // Bounds are inclusive pixel centres in the original sensor.
    std::size_t first_x,first_y,last_x,last_y;
    bool contains(Point2d native,double margin=0) const;
    bool operator==(const FisheyeApertureRegion &) const = default;
};
struct FisheyeApertureRow {
    std::size_t first=1,last=0;  // Inclusive native pixel centres; first > last means empty.
};

struct FisheyeAcquiredAperture {
    std::size_t width,height;
    std::optional<CircularFisheyeAperture> circle;
    std::size_t rectangular_inset = 0;
    // A nonempty list restricts the rectangular support to the union of these
    // regions. Each interpolation footprint must fit in one measured region.
    std::vector<FisheyeApertureRegion> regions{};
    std::vector<FisheyeApertureRow> native_rows{}; // Optional additional optical support constraint.
    bool contains_interpolation_taps(Point2d native) const;
    bool covers_cell(Point2d centre,double native_focal_upper,double radial_bend,
                     double off_axis,double angular_radius,double outer_bend = 0) const;
};
enum class FisheyeRimState { unresolved, rim, lit_sensor_edge };
struct FisheyeRimObservation {
    std::size_t angle = 0;
    Point2d pixel;
    FisheyeRimState state = FisheyeRimState::unresolved;
    bool held_out = false;
    double fit_error = -1;
    double inner_transition_radius = -1;
};
struct FisheyeApertureReview {
    std::optional<CircularFisheyeAperture> aperture;
    double step = 0;
    std::size_t training_rims = 0, training_inliers = 0;
    std::size_t heldout_rims = 0, heldout_inliers = 0, contradictions = 0;
    std::vector<FisheyeRimObservation> observations;
    bool used_inner_rim = false;
    bool used_relative_profile = false;
    bool used_symmetric_relative_profile = false;
    bool used_sensor_border_profile = false;
    std::uint8_t border_black_level = 0;
    std::optional<std::array<std::size_t,4>> rectangular_corners;
};
// A sufficient condition for the entire spherical cell, including all RGB
// interpolation taps, to lie in the inferred optical and sensor apertures.
// native_focal_upper absorbs the larger working-to-original scale.
bool fisheye_aperture_covers_cell(const CircularFisheyeAperture &aperture,
                                 std::size_t width,std::size_t height,Point2d centre,
                                 double native_focal_upper,double radial_bend,
                                 double off_axis,double angular_radius);

// Local photometric evidence only. No optical aperture is inferred from it.
bool illuminated_fisheye_taps(const RgbImage &original,Point2d native);
// Includes every bilinear tap within the given bound on native coordinates.
bool illuminated_fisheye_footprint(const RgbImage &original,Point2d centre,double radius);

// A circle is inferred only from rays with dark exterior evidence and a
// sustained inward transition. If the circle cannot be measured, require
// illuminated edges and four supported corners before using the sensor rectangle.
FisheyeApertureReview measure_fisheye_aperture(const RgbImage &original,bool allow_relative_profile=false,
                                               bool search_relative_profile=false);
// For a rectilinear sensor with inconclusive outer edges, test interior
// rectangles with the same border and corner evidence. Return native pixels.
std::optional<std::size_t> measure_rectangular_aperture_inset(const RgbImage &original);
// Fallback for a sensor without a certified full or inset aperture.
std::vector<FisheyeApertureRegion> measure_rectangular_aperture_regions(const RgbImage &original);

// Replay the conservative disk against original RGB on disjoint angular folds.
bool supports_relative_fisheye_disk(const RgbImage &original,const CircularFisheyeAperture &circle,double step);
// Replay a central disk whose edge was confirmed against the observed
// sensor border, beyond the immediate lens falloff and reflections.
bool supports_sensor_border_fisheye_disk(const RgbImage &original,const CircularFisheyeAperture &circle,double step);

// Width inside the usable circle where strong optical attenuation appears
// across the training and withheld angular sectors of the original.
double measured_fisheye_falloff(const RgbImage &original,const CircularFisheyeAperture &circle,
                                double step,std::uint8_t black_level);
} // namespace panorama
