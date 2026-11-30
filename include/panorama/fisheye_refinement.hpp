#pragma once

#include "panorama/fisheye_rotation.hpp"

namespace panorama {
inline constexpr int fisheye_original_crop_radius = 64;
inline constexpr double maximum_fisheye_centre_shift = .25;
inline constexpr double minimum_fisheye_focal = .24, maximum_fisheye_focal = 1.2;

struct FisheyeImageGrid {
    SeriesFrame working, original;
};
struct FisheyeOriginalRig {
    FisheyeProjection lens = FisheyeProjection::equidistant;
    double focal = 0, radial_bend = 0;
    std::vector<std::optional<Homography>> poses;
    Point2d centre_shift_per_short_side{};
    double outer_radial_bend = 0;
    // Optional radius coefficients in units of a working frame's short side.
    std::optional<FisheyeRadialProfile> radial_profile = std::nullopt;
    // Optional separate centres in a simultaneous two-lens capture.
    std::optional<std::array<Point2d,2>> view_centres = std::nullopt;
    FisheyeSensor sensor(SeriesFrame working,std::size_t index=0) const;
};
enum class FisheyeCentrePolicy { fixed, shared, two_views };
enum class FisheyeRadialPolicy { cubic, quintic, bearing_cubic };
struct FisheyeOriginalFit {
    FisheyeOriginalRig rig;
    std::size_t parameters = 0, rank = 0, steps = 0;
    double initial_loss = -1, final_loss = -1;
    std::string_view status = "not_processed";
};

// Observations are in native pixels and must be independent of the subsequent
// RGB validation. One common focal and monotonic radial bend, with the first
// located frame fixed as the world gauge. Lost correspondence rejects the step.
// A supplied bounded profile replaces the focal and bend variables. Its
// angular limit stays fixed while its coefficients and the active poses move.
FisheyeOriginalFit refine_fisheye_originals(std::span<const FisheyeImageGrid> images,
                                           const FisheyeOriginalRig &initial,
                                           std::span<const SeriesFitMatch> training,
                                           FisheyeCentrePolicy centre = FisheyeCentrePolicy::fixed,
                                           FisheyeRadialPolicy radial = FisheyeRadialPolicy::cubic);
double fisheye_original_error(std::span<const FisheyeImageGrid> images,
                              const FisheyeOriginalRig &rig,const SeriesFitMatch &anchor);

struct FisheyeProfileFit {
    std::optional<FisheyeRadialProfile> profile;
    std::optional<FisheyeRadialProfile> seed_profile;
    std::size_t rank = 0,steps = 0;
    double initial_loss = -1,final_loss = -1;
};
// The profile coefficients use the working image's short side as the unit of
// radius. Fit only training matches and keep the accepted poses and centres
// fixed. The caller establishes the angular limit and checks held-out matches.
FisheyeProfileFit refine_fisheye_profile(std::span<const FisheyeImageGrid> images,
                                        const FisheyeOriginalRig &rig,double angle_limit,
                                        std::span<const SeriesFitMatch> training);
double fisheye_original_error(std::span<const FisheyeImageGrid> images,
                              const FisheyeOriginalRig &rig,const FisheyeRadialProfile &profile,
                              const SeriesFitMatch &anchor);

struct FisheyeViewConsistency {
    std::size_t training_links = 0, heldout_links = 0;
    std::size_t training_observations = 0, heldout_observations = 0;
    double training_median_px = -1, heldout_median_px = -1;
};
struct FisheyeConsistencyReview {
    std::vector<FisheyeViewConsistency> views;
    std::optional<std::size_t> training_outlier, confirmed_outlier;
};

// On a fixed rotation rig, each peer contributes one median original-pixel
// error per split. A training outlier must also stand apart on held-out
// observations. This tests compatibility with the rig, not physical motion.
FisheyeConsistencyReview audit_fisheye_view_consistency(std::span<const FisheyeImageGrid> images,
                                                       const FisheyeOriginalRig &rig,
                                                       std::span<const SeriesFitMatch> training,
                                                       std::span<const SeriesFitMatch> heldout);
struct FisheyeCentreModelComparison {
    std::size_t retained = 0, added = 0, lost = 0;
    bool use_individual_centres() const { return added != 0 && lost == 0; }
};

// Compare support measured on the same unused points for both models. Prefer
// one common centre unless separate centres establish an additional link
// while keeping every previously supported link.
FisheyeCentreModelComparison compare_fisheye_centre_models(
    std::span<const FisheyePairEvidence> shared,
    std::span<const FisheyePairEvidence> individual);

} // namespace panorama
