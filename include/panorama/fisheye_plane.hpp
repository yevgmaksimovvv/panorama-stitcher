#pragma once

#include "panorama/fisheye_refinement.hpp"

namespace panorama {
struct FisheyePlaneClaim {
    // "attached" is the unlocated image, "reference" is an already located view.
    std::size_t reference = 0;
    Point2d attached, reference_pixel;
    bool held_out = false;
};
struct FisheyePlaneMap {
    Homography source_to_world, world_to_source;
    Direction3d source_axis, world_axis;
    std::optional<Direction3d> direction(Direction3d source) const;
    std::optional<Direction3d> source(Direction3d world) const;
};
struct FisheyeAcquiredAperture;
struct FisheyeFloorCell {
    Point2d native_centre;
    double native_radius;
};
// A sufficient bound on all raw sample centres within the angular cell.
// Rejects a cell that leaves a signed hemisphere or the measured aperture.
std::optional<FisheyeFloorCell> project_fisheye_floor_cell(const FisheyePlaneMap &plane,
    const FisheyeOriginalRig &rig,FisheyeImageGrid grid,const FisheyeAcquiredAperture &aperture,
    std::size_t pixel,std::size_t width,std::size_t height);
struct FisheyeFloorGap {
    std::size_t seed;
    std::vector<std::size_t> cells;
    std::vector<std::size_t> observed_boundary;
};
// The source map's green channel is the acquired owner, or zero for a gap.
// Locate the connected missing region nearest the floor chart's axis.
std::optional<FisheyeFloorGap> locate_fisheye_floor_gap(const RgbImage &source_map,
                                                       const Homography &chart_to_world);
struct FisheyePlaneFit {
    std::optional<FisheyePlaneMap> plane;
    std::size_t training = 0, training_inliers = 0, training_views = 0;
    std::size_t held_out = 0, heldout_inliers = 0, heldout_views = 0;
    std::vector<double> errors; // Maximum of the two working-pixel transfer errors, -1 if unavailable.
};

// The attached view may have moved. Fit ONE sphere-to-sphere ray homography
// for a single plane through the already located reference views. No camera
// pose or support of off-plane pixels is implied. Selection sees training only.
FisheyePlaneFit fit_fisheye_plane(SeriesFrame attached,std::span<const SeriesFrame> frames,
                                const FisheyeOriginalRig &rig,std::span<const FisheyePlaneClaim> claims,
                                std::optional<Point2d> attached_shift_per_short_side = {});
struct FisheyePlaneGroup {
    FisheyePlaneMap plane;
    std::vector<std::size_t> members; // Original training rows only.
};
struct FisheyePlaneGrouping {
    std::size_t eligible=0,hypotheses=0;
    bool budget_limited=false;
    std::vector<FisheyePlaneGroup> groups;
};
// Fit hypotheses in calibrated ray charts and cluster their preferences
// using the existing bidirectional working-pixel gate and nonoverlapping
// source windows at original resolution for hypothesis support.
FisheyePlaneGrouping discover_fisheye_plane_groups(FisheyeImageGrid attached,std::span<const SeriesFrame> frames,
        const FisheyeOriginalRig &rig,std::span<const FisheyePlaneClaim> claims);
struct FisheyeAttachmentOptics {
    Point2d centre_shift_per_short_side;
    double radial_scale=1.;
    FisheyeSensor sensor(SeriesFrame working,const FisheyeOriginalRig &shared) const;
};
enum class FisheyeAttachmentFit {fixed,centre,centre_and_scale};
struct FisheyePlaneRefit {
    FisheyePlaneMap map;
    std::size_t training = 0, steps = 0;
    double initial_loss = -1, final_loss = -1;
    std::vector<double> before,after;
    std::optional<FisheyeAttachmentOptics> attachment_optics;
};
// Coordinates in these claims are remeasured original-pixel endpoints.
// The signed hemisphere and all eligible training rays remain fixed.
FisheyePlaneRefit refine_fisheye_original_plane(FisheyeImageGrid attached,
                                              std::span<const FisheyeImageGrid> frames,
                                              const FisheyeOriginalRig &rig,const FisheyePlaneMap &seed,
                                              std::span<const FisheyePlaneClaim> originals,
                                              std::optional<Point2d> attached_shift_per_short_side = {});
// The two tangent directions of a floor through a known world normal
// are constrained to a common-scale rotation. The normal column is free.
std::optional<FisheyePlaneRefit> refine_fisheye_horizontal_plane(FisheyeImageGrid attached,
        std::span<const FisheyeImageGrid> frames,const FisheyeOriginalRig &rig,const FisheyePlaneMap &seed,
        std::span<const FisheyePlaneClaim> originals,Direction3d downward);
// Joint refinement of a planar map and the attachment intrinsics. The
// reference poses and optics stay fixed. The optional scale multiplies the
// complete radial profile and retains the shared profile shape.
std::optional<FisheyePlaneRefit> refine_fisheye_attachment_optics(FisheyeImageGrid attached,
        std::span<const FisheyeImageGrid> frames,const FisheyeOriginalRig &rig,const FisheyePlaneMap &seed,
        std::span<const FisheyePlaneClaim> originals,FisheyeAttachmentFit policy);
struct FisheyePlaneOrientationTrial {
    Point2d shift_per_short_side;
    std::size_t working_inliers = 0;
    std::optional<FisheyePlaneRefit> original;
};
struct FisheyePlaneOrientationReview {
    std::array<FisheyePlaneOrientationTrial,4> trials;
    std::optional<std::size_t> selected;
};
// Test raster rotations of the known lens shift. Selection uses identical
// complete original training rows, with held-out errors used only as evidence.
FisheyePlaneOrientationReview review_fisheye_plane_orientation(FisheyeImageGrid attached,
                                                               std::span<const FisheyeImageGrid> frames,
                                                               const FisheyeOriginalRig &rig,
                                                               std::span<const FisheyePlaneClaim> working,
                                                               std::span<const FisheyePlaneClaim> originals);

using FloorRgb = std::array<double,3>;
struct FisheyeFloorPatch {
    std::vector<std::uint8_t> mask;
    std::size_t foreground_centres = 0, replaced_centres = 0, seam_edges = 0;
    double maximum_seam_excess = 0;
    std::string_view status = "floor_seed_not_supported";
    std::size_t filled_centres = 0;
};
// On the periodic panorama grid, isolate the floor immediately under the
// camera. Every copied centre must have original support. A seam is allowed
// only where the jump above source gradients passes the existing RGB bound.
// A missing seed fills its complete four-connected hole, moving the boundary
// only through the overlapping cells required for a witnessed seam. In that
// branch inside_support certifies complete angular cells for every change.
FisheyeFloorPatch select_fisheye_floor_patch(std::size_t width,std::size_t height,
        std::span<const std::optional<FloorRgb>> fixed,std::span<const std::optional<FloorRgb>> moved,
        std::span<const std::uint8_t> inside_support,std::size_t seed);
// A donor is centred on a complete 3x3 window in the independently supported
// floor projection. The two photos agree in linear RGB and the fixed window
// belongs to one unchanged original. Green in source_map is the fixed owner.
std::vector<std::uint8_t> select_fisheye_floor_donors(const RgbImage &source_map,
        std::span<const std::optional<FloorRgb>> fixed,std::span<const std::optional<FloorRgb>> moved,
        std::span<const std::uint8_t> inside_support,std::span<const std::uint8_t> replaced);
} // namespace panorama
