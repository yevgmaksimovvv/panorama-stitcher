#pragma once
#include "panorama/rotation_camera_validation.hpp"
#include "panorama/planar_motion_discovery.hpp"
#include "panorama/scene_geometry_selection.hpp"
#include "panorama/projective_local_features.hpp"
#include "panorama/native_window_mean_supplement.hpp"
namespace panorama {
struct SceneGeometryReview {
    bool completed = false, image_supported = false;
    std::string_view status = "not_processed";
    SceneGeometrySelection selection;
    std::optional<ProjectiveLensBundle> projective;
    std::optional<RotationCameraImageReview> rotation;
    NativeImageGeometryAudit native;
    std::vector<PlanarMotionPairDiscovery> motion_proposals;
    std::optional<ProjectiveLocalFeatures> local_features;
    std::optional<ProjectiveLocalRefinement> local_refinement;
    std::optional<NativeImageGeometryAudit> global_native, local_native;
    std::optional<NativeRefinementGuard> local_guard;
    std::optional<NativeWindowMeanSupplement> supplemental, local_supplemental;
    bool local_adopted = false;
    // Every projective RGB audit binds the evidence that determined whether
    // to try a local fit, including the measurements of that fit if present.
    std::optional<std::uint64_t> local_evidence_fingerprint = {};
};
// General scene model choice precedes the single RGB audit. Projective maps
// can be supported without declaring calibrated rotation/spherical geometry.
SceneGeometryReview review_scene_geometry(std::span<const RgbImage> images,
                                          std::span<const std::vector<Homography>> all_data_seeds,
                                          std::span<const Homography> frozen_sampling,
                                          std::span<const NativeGeometryPair> pairs,
                                          std::span<const SeriesFitMatch> matches, std::size_t reference,
                                          const std::function<void(std::size_t, std::size_t)> &progress = {},
                                          std::span<const SeriesEdge> raw_matching_edges = {});
} // namespace panorama
