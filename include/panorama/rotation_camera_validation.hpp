#pragma once
#include "panorama/native_image_geometry.hpp"
#include "panorama/native_refinement_guard.hpp"
#include "panorama/rotation_camera.hpp"
#include "panorama/rotation_camera_bundle.hpp"
#include "panorama/rotation_camera_initialization.hpp"
#include "panorama/rotation_camera_selection.hpp"

namespace panorama {
NativeImageGeometryConfig rotation_camera_native_config();
struct RotationCameraVisibilityAttempt {
    std::size_t observation = 0;
    bool physically_visible = false;
    bool positive_depth = false;
};
struct RotationBundleVisibilityProtection {
    bool complete_source_domains = false, frozen_matches_coobservable = false,
         eligible_samples_coobservable = false;
};
RotationBundleVisibilityProtection
assess_rotation_bundle_visibility(std::span<const RotationCamera> cameras,
                                  const NativeImageGeometryAudit &baseline,
                                  const NativeImageGeometryAudit &proposal);
enum class RotationCameraReviewKind { initializer_refinement, new_physical_hypothesis };
struct RotationHypothesisVisibility {
    bool complete_source_domains = false, eligible_samples_coobservable = false,
         fitting_observations_positive_depth = false;
    bool operator==(const RotationHypothesisVisibility &) const = default;
};
RotationHypothesisVisibility
assess_rotation_hypothesis_visibility(std::span<const RotationCamera> cameras,
                                      const NativeImageGeometryAudit &native,
                                      std::span<const SeriesFitMatch> fitting_matches);
struct RotationCameraImageReview {
    RotationCameraReviewKind kind = RotationCameraReviewKind::initializer_refinement;
    bool completed = false, image_supported = false;
    std::string_view status = "not_processed";
    RotationCameraHypothesis model;
    NativeImageGeometryAudit native;
    std::vector<RotationCameraVisibilityAttempt> visibility;
    std::size_t eligible_not_visible = 0, matched_not_visible = 0;
    std::size_t eligible_behind_camera = 0, matched_behind_camera = 0;
    std::optional<RotationCameraBundle> bundle;
    std::optional<NativeRefinementGuard> bundle_guard;
    std::optional<RotationBundleVisibilityProtection> bundle_visibility;
    // Refinement only: the nonselected audit lives here. A new physical family
    // owns its one selected audit in native and has no baseline/frozen guard.
    std::optional<NativeImageGeometryAudit> bundle_baseline_native, bundle_proposal_native;
    bool bundle_adopted = false; // Refinement adoption only; false for a new family.
    std::string_view bundle_status = "not_requested";
    std::vector<Homography> sampling_reference_poses;
    std::optional<RotationCameraInitialization> initialization;
    std::optional<RotationCameraSelection> model_selection;
    // A new family has no accepted camera baseline and no frozen gain claim.
    std::optional<RotationHypothesisVisibility> hypothesis_visibility;
};
// Tests ORIGINAL RGB on the projected rigid poses, retaining the original
// sampling reference, every pair obligation and all fixed native audit gates.
// Eligible homographic samples behind a camera explicitly contradict visibility.
// image_supported is landmark evidence, not dense pixel, colour or sphere certification.
RotationCameraImageReview review_rotation_camera_images(
    std::span<const RgbImage> images, std::span<const Homography> original_poses,
    std::span<const NativeGeometryPair> pairs, std::size_t reference,
    const RotationCameraConfig &camera_config = {},
    const NativeImageGeometryConfig &native_config = rotation_camera_native_config(),
    const std::function<void(std::size_t, std::size_t)> &progress = {},
    std::span<const SeriesFitMatch> fitting_matches = {},
    const RotationCameraBundleConfig &bundle_config = {},
    std::span<const Homography> sampling_reference_poses = {});
// The supplied seeds are image-derived numerical starts, including hypotheses
// from a rejected projective graph. Pair obligations and sampling reference are
// frozen BEFORE fitting; only the training-selected fitted rig reaches native
// RGB, exactly once. No accepted physical baseline or frozen gain is assumed.
RotationCameraImageReview review_rotation_camera_hypotheses(
    std::span<const RgbImage> images, std::span<const std::vector<Homography>> seeds,
    std::span<const Homography> sampling_reference_poses, std::span<const NativeGeometryPair> pairs,
    std::span<const SeriesFitMatch> fitting_matches, std::size_t reference,
    const std::function<void(std::size_t, std::size_t)> &progress = {},
    const RotationCameraBundleConfig &bundle_config = {}, bool automatic_model = false,
    const RotationCameraSelectionConfig &selection_config = {});
std::span<const RotationCamera> selected_rotation_cameras(const RotationCameraImageReview &review);
std::span<const Homography> selected_rotation_camera_poses(const RotationCameraImageReview &review);

struct SphericalRayCoverage {
    std::size_t width = 0, height = 0, frames = 0, sampled_covered_directions = 0;
    std::vector<std::uint16_t> source_mask;
    std::vector<RotationCamera> cameras;
};
// Exact owned sensor-model membership at each sampled world DIRECTION. This is a centre-
// sampled ray map, NOT an area-integrated alpha or a proof of continuous 360 coverage.
// Missing directions retain mask=0. This function does not inspect RGB or grant acceptance.
SphericalRayCoverage sample_spherical_ray_coverage(std::span<const RotationCamera> cameras, std::size_t width,
                                                   std::size_t height,
                                                   std::size_t maximum_queries = 32'000'000);
} // namespace panorama
