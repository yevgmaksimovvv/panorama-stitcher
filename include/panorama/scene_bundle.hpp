#pragma once

#include "panorama/scene_position_seed.hpp"

namespace panorama {
struct SceneBundleConfig {
    std::size_t maximum_iterations = 50, maximum_damping_trials = 10;
    double huber_pixels = 1.5, initial_damping = 1e-3;
    // An explicit diagnostic policy. If exactly one additional camera
    // degree of freedom is unobservable, condition on a prior centre
    // coordinate chosen from the initial undamped normal.
    bool anchor_one_unobservable_centre = false;
};
template<class Camera> struct SceneBundleResult {
    bool improved = false;
    std::string_view status = "not_processed";
    std::size_t input_tracks = 0, active_tracks = 0, active_observations = 0;
    std::size_t camera_parameters = 0, numerical_rank = 0, accepted_steps = 0;
    std::size_t rank_rejected_trials = 0;
    std::size_t gauge_frame = 0, gauge_axis = 0;
    std::size_t unconstrained_parameters = 0, initial_unconstrained_rank = 0;
    std::optional<std::size_t> anchored_centre_frame, anchored_centre_axis;
    double minimum_scaled_pivot = -1, initial_loss = -1, final_loss = -1;
    std::vector<Camera> cameras;
    std::vector<Direction3d> centres;
    std::vector<std::optional<Direction3d>> points; // Track slots remain aligned to the input.
};
using SceneBundle = SceneBundleResult<RotationCamera>;
using CalibratedSceneBundle = SceneBundleResult<Homography>; // Each matrix is a left/world correction.

// Joint fixed-intrinsics bundle adjustment on a frozen set of initially
// available points. Preserve every active acquired observation through
// every accepted step. A refused partial seed may supply diagnostic
// initial values. It does not certify the omitted tracks or the panorama.
SceneBundle refine_scene_bundle(std::span<const RotationCamera> cameras,
                                std::span<const SceneTrack> tracks,
                                const ScenePositionSeed &seed, std::size_t reference = 0,
                                const SceneBundleConfig &config = {});
CalibratedSceneBundle refine_scene_bundle(std::span<const CalibratedRayCamera> cameras,
                                          std::span<const SceneTrack> tracks,const ScenePositionSeed &seed,
                                          std::size_t reference = 0,const SceneBundleConfig &config = {});
// Common-centre alternative. Local landmarks are unit world directions.
CalibratedSceneBundle refine_scene_directions(std::span<const CalibratedRayCamera> cameras,
                                              std::span<const SceneTrack> tracks,std::size_t reference = 0,
                                              const SceneBundleConfig &config = {});
CalibratedRayCamera apply_world_rotation(const CalibratedRayCamera &camera,const Homography &correction);
} // namespace panorama
