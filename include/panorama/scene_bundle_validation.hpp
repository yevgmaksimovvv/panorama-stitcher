#pragma once

#include "panorama/rotation_translation.hpp"
#include "panorama/scene_bundle.hpp"

namespace panorama {
struct SceneBundleValidationFold {
    std::size_t fitting_multiview = 0, fitting_two_view = 0, heldout_two_view = 0;
    std::vector<std::size_t> fitting_track_ids;
    ScenePositionSeed seed;
    SceneBundle bundle;
};
struct SceneBundleValidationObservation {
    std::size_t track = 0, fold = 0;
    RotationTranslationMeasurement fixed_rotations, joint;
};
struct SceneBundleValidation {
    std::vector<SceneBundleValidationFold> folds;
    std::vector<SceneBundleValidationObservation> observations;
};

RotationTranslationMeasurement measure_scene_pair(
    std::span<const RotationCamera> cameras, std::span<const Direction3d> centres, const SceneTrack &track);

// All three-or-more-view tracks may train all folds. The complete two-view
// track is assigned one held-out fold using the existing camera validation
// grid. Position initialization and joint optimization are repeated without
// those tracks. Original rotation/optics priors are shared across the folds.
SceneBundleValidation validate_scene_bundle_with_two_view_holdout(
    std::span<const RotationCamera> cameras, std::span<const SceneTrack> tracks);
} // namespace panorama
