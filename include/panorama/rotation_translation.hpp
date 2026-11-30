#pragma once

#include "panorama/rotation_camera_bundle.hpp"
#include <functional>

namespace panorama {
struct TranslationPairObservation {
    PointPair points;
    double weight = 1;
};
struct RotationTranslationFit {
    bool available = false;
    std::string_view status = "not_processed";
    Direction3d baseline{}; // Centre A -> centre B in world axes, unit length. No scale claim.
    std::size_t fitting_rows = 0, positive_depth_inliers = 0, opposite_depth_inliers = 0;
    double robust_training_loss = -1;
};
struct RotationTranslationMeasurement {
    double rotation_correction_px = -1, translation_correction_px = -1;
    double left_depth_in_baselines = -1, right_depth_in_baselines = -1;
    std::string_view status = "no_fitted_baseline";
};

struct CalibratedRayCamera {
    // Original pixel -> world ray, and world ray -> acquired original pixel.
    std::function<std::optional<Direction3d>(Point2d)> direction;
    std::function<std::optional<Point2d>(Direction3d)> coordinate;
};

// Two calibrated cameras with FIXED orientations. The epipolar plane must
// contain both acquired rays and the unknown baseline. Own robust fit in
// pixel Sampson units, followed by sign selection using training cheirality.
// Testing observations and RGB cannot influence this fit.
RotationTranslationFit fit_rotation_translation(
    const RotationCamera &left, const RotationCamera &right,
    std::span<const TranslationPairObservation> fitting, double huber_pixels = 1.5);
RotationTranslationFit fit_rotation_translation(
    const CalibratedRayCamera &left, const CalibratedRayCamera &right,
    std::span<const TranslationPairObservation> fitting, double huber_pixels = 1.5);

// Both errors are max(original-pixel correction on A, on B). The rigid
// comparison projects the ray bisector. Translation triangulates the closest
// points on both rays and reprojects their midpoint. Missing, incompatible
// or negative-depth observations never become a zero-error result.
RotationTranslationMeasurement measure_rotation_translation(
    const RotationCamera &left, const RotationCamera &right, const RotationTranslationFit &fit, PointPair observed);
RotationTranslationMeasurement measure_rotation_translation(
    const CalibratedRayCamera &left, const CalibratedRayCamera &right, const RotationTranslationFit &fit, PointPair observed);
} // namespace panorama
