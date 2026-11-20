#pragma once

#include "panorama/coupled_deformation.hpp"
#include "panorama/rotation_camera_validation.hpp"

namespace panorama {
struct RotationSensorRefinementReview {
    std::string_view status = "refused_missing_fitted_camera_audit";
    std::size_t fitting_rows = 0, certified_fields = 0;
    CoupledDeformationRefinement fitting;
    std::optional<NativeImageGeometryAudit> native;
    std::optional<NativeRefinementGuard> frozen;
    bool image_supported = false;
};

// Fit on the original camera bundle rows only. Both audits keep the same
// original RGB, camera poses, sampling chart and required pairs.
RotationSensorRefinementReview review_rotation_sensor_refinement(
    std::span<const RgbImage> images, const RotationCameraImageReview &rigid,
    const std::function<void(std::size_t, std::size_t)> &progress = {});
} // namespace panorama
