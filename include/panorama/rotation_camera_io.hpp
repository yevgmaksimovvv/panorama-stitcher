#pragma once
#include "panorama/rotation_camera_validation.hpp"
#include <filesystem>

namespace panorama {
struct RotationRayPreview {
    SphericalRayCoverage directions;
    RgbImage rgb, coverage, checkerboard, source_slots;
};
// A conditional diagnostic render of an explicit rig. Does not infer camera
// validity, calibrate colour, choose seams or permit panorama publication.
RotationRayPreview render_rotation_camera_rays(std::span<const RgbImage> images,
                                               std::span<const RotationCamera> cameras,
                                               std::size_t width = 1024, std::size_t height = 512);
// Diagnostic original-RGB ray preview, camera parameters and every native
// audit attempt. Never emits panorama.png or a publication permission.
void write_rotation_camera_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                  const RotationCameraImageReview &review);
} // namespace panorama
