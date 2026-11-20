#pragma once

#include "panorama/native_image_geometry.hpp"

namespace panorama {
struct InverseDepthRange {
    double far = 0;  // Smaller inverse optical depth.
    double near = 0;
};
struct SceneDepthSweepObservation {
    Point2d source{}, target{};
    std::optional<Direction3d> landmark;
    double inverse_depth = -1, forward_distance = -1, reverse_distance = -1, roundtrip = -1;
    std::string_view status = "not_processed";
};
// Grow a fitted surface on explicitly supplied source centres using fixed
// finite inverse-optical-depth domains. The fitting score uses a warped
// Gaussian descriptor, domain/uniqueness checks and a reciprocal sweep.
// Later original RGB verification must use separate query centres.
std::vector<SceneDepthSweepObservation> sweep_scene_depth(
    const RgbImage &source_image, const RgbImage &target_image,
    const RotationCamera &source_camera, const RotationCamera &target_camera,
    Direction3d source_centre, Direction3d target_centre,
    InverseDepthRange source_range, InverseDepthRange target_range,
    const Homography &frozen_sampling, std::span<const Point2d> source_points,
    const NativeImageGeometryConfig &config);
} // namespace panorama
