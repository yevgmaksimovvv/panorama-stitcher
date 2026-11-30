#pragma once

#include "panorama/rotation_camera.hpp"
#include "panorama/rotation_translation.hpp"
#include "panorama/scene_tracks.hpp"

namespace panorama {
// The caller owns the local world plane and uses the SAME plane for the
// forward and reverse patch maps. A behind-plane ray cannot be measured.
std::optional<Point2d> map_scene_landmark_plane(
    const RotationCamera &source, const RotationCamera &target,
    Direction3d source_centre, Direction3d target_centre,
    Direction3d plane_point, Direction3d plane_normal, Point2d original_pixel);

// Weighted least-squares closest point to fixed acquired bearings.
// Refuse insufficient parallax and any reprojection outside acquisition.
std::optional<Direction3d> triangulate_fixed_scene_track(
    std::span<const RotationCamera> cameras, std::span<const Direction3d> centres,
    std::span<const SceneTrackObservation> observations);
std::optional<Direction3d> triangulate_fixed_scene_track(
    std::span<const CalibratedRayCamera> cameras, std::span<const Direction3d> centres,
    std::span<const SceneTrackObservation> observations);
} // namespace panorama
