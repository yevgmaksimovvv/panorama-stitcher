#pragma once

#include "panorama/rotation_camera.hpp"
#include "panorama/rotation_translation.hpp"
#include "panorama/scene_tracks.hpp"

namespace panorama {
struct ScenePositionSeed {
    std::string_view status = "not_processed";
    std::size_t finite_tracks = 0, parallel_tracks = 0;
    std::size_t structural_rank_bound = 0, required_rank = 0, numerical_rank = 0;
    std::size_t positive_tracks = 0, fully_projected_tracks = 0, projected_observations = 0;
    double minimum_eigenvalue = -1, next_eigenvalue = -1, maximum_eigenvalue = -1;
    double projected_median_px = -1, projected_p95_px = -1;
    std::vector<Direction3d> centres; // Fixed reference origin. Farthest centre is one unit away.
    std::vector<std::optional<Direction3d>> points; // Aligned to every input track.
};
// Global calibrated bearing constraints. Eliminate one shared 3D point per
// track by orthogonal QR, then solve the remaining camera centres up to
// translation, sign and scale. Distinct-centre graph rank is bounded before
// solving. Fixed rotations, no nonlinear refinement or publication claim.
ScenePositionSeed seed_scene_positions(std::span<const RotationCamera> cameras,
                                       std::span<const SceneTrack> tracks,
                                       std::size_t reference = 0);
// Wide-angle cameras may see past the optical axis. Depth sign is checked
// along each acquired world ray rather than against the optical axis.
ScenePositionSeed seed_scene_positions(std::span<const CalibratedRayCamera> cameras,
                                       std::span<const SceneTrack> tracks,
                                       std::size_t reference = 0);
} // namespace panorama
