#pragma once

#include "panorama/native_image_geometry.hpp"

namespace panorama {
// A measured displacement in the ORIGINAL second sensor. An anchor can
// come from either direction, expressed as base prediction -> measured.
struct SceneDepthResidualAnchor {
    Point2d base, measured;
};
LocalDeformationFit fit_scene_depth_residual(std::span<const SceneDepthResidualAnchor> anchors,
                                             std::size_t width, std::size_t height);

// Compose a certified field only in the second sensor. Reverse transfer
// inverts that same field before the original physical transfer.
std::optional<Point2d> corrected_scene_depth_transfer(
    std::size_t from, Point2d p, const NativeCoordinateMap &base,
    std::size_t second_width, std::size_t second_height, const LocalDeformation &field,
    std::size_t inverse_iterations);

struct SceneDepthRgbComparison {
    std::size_t from = 0;
    NativeGeometryObservation before, proposed;
};
struct SceneDepthRefinementDecision {
    bool accepted = false;
    std::string_view disposition = "unverified";
    std::size_t original_matches = 0, proposed_matches = 0;
    std::size_t original_within = 0, proposed_within = 0;
    std::size_t lost_eligible = 0, lost_matches = 0, lost_within = 0;
    std::size_t lost_surface_projection = 0;
    std::size_t lost_frozen_projection = 0, worsened_exceedances = 0;
    std::vector<std::size_t> worsened_rows;
    double frozen_median_before = -1, frozen_median_after = -1;
    double frozen_p95_before = -1, frozen_p95_after = -1;
};
// Decide on fixed RGB centres and original measured target positions.
// The new RGB search may not replace a frozen target for the drift test.
// This pair guard does not grant panorama publication.
SceneDepthRefinementDecision assess_scene_depth_refinement(
    std::span<const SceneDepthRgbComparison> audit,
    const std::array<NativeCoordinateMap,2> &base, const std::array<NativeCoordinateMap,2> &proposed,
    double maximum_p95_drift);
} // namespace panorama
