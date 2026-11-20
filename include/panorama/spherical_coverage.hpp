#pragma once

#include "panorama/rotation_camera.hpp"

namespace panorama {
enum class CubeCoverageCell : std::uint8_t { empty, covered, mixed, unproved };

struct ContinuousCoverageConfig {
    std::size_t face_side = 64; // Must be a power of two.
    std::size_t maximum_depth = 3;
    std::size_t maximum_cells = 200000;
};

struct ContinuousSphericalCoverage {
    std::size_t face_side = 0, visited_cells = 0;
    std::size_t covered_leaves = 0, empty_leaves = 0, unproved_leaves = 0;
    bool budget_exhausted = false;
    double covered_fraction_lower = 0, covered_fraction_upper = 1;
    // Face-major, row-major, u/v increasing with the grid indexes.
    // The faces in order are +X, -X, +Y, -Y, +Z, -Z, each with both
    // varying coordinates taken in increasing XYZ coordinate order:
    // e.g. +(X) maps to (1,u,v), -(Z) maps to (u,v,-1).
    std::vector<CubeCoverageCell> cells;
    bool full() const { return !cells.empty() && empty_leaves == 0 && unproved_leaves == 0; }
};

// Proves statements about the declared pinhole/division apertures on closed
// dyadic cube cells. It requires no trigonometry or sampled centre inference.
// The fraction bounds are in solid angle, conditional on the supplied cameras.
ContinuousSphericalCoverage certify_spherical_coverage(std::span<const RotationCamera> cameras,
                                                         const ContinuousCoverageConfig &config = {});

struct ContinuousHorizonCoverage {
    std::size_t visited = 0, covered = 0, empty = 0, unproved = 0;
    bool full() const { return covered && !empty && !unproved; }
};
// Closed segments of a square in the reference sensor's horizontal plane.
// Radial projection covers the entire horizon, including the chart cut.
ContinuousHorizonCoverage certify_rotation_horizon(std::span<const RotationCamera> cameras,
                                                    std::size_t reference);
} // namespace panorama
