#pragma once
#include "panorama/native_area_raster.hpp"

namespace panorama {
struct NativeCoverageBudget {
    std::size_t maximum_pixels = 8'000'000, maximum_mesh_cells = 1'000'000;
    std::size_t maximum_box_queries = 128'000'000, maximum_links = 16'000'000;
    std::size_t maximum_polygons_per_pixel = 128, maximum_segment_pairs = 64'000'000;
};
struct NativeCoverageUnion {
    NativeAreaRegion region;
    std::vector<double> coverage; // Area of the UNION inside each unit output box.
    std::size_t covered_pixels = 0, fractional_pixels = 0, box_queries = 0, links = 0, segment_pairs = 0;
    std::size_t maximum_polygons = 0;
    double acquired_union_area = 0;
};
// Geometry only: no RGB, source ranking, inpainting or centre-in-image test.
// Certified bilinear mesh-cell images are convex quadrilaterals. Their clipped
// polygons partition the acquired source footprints. Sweep every polygon
// vertex and segment-intersection x; in each open slab the union's vertical
// cross-section length is affine, so its trapezoid integral is exact up to
// floating arithmetic. Identical views do NOT increase opacity. Concavities
// and real gaps are retained. Budgets refuse explicitly, never drop polygons.
NativeCoverageUnion rasterize_native_coverage_union(std::span<const ForwardSourceMesh> meshes,
                                                    const NativeAreaRegion &region,
                                                    const NativeCoverageBudget &budget = {});
} // namespace panorama
