#pragma once
#include "panorama/local_deformation.hpp"
#include "panorama/inverse_mesh.hpp"
namespace panorama {
struct CoverageGapView {
    Homography chart_to_source;
    std::size_t width = 0, height = 0;
    const LocalDeformation *deformation = nullptr; // Borrowed for this measurement only.
    const ForwardSourceMesh *mesh = nullptr;
};
struct CoverageGapSourceProof {
    double min_u = 0, max_u = 0, min_v = 0, max_v = 0;
    std::size_t outside_side = 0; // 0:left, 1:right, 2:top, 3:bottom.
    // A mesh has no invented inverse outside its actual acquired domain.
    // Instead an enclosing support half-plane proves the entire interval
    // absent: minimum_projection > separating_plane.upper_bound.
    std::optional<MeshSupportPlane> separating_plane;
    double minimum_projection=0,maximum_projection=0;
};
struct CoverageGapProof {
    bool proved = false;
    std::string_view status = "not_processed";
    double begin = -1, end = -1;
    std::size_t intervals = 0;
    std::vector<CoverageGapSourceProof> sources;
};
// Geometry ONLY. Proves a positive open subinterval outside EVERY estimated
// full-pixel source footprint. Never infers absence from failed RGB matching.
// A homography derivative bound plus the certified inverse-deformation
// Lipschitz constant encloses each complete interval, not just its samples.
CoverageGapProof prove_coverage_gap(Point2d p, Point2d q, std::span<const CoverageGapView> views,
                                    std::size_t maximum_intervals = 4096, std::size_t maximum_depth = 20);
} // namespace panorama
