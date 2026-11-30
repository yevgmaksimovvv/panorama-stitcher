#pragma once
#include "panorama/coupled_deformation.hpp"
#include "panorama/native_mesh_construction.hpp"
#include "panorama/planar_motion_discovery.hpp"
#include "panorama/projective_lens.hpp"
#include "panorama/series_refinement.hpp"
#include "panorama/native_refinement_guard.hpp"

namespace panorama {
struct ProjectiveLocalConfig {
    CoupledDeformationConfig optimizer = [] {
        CoupledDeformationConfig c;
        c.huber_native_threshold = GeometryConfig{}.inlier_threshold;
        c.fitting_error = CoupledFittingError::geometric_reprojection;
        return c;
    }();
    std::size_t grid_step = 16, maximum_frame_vertices = 8192;
    double alias_radius = 3;
};
struct LocalRawMatchAttempt {
    std::size_t pair = 0, cluster = 0, row = 0;
    bool included = false;
    std::string_view status = "not_processed";
};
struct ProjectiveLocalRefinement {
    bool completed = false, mesh_proposal_available = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0;
    ProjectiveLocalConfig configuration;
    std::vector<CoupledDeformationFrame> frames;
    std::vector<SeriesFitMatch> fitting;
    std::vector<LocalRawMatchAttempt> raw_attempts;
    std::vector<std::size_t> mesh_steps;
    CoupledDeformationRefinement local;
    std::vector<ForwardSourceMesh> meshes;
};
// Keep every original fitting row/weight. Add numerically model-supported raw
// image matches only when neither endpoint pair aliases a more precise fitting
// observation within the existing 3px feature-group radius. Every raw attempt
// remains explicit. No RGB audit result/reference geometry selects this cohort.
// Fit bounded native residuals BEFORE the fixed image-fitted division lenses,
// then sample actual complete-source meshes. Refinement of a geometrically
// uncertified sampling grid is geometry-only and bounded; no image quality
// gate tunes the field, regularizer or grid. Returned meshes are proposals.
ProjectiveLocalRefinement refine_projective_lens_local(
    std::span<const ProjectiveLensSource> global, std::span<const SeriesFitMatch> coarse,
    std::span<const PlanarMotionPairDiscovery> raw_motions, std::size_t reference,
    const ProjectiveLocalConfig &configuration = {});
// Complete native RGB, required graph and unchanged nonregression guard are
// mandatory. Numeric descent/no-fold meshes alone cannot authorize selection.
bool may_adopt_projective_local_mesh(const NativeImageGeometryAudit &baseline,
                                      const NativeImageGeometryAudit &proposal,
                                      const NativeWindowMeanSupplement *baseline_supplement = nullptr,
                                      const NativeWindowMeanSupplement *proposal_supplement = nullptr);
} // namespace panorama
