#pragma once
#include "panorama/native_features.hpp"
#include "panorama/native_mesh_construction.hpp"
#include "panorama/native_refinement_guard.hpp"
#include "panorama/series_pipeline.hpp"

namespace panorama {
struct SeriesMeshRegistrationConfig {
    NativeFeatureConfig features;
    LocalProjectiveConfig model;
    NativeMeshConstructionConfig mesh;
    NativeImageGeometryConfig audit = [] {
        NativeImageGeometryConfig c;
        c.sampling = NativePatchSampling::common_footprint;
        c.descriptor = NativePatchDescriptor::gaussian_grid;
        c.query_placement = NativeQueryPlacement::source_harris;
        c.maximum_inverse_iterations = 256;
        return c;
    }();
    bool propose_local_mesh = true; // Explicit global-model experiment; quality gates are unchanged.
};
struct SeriesMeshRegistration {
    bool completed = false, geometry_supported = false, uses_source_mesh = false;
    bool global_refinement_adopted = false;
    std::string_view status = "not_processed";
    NativeFeatureCollection features;
    NativeMeshConstruction construction;
    NativeImageGeometryAudit audit;
    NativeImageGeometryAudit baseline_audit, proposed_audit;
    NativeImageGeometryAudit global_audit;
    std::optional<NativeRefinementGuard> global_guard, mesh_guard, mesh_guard_from_baseline;
};
void validate_series_mesh_registration_config(const SeriesMeshRegistrationConfig &config);
// Ordinary in-memory RGB-only entry. Initial H proposals come from OUR same-
// image series matcher, never a file, ground-truth matrix or evaluation grid.
// Original images serve as their own working grid (no hidden resize). Initial
// graph/protected-edge evidence is retained. The mesh certificate and fixed
// native audit have separate decisions; neither is independent-scene accuracy.
// A shared global bundle is checked before a spatial mesh. Every proposal
// retains the original measured targets; complex fields also need both the
// cumulative and incremental guards. Construction alone does not adopt a mesh.
SeriesMeshRegistration register_series_source_meshes(
    std::span<const RgbImage> originals, const SeriesPipelineResult &initial,
    const SeriesMeshRegistrationConfig &config = {},
    const SeriesPipelineCallback &progress = {});
} // namespace panorama
