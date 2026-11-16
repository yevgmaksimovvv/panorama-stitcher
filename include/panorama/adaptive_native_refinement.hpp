#pragma once
#include "panorama/coupled_deformation.hpp"

namespace panorama {
struct NativeResidualPair {
    std::size_t source = 0, target = 0, points = 0;
    double median = -1, p95 = -1;
    bool local_required = false;
};
struct AdaptiveNativeRefinement {
    bool available = false;
    std::string_view status = "not_processed";
    CoupledDeformationRefinement calibration, model;
    std::vector<NativeResidualPair> camera_residuals;
    std::vector<std::uint8_t> local_candidates;
    bool supported_camera_graph_connected = false;
    bool local_model_requested = false;
};
// Hierarchical estimation, never adoption. Estimate global projective maps
// from the distributed fitting cohort, without dense local diagnostic queries.
// A connected graph of >=8-point, nondegenerate DLT edges is required before
// calibration; this is a conservative data-support check, not a covariance or
// scene-accuracy certificate. Keep the reference map/field immutable.
// If the ALL-fitting residuals fail the existing native 1px/2px limits, allow
// residual fields at BOTH endpoints of those edges, except the reference.
// An error edge does not identify which endpoint is wrong: no feature-count
// heuristic assigns blame. All observations remain in the residual solve,
// global maps are then fixed, and independent validation remains mandatory.
AdaptiveNativeRefinement
refine_adaptive_native_geometry(std::span<const CoupledDeformationFrame> frames,
                                std::span<const CoupledDeformationObservation> global_fitting,
                                std::span<const CoupledDeformationObservation> local_fitting,
                                std::size_t reference, const CoupledDeformationConfig &optimizer = {});
} // namespace panorama
