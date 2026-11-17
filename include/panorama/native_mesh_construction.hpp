#pragma once
#include "panorama/inverse_mesh.hpp"
#include "panorama/local_projective_model.hpp"
#include <functional>

namespace panorama {
enum class NativeMeshWarmStart { common_lattice, global_projective };
struct NativeMeshConstructionConfig {
    std::size_t grid_step = 16, maximum_frame_vertices = 8192;
    std::size_t maximum_lattice_vertices = 40000, maximum_iterations = 64, workers = 2;
    double tolerance_pixels = 1e-4;
    NativeMeshWarmStart warm_start = NativeMeshWarmStart::common_lattice;
};
struct NativeMeshConstructionProgress {
    std::string_view phase;
    std::size_t frame = 0, completed = 0, total = 0;
};
struct NativeMeshConstructionFailure {
    std::size_t frame = 0, vertex = 0, iterations = 0;
    Point2d source_point{};
    std::string_view solver_status = "not_processed";
    double residual = -1;
};
struct NativeMeshConstruction {
    bool complete = false;
    std::string_view status = "not_processed";
    std::size_t source_vertices = 0, lattice_vertices = 0;
    std::vector<ForwardSourceMesh> meshes;
    std::optional<NativeMeshConstructionFailure> failure;
};
void validate_native_mesh_construction_config(const NativeMeshConstructionConfig &config);
// The coarse common-chart lattice is ONLY a numerical warm start. Every
// original-domain node is then solved using the full fitted model. A complete
// result certifies source-domain coverage/injectivity, NOT image agreement.
// Callback invocations are serialized. Numerical failure is retained as a
// refusal; no partial mesh collection may be promoted into a complete warp.
NativeMeshConstruction
build_native_source_meshes(const LocalProjectiveModel &model, const NativeMeshConstructionConfig &config = {},
                           const std::function<void(const NativeMeshConstructionProgress &)> &progress = {},
                           std::span<const ForwardSourceMesh> numerical_seed = {});
} // namespace panorama
