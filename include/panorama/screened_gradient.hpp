#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace panorama {
struct GradientOffsetEdge {
    std::size_t first = 0, second = 0;
    double delta = 0; // Desired change to (colour[second] - colour[first]); not an RGB value.
};
struct ScreenedGradientConfig {
    double screening = 1. / 65536.;
    double relative_residual = 1e-7, maximum_residual = 1e-6;
    std::size_t maximum_iterations = 256, maximum_pixels = 32'000'000;
};
struct ScreenedGradientResult {
    bool converged = false;
    std::string_view status = "not_processed";
    std::vector<double> offset;
    std::size_t unknown_pixels = 0, fixed_forcing_edges = 0, iterations = 0, levels = 0;
    std::size_t workspace_bytes = 0;
    double rhs_norm = 0, residual_norm = 0, maximum_residual = 0;
};
// Own screened graph-Poisson solver. Variables exist only at OBSERVED, non-fixed
// pixels. Unique/reference pixels can be fixed exactly to zero; holes have no
// variables or invented neighbours. Minimise sum_edges(Dq-Dp-delta)^2 + lambda*sum(Dp^2).
// Own aggregation multigrid preconditioner and double-precision PCG. The return
// gate uses a freshly recomputed FINE-grid residual, never a coarse estimate.
// No source RGB, masks, target edge observations or stopping bounds are changed.
ScreenedGradientResult solve_screened_gradient(std::size_t width, std::size_t height,
                                               std::span<const std::uint8_t> observed,
                                               std::span<const std::uint8_t> fixed,
                                               std::span<const GradientOffsetEdge> forcing,
                                               const ScreenedGradientConfig &config = {});
} // namespace panorama
