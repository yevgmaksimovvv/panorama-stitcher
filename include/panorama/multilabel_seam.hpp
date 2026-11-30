#pragma once
#include "panorama/seam.hpp"
#include "panorama/spherical_capacity.hpp"
#include <functional>
#include <string_view>

namespace panorama {
struct MultiCutStep {
    std::size_t round = 0, alpha = 0;
    double energy = 0;
    bool adopted = false;
};
using MultiCutCallback = std::function<void(const MultiCutStep &, std::span<const std::uint8_t>)>;
struct MultiLabelCut {
    bool constraints_satisfied = false, converged = false;
    std::string_view status = "not_processed";
    double initial_energy = 0, energy = 0;
    std::vector<std::uint8_t> labels; // 0..label_count-1; original source indices.
    std::vector<MultiCutStep> steps;
};
// Own alpha-expansion using our exact binary Dinic cut. Node-major unaries,
// metric Potts edge costs, exact allowed-source masks and exact must-links.
// Groups=0 leaves a node independent; nonzero equal IDs must share a source.
// A stationary expansion solution is NOT a global optimum or panorama-quality
// certificate. Budget exhaustion is explicit and never reported as convergence.
MultiLabelCut minimum_multilabel_cut(std::span<const double> unary, std::size_t label_count,
                                     std::span<const SeamEdge> edges, std::span<const std::uint16_t> allowed = {},
                                     std::span<const std::uint32_t> groups = {},
                                     std::span<const std::uint8_t> initial = {}, std::size_t maximum_rounds = 4,
                                     const MultiCutCallback &progress = {});
MultiLabelCut minimum_multilabel_spherical_cut(std::span<const double> unary,std::size_t label_count,
        std::span<const SeamEdge> edges,std::span<const SphericalSourceMask> allowed,std::size_t maximum_rounds);
} // namespace panorama
