#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace panorama {
struct SeamEdge {
    std::size_t a, b;
    double weight;
};
struct BinaryCut {
    std::vector<std::uint8_t> labels;
    double energy = 0, flow = 0;
    bool constraints_satisfied = true;
    bool hard_preflight_infeasible = false; // Labels are a diagnostic witness, NOT a minimum cut.
};
struct DirectedSeamEdge {
    std::size_t a = 0, b = 0;
    double cost_ab = 0, cost_ba = 0;
    bool allow_ab = true, allow_ba = true;
};
// Label A=1 / B=2. Directional hard transitions use a capacity strictly above
// the sum of all finite costs; infeasible constraints return false, not a
// silently accepted penalized seam. Must-links remain exact node contraction.
BinaryCut grouped_directed_binary_cut(std::span<const double> cost_a, std::span<const double> cost_b,
                                      std::span<const DirectedSeamEdge> edges,
                                      std::span<const std::uint32_t> groups,
                                      std::span<const std::uint8_t> allowed);
// Own iterative Dinic, no recursion or external graph library. Labels: 1=A, 2=B.
// Energy = sum unary(label) + sum weight * [labels differ].
BinaryCut minimum_binary_cut(std::span<const double> cost_a, std::span<const double> cost_b,
                             std::span<const SeamEdge> edges);
// Exact must-link constraints by node contraction, not a finite penalty approximation.
// Group 0 leaves a node independent; allowed bits are 1=A, 2=B, 3=either.
BinaryCut grouped_binary_cut(std::span<const double> cost_a, std::span<const double> cost_b,
                             std::span<const SeamEdge> edges, std::span<const std::uint32_t> groups,
                             std::span<const std::uint8_t> allowed);
} // namespace panorama
