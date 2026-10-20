#pragma once
#include "panorama/seam.hpp"
#include <optional>
#include <string_view>

namespace panorama {
struct ConstraintAtlasConfig {
    std::size_t maximum_decisions = 100'000, maximum_revisions = 8'000'000;
    std::size_t maximum_trail = 1'000'000;
};
struct ConstraintAtlas {
    bool feasible = false;
    std::string_view status = "not_processed";
    std::size_t decisions = 0, revisions = 0;
    std::vector<std::uint8_t> labels; // Empty on contradiction or exhausted work budget.
    // Root AC-3 proof only: endpoints of the causal constraints that removed
    // every original label at one node. Empty for search/budget failures.
    std::vector<std::size_t> conflict_nodes, conflict_edges;
    std::optional<std::size_t> contradiction_node;
};
// Bounded AC-3 + chronological backtracking over ALL observed label domains.
// rows[e*sources+left] is a bitset of allowed right labels. Unary values order
// search only: feasibility is decided exclusively by the unchanged hard rows.
ConstraintAtlas solve_constraint_atlas(std::span<const double> unary, std::size_t sources,
                                       std::span<const SeamEdge> edges,
                                       std::span<const std::uint16_t> domains,
                                       std::span<const std::uint16_t> rows,
                                       const ConstraintAtlasConfig &config = {});
} // namespace panorama
