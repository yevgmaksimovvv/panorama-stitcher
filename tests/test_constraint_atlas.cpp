#include "panorama/constraint_atlas.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
bool brute(std::size_t sources, std::span<const SeamEdge> edges, std::span<const std::uint16_t> domains,
           std::span<const std::uint16_t> rows) {
    std::size_t count = 1;
    for (std::size_t i = 0; i < domains.size(); ++i)
        count *= sources;
    for (std::size_t code = 0; code < count; ++code) {
        auto value = code;
        std::vector<std::uint8_t> labels(domains.size());
        bool ok = true;
        for (std::size_t p = 0; p < domains.size(); ++p) {
            labels[p] = std::uint8_t(value % sources);
            value /= sources;
            ok &= bool(domains[p] & (1U << labels[p]));
        }
        if (!ok)
            continue;
        for (std::size_t e = 0; e < edges.size(); ++e)
            ok &= bool(rows[e * sources + labels[edges[e].a]] & (1U << labels[edges[e].b]));
        if (ok)
            return true;
    }
    return false;
}
void controls() {
    const std::vector<SeamEdge> chain{{0, 1, 1}, {1, 2, 1}, {2, 3, 1}, {3, 4, 1}, {5, 6, 1}};
    const std::vector<std::uint16_t> chain_domains{1, 3, 3, 3, 2, 3, 3};
    const std::vector<std::uint16_t> equality{1, 2, 1, 2, 1, 2, 1, 2, 1, 2};
    const auto chain_failure =
        solve_constraint_atlas(std::vector<double>(14), 2, chain, chain_domains, equality);
    require(!chain_failure.feasible && chain_failure.contradiction_node && chain_failure.decisions == 0 &&
                chain_failure.conflict_nodes == std::vector<std::size_t>{0, 1, 2, 3, 4} &&
                chain_failure.conflict_edges == std::vector<std::size_t>{0, 1, 2, 3},
            "Root contradiction proof missed causal cells or included an unrelated component");
    // One coarse middle cell incorrectly requires a constant source across
    // two native pixels; the native boundary itself is explicitly safe.
    const std::vector<SeamEdge> coarse_edges{{0, 1, 1}, {1, 2, 1}};
    const std::vector<std::uint16_t> coarse_domains{1, 3, 2}, coarse_rows{1, 2, 1, 2};
    const auto coarse =
        solve_constraint_atlas(std::vector<double>(6), 2, coarse_edges, coarse_domains, coarse_rows);
    require(!coarse.feasible && coarse.conflict_nodes == std::vector<std::size_t>{0, 1, 2},
            "Coarse contradiction did not identify the cell that needs native refinement");
    const std::vector<SeamEdge> native_edges{{0, 1, 1}, {1, 2, 1}, {2, 3, 1}};
    const std::vector<std::uint16_t> native_domains{1, 3, 3, 2}, native_rows{1, 2, 3, 3, 1, 2};
    const auto native =
        solve_constraint_atlas(std::vector<double>(8), 2, native_edges, native_domains, native_rows);
    require(native.feasible && native.labels == std::vector<std::uint8_t>{0, 0, 1, 1},
            "Refined native graph failed the safe seam hidden by a coarse constant-label cell");
    const std::vector<SeamEdge> triangle{{0, 1, 1}, {1, 2, 1}, {0, 2, 1}};
    const std::vector<std::uint16_t> binary{3, 3, 3}, neq{2, 1, 2, 1, 2, 1};
    const auto impossible = solve_constraint_atlas(std::vector<double>(6), 2, triangle, binary, neq);
    require(!impossible.feasible && impossible.labels.empty() &&
                impossible.status == "constraint_atlas_infeasible" && impossible.decisions >= 2,
            "Backtracking failed to prove an arc-consistent odd cycle infeasible");
    const std::vector<std::uint16_t> ternary{7, 7, 7}, neq3{6, 5, 3, 6, 5, 3, 6, 5, 3};
    const auto possible = solve_constraint_atlas(std::vector<double>(9), 3, triangle, ternary, neq3);
    require(possible.feasible && possible.labels.size() == 3 && possible.labels[0] != possible.labels[1] &&
                possible.labels[1] != possible.labels[2] && possible.labels[0] != possible.labels[2],
            "Simultaneous multi-source assignment failed");
    ConstraintAtlasConfig limited;
    limited.maximum_revisions = 1;
    const auto budget = solve_constraint_atlas(std::vector<double>(9), 3, triangle, ternary, neq3, limited);
    require(!budget.feasible && budget.labels.empty() && budget.status == "constraint_atlas_work_budget" &&
                budget.revisions == 1 && budget.conflict_nodes.empty() && !budget.contradiction_node,
            "Work-budget exhaustion leaked a partial safe atlas");
    std::mt19937 rng(10031);
    std::size_t yes = 0, no = 0;
    for (std::size_t test = 0; test < 200; ++test) {
        const auto n = 3 + rng() % 5;
        std::vector<std::uint16_t> domains(n), rows;
        std::vector<double> unary(n * 3);
        std::vector<SeamEdge> edges;
        for (auto &d : domains)
            d = std::uint16_t(1 + rng() % 7);
        for (auto &u : unary)
            u = double(rng() % 100) / 100;
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = a + 1; b < n; ++b)
                if (rng() % 3) {
                    edges.push_back({a, b, 1});
                    for (std::size_t f = 0; f < 3; ++f)
                        rows.push_back(std::uint16_t(rng() % 8));
                }
        const auto original = domains;
        const auto r = solve_constraint_atlas(unary, 3, edges, domains, rows);
        if (!r.conflict_edges.empty()) {
            require(r.contradiction_node && !r.feasible && r.decisions == 0 && !r.conflict_nodes.empty(),
                    "Search failure or feasible output manufactured a root contradiction proof");
            std::vector<SeamEdge> core_edges;
            std::vector<std::uint16_t> core_rows;
            std::vector<std::size_t> core_nodes;
            for (auto e : r.conflict_edges) {
                require(e < edges.size(), "Contradiction proof edge is outside the original graph");
                core_edges.push_back(edges[e]);
                core_nodes.push_back(edges[e].a);
                core_nodes.push_back(edges[e].b);
                for (std::size_t label = 0; label < 3; ++label)
                    core_rows.push_back(rows[e * 3 + label]);
            }
            std::sort(core_nodes.begin(), core_nodes.end());
            core_nodes.erase(std::unique(core_nodes.begin(), core_nodes.end()), core_nodes.end());
            require(core_nodes == r.conflict_nodes && !brute(3, core_edges, domains, core_rows),
                    "Independent exhaustive oracle found a satisfying assignment in the reported unsat core");
        }
        const bool expected = brute(3, edges, domains, rows);
        require(r.feasible == expected && domains == original,
                "AC-3/backtracking disagrees with independent exhaustive oracle");
        if (r.feasible)
            ++yes;
        else {
            ++no;
            require(r.labels.empty(), "Infeasible search leaked labels");
        }
    }
    require(yes > 0 && no > 0, "Exhaustive oracle controls were one-sided");
    std::cout << "constraint atlas exhaustive graphs: " << yes << " feasible / " << no << " infeasible\n";
}
} // namespace
int main() {
    try {
        controls();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
