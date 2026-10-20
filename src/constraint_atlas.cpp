#include "panorama/constraint_atlas.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace panorama {
ConstraintAtlas solve_constraint_atlas(std::span<const double> unary, std::size_t sources,
                                       std::span<const SeamEdge> edges,
                                       std::span<const std::uint16_t> domains,
                                       std::span<const std::uint16_t> rows,
                                       const ConstraintAtlasConfig &config) {
    const auto n = domains.size();
    if (!n || n > 300'000 || sources < 2 || sources > 15 || unary.size() != n * sources ||
        edges.size() > 1'200'000 || rows.size() != edges.size() * sources || !config.maximum_decisions ||
        config.maximum_decisions > 100'000 || !config.maximum_revisions ||
        config.maximum_revisions > 8'000'000 || !config.maximum_trail || config.maximum_trail > 1'000'000)
        throw std::invalid_argument("Invalid constraint atlas dimensions/work budget");
    const auto all = std::uint16_t((1U << sources) - 1);
    for (auto d : domains)
        if (!d || (d & ~all))
            throw std::invalid_argument("Constraint atlas has an unobserved source domain");
    for (auto v : unary)
        if (!std::isfinite(v) || v < 0 || v > 1e12)
            throw std::invalid_argument("Invalid constraint atlas unary");
    for (auto r : rows)
        if (r & ~all)
            throw std::invalid_argument("Constraint atlas row has an invalid label");
    std::vector<std::size_t> offsets(n + 1);
    for (const auto &edge : edges) {
        if (edge.a >= n || edge.b >= n || edge.a == edge.b || !std::isfinite(edge.weight) || edge.weight < 0)
            throw std::invalid_argument("Invalid constraint atlas edge");
        ++offsets[edge.a + 1];
        ++offsets[edge.b + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto positions = offsets;
    std::vector<std::size_t> incident(2 * edges.size());
    for (std::size_t e = 0; e < edges.size(); ++e) {
        incident[positions[edges[e].a]++] = e;
        incident[positions[edges[e].b]++] = e;
    }
    std::vector<std::uint16_t> remaining(domains.begin(), domains.end());
    std::set<std::pair<int, std::size_t>> unresolved;
    for (std::size_t p = 0; p < n; ++p)
        if (std::popcount(remaining[p]) > 1)
            unresolved.emplace(std::popcount(remaining[p]), p);
    std::deque<std::size_t> queue;
    std::vector<std::uint8_t> queued(2 * edges.size());
    const auto enqueue = [&](std::size_t arc) {
        if (!queued[arc]) {
            queued[arc] = 1;
            queue.push_back(arc);
        }
    };
    for (std::size_t arc = 0; arc < queued.size(); ++arc)
        enqueue(arc);
    std::vector<std::pair<std::size_t, std::uint16_t>> trail;
    ConstraintAtlas out;
    bool budget = false, root_phase = true;
    constexpr auto absent = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> removal_edge(n * sources, absent);
    const auto set_domain = [&](std::size_t p, std::uint16_t next, bool record) {
        const auto old = remaining[p];
        if (old == next)
            return;
        if (std::popcount(old) > 1)
            unresolved.erase({std::popcount(old), p});
        remaining[p] = next;
        if (std::popcount(next) > 1)
            unresolved.emplace(std::popcount(next), p);
        if (record) {
            if (trail.size() >= config.maximum_trail)
                budget = true;
            else
                trail.emplace_back(p, old);
        }
    };
    const auto changed = [&](std::size_t p) {
        for (auto at = offsets[p]; at < offsets[p + 1]; ++at) {
            const auto e = incident[at];
            // Revise the opposite endpoint against this changed domain.
            enqueue(2 * e + (edges[e].a == p ? 1 : 0));
        }
    };
    const auto propagate = [&]() {
        while (!queue.empty() && !budget) {
            if (out.revisions >= config.maximum_revisions) {
                budget = true;
                return false;
            }
            ++out.revisions;
            const auto arc = queue.front();
            queue.pop_front();
            queued[arc] = 0;
            const auto e = arc / 2;
            const bool reverse = arc % 2;
            const auto p = reverse ? edges[e].b : edges[e].a;
            const auto q = reverse ? edges[e].a : edges[e].b;
            auto next = remaining[p];
            for (std::size_t label = 0; label < sources; ++label)
                if (next & (1U << label)) {
                    bool supported = false;
                    if (!reverse)
                        supported = rows[e * sources + label] & remaining[q];
                    else
                        for (std::size_t other = 0; other < sources && !supported; ++other)
                            supported =
                                (remaining[q] & (1U << other)) && (rows[e * sources + other] & (1U << label));
                    if (!supported) {
                        if (root_phase)
                            removal_edge[p * sources + label] = e;
                        next &= std::uint16_t(~(1U << label));
                    }
                }
            if (next != remaining[p]) {
                set_domain(p, next, true);
                if (!next) {
                    if (root_phase && !budget)
                        out.contradiction_node = p;
                    return false;
                }
                changed(p);
            }
        }
        return !budget;
    };
    struct Decision {
        std::size_t node, mark;
        std::uint16_t alternatives;
    };
    std::vector<Decision> decisions;
    bool consistent = propagate();
    if (!consistent && !budget && out.contradiction_node) {
        // Constant-label coarse cells can contradict even though their native
        // pixels admit a safe seam. Refine the actual causal cells.
        std::vector<std::size_t> pending;
        std::vector<std::uint8_t> visited(n * sources), used_node(n), used_edge(edges.size());
        const auto add = [&](std::size_t node, std::size_t label) {
            const auto id = node * sources + label;
            if (!visited[id]) {
                visited[id] = 1;
                pending.push_back(id);
            }
        };
        for (std::size_t f = 0; f < sources; ++f)
            if (domains[*out.contradiction_node] & (1U << f))
                add(*out.contradiction_node, f);
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            const auto node = id / sources, label = id % sources, e = removal_edge[id];
            if (e == absent)
                throw std::logic_error("Root contradiction contains an unexplained removed label");
            const auto &edge = edges[e];
            const bool reverse = node == edge.b;
            const auto neighbour = reverse ? edge.a : edge.b;
            used_node[node] = used_node[neighbour] = used_edge[e] = 1;
            for (std::size_t other = 0; other < sources; ++other)
                if ((domains[neighbour] & (1U << other)) &&
                    (reverse ? rows[e * sources + other] & (1U << label)
                             : rows[e * sources + label] & (1U << other)))
                    add(neighbour, other);
        }
        for (std::size_t p = 0; p < n; ++p)
            if (used_node[p])
                out.conflict_nodes.push_back(p);
        for (std::size_t e = 0; e < edges.size(); ++e)
            if (used_edge[e])
                out.conflict_edges.push_back(e);
        out.status = "constraint_atlas_infeasible";
        return out;
    }
    root_phase = false;
    std::vector<std::size_t>{}.swap(removal_edge);
    if (consistent)
        trail.clear(); // Root AC-3 reductions are immutable, not branch decisions.
    while (!budget) {
        if (consistent && unresolved.empty()) {
            out.labels.resize(n);
            for (std::size_t p = 0; p < n; ++p)
                out.labels[p] = std::uint8_t(std::countr_zero(remaining[p]));
            for (std::size_t e = 0; e < edges.size(); ++e)
                if (!(rows[e * sources + out.labels[edges[e].a]] & (1U << out.labels[edges[e].b])))
                    throw std::logic_error("Constraint atlas certificate failed");
            out.feasible = true;
            out.status = "safe_complete_constraint_atlas";
            return out;
        }
        if (consistent) {
            const auto p = unresolved.begin()->second;
            decisions.push_back({p, trail.size(), remaining[p]});
        }
        bool assigned = false;
        while (!decisions.empty() && !assigned) {
            auto &d = decisions.back();
            while (trail.size() > d.mark) {
                const auto [p, old] = trail.back();
                trail.pop_back();
                set_domain(p, old, false);
            }
            while (!queue.empty()) {
                queued[queue.front()] = 0;
                queue.pop_front();
            }
            if (!d.alternatives) {
                decisions.pop_back();
                continue;
            }
            if (out.decisions >= config.maximum_decisions) {
                budget = true;
                break;
            }
            ++out.decisions;
            std::size_t chosen = sources;
            for (std::size_t f = 0; f < sources; ++f)
                if ((d.alternatives & (1U << f)) &&
                    (chosen == sources || unary[d.node * sources + f] < unary[d.node * sources + chosen]))
                    chosen = f;
            d.alternatives &= std::uint16_t(~(1U << chosen));
            set_domain(d.node, std::uint16_t(1U << chosen), true);
            changed(d.node);
            assigned = true;
        }
        if (!assigned)
            break;
        consistent = propagate();
    }
    out.status = budget ? "constraint_atlas_work_budget" : "constraint_atlas_infeasible";
    return out;
}
} // namespace panorama
