#include "panorama/safe_fusion.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
SafeFusion fuse_safe_source(std::span<const double> unary, std::size_t sources, std::span<const SeamEdge> edges,
                            std::span<const std::uint16_t> domains, std::span<const std::uint8_t> previous,
                            std::size_t source, const SeamTransition &safe) {
    const auto n = domains.size(), none = std::numeric_limits<std::size_t>::max();
    if (sources < 2 || sources > 15 || source >= sources || previous.size() != n || unary.size() != n * sources ||
        n > 300000 || edges.size() > 1200000 || !safe)
        throw std::invalid_argument("Invalid safe source fusion dimensions/budget");
    std::vector<std::size_t> nodes(n, none), pixels;
    std::vector<double> a, b;
    std::vector<std::uint8_t> allowed;
    const auto old = [&](std::size_t p) { return previous[p] == 255 ? std::uint8_t(source) : previous[p]; };
    for (std::size_t p = 0; p < n; ++p) {
        if (domains[p] >= (1U << sources) ||
            (previous[p] != 255 && (previous[p] >= sources || !(domains[p] & (1U << previous[p])))))
            throw std::invalid_argument("Safe fusion initial source is not observed");
        for (std::size_t f = 0; f < sources; ++f)
            if (!std::isfinite(unary[p * sources + f]) || unary[p * sources + f] < 0 || unary[p * sources + f] > 1e12)
                throw std::invalid_argument("Invalid safe fusion unary");
        const auto mask = std::uint8_t((previous[p] != 255 ? 1 : 0) | ((domains[p] & (1U << source)) ? 2 : 0));
        if (!mask)
            continue;
        nodes[p] = pixels.size();
        pixels.push_back(p);
        allowed.push_back(mask);
        a.push_back(previous[p] != 255 ? unary[p * sources + previous[p]] : 0);
        b.push_back(domains[p] & (1U << source) ? unary[p * sources + source] : 0);
    }
    std::vector<DirectedSeamEdge> directed;
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const auto &edge = edges[e];
        if (edge.a >= n || edge.b >= n || edge.a == edge.b || !std::isfinite(edge.weight) || edge.weight < 0 ||
            edge.weight > 1e12)
            throw std::invalid_argument("Invalid safe fusion edge");
        if (previous[edge.a] != 255 && previous[edge.b] != 255 && previous[edge.a] != previous[edge.b] &&
            !safe(e, previous[edge.a], previous[edge.b]))
            throw std::invalid_argument("Safe fusion requires an already safe partial atlas");
        const auto i = nodes[edge.a], j = nodes[edge.b];
        if (i == none || j == none)
            continue;
        const auto left = old(edge.a), right = old(edge.b);
        const double e00 = edge.weight * (left != right), e01 = edge.weight * (left != source),
                     e10 = edge.weight * (source != right);
        const auto pair = (e01 + e10 - e00) / 2;
        if (pair < -1e-10)
            throw std::logic_error("Non-submodular safe fusion");
        b[i] += e10 - e00 - pair;
        b[j] += e01 - e00 - pair;
        const bool ab = left == source || !(allowed[i] & 1) || !(allowed[j] & 2) || safe(e, left, std::uint8_t(source));
        const bool ba =
            right == source || !(allowed[i] & 2) || !(allowed[j] & 1) || safe(e, std::uint8_t(source), right);
        directed.push_back({i, j, std::max(0., pair), std::max(0., pair), ab, ba});
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto shift = std::min(a[i], b[i]);
        a[i] -= shift;
        b[i] -= shift;
    }
    const std::vector<std::uint32_t> groups(a.size());
    const auto cut = grouped_directed_binary_cut(a, b, directed, groups, allowed);
    SafeFusion out;
    out.feasible = cut.constraints_satisfied;
    out.labels.assign(previous.begin(), previous.end());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const auto p = pixels[i];
        out.labels[p] = cut.labels[i] == 1 ? previous[p] : std::uint8_t(source);
        if (out.labels[p] == 255 || !(domains[p] & (1U << out.labels[p]))) {
            out.blocked_nodes.push_back(p);
            continue;
        }
        out.changed |= out.labels[p] != previous[p];
        out.energy += unary[p * sources + out.labels[p]];
    }
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const auto &edge = edges[e];
        const auto l = out.labels[edge.a], r = out.labels[edge.b];
        if (l == 255 || r == 255 || l == r)
            continue;
        if (!safe(e, l, r)) {
            out.blocked_nodes.push_back(edge.a);
            out.blocked_nodes.push_back(edge.b);
        }
        out.energy += edge.weight;
    }
    std::sort(out.blocked_nodes.begin(), out.blocked_nodes.end());
    out.blocked_nodes.erase(std::unique(out.blocked_nodes.begin(), out.blocked_nodes.end()), out.blocked_nodes.end());
    if (out.feasible != out.blocked_nodes.empty())
        throw std::logic_error("Safe fusion hard-constraint certificate mismatch");
    return out;
}
} // namespace panorama
