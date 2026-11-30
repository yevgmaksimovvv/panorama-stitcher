#include "panorama/multilabel_seam.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace panorama {
namespace {
template<class Mask>
bool contains(const Mask &mask,std::size_t source) {
    if constexpr (std::is_integral_v<Mask>)
        return (mask & (1U<<source))!=0;
    else
        return mask.test(source);
}

template<class Mask>
bool populated(const Mask &mask) {
    if constexpr (std::is_integral_v<Mask>)
        return mask!=0;
    else
        return mask.any();
}

template<class Mask>
Mask label_mask(std::size_t count) {
    if constexpr (std::is_integral_v<Mask>)
        return count==std::numeric_limits<Mask>::digits ? std::numeric_limits<Mask>::max() : Mask((1U<<count)-1);
    else {
        Mask result;
        for (std::size_t i=0;i<count;++i)
            result.set(i);
        return result;
    }
}

double energy(std::span<const double> unary, std::size_t labels, std::span<const SeamEdge> edges,
              std::span<const std::uint8_t> assignment) {
    double result = 0;
    for (std::size_t i = 0; i < assignment.size(); ++i)
        result += unary[i * labels + assignment[i]];
    for (const auto &e : edges)
        if (assignment[e.a] != assignment[e.b])
            result += e.weight;
    return result;
}
std::vector<std::uint8_t> expand(std::span<const std::uint8_t> labels, std::span<const std::size_t> owner) {
    std::vector<std::uint8_t> out(owner.size());
    for (std::size_t i = 0; i < owner.size(); ++i)
        out[i] = labels[owner[i]];
    return out;
}
template<class Mask>
std::vector<std::uint8_t> alpha_move(std::span<const double> unary, std::size_t label_count,
                                     std::span<const SeamEdge> edges, std::span<const Mask> allowed,
                                     std::span<const std::uint8_t> current, std::size_t alpha) {
    constexpr auto absent = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> active(current.size(), absent), original;
    for (std::size_t i = 0; i < current.size(); ++i)
        if (current[i] != alpha && contains(allowed[i],alpha)) {
            active[i] = original.size();
            original.push_back(i);
        }
    std::vector<std::uint8_t> proposed(current.begin(), current.end());
    if (original.empty())
        return proposed;
    std::vector<double> keep(original.size()), change(original.size());
    for (std::size_t i = 0; i < original.size(); ++i) {
        keep[i] = unary[original[i] * label_count + current[original[i]]];
        change[i] = unary[original[i] * label_count + alpha];
    }
    std::vector<SeamEdge> binary_edges;
    binary_edges.reserve(edges.size());
    for (const auto &edge : edges) {
        const auto a = active[edge.a], b = active[edge.b];
        if (a != absent && b != absent) {
            const double e00 = edge.weight * (current[edge.a] != current[edge.b]);
            const double e01 = edge.weight * (current[edge.a] != alpha);
            const double e10 = edge.weight * (alpha != current[edge.b]);
            // E11=0. Potts is a metric, so e00 <= e01+e10.
            const auto capacity = .5 * (e01 + e10 - e00);
            if (!std::isfinite(capacity) || capacity < 0)
                throw std::logic_error("Non-submodular Potts expansion");
            change[a] += e10 - e00 - capacity;
            change[b] += e01 - e00 - capacity;
            if (capacity > 0)
                binary_edges.push_back({a, b, capacity});
        } else if (a != absent) {
            keep[a] += edge.weight * (current[edge.a] != current[edge.b]);
            change[a] += edge.weight * (alpha != current[edge.b]);
        } else if (b != absent) {
            keep[b] += edge.weight * (current[edge.a] != current[edge.b]);
            change[b] += edge.weight * (current[edge.a] != alpha);
        }
    }
    for (std::size_t i = 0; i < original.size(); ++i) {
        const auto shift = std::min(keep[i], change[i]);
        keep[i] -= shift;
        change[i] -= shift;
        if (!std::isfinite(keep[i]) || !std::isfinite(change[i]))
            throw std::invalid_argument("Potts cost overflow");
    }
    const auto cut = minimum_binary_cut(keep, change, binary_edges);
    if (!cut.constraints_satisfied || cut.labels.size() != original.size())
        throw std::logic_error("Incomplete binary Potts expansion");
    for (std::size_t i = 0; i < original.size(); ++i)
        if (cut.labels[i] == 2)
            proposed[original[i]] = std::uint8_t(alpha);
    return proposed;
}
template<class Mask>
MultiLabelCut multilabel_cut(std::span<const double> input, std::size_t count, std::span<const SeamEdge> edges,
                                     std::span<const Mask> domains, std::span<const std::uint32_t> groups,
                                     std::span<const std::uint8_t> initial, std::size_t rounds,
                                     const MultiCutCallback &progress,std::size_t limit) {
    if (count < 2 || count > limit || input.size() % count || input.size() / count > 300000 || edges.size() > 1200000 ||
        !rounds || rounds > 8)
        throw std::invalid_argument("Invalid multilabel seam dimensions or budget");
    const auto n = input.size() / count;
    const auto mask=label_mask<Mask>(count);
    if ((!domains.empty() && domains.size() != n) || (!groups.empty() && groups.size() != n) ||
        (!initial.empty() && initial.size() != n))
        throw std::invalid_argument("Multilabel seam arrays differ");
    for (const auto value : input)
        if (!std::isfinite(value) || value < 0 || value > 1e6)
            throw std::invalid_argument("Invalid multilabel seam unary");
    for (const auto &e : edges)
        if (e.a >= n || e.b >= n || e.a == e.b || !std::isfinite(e.weight) || e.weight < 0 || e.weight > 1e6)
            throw std::invalid_argument("Invalid multilabel seam edge");
    for (std::size_t i = 0; i < n; ++i) {
        const auto allowed = domains.empty() ? mask : domains[i];
        if (populated(Mask(allowed & ~mask)))
            throw std::invalid_argument("Unknown source bit in seam domain");
        if (!initial.empty() && (initial[i] >= count || !contains(allowed,initial[i])))
            throw std::invalid_argument("Initial seam source is unavailable");
    }
    MultiLabelCut out;
    std::unordered_map<std::uint32_t, std::size_t> group_index;
    std::vector<std::size_t> owner(n);
    std::size_t nodes = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto group = groups.empty() ? 0 : groups[i];
        if (!group)
            owner[i] = nodes++;
        else {
            const auto [it, inserted] = group_index.emplace(group, nodes);
            owner[i] = it->second;
            nodes += inserted;
        }
    }
    std::vector<double> unary(nodes * count);
    std::vector<Mask> allowed(nodes, mask);
    std::vector<std::uint8_t> current(nodes, 255);
    for (std::size_t i = 0; i < n; ++i) {
        const auto node = owner[i];
        allowed[node] &= domains.empty() ? mask : domains[i];
        for (std::size_t l = 0; l < count; ++l)
            unary[node * count + l] += input[i * count + l];
        if (!initial.empty()) {
            if (current[node] != 255 && current[node] != initial[i])
                throw std::invalid_argument("Initial labels violate an exact seam group");
            current[node] = initial[i];
        }
    }
    for (std::size_t i = 0; i < nodes; ++i) {
        if (!populated(allowed[i])) {
            out.status = "no_source_covers_exact_group";
            return out;
        }
        if (current[i] == 255) {
            for (std::size_t l = 0; l < count; ++l)
                if (contains(allowed[i],l) &&
                    (current[i] == 255 || unary[i * count + l] < unary[i * count + current[i]]))
                    current[i] = std::uint8_t(l);
        }
        for (std::size_t l = 0; l < count; ++l)
            if (!std::isfinite(unary[i * count + l]) || unary[i * count + l] > 1e12)
                throw std::invalid_argument("Contracted seam unary overflow");
    }
    std::vector<SeamEdge> contracted;
    contracted.reserve(edges.size());
    for (const auto &e : edges)
        if (owner[e.a] != owner[e.b])
            contracted.push_back({owner[e.a], owner[e.b], e.weight});
    out.initial_energy = out.energy = energy(unary, count, contracted, current);
    if (!std::isfinite(out.energy) || out.energy > 1e12)
        throw std::invalid_argument("Multilabel seam energy overflow");
    out.constraints_satisfied = true;
    if (!nodes) {
        out.converged = true;
        out.status = "empty_seam";
        return out;
    }
    for (std::size_t round = 0; round < rounds; ++round) {
        bool changed = false;
        for (std::size_t alpha = 0; alpha < count; ++alpha) {
            auto proposed = alpha_move<Mask>(unary, count, contracted, allowed, current, alpha);
            const auto next = energy(unary, count, contracted, proposed);
            if (!std::isfinite(next))
                throw std::logic_error("Nonfinite expansion energy");
            const auto tolerance = 1e-10 * std::max(1., std::abs(out.energy));
            const bool adopted = next < out.energy - tolerance;
            if (adopted) {
                current = std::move(proposed);
                out.energy = next;
                changed = true;
            }
            out.steps.push_back({round, alpha, out.energy, adopted});
            if (progress) {
                const auto full = expand(current, owner);
                progress(out.steps.back(), full);
            }
        }
        if (!changed) {
            out.converged = true;
            break;
        }
    }
    out.labels = expand(current, owner);
    out.status = out.converged ? "alpha_expansion_stationary" : "alpha_expansion_round_budget";
    for (std::size_t i = 0; i < n; ++i)
        if (!contains(domains.empty() ? mask : domains[i],out.labels[i]))
            throw std::logic_error("Expansion selected an unobserved source");
    return out;
}
} // namespace

MultiLabelCut minimum_multilabel_cut(std::span<const double> unary,std::size_t label_count,
        std::span<const SeamEdge> edges,std::span<const std::uint16_t> allowed,
        std::span<const std::uint32_t> groups,std::span<const std::uint8_t> initial,
        std::size_t maximum_rounds,const MultiCutCallback &progress) {
    return multilabel_cut(unary,label_count,edges,allowed,groups,initial,maximum_rounds,progress,
                          default_fisheye_source_limit);
}

MultiLabelCut minimum_multilabel_spherical_cut(std::span<const double> unary,std::size_t label_count,
        std::span<const SeamEdge> edges,std::span<const SphericalSourceMask> allowed,std::size_t maximum_rounds) {
    return multilabel_cut(unary,label_count,edges,allowed,{},{},maximum_rounds,{},maximum_spherical_sources);
}
} // namespace panorama
