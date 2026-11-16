#include "panorama/convex_handoff.hpp"
#include <algorithm>
#include <bitset>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
ConvexHandoff find_convex_handoff(std::array<float, 3> first, std::array<float, 3> second,
                                  std::span<const ConvexHandoffEdge> edges, double threshold) {
    if (edges.empty() || edges.size() > 4 || !std::isfinite(threshold) || threshold <= 0 || threshold > 1)
        throw std::invalid_argument("Invalid convex handoff constraints");
    ConvexHandoff out;
    for (const auto &e : edges)
        for (std::size_t c = 0; c < 3; ++c) {
            if (!std::isfinite(first[c]) || !std::isfinite(second[c]) || !std::isfinite(e.neighbour[c]) ||
                !std::isfinite(e.native_contrast[c]) || e.native_contrast[c] < 0)
                throw std::invalid_argument("Nonfinite/unobserved convex handoff evidence");
            const double a = first[c], d = double(second[c]) - a, b = e.native_contrast[c] + threshold;
            if (d == 0) {
                if (std::abs(a - e.neighbour[c]) > b)
                    return out;
                continue;
            }
            const auto x = (e.neighbour[c] - b - a) / d, y = (e.neighbour[c] + b - a) / d;
            out.lower = std::max(out.lower, std::min(x, y));
            out.upper = std::min(out.upper, std::max(x, y));
        }
    if (out.lower > out.upper || out.upper <= 0 || out.lower >= 1)
        return out;
    out.weights[1] = float((out.lower + out.upper) / 2);
    out.weights[0] = 1.f - out.weights[1];
    if (out.weights[0] <= 0 || out.weights[1] <= 0)
        return out;
    for (std::size_t c = 0; c < 3; ++c)
        out.rgb[c] = float(double(out.weights[0]) * first[c] + double(out.weights[1]) * second[c]);
    out.maximum_excess = 0;
    for (const auto &e : edges)
        for (std::size_t c = 0; c < 3; ++c)
            out.maximum_excess = std::max(out.maximum_excess, std::abs(double(out.rgb[c]) - e.neighbour[c]) -
                                                                  e.native_contrast[c]);
    out.feasible = out.maximum_excess <= threshold;
    return out;
}
ConvexHandoff propose_convex_handoff_options(std::array<float, 3> first, std::array<float, 3> second,
                                             std::span<const std::vector<ConvexHandoffEdge>> neighbours,
                                             double threshold,
                                             std::span<const std::array<float, 3>> already_tried) {
    if (neighbours.empty() || neighbours.size() > 4 || already_tried.size() > 1024)
        throw std::invalid_argument("Invalid observed neighbour-option budget");
    std::vector<double> ends{0, 1};
    for (const auto &options : neighbours) {
        if (options.empty() || options.size() > 15)
            throw std::invalid_argument("Unknown/too many neighbour source options");
        for (const auto &e : options) {
            const auto interval = find_convex_handoff(first, second, std::span(&e, 1), threshold);
            if (interval.feasible) {
                ends.push_back(interval.lower);
                ends.push_back(interval.upper);
            }
        }
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    std::vector<std::array<double, 2>> ranges;
    for (std::size_t i = 1; i < ends.size(); ++i)
        if (ends[i] > ends[i - 1])
            ranges.push_back({ends[i - 1], ends[i]});
    std::sort(ranges.begin(), ranges.end(), [](auto a, auto b) {
        return a[1] - a[0] != b[1] - b[0] ? a[1] - a[0] > b[1] - b[0] : a[0] < b[0];
    });
    for (auto range : ranges) {
        ConvexHandoff out;
        out.lower = range[0];
        out.upper = range[1];
        out.weights[1] = float((range[0] + range[1]) / 2);
        out.weights[0] = 1.f - out.weights[1];
        if (out.weights[0] <= 0 || out.weights[1] <= 0)
            continue;
        for (std::size_t c = 0; c < 3; ++c)
            out.rgb[c] = float(double(out.weights[0]) * first[c] + double(out.weights[1]) * second[c]);
        if (std::find(already_tried.begin(), already_tried.end(), out.rgb) != already_tried.end())
            continue;
        out.maximum_excess = 0;
        for (const auto &options : neighbours) {
            double best = std::numeric_limits<double>::infinity();
            for (const auto &e : options) {
                double excess = 0;
                for (std::size_t c = 0; c < 3; ++c)
                    excess = std::max(excess,
                                      std::abs(double(out.rgb[c]) - e.neighbour[c]) - e.native_contrast[c]);
                best = std::min(best, excess);
            }
            out.maximum_excess = std::max(out.maximum_excess, best);
        }
        out.feasible = out.maximum_excess <= threshold;
        if (out.feasible)
            return out;
    }
    return {};
}
ConvexHandoffGroup find_convex_handoff_group(std::span<const ConvexHandoffNode> nodes,
                                             std::span<const ConvexHandoffLink> links, double threshold,
                                             std::size_t maximum_nodes) {
    if (!maximum_nodes || maximum_nodes>1024 || nodes.empty() || nodes.size() > maximum_nodes || links.empty() || links.size() > 4 * nodes.size() ||
        !std::isfinite(threshold) || threshold <= 0 || threshold > 1)
        throw std::invalid_argument("Invalid coupled convex handoff budget");
    struct Constraint {
        std::size_t i, j, link;
        double a, b, c, roundoff;
    };
    constexpr auto absent = std::numeric_limits<std::size_t>::max();
    std::vector<Constraint> constraints;
    for (const auto &n : nodes)
        for (auto c : {n.first, n.second})
            for (float x : c)
                if (!std::isfinite(x))
                    throw std::invalid_argument("Unobserved coupled handoff RGB");
    for (std::size_t link_index = 0; link_index < links.size(); ++link_index) {
        const auto &link = links[link_index];
        if (link.first >= nodes.size() ||
            (link.second && (*link.second >= nodes.size() || *link.second == link.first)))
            throw std::invalid_argument("Invalid coupled handoff adjacency");
        for (unsigned channel = 0; channel < 3; ++channel) {
            const auto contrast = link.evidence.native_contrast[channel];
            if (!std::isfinite(contrast) || contrast < 0 ||
                (!link.second && !std::isfinite(link.evidence.neighbour[channel])))
                throw std::invalid_argument("Unknown coupled handoff edge evidence");
            const auto &a = nodes[link.first];
            const double left = a.first[channel], slope = double(a.second[channel]) - left;
            const double right =
                link.second ? nodes[*link.second].first[channel] : link.evidence.neighbour[channel];
            const double other = link.second ? double(nodes[*link.second].second[channel]) - right : 0;
            // Conversion of t and 1-t to float and final RGB rounding can
            // move a mathematically feasible boundary midpoint outside the
            // ORIGINAL gate. Four float epsilons times the largest endpoint
            // bound that error conservatively for each variable RGB. This is
            // used only for a second, stricter interior proposal; acceptance
            // always audits the actual float output against the original gate.
            const auto magnitude = [](const ConvexHandoffNode &node, unsigned c) {
                return std::max(std::abs(double(node.first[c])), std::abs(double(node.second[c])));
            };
            const double roundoff =
                4 * std::numeric_limits<float>::epsilon() *
                (magnitude(a, channel) + (link.second ? magnitude(nodes[*link.second], channel) : 0));
            constraints.push_back({link.first, link.second.value_or(absent), link_index, slope, -other,
                                   contrast + threshold - (left - right), roundoff});
            constraints.push_back({link.first, link.second.value_or(absent), link_index, -slope, other,
                                   contrast + threshold + (left - right), roundoff});
        }
    }
    ConvexHandoffGroup result;
    result.nodes.resize(nodes.size());
    for (unsigned interior_attempt = 0; interior_attempt < 2; ++interior_attempt) {
        std::vector<double> lower(nodes.size(), 0), upper(nodes.size(), 1);
        using Reason = std::bitset<4096>; // Complete provenance for at most 4*1024 observed links.
        std::vector<Reason> lower_reason(nodes.size()), upper_reason(nodes.size());
        Reason conflict;
        for (std::size_t pass = 0; pass < 1024; ++pass) {
            ++result.iterations;
            bool changed = false, impossible = false;
            const auto restrict = [&](std::size_t i, double a, double remainder, Reason reason) {
                if (a == 0) {
                    if (remainder < 0) {
                        impossible = true;
                        conflict |= reason;
                    }
                    return;
                }
                const auto bound = remainder / a;
                if (a > 0) {
                    const auto next =
                        std::min(upper[i], std::nextafter(bound, std::numeric_limits<double>::infinity()));
                    changed |= next < upper[i];
                    if (next < upper[i])
                        upper_reason[i] = reason;
                    upper[i] = next;
                } else {
                    const auto next =
                        std::max(lower[i], std::nextafter(bound, -std::numeric_limits<double>::infinity()));
                    changed |= next > lower[i];
                    if (next > lower[i])
                        lower_reason[i] = reason;
                    lower[i] = next;
                }
                if (lower[i] > upper[i]) {
                    impossible = true;
                    conflict |= lower_reason[i] | upper_reason[i];
                }
            };
            for (const auto &c : constraints) {
                const auto limit = c.c - (interior_attempt ? c.roundoff : 0);
                const auto minimum = c.j == absent ? 0 : c.b * (c.b >= 0 ? lower[c.j] : upper[c.j]);
                Reason reason;
                if (c.j != absent && c.b != 0)
                    reason = c.b >= 0 ? lower_reason[c.j] : upper_reason[c.j];
                reason.set(c.link);
                restrict(c.i, c.a, limit - minimum, reason);
                if (c.j != absent) {
                    reason.reset();
                    if (c.a != 0)
                        reason = c.a >= 0 ? lower_reason[c.i] : upper_reason[c.i];
                    reason.set(c.link);
                    restrict(c.j, c.b, limit - c.a * (c.a >= 0 ? lower[c.i] : upper[c.i]), reason);
                }
                if (impossible) {
                    for (std::size_t i = 0; i < links.size(); ++i)
                        if (conflict[i])
                            result.conflicting_links.push_back(i);
                    result.status =
                        interior_attempt ? "refused_no_float_safe_interior" : "infeasible_coupled_intervals";
                    return result;
                }
            }
            bool interior = true;
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                auto &out = result.nodes[i];
                out.lower = lower[i];
                out.upper = upper[i];
                out.weights[1] = float((lower[i] + upper[i]) / 2);
                out.weights[0] = 1.f - out.weights[1];
                interior &= out.weights[0] > 0 && out.weights[1] > 0;
                for (unsigned c = 0; c < 3; ++c)
                    out.rgb[c] = float(double(out.weights[0]) * nodes[i].first[c] +
                                       double(out.weights[1]) * nodes[i].second[c]);
                out.maximum_excess = 0;
            }
            result.maximum_excess = 0;
            for (const auto &link : links) {
                const auto &a = result.nodes[link.first].rgb;
                const auto &b = link.second ? result.nodes[*link.second].rgb : link.evidence.neighbour;
                double excess = 0;
                for (unsigned c = 0; c < 3; ++c)
                    excess =
                        std::max(excess, std::abs(double(a[c]) - b[c]) - link.evidence.native_contrast[c]);
                result.maximum_excess = std::max(result.maximum_excess, excess);
                result.nodes[link.first].maximum_excess =
                    std::max(result.nodes[link.first].maximum_excess, excess);
                if (link.second)
                    result.nodes[*link.second].maximum_excess =
                        std::max(result.nodes[*link.second].maximum_excess, excess);
            }
            if (interior && result.maximum_excess <= threshold) {
                result.feasible = true;
                result.status = "verified_float_coupled_handoff";
                for (auto &node : result.nodes)
                    node.feasible = true;
                return result;
            }
            if (!changed)
                break;
        }
    }
    result.status = "refused_no_verified_float_midpoint";
    return result;
}
} // namespace panorama
