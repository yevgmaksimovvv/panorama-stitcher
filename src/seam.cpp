#include "panorama/seam.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace panorama {
namespace {
constexpr double epsilon = 1e-10;
struct Arc {
    int to, next;
    double capacity;
};
class FlowGraph {
  public:
    explicit FlowGraph(std::size_t n) : head(n, -1), level(n), cursor(n) {}
    void add(int a, int b, double ab, double ba = 0) {
        const auto at = static_cast<int>(arcs.size());
        arcs.push_back({b, head[a], ab});
        head[a] = at;
        arcs.push_back({a, head[b], ba});
        head[b] = at + 1;
    }
    double solve(int source, int sink) {
        double total = 0;
        while (levels(source, sink)) {
            cursor = head;
            // Explicit DFS activation records accumulate a BLOCKING flow
            // before returning through a shared prefix. Restarting a complete
            // source->sink path for every tiny branch costs depth*branches.
            // No recursion, changed capacities, finite costs or residual epsilon.
            struct Frame {
                int node, incoming;
                double limit, sent;
            };
            std::vector<Frame> stack;
            stack.reserve(head.size());
            stack.push_back({source, -1, std::numeric_limits<double>::infinity(), 0});
            const auto finish = [&](double amount) {
                const auto incoming = stack.back().incoming;
                stack.pop_back();
                if (incoming < 0) {
                    total += amount;
                    return;
                }
                if (amount < 0 || amount > arcs[incoming].capacity)
                    throw std::logic_error("Blocking flow exceeded its incoming capacity");
                arcs[incoming].capacity -= amount;
                arcs[incoming ^ 1].capacity += amount;
                auto &parent = stack.back();
                // The mathematical sum is bounded by limit. min preserves
                // that exact credit invariant against floating-point addition.
                parent.sent = std::min(parent.limit, parent.sent + amount);
            };
            while (!stack.empty()) {
                auto &frame = stack.back();
                const auto u = frame.node;
                if (u == sink) {
                    finish(frame.limit);
                    continue;
                }
                const auto remaining = frame.limit - frame.sent;
                if (remaining <= epsilon) {
                    finish(frame.sent);
                    continue;
                }
                auto &edge = cursor[u];
                while (edge != -1 && (arcs[edge].capacity <= epsilon || level[arcs[edge].to] != level[u] + 1))
                    edge = arcs[edge].next;
                if (edge == -1) {
                    level[u] = -1;
                    finish(frame.sent);
                } else {
                    const auto next = edge;
                    stack.push_back({arcs[next].to, next, std::min(remaining, arcs[next].capacity), 0});
                }
            }
        }
        return total;
    }
    std::vector<std::uint8_t> reachable(int source) const {
        std::vector<std::uint8_t> seen(head.size());
        std::vector<int> queue{source};
        seen[source] = 1;
        for (std::size_t at = 0; at < queue.size(); ++at)
            for (auto e = head[queue[at]]; e != -1; e = arcs[e].next)
                if (arcs[e].capacity > epsilon && !seen[arcs[e].to]) {
                    seen[arcs[e].to] = 1;
                    queue.push_back(arcs[e].to);
                }
        return seen;
    }

  private:
    bool levels(int source, int sink) {
        std::fill(level.begin(), level.end(), -1);
        std::vector<int> queue{source};
        level[source] = 0;
        for (std::size_t at = 0; at < queue.size(); ++at)
            for (auto e = head[queue[at]]; e != -1; e = arcs[e].next)
                if (arcs[e].capacity > epsilon && level[arcs[e].to] < 0) {
                    level[arcs[e].to] = level[queue[at]] + 1;
                    queue.push_back(arcs[e].to);
                }
        return level[sink] >= 0;
    }
    std::vector<int> head, level, cursor;
    std::vector<Arc> arcs;
};
} // namespace
BinaryCut minimum_binary_cut(std::span<const double> a, std::span<const double> b,
                             std::span<const SeamEdge> edges) {
    if (a.size() != b.size() || a.size() > 300'000 || edges.size() > 1'200'000)
        throw std::invalid_argument("Binary seam graph budget/dimensions exceeded");
    for (const auto costs : {a, b})
        for (auto value : costs)
            if (!std::isfinite(value) || value < 0 || value > 1e12)
                throw std::invalid_argument("Invalid seam unary cost");
    for (const auto &e : edges)
        if (e.a >= a.size() || e.b >= a.size() || e.a == e.b || !std::isfinite(e.weight) || e.weight < 0 ||
            e.weight > 1e12)
            throw std::invalid_argument("Invalid seam edge");
    FlowGraph graph(a.size() + 2);
    const auto source = static_cast<int>(a.size()), sink = source + 1;
    for (std::size_t i = 0; i < a.size(); ++i) {
        graph.add(source, static_cast<int>(i), b[i]);
        graph.add(static_cast<int>(i), sink, a[i]);
    }
    for (const auto &e : edges)
        graph.add(static_cast<int>(e.a), static_cast<int>(e.b), e.weight, e.weight);
    BinaryCut out;
    out.flow = graph.solve(source, sink);
    const auto reach = graph.reachable(source);
    out.labels.resize(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out.labels[i] = reach[i] ? 1 : 2;
        out.energy += reach[i] ? a[i] : b[i];
    }
    for (const auto &e : edges)
        if (out.labels[e.a] != out.labels[e.b])
            out.energy += e.weight;
    if (std::abs(out.energy - out.flow) > 1e-6 * std::max(1.0, out.energy))
        throw std::runtime_error("Seam max-flow/min-cut certificate mismatch");
    return out;
}
BinaryCut grouped_directed_binary_cut(std::span<const double> a, std::span<const double> b,
                                      std::span<const DirectedSeamEdge> edges,
                                      std::span<const std::uint32_t> groups,
                                      std::span<const std::uint8_t> allowed) {
    if (a.size() != b.size() || groups.size() != a.size() || allowed.size() != a.size() ||
        a.size() > 300000 || edges.size() > 1200000)
        throw std::invalid_argument("Directed seam dimensions/budget exceeded");
    std::unordered_map<std::uint32_t, std::size_t> group_ids;
    std::vector<std::size_t> ids(a.size());
    std::vector<double> ca, cb;
    std::vector<std::uint8_t> masks;
    long double finite = 1;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || a[i] < 0 || b[i] < 0 || allowed[i] > 3)
            throw std::invalid_argument("Invalid directed seam unary/mask");
        std::size_t node = ca.size();
        if (groups[i]) {
            const auto entry = group_ids.emplace(groups[i], node);
            node = entry.first->second;
        }
        if (node == ca.size()) {
            ca.push_back(0);
            cb.push_back(0);
            masks.push_back(3);
        }
        ids[i] = node;
        ca[node] += a[i];
        cb[node] += b[i];
        masks[node] &= allowed[i];
        finite += a[i] + b[i];
    }
    for (const auto &e : edges) {
        if (e.a >= a.size() || e.b >= a.size() || e.a == e.b || !std::isfinite(e.cost_ab) ||
            !std::isfinite(e.cost_ba) || e.cost_ab < 0 || e.cost_ba < 0)
            throw std::invalid_argument("Invalid directed seam edge");
        finite += e.cost_ab + e.cost_ba;
    }
    if (!std::isfinite(finite) || finite > 1e12)
        throw std::invalid_argument("Directed seam energy budget exceeded");
    BinaryCut out;
    for (auto mask : masks)
        if (!mask) {
            out.constraints_satisfied = false;
            return out;
        }
    // Forbidden A->B / B->A transitions are same-label implications.
    // Propagate forced labels BEFORE paying for a max-flow whose hard
    // constraints may already be contradictory. This is logical entailment,
    // not source pruning, a cost change, or a numerical acceptance shortcut.
    if (std::any_of(edges.begin(), edges.end(), [](const auto &e) { return !e.allow_ab || !e.allow_ba; })) {
        struct Link {
            int to, next;
        };
        std::vector<int> heads(2 * masks.size(), -1);
        std::vector<Link> links;
        const auto add = [&](std::size_t from, std::size_t to) {
            links.push_back({int(to), heads[from]});
            heads[from] = int(links.size() - 1);
        };
        for (const auto &e : edges) {
            const auto i = ids[e.a], j = ids[e.b];
            if (i == j)
                continue;
            if (!e.allow_ab) {
                add(2 * i, 2 * j);
                add(2 * j + 1, 2 * i + 1);
            }
            if (!e.allow_ba) {
                add(2 * i + 1, 2 * j + 1);
                add(2 * j, 2 * i);
            }
        }
        auto forced = masks;
        std::vector<std::size_t> queue;
        for (std::size_t i = 0; i < forced.size(); ++i)
            if (forced[i] != 3)
                queue.push_back(2 * i + (forced[i] == 2));
        bool conflict = false;
        for (std::size_t at = 0; at < queue.size() && !conflict; ++at)
            for (auto e = heads[queue[at]]; e != -1; e = links[e].next) {
                const auto state = std::size_t(links[e].to), node = state / 2;
                const auto label = std::uint8_t(1U << (state % 2));
                if (!(forced[node] & label)) {
                    conflict = true;
                    break;
                }
                if (forced[node] == 3) {
                    forced[node] = label;
                    queue.push_back(state);
                }
            }
        if (conflict) {
            out.constraints_satisfied = false;
            out.hard_preflight_infeasible = true;
            out.labels.resize(a.size());
            for (std::size_t i = 0; i < a.size(); ++i) {
                const auto node = ids[i];
                out.labels[i] = masks[node] == 1 ? 1 : masks[node] == 2 ? 2 : ca[node] <= cb[node] ? 1 : 2;
                out.energy += out.labels[i] == 1 ? a[i] : b[i];
            }
            for (const auto &e : edges) {
                if (out.labels[e.a] == 1 && out.labels[e.b] == 2)
                    out.energy += e.cost_ab;
                if (out.labels[e.a] == 2 && out.labels[e.b] == 1)
                    out.energy += e.cost_ba;
            }
            return out;
        }
        masks = std::move(forced);
    }
    const double hard = double(finite) + 1;
    FlowGraph graph(ca.size() + 2);
    const auto source = int(ca.size());
    const auto sink = source + 1;
    for (std::size_t i = 0; i < ca.size(); ++i) {
        graph.add(source, int(i), masks[i] & 2 ? cb[i] : hard);
        graph.add(int(i), sink, masks[i] & 1 ? ca[i] : hard);
    }
    for (const auto &e : edges)
        if (ids[e.a] != ids[e.b])
            graph.add(int(ids[e.a]), int(ids[e.b]), e.allow_ab ? e.cost_ab : hard,
                      e.allow_ba ? e.cost_ba : hard);
    out.flow = graph.solve(source, sink);
    const auto reach = graph.reachable(source);
    out.labels.resize(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out.labels[i] = reach[ids[i]] ? 1 : 2;
        out.constraints_satisfied &= (allowed[i] & out.labels[i]) != 0;
        out.energy += out.labels[i] == 1 ? a[i] : b[i];
    }
    for (const auto &e : edges) {
        if (out.labels[e.a] == 1 && out.labels[e.b] == 2) {
            out.constraints_satisfied &= e.allow_ab;
            out.energy += e.cost_ab;
        } else if (out.labels[e.a] == 2 && out.labels[e.b] == 1) {
            out.constraints_satisfied &= e.allow_ba;
            out.energy += e.cost_ba;
        }
    }
    if (out.constraints_satisfied && std::abs(out.energy - out.flow) > 1e-6 * std::max(1., out.energy))
        throw std::runtime_error("Directed seam flow/cut certificate mismatch");
    return out;
}
BinaryCut grouped_binary_cut(std::span<const double> a, std::span<const double> b,
                             std::span<const SeamEdge> edges, std::span<const std::uint32_t> groups,
                             std::span<const std::uint8_t> allowed) {
    if (a.size() != b.size() || groups.size() != a.size() || allowed.size() != a.size() ||
        a.size() > 300'000 || edges.size() > 1'200'000)
        throw std::invalid_argument("Invalid grouped cut dimensions/budget");
    std::unordered_map<std::uint32_t, std::size_t> group_ids;
    std::vector<std::size_t> ids(a.size());
    std::vector<double> ca, cb;
    std::vector<std::uint8_t> masks;
    double bound = 1;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || a[i] < 0 || b[i] < 0 || allowed[i] == 0 ||
            allowed[i] > 3)
            throw std::invalid_argument("Invalid grouped unary/allowed labels");
        std::size_t node = ca.size();
        if (groups[i]) {
            const auto [it, inserted] = group_ids.emplace(groups[i], node);
            if (!inserted)
                node = it->second;
        }
        if (node == ca.size()) {
            ca.push_back(0);
            cb.push_back(0);
            masks.push_back(3);
        }
        ids[i] = node;
        ca[node] += a[i];
        cb[node] += b[i];
        masks[node] &= allowed[i];
        bound += a[i] + b[i];
    }
    std::vector<SeamEdge> contracted;
    contracted.reserve(edges.size());
    for (const auto &e : edges) {
        if (e.a >= a.size() || e.b >= a.size() || !std::isfinite(e.weight) || e.weight < 0)
            throw std::invalid_argument("Invalid grouped edge");
        if (ids[e.a] != ids[e.b]) {
            contracted.push_back({ids[e.a], ids[e.b], e.weight});
            bound += e.weight;
        }
    }
    if (!std::isfinite(bound) || bound > 1e12)
        throw std::invalid_argument("Grouped cut energy budget exceeded");
    for (std::size_t i = 0; i < ca.size(); ++i) {
        if (!masks[i])
            throw std::invalid_argument("Region has incompatible source coverage constraints");
        if (!(masks[i] & 1))
            ca[i] = bound;
        if (!(masks[i] & 2))
            cb[i] = bound;
    }
    const auto cut = minimum_binary_cut(ca, cb, contracted);
    BinaryCut out;
    out.labels.resize(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out.labels[i] = cut.labels[ids[i]];
        if (!(allowed[i] & out.labels[i]))
            throw std::runtime_error("Grouped cut violated coverage");
        out.energy += out.labels[i] == 1 ? a[i] : b[i];
    }
    for (const auto &e : edges)
        if (out.labels[e.a] != out.labels[e.b])
            out.energy += e.weight;
    out.flow = cut.flow;
    if (std::abs(out.energy - cut.energy) > 1e-6 * std::max(1.0, out.energy))
        throw std::runtime_error("Grouped cut contraction certificate mismatch");
    return out;
}
} // namespace panorama
