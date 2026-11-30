#include "panorama/multilabel_seam.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid multilabel seam accepted");
}
double evaluate(std::span<const double> costs, std::size_t count, std::span<const SeamEdge> edges,
                std::span<const std::uint8_t> labels) {
    double result = 0;
    for (std::size_t i = 0; i < labels.size(); ++i)
        result += costs[i * count + labels[i]];
    for (const auto &edge : edges)
        result += edge.weight * (labels[edge.a] != labels[edge.b]);
    return result;
}
double oracle(std::span<const double> costs, std::size_t count, std::span<const SeamEdge> edges,
              std::span<const std::uint16_t> allowed, std::span<const std::uint32_t> groups = {},
              std::span<const std::uint8_t> current = {}, std::size_t alpha = 0) {
    const auto n = costs.size() / count;
    std::size_t configurations = 1;
    for (std::size_t i = 0; i < n; ++i)
        configurations *= current.empty() ? count : 2;
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t state = 0; state < configurations; ++state) {
        auto code = state;
        bool valid = true;
        std::vector<std::uint8_t> labels(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (current.empty()) {
                labels[i] = std::uint8_t(code % count);
                code /= count;
            } else {
                labels[i] = code % 2 ? std::uint8_t(alpha) : current[i];
                code /= 2;
            }
            valid &= bool(allowed[i] & (1U << labels[i]));
            for (std::size_t j = 0; !groups.empty() && j < i; ++j)
                if (groups[i] && groups[i] == groups[j])
                    valid &= labels[i] == labels[j];
        }
        if (valid)
            best = std::min(best, evaluate(costs, count, edges, labels));
    }
    return best;
}
void random_oracle(std::size_t count) {
    std::mt19937_64 random(73461 + count);
    std::uniform_real_distribution<double> value(0, 3);
    for (std::size_t trial = 0; trial < 160; ++trial) {
        std::vector<double> costs(4 * count);
        for (auto &v : costs)
            v = value(random);
        const std::vector<SeamEdge> edges{{0, 1, value(random)},
                                          {1, 2, value(random)},
                                          {2, 3, value(random)},
                                          {0, 3, value(random)},
                                          {0, 2, value(random)}};
        std::vector<std::uint16_t> allowed(4);
        std::vector<std::uint8_t> initial(4);
        for (std::size_t i = 0; i < 4; ++i) {
            allowed[i] = std::uint16_t(1 + random() % ((1U << count) - 1));
            for (std::size_t l = 0; l < count; ++l)
                if (allowed[i] & (1U << l)) {
                    initial[i] = std::uint8_t(l);
                    break;
                }
        }
        auto previous = initial;
        const auto result = minimum_multilabel_cut(
            costs, count, edges, allowed, {}, initial, 8,
            [&](const MultiCutStep &step, std::span<const std::uint8_t> labels) {
                const auto expected = oracle(costs, count, edges, allowed, {}, previous, step.alpha);
                const auto actual = evaluate(costs, count, edges, labels);
                require(std::abs(actual - expected) < 1e-8,
                        "Alpha binary subproblem differs from independent exhaustive moves");
                require(std::abs(actual - step.energy) < 1e-8 &&
                            actual <= evaluate(costs, count, edges, previous) + 1e-8,
                        "Expansion energy increased or its trace is false");
                previous.assign(labels.begin(), labels.end());
            });
        const auto optimum = oracle(costs, count, edges, allowed);
        require(result.constraints_satisfied && result.converged && result.labels == previous,
                "Finite small Potts instance did not reach expansion stationarity");
        require(result.energy <= (count == 2 ? optimum : 2 * optimum) + 1e-8,
                "Seam violates binary optimum or stationary metric-Potts approximation bound");
    }
}
void exact_groups() {
    const std::vector<double> costs{0, 5, 10, 6, 0, 10, 5, 5, 0};
    const std::vector<SeamEdge> edges{{0, 1, 2}, {1, 2, 1}};
    const std::vector<std::uint16_t> allowed{7, 7, 4};
    const std::vector<std::uint32_t> groups{91, 91, 0};
    const auto fit = minimum_multilabel_cut(costs, 3, edges, allowed, groups, {}, 8);
    require(fit.constraints_satisfied && fit.converged && fit.labels[0] == fit.labels[1] &&
                fit.labels[2] == 2,
            "Exact multi-source must-link or source availability failed");
    require(std::abs(fit.energy - oracle(costs, 3, edges, allowed, groups)) < 1e-8,
            "Contracted group energy differs from exhaustive original-node objective");
    const std::vector<std::uint16_t> impossible{1, 2, 4};
    const auto refused = minimum_multilabel_cut(costs, 3, edges, impossible, groups);
    require(!refused.constraints_satisfied && refused.labels.empty() &&
                refused.status == "no_source_covers_exact_group",
            "Infeasible seam group was approximated by a finite penalty");
}
void budget() {
    const std::vector<double> costs{0, 2, 3, 2, 0, 3};
    const std::vector<SeamEdge> edges{{0, 1, 5}};
    const std::vector<std::uint8_t> initial{0, 1};
    const auto fit = minimum_multilabel_cut(costs, 3, edges, {}, {}, initial, 1);
    require(fit.constraints_satisfied && !fit.converged && fit.status == "alpha_expansion_round_budget" &&
                fit.energy < fit.initial_energy,
            "Round exhaustion was reported as proven convergence");
}
void fifteen() {
    std::vector<double> costs(15 * 1024, 1);
    std::vector<std::uint16_t> allowed(1024, 0x7fff);
    for (std::size_t i = 0; i < 1024; ++i)
        costs[15 * i + 14] = 0;
    const auto result = minimum_multilabel_cut(costs, 15, {}, allowed);
    require(result.converged && result.constraints_satisfied && result.energy == 0 &&
                result.labels.size() == 1024 &&
                std::all_of(result.labels.begin(), result.labels.end(), [](auto l) { return l == 14; }),
            "Fifteen-source seam capacity failed");
}
void deep_fan() {
    constexpr std::size_t depth = 40'000, branches = 40'000, n = depth + branches;
    std::vector<double> a(n), b(n);
    b[0] = branches + 1;
    std::vector<SeamEdge> edges;
    edges.reserve(n - 1);
    for (std::size_t i = 1; i < depth; ++i)
        edges.push_back({i - 1, i, double(branches + 1)});
    for (std::size_t i = depth; i < n; ++i) {
        edges.push_back({depth - 1, i, 2});
        a[i] = 1;
    }
    const auto result = minimum_binary_cut(a, b, edges);
    require(
        result.constraints_satisfied && result.flow == branches && result.energy == branches &&
            std::all_of(result.labels.begin(), result.labels.end(), [](auto value) { return value == 1; }),
        "Iterative blocking flow failed the exact deep shared-prefix/fan-out minimum cut");
}
void hard_preflight() {
    constexpr std::size_t n = 80'000;
    std::vector<double> a(n), b(n);
    std::vector<std::uint8_t> allowed(n, 3);
    allowed.front() = 1;
    allowed.back() = 2;
    const std::vector<std::uint32_t> groups(n);
    std::vector<DirectedSeamEdge> edges;
    for (std::size_t i = 1; i < n; ++i)
        edges.push_back({i - 1, i, 0, 0, false, true});
    const auto failed = grouped_directed_binary_cut(a, b, edges, groups, allowed);
    require(
        !failed.constraints_satisfied && failed.hard_preflight_infeasible && failed.labels.size() == n &&
            failed.labels.front() == 1 && failed.labels.back() == 2,
        "Long exact implication contradiction reached max-flow or lost its complete source-domain witness");
    allowed.back() = 3;
    const auto good = grouped_directed_binary_cut(a, b, edges, groups, allowed);
    require(good.constraints_satisfied && !good.hard_preflight_infeasible && good.energy == 0 &&
                std::all_of(good.labels.begin(), good.labels.end(), [](auto l) { return l == 1; }),
            "Logical propagation removed a valid solution or changed the finite objective");
}
void invalid() {
    const std::vector<double> costs(6);
    rejects([&] { minimum_multilabel_cut(costs, 1, {}); });
    rejects([&] { minimum_multilabel_cut(costs, 16, {}); });
    rejects([&] { minimum_multilabel_cut(costs, 3, {}, std::vector<std::uint16_t>{8, 1}); });
    rejects([&] { minimum_multilabel_cut(costs, 3, std::vector<SeamEdge>{{0, 2, 1}}); });
    rejects([&] { minimum_multilabel_cut(costs, 3, std::vector<SeamEdge>{{0, 1, -1}}); });
    auto bad = costs;
    bad[0] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { minimum_multilabel_cut(bad, 3, {}); });
    rejects([&] { minimum_multilabel_cut(costs, 3, {}, {}, {}, std::vector<std::uint8_t>{0, 3}); });
    const auto empty = minimum_multilabel_cut({}, 3, {});
    require(empty.converged && empty.constraints_satisfied && empty.labels.empty(),
            "Empty objective mishandled");
    constexpr auto count=maximum_spherical_sources;
    constexpr auto last=count-1;
    static_assert(last>64);
    std::vector<double> wide_costs(2*count);
    wide_costs[count+last]=2;
    const std::array wide_domains{SphericalSourceMask{}.set(last),SphericalSourceMask{}.set(last).set(0)};
    const std::array wide_edges{SeamEdge{0,1,5}};
    const auto wide=minimum_multilabel_spherical_cut(wide_costs,count,wide_edges,wide_domains,4);
    require(wide.constraints_satisfied && wide.converged && wide.labels==std::vector<std::uint8_t>{last,last} &&
                wide.energy==2.,"A high source label disappeared from the spherical seam domain");
    rejects([&] {
        minimum_multilabel_spherical_cut(std::span(wide_costs).first(2*72),72,wide_edges,wide_domains,4);
    });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply a multilabel seam test group");
        const std::string_view name(argv[1]);
        if (name == "binary_oracle")
            random_oracle(2);
        else if (name == "potts_oracle")
            random_oracle(3);
        else if (name == "groups")
            exact_groups();
        else if (name == "budget")
            budget();
        else if (name == "fifteen")
            fifteen();
        else if (name == "deep_fan")
            deep_fan();
        else if (name == "hard_preflight")
            hard_preflight();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown multilabel seam test");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
