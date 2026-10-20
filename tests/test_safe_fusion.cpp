#include "panorama/safe_fusion.hpp"
#include <array>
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
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "Invalid fusion input accepted");
}
void oracle() {
    std::mt19937 rng(381301);
    constexpr std::size_t n = 5, k = 3;
    const std::vector<SeamEdge> topology{{0, 1, .7}, {1, 2, 1.2}, {2, 3, .5}, {3, 4, 2.1}, {0, 4, .3}};
    for (std::size_t trial = 0; trial < 360; ++trial) {
        auto edges = topology;
        for (auto &e : edges)
            e.weight = double(rng() % 30) / 11;
        std::vector<double> unary(n * k);
        for (auto &u : unary)
            u = double(rng() % 60) / 13;
        std::vector<std::uint16_t> domains(n);
        std::vector<std::uint8_t> previous(n);
        for (std::size_t p = 0; p < n; ++p) {
            domains[p] = std::uint16_t(1 + rng() % 7);
            previous[p] = 255;
            if (rng() % 3)
                for (std::size_t l = 0; l < k; ++l)
                    if (domains[p] & (1U << l)) {
                        previous[p] = std::uint8_t(l);
                        break;
                    }
        }
        std::vector<std::array<std::uint8_t, 9>> transitions(edges.size());
        for (std::size_t e = 0; e < edges.size(); ++e)
            for (std::size_t a = 0; a < k; ++a)
                for (std::size_t b = 0; b < k; ++b)
                    transitions[e][a * k + b] = a == b || rng() % 3;
        for (std::size_t e = 0; e < edges.size(); ++e) {
            const auto &a = previous[edges[e].a];
            const auto &b = previous[edges[e].b];
            if (a != 255 && b != 255)
                transitions[e][a * k + b] = 1;
        }
        const auto safe = [&](std::size_t e, std::uint8_t a, std::uint8_t b) { return transitions[e][a * k + b] != 0; };
        const auto source = std::size_t(rng() % k);
        double best = std::numeric_limits<double>::infinity();
        for (unsigned bits = 0; bits < (1U << n); ++bits) {
            std::array<std::uint8_t, n> candidate{};
            bool ok = true;
            double energy = 0;
            for (std::size_t p = 0; p < n; ++p) {
                candidate[p] = (bits & (1U << p)) ? std::uint8_t(source) : previous[p];
                const bool active = previous[p] != 255 || (domains[p] & (1U << source));
                if (!active) {
                    candidate[p] = 255;
                    continue;
                }
                if (candidate[p] == 255 || !(domains[p] & (1U << candidate[p]))) {
                    ok = false;
                    break;
                }
                energy += unary[p * k + candidate[p]];
            }
            if (!ok)
                continue;
            for (std::size_t e = 0; e < edges.size(); ++e) {
                const auto a = candidate[edges[e].a], b = candidate[edges[e].b];
                if (a == 255 || b == 255 || a == b)
                    continue;
                if (!safe(e, a, b)) {
                    ok = false;
                    break;
                }
                energy += edges[e].weight;
            }
            if (ok)
                best = std::min(best, energy);
        }
        const auto fit = fuse_safe_source(unary, k, edges, domains, previous, source, safe);
        require(fit.feasible == std::isfinite(best), "Directed fusion feasibility differs from exhaustive oracle");
        if (fit.feasible)
            require(std::abs(fit.energy - best) < 1e-8, "Directed fusion is not the exact binary constrained minimum");
    }
}
void frontier() {
    const std::vector<double> unary{0, 3, 0, 3, 0, 3, 0, 3};
    const std::vector<SeamEdge> edges{{0, 1, 1}, {1, 2, 1}, {2, 3, 1}};
    const std::vector<std::uint16_t> domains{1, 3, 3, 2};
    const std::vector<std::uint8_t> previous{0, 0, 255, 255};
    const auto fit = fuse_safe_source(unary, 2, edges, domains, previous, 1, [](auto e, auto, auto) { return e == 1; });
    require(fit.feasible && fit.labels == std::vector<std::uint8_t>({0, 0, 1, 1}),
            "Forced frontier was dropped or unsafe transition used");
}
void infeasible() {
    const std::vector<double> unary(4);
    const std::vector<SeamEdge> edges{{0, 1, 1}};
    const std::vector<std::uint16_t> domains{1, 2};
    const std::vector<std::uint8_t> previous{0, 255};
    const auto r = fuse_safe_source(unary, 2, edges, domains, previous, 1, [](auto, auto, auto) { return false; });
    require(!r.feasible && !r.blocked_nodes.empty(), "Unavoidable forbidden seam was softened into a finite penalty");
}
void invalid() {
    const std::vector<double> unary(4);
    const std::vector<SeamEdge> edges{{0, 1, 1}};
    const std::vector<std::uint16_t> domains{3, 3};
    const std::vector<std::uint8_t> previous{0, 1};
    rejects([&] { fuse_safe_source(unary, 2, edges, domains, previous, 1, [](auto, auto, auto) { return false; }); });
    rejects([&] { fuse_safe_source(unary, 2, edges, domains, previous, 2, [](auto, auto, auto) { return true; }); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply a safe fusion test group");
        const std::string_view name(argv[1]);
        if (name == "oracle")
            oracle();
        else if (name == "frontier")
            frontier();
        else if (name == "infeasible")
            infeasible();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown group");
        std::cout << "PASS " << name << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
