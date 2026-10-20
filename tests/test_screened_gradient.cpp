#include "panorama/screened_gradient.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool bad = false;
    try {
        f();
    } catch (const std::exception &) {
        bad = true;
    }
    require(bad, "Invalid gradient problem accepted");
}
void zero() {
    std::vector<std::uint8_t> observed(31 * 17, 1), fixed(observed.size());
    const auto r = solve_screened_gradient(31, 17, observed, fixed, {});
    require(r.converged && r.iterations == 0 && r.levels == 1 &&
                r.workspace_bytes >= 4 * observed.size() * sizeof(double) &&
                std::all_of(r.offset.begin(), r.offset.end(), [](auto x) { return x == 0; }),
            "Zero forcing changed pristine native RGB");
}
void step() {
    const std::size_t w = 129, h = 33;
    std::vector<std::uint8_t> observed(w * h, 1), fixed(w * h);
    std::vector<GradientOffsetEdge> edges;
    for (std::size_t y = 0; y < h; ++y)
        edges.push_back({y * w + 63, y * w + 64, -.04});
    ScreenedGradientConfig config;
    config.screening = 1. / 256.;
    const auto r = solve_screened_gradient(w, h, observed, fixed, edges, config);
    require(r.converged && r.maximum_residual <= config.maximum_residual && r.iterations < 128,
            "Step multigrid/PCG did not converge");
    const auto y = h / 2;
    const auto raw_jump = .04;
    const auto jump = raw_jump + r.offset[y * w + 64] - r.offset[y * w + 63];
    require(std::abs(jump) < .003 && r.offset[y * w + 63] > .015 && r.offset[y * w + 64] < -.015,
            "Gradient solver did not remove a tonal step");
    require(std::abs(r.offset[y * w + 20]) < std::abs(r.offset[y * w + 60]),
            "Screening did not localise the tonal correction");
}
void reference() {
    const std::size_t w = 65, h = 17;
    std::vector<std::uint8_t> observed(w * h, 1), fixed(w * h);
    std::vector<GradientOffsetEdge> edges;
    for (std::size_t y = 0; y < h; ++y) {
        for (std::size_t x = 0; x < 32; ++x)
            fixed[y * w + x] = 1;
        edges.push_back({y * w + 31, y * w + 32, -.025});
    }
    const auto r = solve_screened_gradient(w, h, observed, fixed, edges);
    require(r.converged, "Reference-anchored tone solve failed");
    for (std::size_t p = 0; p < w * h; ++p)
        if (fixed[p])
            require(r.offset[p] == 0, "Reference source changed");
    require(std::abs(.025 + r.offset[8 * w + 32]) < 1e-4,
            "Anchored source did not correct the other side of a seam");
}
void oracle() {
    const std::size_t w = 23, h = 19, area = w * h;
    std::vector<std::uint8_t> observed(area, 1), fixed(area);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto p = y * w + x;
            observed[p] = !(x > 8 && x < 12 && y > 6 && y < 10);
            fixed[p] = observed[p] && (x == 0 || y == 0 || x + 1 == w || y + 1 == h);
        }
    ScreenedGradientConfig c;
    c.screening = .125;
    std::vector<GradientOffsetEdge> forces;
    // Dense independent Gaussian elimination on a SMALL holed graph, arbitrary
    // edge forces. This oracle shares neither multigrid nor PCG implementation.
    for (std::size_t p = 0; p < area; ++p)
        if (observed[p] && p % w + 1 < w && observed[p + 1])
            forces.push_back({p, p + 1, .001 * std::sin(double(p))});
    const auto r = solve_screened_gradient(w, h, observed, fixed, forces, c);
    require(r.converged, "Holed graph failed fine-grid convergence");
    std::vector<int> index(area, -1);
    std::size_t n = 0;
    for (std::size_t p = 0; p < area; ++p)
        if (observed[p] && !fixed[p])
            index[p] = int(n++);
    std::vector<long double> a(n * (n + 1));
    for (std::size_t p = 0; p < area; ++p)
        if (index[p] >= 0) {
            const auto i = std::size_t(index[p]);
            a[i * (n + 1) + i] = c.screening;
            for (auto q : {p % w ? p - 1 : area, p % w + 1 < w ? p + 1 : area, p >= w ? p - w : area,
                           p + w < area ? p + w : area})
                if (q != area && observed[q]) {
                    a[i * (n + 1) + i] += 1;
                    if (index[q] >= 0)
                        a[i * (n + 1) + std::size_t(index[q])] -= 1;
                }
        }
    for (const auto &edge : forces) {
        if (index[edge.first] >= 0)
            a[std::size_t(index[edge.first]) * (n + 1) + n] -= edge.delta;
        if (index[edge.second] >= 0)
            a[std::size_t(index[edge.second]) * (n + 1) + n] += edge.delta;
    }
    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t i = k + 1; i < n; ++i) {
            const auto f = a[i * (n + 1) + k] / a[k * (n + 1) + k];
            for (std::size_t j = k; j <= n; ++j)
                a[i * (n + 1) + j] -= f * a[k * (n + 1) + j];
        }
    }
    std::vector<long double> gold(n);
    for (std::size_t i = n; i-- > 0;) {
        auto value = a[i * (n + 1) + n];
        for (std::size_t j = i + 1; j < n; ++j)
            value -= a[i * (n + 1) + j] * gold[j];
        gold[i] = value / a[i * (n + 1) + i];
    }
    for (std::size_t p = 0; p < area; ++p)
        require(index[p] >= 0 ? std::abs(r.offset[p] - gold[std::size_t(index[p])]) < 1e-6L
                              : r.offset[p] == 0,
                "Screened gradient disagrees with independent dense oracle or filled a hole");
}
void invalid() {
    std::vector<std::uint8_t> observed(64, 1), fixed(64);
    const std::vector<GradientOffsetEdge> invalid_edge{{0, 0, 0}};
    rejects([&] { (void)solve_screened_gradient(8, 8, observed, fixed, invalid_edge); });
    std::vector<GradientOffsetEdge> edges{{0, 1, .02}, {0, 1, .03}};
    rejects([&] { (void)solve_screened_gradient(8, 8, observed, fixed, edges); });
    edges = {{7, 8, .02}};
    rejects([&] { (void)solve_screened_gradient(8, 8, observed, fixed, edges); });
    edges = {{0, 1, .02}};
    observed[0] = 0;
    rejects([&] { (void)solve_screened_gradient(8, 8, observed, fixed, edges); });
    fixed[0] = 1;
    rejects([&] { (void)solve_screened_gradient(8, 8, observed, fixed, {}); });
}
void budget() {
    std::vector<std::uint8_t> observed(97 * 65, 1), fixed(observed.size());
    std::vector<GradientOffsetEdge> edges{{48, 49, -.04}};
    ScreenedGradientConfig c;
    c.maximum_iterations = 1;
    const auto r = solve_screened_gradient(97, 65, observed, fixed, edges, c);
    require(!r.converged && r.iterations == 1, "An unfinished solve was claimed converged");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected screened-gradient test");
        const std::string_view name(argv[1]);
        if (name == "zero")
            zero();
        else if (name == "step")
            step();
        else if (name == "reference")
            reference();
        else if (name == "oracle")
            oracle();
        else if (name == "invalid")
            invalid();
        else if (name == "budget")
            budget();
        else
            throw std::invalid_argument("Unknown gradient test");
        std::cout << "screened gradient " << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
