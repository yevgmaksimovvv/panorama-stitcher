#include "panorama/convex_handoff.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
void controls() {
    const std::array<float, 3> a{0, 0, 0}, b{.12f, .12f, .12f};
    std::array<ConvexHandoffEdge, 2> edges{{{a, {.01, .01, .01}}, {b, {.01, .01, .01}}}};
    const auto r = find_convex_handoff(a, b, edges);
    require(r.feasible && r.weights[0] > 0 && r.weights[1] > 0 && r.maximum_excess <= .06,
            "A safe convex handoff was rejected when neither binary label can satisfy both neighbours");
    for (std::size_t c = 0; c < 3; ++c) {
        require(std::abs(double(a[c]) - b[c]) - .01 > .06,
                "Positive fixture accidentally permits a pure source");
        require(r.rgb[c] == float(double(r.weights[0]) * a[c] + double(r.weights[1]) * b[c]),
                "Handoff RGB lost its original-source equation");
        for (const auto &edge : edges)
            require(std::abs(double(r.rgb[c]) - edge.neighbour[c]) - edge.native_contrast[c] <= .06,
                    "Independent float-output audit refuted an accepted convex handoff");
    }
    std::vector<std::vector<ConvexHandoffEdge>> alternatives{{{{.9f, .9f, .9f}, {0, 0, 0}}, {a, {0, 0, 0}}},
                                                             {{{.9f, .9f, .9f}, {0, 0, 0}}, {b, {0, 0, 0}}}};
    const auto conditional = propose_convex_handoff_options(a, b, alternatives);
    require(conditional.feasible,
            "A bad preliminary neighbour label concealed a valid observed source alternative");
    for (const auto &options : alternatives) {
        bool compatible = false;
        for (const auto &edge : options) {
            double error = 0;
            for (std::size_t c = 0; c < 3; ++c)
                error = std::max(error, std::abs(double(conditional.rgb[c]) - edge.neighbour[c]) -
                                            edge.native_contrast[c]);
            compatible |= error <= .06;
        }
        require(compatible, "Conditional mixture has no genuinely observed compatible neighbour");
    }
    const std::array<std::array<float, 3>, 1> tried{conditional.rgb};
    const auto another = propose_convex_handoff_options(a, b, alternatives, .06, tried);
    require(!another.feasible || another.rgb != conditional.rgb,
            "Proposal repeated a frozen failed float colour");
    edges[1].neighbour = {.8f, .8f, .8f};
    require(!find_convex_handoff(a, b, edges).feasible, "An infeasible mixture manufactured a passing seam");
    edges[1].neighbour = {.05f, .8f, .05f};
    edges[1].native_contrast = {1, 0, 1};
    require(!find_convex_handoff(a, b, edges).feasible,
            "A red/blue gradient excused an artificial green seam");
    // Exhaustive scalar oracle on 500 fixed rational fixtures. Production uses
    // interval intersection; the independent oracle enumerates 10001 weights.
    for (int trial = 0; trial < 500; ++trial) {
        const std::array<float, 3> x{.1f, .2f, .3f}, y{.9f, .6f, .4f};
        const float target = float((trial * 71) % 101) / 100;
        const std::array<ConvexHandoffEdge, 1> e{{{{target, target, target}, {.01, .02, .03}}}};
        const auto actual = find_convex_handoff(x, y, e);
        bool grid = false;
        for (int k = 0; k <= 10000; ++k) {
            const double t = double(k) / 10000;
            bool good = true;
            for (std::size_t c = 0; c < 3; ++c)
                good &= std::abs((1 - t) * x[c] + t * y[c] - target) <= e[0].native_contrast[c] + .059;
            grid |= good;
        }
        require(!grid || actual.feasible,
                "Scalar enumeration found a strict interior solution missed by interval intersection");
        if (actual.feasible)
            for (std::size_t c = 0; c < 3; ++c)
                require(std::abs(double(actual.rgb[c]) - target) - e[0].native_contrast[c] <= .06,
                        "Accepted convex output fails its unchanged numerical gate");
    }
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
