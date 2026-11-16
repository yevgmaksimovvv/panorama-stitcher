#include "panorama/convex_handoff.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
void declared_group_budget() {
    std::vector<ConvexHandoffNode> nodes(300, {{0, 0, 0}, {1, 1, 1}});
    std::vector<ConvexHandoffLink> links;
    for (std::size_t i = 0; i + 1 < nodes.size(); ++i)
        for (unsigned copy = 0; copy < 2; ++copy)
            links.push_back({i, i + 1, {{}, {.001, .001, .001}}});
    links.push_back({0, {}, {{.2f, .2f, .2f}, {}}});
    links.push_back({nodes.size() - 1, {}, {{.8f, .8f, .8f}, {}}});
    bool refused = false;
    try {
        (void)find_convex_handoff_group(nodes, links);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    require(refused, "Default group work budget was silently exceeded");
    const auto actual = find_convex_handoff_group(nodes, links, .06, 1024);
    require(actual.feasible && actual.nodes.size() == nodes.size(),
            "An explicit larger group budget still hit the hidden 128-node ceiling");
    for (const auto &edge : links)
        for (unsigned c = 0; c < 3; ++c) {
            const auto right = edge.second ? actual.nodes[*edge.second].rgb[c] : edge.evidence.neighbour[c];
            require(std::abs(double(actual.nodes[edge.first].rgb[c]) - right) -
                            edge.evidence.native_contrast[c] <=
                        .06,
                    "Large group passed without checking the unchanged actual-float seam gate");
        }
    links.back().evidence.neighbour = {2, 2, 2};
    const auto bad = find_convex_handoff_group(nodes, links, .06, 1024);
    require(!bad.feasible && std::find(bad.conflicting_links.begin(), bad.conflicting_links.end(),
                                       links.size() - 1) != bad.conflicting_links.end(),
            "Contradiction provenance beyond link 512 was lost or accepted");
    std::cout << "Declared work budget: 300 coupled pixels / 600 links, all float gates checked, high-index "
                 "contradiction retained\n";
}
void coupled_oracle() {
    std::size_t witnesses = 0, accepted = 0, rejected = 0;
    for (unsigned trial = 0; trial < 240; ++trial) {
        std::array<ConvexHandoffNode, 2> nodes;
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned c = 0; c < 3; ++c) {
                nodes[i].first[c] = float((trial * (11 + c) + i * 17 + c * 7) % 21) / 20;
                nodes[i].second[c] = float((trial * (7 + c) + i * 23 + c * 3 + 9) % 21) / 20;
            }
        std::array<ConvexHandoffLink, 3> links{{{0, {}, {}}, {1, {}, {}}, {0, 1, {}}}};
        const double planted[2]{double((trial * 13) % 17 + 2) / 20, double((trial * 7) % 17 + 2) / 20};
        for (unsigned c = 0; c < 3; ++c) {
            for (unsigned i = 0; i < 2; ++i) {
                const auto value = (1 - planted[i]) * nodes[i].first[c] + planted[i] * nodes[i].second[c];
                links[i].evidence.neighbour[c] = float(trial % 3 == 0 ? 1 - value : value);
                links[i].evidence.native_contrast[c] = .01 * ((trial + c + i) % 3);
            }
            const auto a = (1 - planted[0]) * nodes[0].first[c] + planted[0] * nodes[0].second[c];
            const auto b = (1 - planted[1]) * nodes[1].first[c] + planted[1] * nodes[1].second[c];
            links[2].evidence.native_contrast[c] = trial % 2 ? std::abs(a - b) : 0;
        }
        // Independent finite grid in source weights; no production intervals,
        // residuals or proposed RGB are used to establish a strict witness.
        bool witness = false;
        for (unsigned a = 1; a < 80 && !witness; ++a)
            for (unsigned b = 1; b < 80 && !witness; ++b) {
                const double t[2]{a / 80., b / 80.};
                double rgb[2][3]{};
                for (unsigned i = 0; i < 2; ++i)
                    for (unsigned c = 0; c < 3; ++c)
                        rgb[i][c] = (1 - t[i]) * nodes[i].first[c] + t[i] * nodes[i].second[c];
                bool good = true;
                for (const auto &link : links)
                    for (unsigned c = 0; c < 3; ++c) {
                        const auto neighbour =
                            link.second ? rgb[*link.second][c] : link.evidence.neighbour[c];
                        good &= std::abs(rgb[link.first][c] - neighbour) - link.evidence.native_contrast[c] <
                                .059;
                    }
                witness = good;
            }
        const auto result = find_convex_handoff_group(nodes, links);
        witnesses += witness;
        accepted += result.feasible;
        rejected += !result.feasible;
        if (witness && !result.feasible) {
            std::cerr << "missed coupled fixture " << trial << " status " << result.status << " passes "
                      << result.iterations << " excess " << result.maximum_excess << '\n';
            for (unsigned i = 0; i < 2; ++i) {
                std::cerr << "node " << i;
                for (auto x : nodes[i].first)
                    std::cerr << ' ' << x;
                for (auto x : nodes[i].second)
                    std::cerr << ' ' << x;
                if (result.nodes.size() > i)
                    std::cerr << " interval " << result.nodes[i].lower << ' ' << result.nodes[i].upper;
                std::cerr << '\n';
            }
        }
        require(!witness || result.feasible,
                "Coupled solver missed an independently enumerated strict witness");
        if (result.feasible) {
            for (unsigned i = 0; i < 2; ++i) {
                require(result.nodes[i].weights[0] > 0 && result.nodes[i].weights[1] > 0,
                        "Coupled solver accepted a zero/negative source contribution");
                for (unsigned c = 0; c < 3; ++c)
                    require(result.nodes[i].rgb[c] ==
                                float(double(result.nodes[i].weights[0]) * nodes[i].first[c] +
                                      double(result.nodes[i].weights[1]) * nodes[i].second[c]),
                            "Coupled solver changed the immutable source RGB equation");
            }
            for (const auto &link : links)
                for (unsigned c = 0; c < 3; ++c) {
                    const auto neighbour =
                        link.second ? result.nodes[*link.second].rgb[c] : link.evidence.neighbour[c];
                    require(std::abs(double(result.nodes[link.first].rgb[c]) - neighbour) -
                                    link.evidence.native_contrast[c] <=
                                .06,
                            "Independent coupled edge oracle refuted an accepted float result");
                }
        }
    }
    require(witnesses > 40 && accepted > 40 && rejected > 40, "Coupled oracle fixtures became vacuous");
    std::cout << "coupled independent grid: " << witnesses << " strict witnesses, " << accepted
              << " accepted, " << rejected << " refused\n";
    const std::array<ConvexHandoffNode, 3> cycle_nodes{
        {{{0, 0, 0}, {1, 1, 1}}, {{0, 0, 0}, {1, 1, 1}}, {{0, 0, 0}, {1, 1, 1}}}};
    std::array<ConvexHandoffLink, 5> cycle_links{
        {{0, 1, {}}, {1, 2, {}}, {2, 0, {}}, {0, {}, {{.2f, .2f, .2f}, {}}}, {2, {}, {{.8f, .8f, .8f}, {}}}}};
    require(!find_convex_handoff_group(cycle_nodes, cycle_links).feasible,
            "Cyclic coupling accepted incompatible fixed boundaries");
    cycle_links[4].evidence.neighbour = {.25f, .25f, .25f};
    require(find_convex_handoff_group(cycle_nodes, cycle_links).feasible,
            "Feasible cyclic handoff was lost by propagation");
    const auto invalid = [&](auto nodes, auto links, double threshold = .06) {
        bool threw = false;
        try {
            (void)find_convex_handoff_group(nodes, links, threshold);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, "Malformed coupled evidence did not fail closed");
    };
    auto bad_links = cycle_links;
    bad_links[0].second = 0;
    invalid(cycle_nodes, bad_links);
    bad_links = cycle_links;
    bad_links[0].first = 3;
    invalid(cycle_nodes, bad_links);
    bad_links = cycle_links;
    bad_links[0].evidence.native_contrast[1] = -1;
    invalid(cycle_nodes, bad_links);
    auto bad_nodes = cycle_nodes;
    bad_nodes[2].second[0] = std::numeric_limits<float>::quiet_NaN();
    invalid(bad_nodes, cycle_links);
    invalid(cycle_nodes, cycle_links, 0);
}
void controls() {
    const std::array<ConvexHandoffNode, 2> coupled_nodes{{{{0, 0, 0}, {1, 1, 1}}, {{0, 0, 0}, {1, 1, 1}}}};
    std::array<ConvexHandoffLink, 3> coupled_links{{{0, {}, {{.45f, .45f, .45f}, {0, 0, 0}}},
                                                    {1, {}, {{.55f, .55f, .55f}, {0, 0, 0}}},
                                                    {0, 1, {{}, {0, 0, 0}}}}};
    const std::array<ConvexHandoffEdge, 2> stuck0{{coupled_links[0].evidence, {{1, 1, 1}, {0, 0, 0}}}},
        stuck1{{coupled_links[1].evidence, {{0, 0, 0}, {0, 0, 0}}}};
    require(!find_convex_handoff(coupled_nodes[0].first, coupled_nodes[0].second, stuck0).feasible &&
                !find_convex_handoff(coupled_nodes[1].first, coupled_nodes[1].second, stuck1).feasible,
            "Coupled control accidentally permits either isolated pixel update");
    const auto coupled = find_convex_handoff_group(coupled_nodes, coupled_links);
    require(coupled.feasible && coupled.nodes.size() == 2 && coupled.maximum_excess <= .06,
            "Joint original-RGB handoff was missed by the coupled interval solver");
    for (const auto &link : coupled_links)
        for (unsigned c = 0; c < 3; ++c) {
            const auto other = link.second ? coupled.nodes[*link.second].rgb[c] : link.evidence.neighbour[c];
            require(std::abs(double(coupled.nodes[link.first].rgb[c]) - other) -
                            link.evidence.native_contrast[c] <=
                        .06,
                    "Independent edge check refuted the accepted coupled float colours");
        }
    coupled_links[0].evidence.neighbour = {0, 0, 0};
    coupled_links[1].evidence.neighbour = {1, 1, 1};
    require(!find_convex_handoff_group(coupled_nodes, coupled_links).feasible,
            "Coupled propagation accepted an impossible fixed-boundary seam");
    auto reversed_nodes = coupled_nodes;
    reversed_nodes[1] = {{1, 1, 1}, {0, 0, 0}};
    coupled_links[0].evidence.neighbour = {.45f, .45f, .45f};
    coupled_links[1].evidence.neighbour = {.55f, .55f, .55f};
    require(find_convex_handoff_group(reversed_nodes, coupled_links).feasible,
            "Negative RGB coefficient broke the coupled source-weight constraints");
    std::cout << "coupled handoff recovered two individually infeasible updates in " << coupled.iterations
              << " passes\n";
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
        coupled_oracle();
        declared_group_budget();
        controls();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
