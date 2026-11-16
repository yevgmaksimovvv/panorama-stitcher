#pragma once
#include <array>
#include <optional>
#include <span>
#include <string_view>
#include <vector>
namespace panorama {
struct ConvexHandoffEdge {
    std::array<float, 3> neighbour{};
    std::array<double, 3> native_contrast{};
};
struct ConvexHandoff {
    bool feasible = false;
    std::array<float, 2> weights{};
    std::array<float, 3> rgb{};
    double maximum_excess = -1, lower = 0, upper = 1;
};
// Intersect every channel/edge linear inequality in ONE common RGB weight.
// Then audit actual float RGB, with the identical strict excess threshold.
// Inputs must be genuinely observed source RGB and immutable native contrast.
ConvexHandoff find_convex_handoff(std::array<float, 3> first, std::array<float, 3> second,
                                  std::span<const ConvexHandoffEdge> edges, double threshold = .06);
// Local proposal over ALL observed neighbour options. Global hard constraints
// and actual-output audit MUST still pass before this can be accepted.
ConvexHandoff propose_convex_handoff_options(std::array<float, 3> first, std::array<float, 3> second,
                                             std::span<const std::vector<ConvexHandoffEdge>> neighbours,
                                             double threshold = .06,
                                             std::span<const std::array<float, 3>> already_tried = {});
struct ConvexHandoffNode {
    std::array<float, 3> first{}, second{};
};
struct ConvexHandoffLink {
    std::size_t first = 0;
    std::optional<std::size_t> second; // Empty: immutable acquired boundary RGB.
    ConvexHandoffEdge evidence;
};
struct ConvexHandoffGroup {
    bool feasible = false;
    std::string_view status = "not_processed";
    std::size_t iterations = 0;
    std::vector<ConvexHandoff> nodes;
    std::vector<std::size_t> conflicting_links; // Bound provenance, not a guessed spatial neighbourhood.
    double maximum_excess = -1;
};
// Each channel/edge is linear in at most TWO source weights. Bounds
// propagation retains the whole feasible interval at every node; at a fixed
// point its box midpoint satisfies every such inequality in exact arithmetic.
// Actual float RGB is independently checked against every original link.
// No unknown contrast, endpoint-only weight, or numerical slack is accepted.
// maximum_nodes (1..1024) is a work/allocation budget; it never changes the gate.
ConvexHandoffGroup find_convex_handoff_group(std::span<const ConvexHandoffNode> nodes,
                                             std::span<const ConvexHandoffLink> links, double threshold = .06,
                                             std::size_t maximum_nodes = 128);
} // namespace panorama
