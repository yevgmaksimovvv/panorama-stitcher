#pragma once
#include <array>
#include <span>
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
} // namespace panorama
