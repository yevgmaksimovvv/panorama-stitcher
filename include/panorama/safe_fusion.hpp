#pragma once
#include "panorama/seam.hpp"
#include <functional>

namespace panorama {
using SeamTransition = std::function<bool(std::size_t edge, std::uint8_t left, std::uint8_t right)>;
struct SafeFusion {
    bool feasible = false, changed = false;
    double energy = 0;
    std::vector<std::uint8_t> labels;
    std::vector<std::size_t> blocked_nodes; // Hard-constraint witness when infeasible; never usable as an atlas.
};
// Exact binary fusion between a previously feasible (possibly partial) atlas
// and one new source. 255 means not covered YET, never fabricated RGB. Unsafe
// directed label transitions are hard constraints, not large soft penalties.
// All existing covered nodes remain covered; new source coverage is inserted.
SafeFusion fuse_safe_source(std::span<const double> unary, std::size_t sources, std::span<const SeamEdge> edges,
                            std::span<const std::uint16_t> domains, std::span<const std::uint8_t> previous,
                            std::size_t source, const SeamTransition &safe);
} // namespace panorama
