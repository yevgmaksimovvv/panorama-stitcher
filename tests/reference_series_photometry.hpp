#pragma once
#include <array>
#include <cstddef>
#include <span>
#include <vector>
namespace reference {
struct ColourEdge {
    std::size_t source = 0, target = 0;
    std::array<double, 3> gain{}, bias{};
};
struct ColourMap {
    std::array<double, 3> gain{}, bias{};
};
// Independent reorthogonalized long-double QR, not the production Cholesky.
std::vector<ColourMap> joint_colour_oracle(std::size_t frames, std::size_t anchor, std::size_t reference,
                                           std::span<const ColourEdge> edges);
} // namespace reference
