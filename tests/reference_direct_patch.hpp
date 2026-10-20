#pragma once
#include <array>
#include <cstddef>
#include <span>
namespace reference {
struct DirectPatchOracle {
    std::array<double, 81> residuals;
    std::array<std::array<double, 8>, 81> jacobian;
};
// Independent sampling, normalization and central differences; no panorama
// headers, production projection/interpolation/normalization/Jacobian calls.
DirectPatchOracle direct_patch_oracle(std::size_t width, std::size_t height, std::span<const float> pixels,
                                      const std::array<float, 81> &source,
                                      const std::array<std::array<double, 2>, 81> &locations,
                                      const std::array<double, 9> &mapping,
                                      const std::array<std::array<double, 9>, 8> &derivatives);
} // namespace reference
