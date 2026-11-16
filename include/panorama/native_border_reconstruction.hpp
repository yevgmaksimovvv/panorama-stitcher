#pragma once
#include "panorama/image.hpp"
#include <array>
#include <span>
namespace panorama {
enum class NativeBorderReconstruction { constant_edge, monotone_linear };
struct NativeBorderRgbSample {
    std::array<double, 3> linear_rgb{};
    bool native_clipped = false;
};
// Same acquired domain [-.5,w-.5] x [-.5,h-.5]; NEVER outside the pixel cells.
// Interior uses the legacy bilinear arithmetic. At a half-cell border, extend
// the inward trend with minmod of the first two differences and a positivity
// bound over the FULL half-cell. Average XY/YX tensor orders for axis symmetry.
// Native sample centres are unchanged. No scene, pose, seam or quality limit
// selects a slope. Input lookup values represent normalized linear light.
NativeBorderRgbSample reconstruct_native_border(const RgbImage &image, double x, double y,
                                                std::span<const double, 256> linear_lookup,
                                                NativeBorderReconstruction reconstruction);
} // namespace panorama
