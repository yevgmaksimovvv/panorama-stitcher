#pragma once
#include "panorama/detail/direct_patch.hpp"
namespace panorama::detail {
struct GradientPlanes {
    FloatImage x, y;
};
std::optional<std::array<Point2d, 81>>
sample_direct_source_gradients(const GradientPlanes &source,
                               const std::array<Point2d, 81> &normalized_locations);
// RMS angular disagreement of augmented gradients (gx,gy,noise). The 3-D
// cross product penalizes moving a textured source into a flat target too.
// Target gradients are pulled into SOURCE pixel axes using J_H^T. Analytic
// derivatives include BOTH bilinear gradient sampling and the warp Jacobian.
DirectPatchLinearization
linearize_gradient_direct_patch(const FloatImage &target, const GradientPlanes &target_gradients,
                                const std::array<Point2d, 81> &source_gradients,
                                const std::array<Point2d, 81> &source_normalized,
                                std::array<std::size_t, 2> source_dimensions, const Homography &mapping,
                                const std::array<Homography, 8> &derivatives, bool need_jacobian = true,
                                double noise = .005, std::size_t maximum_target_pixels = 8'000'000);
} // namespace panorama::detail
