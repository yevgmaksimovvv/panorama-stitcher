#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace panorama {
using BlendPrimary = std::function<std::array<float, 3>(std::size_t)>;
using BlendNativeContrast = std::function<std::optional<std::array<double, 3>>(std::size_t, std::size_t)>;
struct BlendGuardResult {
    std::size_t restored_pixels = 0, blocked_edges = 0;
    double maximum_excess = 0;
};
struct BlendGuardConfig {
    std::size_t maximum_pixels = 8'000'000;
    double numerical_slack = 1e-7;
};
// Immutable primary/native evidence; current RGB and active blend flags are
// modified in place. The PRIMARY field must already pass the same bound.
// Only unsafe blend pixels and their affected neighbours are restored; a bad
// edge cannot discard an unrelated safe blend elsewhere. No clipping occurs.
// Each blend can be restored once: O(pixels) work/queue, not an iterative full
// image erosion. A final complete native-edge audit is mandatory.
BlendGuardResult guard_blended_rgb(std::size_t width, std::size_t height,
                                   std::span<const std::uint8_t> observed,
                                   std::span<std::array<float, 3>> current, std::span<std::uint8_t> blended,
                                   const BlendPrimary &primary, const BlendNativeContrast &native_contrast,
                                   double threshold = .06);
BlendGuardResult guard_blended_rgb(std::size_t width, std::size_t height,
                                   std::span<const std::uint8_t> observed,
                                   std::span<std::array<float, 3>> current, std::span<std::uint8_t> blended,
                                   const BlendPrimary &primary, const BlendNativeContrast &native_contrast,
                                   double threshold, const BlendGuardConfig &config);
} // namespace panorama
