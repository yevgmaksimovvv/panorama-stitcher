#pragma once
#include "panorama/geometry.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace panorama::response {
struct NativeResponseExtent {
    std::size_t width = 0, height = 0;
};
struct ResponseFootprint {
    std::size_t first = 0, second = 0;
    Homography target_to_first = identity_homography;
    Point2d target{};
    std::uint8_t eligible_channels = 0;
    bool validation = false;
};
struct ResponseHoldout {
    // Indexed like footprints. Validation rows have zero allowed-training bits.
    std::vector<std::uint8_t> training_channels;
    std::array<std::size_t, 3> removed_training{}, protected_native_pixels{};
};
// Protect every bilinear native tap of every validation window, across ALL
// edges sharing a frame. No alternative edge may train on that channel/pixel.
ResponseHoldout protect_response_holdout(std::span<const NativeResponseExtent> frames,
                                         std::span<const ResponseFootprint> footprints, std::size_t radius = 3);
} // namespace panorama::response
