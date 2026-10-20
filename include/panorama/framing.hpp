#pragma once
#include "panorama/image.hpp"
#include <optional>

namespace panorama {
struct PixelRectangle {
    std::size_t x = 0, y = 0, width = 0, height = 0;
    bool operator==(const PixelRectangle &) const = default;
};
// Own O(width*height) monotone-stack search. Every selected pixel must be
// observed; image intensity (including true black) is irrelevant. Ties prefer
// larger width, then the topmost/leftmost location. This is PRESENTATION only:
// it does not repair registration or replace the full scientific canvas.
std::optional<PixelRectangle> maximum_observed_rectangle(std::size_t width, std::size_t height,
                                                         std::span<const std::uint8_t> observed);
// Exact RGB copy, no geometric resampling, stretching, synthesis or inpainting.
RgbImage crop_rgb(const RgbImage &image, const PixelRectangle &rectangle);
} // namespace panorama
