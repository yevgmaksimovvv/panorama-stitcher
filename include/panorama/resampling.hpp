#pragma once
#include "panorama/geometry.hpp"
#include "panorama/image.hpp"
namespace panorama {
inline constexpr std::size_t maximum_resampling_source_pixels = 64'000'000;

struct WorkingRgbImage {
    RgbImage image{0, 0, {}};
    std::size_t original_width = 0, original_height = 0;
    Homography original_to_working = identity_homography;
};
// Own exact pixel-box area integration in LINEAR RGB, one final RGB8 encode.
// Entire original support is retained; no cropping or source-file modification.
// Coordinate conversion includes half-pixel centres, not only a scale factor.
// Working pixels are for analysis, not a claim of original-resolution rendering.
WorkingRgbImage prepare_working_rgb(const RgbImage &original, std::size_t maximum_working_pixels = 1000000);
} // namespace panorama
