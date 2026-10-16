#pragma once

#include "panorama/image.hpp"
#include <filesystem>

namespace panorama {

struct SobelResult;

// PNG/JPEG RGB8 only; transparent, HDR and 16-bit inputs are rejected explicitly.
[[nodiscard]] RgbImage read_rgb8(const std::filesystem::path& path,
                               std::size_t max_pixels = 32'000'000);
void write_rgb_png(const std::filesystem::path& path, const RgbImage& image);
void write_pfm(const std::filesystem::path& path, const FloatImage& image);
[[nodiscard]] RgbImage display_luminance(const FloatImage& image);
[[nodiscard]] RgbImage display_unsigned(const FloatImage& image, double maximum);
[[nodiscard]] RgbImage display_signed(const FloatImage& image, double absolute_maximum);
[[nodiscard]] RgbImage display_direction(const SobelResult& gradient, double magnitude_maximum);

}  // namespace panorama
