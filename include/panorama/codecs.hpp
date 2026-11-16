#pragma once

#include "panorama/image.hpp"
#include <array>
#include <filesystem>

namespace panorama {

struct SobelResult;

// PNG/JPEG RGB8 only; transparent, HDR and 16-bit inputs are rejected explicitly.
[[nodiscard]] RgbImage read_rgb8(const std::filesystem::path &path, std::size_t max_pixels = 32'000'000);
void write_rgb_png(const std::filesystem::path &path, const RgbImage &image);
// Same RGB samples, binary alpha from an explicit 0/255 coverage mask.
void write_coverage_png(const std::filesystem::path &path, const RgbImage &image, const RgbImage &coverage);
// Straight RGB with measured fractional area alpha; RGB is not premultiplied.
// This is an 8-bit display export. Preserve floating coverage separately.
void write_fractional_coverage_png(const std::filesystem::path &path, const RgbImage &image,
                                   std::span<const double> coverage);
void write_pfm(const std::filesystem::path &path, const FloatImage &image);
// Computed linear RGB, including negative/out-of-unit canonical coordinates.
// This preserves numeric values; it does not recover missing sensor range.
void write_rgb_pfm(const std::filesystem::path &path, std::size_t width, std::size_t height,
                   std::span<const std::array<float, 3>> pixels);
[[nodiscard]] RgbImage display_luminance(const FloatImage &image);
[[nodiscard]] RgbImage display_unsigned(const FloatImage &image, double maximum);
[[nodiscard]] RgbImage display_signed(const FloatImage &image, double absolute_maximum);
[[nodiscard]] RgbImage display_direction(const SobelResult &gradient, double magnitude_maximum);

} // namespace panorama
