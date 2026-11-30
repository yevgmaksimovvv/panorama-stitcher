#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace panorama {
enum class PixelSupport { sample_centres, complete_pixels };
inline constexpr std::size_t maximum_original_image_pixels = 32'000'000;
inline constexpr std::size_t maximum_original_series_pixels = 256'000'000;
// Full pixels occupy [-.5,w-.5) x [-.5,h-.5). Reconstruction is clamped
// only inside that border cell; coordinates themselves keep the same origin.
bool inside_pixel_support(std::size_t width, std::size_t height, double x, double y, PixelSupport support);

// Row-major float32 scalar field; (0, 0) is top-left, y increases downwards.
// Filter results may be signed and are never implicitly clamped.
class FloatImage {
public:
    FloatImage(std::size_t width, std::size_t height, float value = 0.0F);
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t height() const noexcept { return height_; }
    [[nodiscard]] float& at(std::size_t x, std::size_t y);
    [[nodiscard]] float at(std::size_t x, std::size_t y) const;
    [[nodiscard]] std::span<float> pixels() noexcept { return data_; }
    [[nodiscard]] std::span<const float> pixels() const noexcept { return data_; }
private:
    std::size_t width_;
    std::size_t height_;
    std::vector<float> data_;
};

struct RgbImage {
    std::size_t width;
    std::size_t height;
    std::vector<std::uint8_t> pixels;
};

struct ImageStats {
    double minimum;
    double maximum;
    double mean;
    double standard_deviation;
};

[[nodiscard]] std::size_t checked_area(std::size_t width, std::size_t height);
// Canonical dimensions+RGB8 FNV-1a binding/order key. Not a security hash,
// quality score or proof that different source resolutions are equivalent.
[[nodiscard]] std::uint64_t rgb8_fingerprint(const RgbImage &image,
                                             std::size_t maximum_pixels = maximum_original_image_pixels);
[[nodiscard]] double srgb_to_linear(double value);
[[nodiscard]] double linear_to_srgb(double value);
// Assumes untagged RGB8 sRGB. Produces linear-light Rec.709 relative luminance.
[[nodiscard]] FloatImage to_grayscale(const RgbImage& source);
void validate_finite(const FloatImage& image);
[[nodiscard]] ImageStats statistics(const FloatImage& image);

}  // namespace panorama
