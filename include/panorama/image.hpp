#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace panorama {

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
[[nodiscard]] double srgb_to_linear(double value);
[[nodiscard]] double linear_to_srgb(double value);
// Assumes untagged RGB8 sRGB. Produces linear-light Rec.709 relative luminance.
[[nodiscard]] FloatImage to_grayscale(const RgbImage& source);
void validate_finite(const FloatImage& image);
[[nodiscard]] ImageStats statistics(const FloatImage& image);

}  // namespace panorama
