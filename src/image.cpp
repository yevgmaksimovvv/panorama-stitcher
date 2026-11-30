#include "panorama/image.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
bool inside_pixel_support(std::size_t width, std::size_t height, double x, double y, PixelSupport support) {
    if (support != PixelSupport::sample_centres && support != PixelSupport::complete_pixels)
        throw std::invalid_argument("Invalid image pixel-support convention");
    if (!width || !height || !std::isfinite(x) || !std::isfinite(y)) return false;
    if (support == PixelSupport::complete_pixels)
        return x >= -.5 && y >= -.5 && x < double(width)-.5 && y < double(height)-.5;
    return x >= 0 && y >= 0 && x <= width-1 && y <= height-1;
}

std::uint64_t rgb8_fingerprint(const RgbImage &image,std::size_t maximum_pixels) {
    const auto area = checked_area(image.width, image.height);
    if (area > maximum_pixels || area > std::numeric_limits<std::size_t>::max()/3 || image.pixels.size() != 3 * area)
        throw std::invalid_argument("Invalid RGB8 fingerprint image");
    std::uint64_t value = 14695981039346656037ULL;
    for (auto extent : {image.width, image.height})
        for (int byte = 0; byte < 8; ++byte) {
            value ^= std::uint8_t(std::uint64_t(extent) >> (8 * byte));
            value *= 1099511628211ULL;
        }
    for (auto byte : image.pixels) {
        value ^= byte;
        value *= 1099511628211ULL;
    }
    return value;
}

std::size_t checked_area(std::size_t width, std::size_t height) {
    const auto coordinate_limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max() / 4);
    if (width == 0 || height == 0 || width > coordinate_limit || height > coordinate_limit ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        throw std::invalid_argument("Invalid or overflowing image dimensions");
    }
    return width * height;
}

FloatImage::FloatImage(std::size_t width, std::size_t height, float value)
    : width_(width), height_(height), data_(checked_area(width, height), value) {
    if (!std::isfinite(value)) throw std::invalid_argument("Image value must be finite");
}

float& FloatImage::at(std::size_t x, std::size_t y) {
    if (x >= width_ || y >= height_) throw std::out_of_range("Image coordinate out of range");
    return data_[y * width_ + x];
}

float FloatImage::at(std::size_t x, std::size_t y) const {
    if (x >= width_ || y >= height_) throw std::out_of_range("Image coordinate out of range");
    return data_[y * width_ + x];
}

namespace {
void unit_interval(double value) {
    if (!std::isfinite(value) || value < 0 || value > 1) {
        throw std::invalid_argument("Colour channel must be finite and in [0, 1]");
    }
}
}  // namespace

double srgb_to_linear(double value) {
    unit_interval(value);
    return value <= 0.04045 ? value / 12.92 : std::pow((value + 0.055) / 1.055, 2.4);
}

double linear_to_srgb(double value) {
    unit_interval(value);
    return value <= 0.0031308 ? 12.92 * value : 1.055 * std::pow(value, 1.0 / 2.4) - 0.055;
}

FloatImage to_grayscale(const RgbImage& source) {
    const auto area = checked_area(source.width, source.height);
    if (area > std::numeric_limits<std::size_t>::max() / 3 || source.pixels.size() != area * 3) {
        throw std::invalid_argument("RGB buffer size does not match dimensions");
    }
    FloatImage result(source.width, source.height);
    for (std::size_t i = 0; i < area; ++i) {
        const auto r = srgb_to_linear(source.pixels[3 * i] / 255.0);
        const auto g = srgb_to_linear(source.pixels[3 * i + 1] / 255.0);
        const auto b = srgb_to_linear(source.pixels[3 * i + 2] / 255.0);
        result.pixels()[i] = static_cast<float>(0.2126 * r + 0.7152 * g + 0.0722 * b);
    }
    return result;
}

void validate_finite(const FloatImage& image) {
    if (!std::all_of(image.pixels().begin(), image.pixels().end(), [](float v) { return std::isfinite(v); })) {
        throw std::invalid_argument("Image contains NaN or infinity");
    }
}

ImageStats statistics(const FloatImage& image) {
    validate_finite(image);
    double minimum = image.pixels().front();
    double maximum = minimum;
    double mean = 0;
    double m2 = 0;
    std::size_t count = 0;
    for (const auto value : image.pixels()) {
        minimum = std::min(minimum, static_cast<double>(value));
        maximum = std::max(maximum, static_cast<double>(value));
        ++count;
        const double delta = value - mean;
        mean += delta / static_cast<double>(count);
        m2 += delta * (value - mean);
    }
    return {minimum, maximum, mean, std::sqrt(std::max(0.0, m2 / static_cast<double>(count)))};
}

}  // namespace panorama
