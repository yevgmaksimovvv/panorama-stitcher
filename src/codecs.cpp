#include "panorama/codecs.hpp"
#include "panorama/filters.hpp"

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_MAX_DIMENSIONS 65536
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace panorama {
namespace {
std::uint8_t byte(double v) { return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 1.0) * 255)); }
RgbImage blank(const FloatImage &image) {
    const auto area = checked_area(image.width(), image.height());
    if (area > std::numeric_limits<std::size_t>::max() / 3)
        throw std::length_error("RGB image too large");
    return {image.width(), image.height(), std::vector<std::uint8_t>(area * 3)};
}
void validate_rgb(const RgbImage &image) {
    const auto area = checked_area(image.width, image.height);
    if (area > std::numeric_limits<std::size_t>::max() / 3 || image.pixels.size() != 3 * area) {
        throw std::invalid_argument("RGB image buffer mismatch");
    }
}
} // namespace

RgbImage read_rgb8(const std::filesystem::path &path, std::size_t max_pixels) {
    std::ifstream stream(path, std::ios::binary);
    std::array<unsigned char, 8> signature{};
    stream.read(reinterpret_cast<char *>(signature.data()), signature.size());
    const auto size = stream.gcount();
    const std::array<unsigned char, 8> png{137, 80, 78, 71, 13, 10, 26, 10};
    const bool is_png = size == 8 && signature == png;
    const bool is_jpeg = size >= 3 && signature[0] == 255 && signature[1] == 216 && signature[2] == 255;
    if (!is_png && !is_jpeg)
        throw std::runtime_error("Input must be an RGB8/grayscale8 PNG or JPEG: " + path.string());
    int width = 0, height = 0, channels = 0;
    const auto name = path.string();
    if (!stbi_info(name.c_str(), &width, &height, &channels))
        throw std::runtime_error("Cannot read image header: " + name);
    if (width <= 0 || height <= 0 || checked_area(width, height) > max_pixels) {
        throw std::runtime_error("Image exceeds the configured pixel budget");
    }
    if (stbi_is_16_bit(name.c_str()) || (channels != 1 && channels != 3)) {
        throw std::runtime_error("16-bit and alpha-channel images require explicit conversion before this stage");
    }
    using Buffer = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;
    Buffer pixels(stbi_load(name.c_str(), &width, &height, &channels, 3), stbi_image_free);
    if (!pixels)
        throw std::runtime_error("Cannot decode image: " + name);
    const auto area = checked_area(width, height);
    if (area > max_pixels || area > std::numeric_limits<std::size_t>::max() / 3) {
        throw std::runtime_error("Decoded image exceeds pixel budget");
    }
    return {static_cast<std::size_t>(width), static_cast<std::size_t>(height),
            std::vector<std::uint8_t>(pixels.get(), pixels.get() + area * 3)};
}

void write_rgb_png(const std::filesystem::path &path, const RgbImage &image) {
    validate_rgb(image);
    if (image.width > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3) ||
        image.height > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("PNG dimensions too large");
    }
    if (!stbi_write_png(path.string().c_str(), static_cast<int>(image.width), static_cast<int>(image.height), 3,
                        image.pixels.data(), static_cast<int>(3 * image.width))) {
        throw std::runtime_error("Cannot write PNG: " + path.string());
    }
}

void write_coverage_png(const std::filesystem::path &path, const RgbImage &image, const RgbImage &coverage) {
    validate_rgb(image);
    validate_rgb(coverage);
    if (image.width != coverage.width || image.height != coverage.height ||
        checked_area(image.width, image.height) > 8'000'000)
        throw std::invalid_argument("Invalid alpha coverage dimensions/budget");
    std::vector<std::uint8_t> rgba(4 * image.width * image.height);
    for (std::size_t i = 0; i < image.width * image.height; ++i) {
        const auto alpha = coverage.pixels[3 * i];
        if ((alpha != 0 && alpha != 255) || coverage.pixels[3 * i + 1] != alpha || coverage.pixels[3 * i + 2] != alpha)
            throw std::invalid_argument("Coverage alpha must be a binary RGB mask");
        for (std::size_t c = 0; c < 3; ++c)
            rgba[4 * i + c] = image.pixels[3 * i + c];
        rgba[4 * i + 3] = alpha;
    }
    if (!stbi_write_png(path.string().c_str(), static_cast<int>(image.width), static_cast<int>(image.height), 4,
                        rgba.data(), static_cast<int>(4 * image.width)))
        throw std::runtime_error("Cannot write coverage PNG: " + path.string());
}

void write_fractional_coverage_png(const std::filesystem::path &path,const RgbImage &image,
    std::span<const double> coverage){
    validate_rgb(image);const auto area=checked_area(image.width,image.height);
    if(area>8'000'000||coverage.size()!=area)throw std::invalid_argument("Invalid fractional coverage dimensions or budget");
    std::vector<std::uint8_t> rgba(4*area);
    for(std::size_t p=0;p<area;++p){const auto alpha=coverage[p];if(!std::isfinite(alpha)||alpha<0||alpha>1)throw std::invalid_argument("Invalid fractional acquired-area alpha");for(unsigned c=0;c<3;++c)rgba[4*p+c]=image.pixels[3*p+c];rgba[4*p+3]=std::uint8_t(std::lround(255*alpha));}
    if(!stbi_write_png(path.string().c_str(),int(image.width),int(image.height),4,rgba.data(),int(4*image.width)))throw std::runtime_error("Cannot write fractional coverage PNG: "+path.string());
}
void write_pfm(const std::filesystem::path &path, const FloatImage &image) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    validate_finite(image);
    std::ofstream stream(path, std::ios::binary);
    stream << "Pf\n"
           << image.width() << ' ' << image.height() << '\n'
           << (std::endian::native == std::endian::little ? "-1.0\n" : "1.0\n");
    for (std::size_t y = image.height(); y-- > 0;) {
        const auto row = image.pixels().subspan(y * image.width(), image.width());
        stream.write(reinterpret_cast<const char *>(row.data()), static_cast<std::streamsize>(row.size_bytes()));
    }
    stream.flush();
    if (!stream)
        throw std::runtime_error("Cannot write PFM: " + path.string());
}

void write_rgb_pfm(const std::filesystem::path &path, std::size_t width, std::size_t height,
                   std::span<const std::array<float, 3>> pixels) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto area = checked_area(width, height);
    if (area > 32000000 || pixels.size() != area)
        throw std::invalid_argument("Invalid linear RGB PFM dimensions/budget");
    for (const auto &p : pixels)
        for (const auto value : p)
            if (!std::isfinite(value))
                throw std::invalid_argument("Nonfinite linear RGB PFM value");
    std::ofstream stream(path, std::ios::binary);
    stream << "PF\n"
           << width << ' ' << height << '\n'
           << (std::endian::native == std::endian::little ? "-1.0\n" : "1.0\n");
    std::vector<float> row(3 * width);
    for (std::size_t y = height; y-- > 0;) {
        for (std::size_t x = 0; x < width; ++x)
            std::copy(pixels[y * width + x].begin(), pixels[y * width + x].end(), row.begin() + std::ptrdiff_t(3 * x));
        stream.write(reinterpret_cast<const char *>(row.data()), std::streamsize(row.size() * sizeof(float)));
    }
    stream.close();
    if (!stream)
        throw std::runtime_error("Cannot write linear RGB PFM: " + path.string());
}

RgbImage display_luminance(const FloatImage &image) {
    validate_finite(image);
    auto out = blank(image);
    for (std::size_t i = 0; i < image.pixels().size(); ++i) {
        const auto value = byte(linear_to_srgb(std::clamp(static_cast<double>(image.pixels()[i]), 0.0, 1.0)));
        std::fill_n(out.pixels.begin() + static_cast<std::ptrdiff_t>(3 * i), 3, value);
    }
    return out;
}

RgbImage display_unsigned(const FloatImage &image, double maximum) {
    validate_finite(image);
    if (!std::isfinite(maximum) || maximum < 0)
        throw std::invalid_argument("Invalid display scale");
    auto out = blank(image);
    for (std::size_t i = 0; i < image.pixels().size(); ++i) {
        const auto value = maximum > 0 ? byte(image.pixels()[i] / maximum) : std::uint8_t{0};
        std::fill_n(out.pixels.begin() + static_cast<std::ptrdiff_t>(3 * i), 3, value);
    }
    return out;
}

RgbImage display_signed(const FloatImage &image, double absolute_maximum) {
    validate_finite(image);
    if (!std::isfinite(absolute_maximum) || absolute_maximum < 0)
        throw std::invalid_argument("Invalid signed display scale");
    auto out = blank(image);
    for (std::size_t i = 0; i < image.pixels().size(); ++i) {
        const auto v = absolute_maximum > 0 ? std::clamp(image.pixels()[i] / absolute_maximum, -1.0, 1.0) : 0.0;
        out.pixels[3 * i] = byte(1 + std::min(0.0, v));
        out.pixels[3 * i + 1] = byte(1 - std::abs(v));
        out.pixels[3 * i + 2] = byte(1 - std::max(0.0, v));
    }
    return out;
}

RgbImage display_direction(const SobelResult &gradient, double maximum) {
    validate_finite(gradient.direction);
    validate_finite(gradient.magnitude);
    if (gradient.direction.width() != gradient.magnitude.width() ||
        gradient.direction.height() != gradient.magnitude.height() || !std::isfinite(maximum) || maximum < 0) {
        throw std::invalid_argument("Invalid gradient display inputs");
    }
    auto out = blank(gradient.direction);
    for (std::size_t i = 0; i < gradient.direction.pixels().size(); ++i) {
        const double h = (gradient.direction.pixels()[i] + std::numbers::pi) / (2 * std::numbers::pi) * 6;
        const double value = maximum > 0 ? std::clamp(gradient.magnitude.pixels()[i] / maximum, 0.0, 1.0) : 0;
        const double c = value;
        const double x = c * (1 - std::abs(std::fmod(h, 2.0) - 1));
        std::array<double, 3> rgb;
        if (h < 1)
            rgb = {c, x, 0};
        else if (h < 2)
            rgb = {x, c, 0};
        else if (h < 3)
            rgb = {0, c, x};
        else if (h < 4)
            rgb = {0, x, c};
        else if (h < 5)
            rgb = {x, 0, c};
        else
            rgb = {c, 0, x};
        for (std::size_t channel = 0; channel < 3; ++channel)
            out.pixels[3 * i + channel] = byte(rgb[channel]);
    }
    return out;
}

} // namespace panorama
