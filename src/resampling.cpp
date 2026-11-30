#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
WorkingRgbImage prepare_working_rgb(const RgbImage &original, std::size_t maximum) {
    const auto area = checked_area(original.width, original.height);
    if (area > maximum_resampling_source_pixels || original.pixels.size() != 3 * area || !maximum || maximum > 8000000)
        throw std::invalid_argument("Invalid working-image dimensions or budget");
    WorkingRgbImage out;
    out.original_width = original.width;
    out.original_height = original.height;
    if (area <= maximum) {
        out.image = original;
        return out;
    }
    const auto factor = std::sqrt(double(maximum) / area);
    auto width = std::max<std::size_t>(1, std::size_t(std::floor(original.width * factor)));
    auto height = std::max<std::size_t>(1, std::size_t(std::floor(original.height * factor)));
    if (width > maximum / height) {
        if (width >= height)
            width = std::max<std::size_t>(1, maximum / height);
        else
            height = std::max<std::size_t>(1, maximum / width);
    }
    if (width > maximum / height)
        throw std::logic_error("Working image failed its exact pixel budget");
    out.image = {width, height, std::vector<std::uint8_t>(3 * width * height)};
    const double scale_x = double(original.width) / width, scale_y = double(original.height) / height;
    out.original_to_working = {1 / scale_x, 0, .5 / scale_x - .5, 0, 1 / scale_y, .5 / scale_y - .5, 0, 0, 1};
    std::array<double, 256> linear;
    for (std::size_t i = 0; i < 256; ++i)
        linear[i] = srgb_to_linear(i / 255.);
    for (std::size_t y = 0; y < height; ++y) {
        const double top = y * scale_y, bottom = std::min(double(original.height), (y + 1) * scale_y);
        const auto first_y = std::size_t(std::floor(top)),
                   end_y = std::min(original.height, std::size_t(std::ceil(bottom)));
        for (std::size_t x = 0; x < width; ++x) {
            const double left = x * scale_x, right = std::min(double(original.width), (x + 1) * scale_x);
            const auto first_x = std::size_t(std::floor(left)),
                       end_x = std::min(original.width, std::size_t(std::ceil(right)));
            std::array<double, 3> value{};
            double mass = 0;
            for (std::size_t yy = first_y; yy < end_y; ++yy) {
                const auto wy = std::max(0., std::min(bottom, double(yy + 1)) - std::max(top, double(yy)));
                for (std::size_t xx = first_x; xx < end_x; ++xx) {
                    const auto wx = std::max(0., std::min(right, double(xx + 1)) - std::max(left, double(xx)));
                    const auto weight = wx * wy;
                    mass += weight;
                    for (std::size_t c = 0; c < 3; ++c)
                        value[c] += weight * linear[original.pixels[3 * (yy * original.width + xx) + c]];
                }
            }
            const auto expected = (right - left) * (bottom - top);
            if (!(mass > 0) || std::abs(mass - expected) > 1e-10 * expected)
                throw std::logic_error("Area integration lost original pixel support");
            for (std::size_t c = 0; c < 3; ++c)
                out.image.pixels[3 * (y * width + x) + c] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value[c] / mass, 0., 1.))));
        }
    }
    return out;
}
} // namespace panorama
