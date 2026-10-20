#include "panorama/framing.hpp"
#include <algorithm>
#include <stdexcept>

namespace panorama {
std::optional<PixelRectangle> maximum_observed_rectangle(std::size_t width, std::size_t height,
                                                         std::span<const std::uint8_t> observed) {
    const auto area = checked_area(width, height);
    if (area > 32000000 || observed.size() != area)
        throw std::invalid_argument("Invalid framing coverage dimensions/budget");
    for (const auto value : observed)
        if (value > 1)
            throw std::invalid_argument("Framing coverage must be a binary 0/1 mask");
    struct Bar {
        std::size_t start, height;
    };
    std::vector<std::size_t> heights(width);
    std::vector<Bar> stack;
    stack.reserve(width);
    std::optional<PixelRectangle> best;
    const auto consider = [&](PixelRectangle r) {
        const auto size = r.width * r.height, old = best ? best->width * best->height : 0;
        if (!best || size > old ||
            (size == old && (r.width > best->width ||
                             (r.width == best->width && (r.y < best->y || (r.y == best->y && r.x < best->x))))))
            best = r;
    };
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x)
            heights[x] = observed[y * width + x] ? heights[x] + 1 : 0;
        stack.clear();
        for (std::size_t x = 0; x <= width; ++x) {
            const auto value = x < width ? heights[x] : 0;
            auto start = x;
            while (!stack.empty() && stack.back().height > value) {
                const auto bar = stack.back();
                stack.pop_back();
                consider({bar.start, y + 1 - bar.height, x - bar.start, bar.height});
                start = bar.start;
            }
            if (value && (stack.empty() || stack.back().height < value))
                stack.push_back({start, value});
        }
    }
    return best;
}
RgbImage crop_rgb(const RgbImage &image, const PixelRectangle &r) {
    const auto area = checked_area(image.width, image.height);
    if (area > 32000000 || image.pixels.size() != 3 * area || !r.width || !r.height || r.x >= image.width ||
        r.y >= image.height || r.width > image.width - r.x || r.height > image.height - r.y)
        throw std::invalid_argument("Invalid exact RGB crop");
    RgbImage result{r.width, r.height, std::vector<std::uint8_t>(3 * r.width * r.height)};
    for (std::size_t y = 0; y < r.height; ++y)
        std::copy_n(image.pixels.begin() + std::ptrdiff_t(3 * ((r.y + y) * image.width + r.x)), 3 * r.width,
                    result.pixels.begin() + std::ptrdiff_t(3 * y * r.width));
    return result;
}
} // namespace panorama
