#include "panorama/match_visualization.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace panorama {
RgbImage correspondence_image(const RgbImage &a, const RgbImage &b, std::span<const CorrespondenceLine> lines) {
    const auto valid = [](const RgbImage &i) {
        return checked_area(i.width, i.height) <= 8'000'000 && i.pixels.size() == 3 * i.width * i.height;
    };
    if (!valid(a) || !valid(b) || lines.size() > 10000)
        throw std::invalid_argument("Match drawing input budget or dimensions invalid");
    const auto offset = a.width + 24, w = offset + b.width, h = std::max(a.height, b.height);
    if (checked_area(w, h) > 24'000'000)
        throw std::invalid_argument("Correspondence canvas exceeds pixel budget");
    RgbImage image{w, h, std::vector<std::uint8_t>(3 * w * h, 24)};
    for (const auto [source, x0] : {std::pair{&a, std::size_t{0}}, {&b, offset}})
        for (std::size_t y = 0; y < source->height; ++y)
            std::copy_n(source->pixels.begin() + static_cast<std::ptrdiff_t>(3 * y * source->width), 3 * source->width,
                        image.pixels.begin() + static_cast<std::ptrdiff_t>(3 * (y * w + x0)));
    const auto colour = [](LineAssessment c) -> std::array<std::uint8_t, 3> {
        switch (c) {
        case LineAssessment::Unknown:
            return {30, 210, 255};
        case LineAssessment::Consistent:
            return {40, 245, 100};
        case LineAssessment::Borderline:
            return {255, 198, 35};
        case LineAssessment::Inconsistent:
            return {255, 55, 60};
        }
        throw std::invalid_argument("Unknown line assessment");
    };
    const auto pixel = [&](long long x, long long y, std::array<std::uint8_t, 3> c) {
        if (x < 0 || y < 0 || x >= static_cast<long long>(w) || y >= static_cast<long long>(h))
            return;
        const auto i = 3 * (static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x));
        std::copy(c.begin(), c.end(), image.pixels.begin() + static_cast<std::ptrdiff_t>(i));
    };
    for (const auto &p : lines)
        if (p.ax >= a.width || p.ay >= a.height || p.bx >= b.width || p.by >= b.height)
            throw std::invalid_argument("Match endpoint outside image");
    // Draw bad/reference-inconsistent lines LAST; they must not be hidden under good ones.
    for (const auto category : {LineAssessment::Unknown, LineAssessment::Consistent, LineAssessment::Borderline,
                                LineAssessment::Inconsistent})
        for (const auto &p : lines)
            if (p.assessment == category) {
                long long x = p.ax, y = p.ay;
                const long long tx = static_cast<long long>(offset + p.bx), ty = p.by;
                const auto dx = std::abs(tx - x), dy = -std::abs(ty - y), sx = x < tx ? 1LL : -1LL,
                           sy = y < ty ? 1LL : -1LL;
                auto error = dx + dy;
                const auto c = colour(category);
                for (;;) {
                    pixel(x, y, c);
                    pixel(x, y + 1, c);
                    if (x == tx && y == ty)
                        break;
                    const auto twice = 2 * error;
                    if (twice >= dy) {
                        error += dy;
                        x += sx;
                    }
                    if (twice <= dx) {
                        error += dx;
                        y += sy;
                    }
                }
            }
    for (const auto &p : lines)
        for (const auto [x, y] : {std::pair{p.ax, p.ay}, {offset + p.bx, p.by}}) {
            const auto c = colour(p.assessment);
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx)
                    if (dx * dx + dy * dy <= 9)
                        pixel(static_cast<long long>(x) + dx, static_cast<long long>(y) + dy,
                              dx * dx + dy * dy >= 6 ? std::array<std::uint8_t, 3>{0, 0, 0} : c);
        }
    return image;
}
} // namespace panorama
