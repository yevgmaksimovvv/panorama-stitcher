#pragma once
#include "panorama/geometry.hpp"
#include <cmath>

namespace panorama::detail {
// Pixel centres in perimeter order. Even finite corners can straddle a projective pole.
inline std::optional<std::array<Point2d, 4>> bounded_projected_corners(
    const Homography &h, std::size_t width, std::size_t height) {
    if (!width || !height)
        return std::nullopt;
    const double x = double(width - 1), y = double(height - 1);
    std::array<Point2d, 4> corners{{{0, 0}, {x, 0}, {x, y}, {0, y}}};
    double previous = 0;
    for (auto &point : corners) {
        const auto q = project(h, point);
        const double divisor = h[6] * point.x + h[7] * point.y + h[8];
        if (!q || (previous && previous * divisor <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000)
            return std::nullopt;
        previous = divisor;
        point = *q;
    }
    return corners;
}
} // namespace panorama::detail
