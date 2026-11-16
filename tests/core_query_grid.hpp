#pragma once
#include "panorama/geometry.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>

namespace verification {
// Geometry-only design: preserve every original query and its ID, then append
// a half-cell phase. RGB, fit errors and held-out results cannot choose points.
inline std::vector<panorama::Point2d> core_query_grid(panorama::Point2d centre, double sx,
                                                    double sy, bool interlaced = false) {
    if (!std::isfinite(centre.x) || !std::isfinite(centre.y) || !std::isfinite(sx) ||
        !std::isfinite(sy) || sx <= 0 || sy <= 0)
        throw std::invalid_argument("Invalid fixed core query grid");
    std::vector<panorama::Point2d> points;
    points.reserve(interlaced ? 442 : 221);
    for (int y = -6; y <= 6; ++y)
        for (int x = -8; x <= 8; ++x) {
            const panorama::Point2d p{centre.x + x * sx, centre.y + y * sy};
            if (!std::isfinite(p.x) || !std::isfinite(p.y))
                throw std::invalid_argument("Core query coordinate overflow");
            points.push_back(p);
        }
    if (interlaced)
        for (std::size_t i = 0; i < 221; ++i) {
            const panorama::Point2d p{points[i].x + sx / 2, points[i].y - sy / 2};
            if (!std::isfinite(p.x) || !std::isfinite(p.y))
                throw std::invalid_argument("Interlaced coordinate overflow");
            points.push_back(p);
        }
    return points;
}
} // namespace verification
