#pragma once
#include "panorama/geometry.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace panorama::detail {
struct NativeLocalMinima {
    double second = std::numeric_limits<double>::infinity();
    std::size_t competing_minima = 0;
    bool unique = false;
};
// A shoulder of ONE correlation basin is not another correspondence. Compare
// distinct discrete LOCAL minima, not arbitrary samples a few pixels away.
// Boundary minima remain rivals; an optimum on the boundary is refused by the
// caller. Flat/repeated minima are ambiguous, even with zero best residual.
inline std::vector<std::size_t> native_coarse_minimum_indices_bounded(std::span<const double> costs,
                                                                      std::size_t radius,
                                                                      std::size_t subdivisions,
                                                                      std::size_t maximum_radius) {
    const auto side = 2 * radius * subdivisions + 1;
    if (maximum_radius < 2 || maximum_radius > 24 || radius < 2 || radius > maximum_radius || !subdivisions ||
        subdivisions > 4 || costs.size() != side * side)
        throw std::invalid_argument("Invalid native local-minimum evidence");
    for (auto cost : costs)
        if (std::isnan(cost) || cost < 0)
            throw std::invalid_argument("Invalid native correlation cost");
    std::vector<std::size_t> out;
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x) {
            const auto score = costs[y * side + x];
            if (!std::isfinite(score))
                continue;
            bool minimum = true;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!dx && !dy)
                        continue;
                    const auto xx = int(x) + dx, yy = int(y) + dy;
                    if (xx >= 0 && yy >= 0 && xx < int(side) && yy < int(side) &&
                        costs[std::size_t(yy) * side + std::size_t(xx)] < score - 1e-12)
                        minimum = false;
                }
            if (minimum)
                out.push_back(y * side + x);
        }
    return out;
}
inline std::vector<std::size_t> native_coarse_minimum_indices(std::span<const double> costs,
                                                              std::size_t radius,
                                                              std::size_t subdivisions = 1) {
    return native_coarse_minimum_indices_bounded(costs, radius, subdivisions, 8);
}
inline NativeLocalMinima native_refined_minima_bounded(std::span<const std::pair<Point2d, double>> candidates,
                                                       std::size_t radius, Point2d best, double value,
                                                       double ratio, std::size_t maximum_radius) {
    if (maximum_radius < 2 || maximum_radius > 24 || candidates.empty() || radius < 2 ||
        radius > maximum_radius || !std::isfinite(value) || value < 0 || !std::isfinite(ratio) ||
        ratio <= 0 || ratio >= 1 || !std::isfinite(best.x) || !std::isfinite(best.y) ||
        std::abs(best.x) > radius || std::abs(best.y) > radius)
        throw std::invalid_argument("Invalid refined native local-minimum evidence");
    NativeLocalMinima out;
    for (const auto &[p, score] : candidates) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::abs(p.x) > radius || std::abs(p.y) > radius ||
            std::isnan(score) || score < 0)
            throw std::invalid_argument("Invalid refined native correlation candidate");
        if (std::isfinite(score) && std::hypot(p.x - best.x, p.y - best.y) >= 1.5) {
            ++out.competing_minima;
            out.second = std::min(out.second, score);
        }
    }
    out.unique = !out.competing_minima || (out.second > value + 1e-8 && value <= ratio * ratio * out.second);
    return out;
}
inline NativeLocalMinima native_refined_minima(std::span<const std::pair<Point2d, double>> candidates,
                                               std::size_t radius, Point2d best, double value, double ratio) {
    return native_refined_minima_bounded(candidates, radius, best, value, ratio, 8);
}
inline NativeLocalMinima native_local_minima(std::span<const double> costs, std::size_t radius, Point2d best,
                                             double value, double ratio) {
    const auto indices = native_coarse_minimum_indices(costs, radius);
    std::vector<std::pair<Point2d, double>> candidates;
    const auto side = 2 * radius + 1;
    for (auto i : indices)
        candidates.push_back({{double(i % side) - radius, double(i / side) - radius}, costs[i]});
    return native_refined_minima(candidates, radius, best, value, ratio);
}
} // namespace panorama::detail
