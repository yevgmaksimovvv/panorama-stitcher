#pragma once
#include "panorama/geometry.hpp"
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace panorama::detail {
struct FixedPoint2dResult {
    bool converged = false, mapping_available = true;
    Point2d iterate{}, mapped{};
    double residual = -1;
    std::size_t iterations = 0, damped_updates = 0;
};
// Safeguard an oscillating Picard iteration by averaging a reversed-residual
// update. Convergence is always ||g(x)-x|| <= tolerance, NEVER the smaller
// damped step. Non-reversing residuals follow the original unrelaxed path.
template <class Mapping>
FixedPoint2dResult iterate_fixed_point(Point2d initial, std::size_t maximum_iterations, double tolerance,
                                       Mapping &&mapping, bool damp_oscillation = true) {
    if (!maximum_iterations || !std::isfinite(tolerance) || tolerance <= 0 || !std::isfinite(initial.x) ||
        !std::isfinite(initial.y))
        throw std::invalid_argument("Invalid fixed-point numerical work context");
    FixedPoint2dResult out;
    out.iterate = initial;
    std::optional<Point2d> previous_residual;
    for (std::size_t i = 0; i < maximum_iterations; ++i) {
        out.iterations = i + 1;
        const auto next = mapping(out.iterate);
        if (!next || !std::isfinite(next->x) || !std::isfinite(next->y)) {
            out.mapping_available = false;
            return out;
        }
        out.mapped = *next;
        const Point2d r{next->x - out.iterate.x, next->y - out.iterate.y};
        out.residual = std::hypot(r.x, r.y);
        if (!std::isfinite(out.residual)) {
            out.mapping_available = false;
            return out;
        }
        if (out.residual <= tolerance) {
            out.converged = true;
            return out;
        }
        bool reversed = false;
        if (damp_oscillation && previous_residual) {
            const auto old_norm = std::hypot(previous_residual->x, previous_residual->y);
            reversed = (r.x / out.residual) * (previous_residual->x / old_norm) +
                           (r.y / out.residual) * (previous_residual->y / old_norm) <
                       0;
        }
        out.damped_updates += reversed;
        out.iterate =
            reversed ? Point2d{std::midpoint(out.iterate.x, next->x), std::midpoint(out.iterate.y, next->y)}
                     : *next;
        previous_residual = r;
    }
    return out;
}
} // namespace panorama::detail
