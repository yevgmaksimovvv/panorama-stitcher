#pragma once
#include "panorama/rotation_camera.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace verification {
// Independent long-double projection for evaluation only. No production ray,
// distortion inverse, residual, Jacobian or solver is called. Radius inversion
// uses bisection on the full mathematical monotone branch, without clipping a
// predicted training point into the acquired sensor rectangle.
inline std::optional<panorama::Point2d>
try_reference_camera_projection(const panorama::RotationCamera &source,
                                const panorama::RotationCamera &destination, panorama::Point2d pixel) {
    const auto radius_squared = [](const auto &k) {
        const auto x = std::max(std::abs(-.5L - k.cx), std::abs(k.width - .5L - k.cx));
        const auto y = std::max(std::abs(-.5L - k.cy), std::abs(k.height - .5L - k.cy));
        return x * x + y * y;
    };
    const auto &a = source.intrinsics(), &b = destination.intrinsics();
    const auto &ra = source.camera_to_world(), &rb = destination.camera_to_world();
    const long double dx = pixel.x - a.cx, dy = pixel.y - a.cy;
    const auto divisor = 1 + source.division_coefficient() * (dx * dx + dy * dy) / radius_squared(a);
    const std::array<long double, 3> native{dx / a.fx / divisor, dy / a.fy / divisor, 1};
    std::array<long double, 3> world{}, target{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            world[r] += ra[3 * r + c] * native[c];
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            target[r] += rb[3 * c + r] * world[c];
    if (!(target[2] > 0))
        return {};
    auto u = b.fx * target[0] / target[2], v = b.fy * target[1] / target[2];
    const long double beta = destination.division_coefficient();
    const auto norm = std::hypot(u, v), squared = radius_squared(b);
    if (beta != 0 && norm > 0) {
        long double low = 0, high = std::sqrt(squared / std::abs(beta));
        if (beta > 0 && norm >= high / 2)
            return {};
        for (unsigned i = 0; i < 100; ++i) {
            const auto middle = (low + high) / 2;
            if (middle / (1 + beta * middle * middle / squared) < norm)
                low = middle;
            else
                high = middle;
        }
        const auto factor = (low + high) / (2 * norm);
        u *= factor;
        v *= factor;
    }
    return panorama::Point2d{double(u + b.cx), double(v + b.cy)};
}
inline panorama::Point2d reference_camera_projection(const panorama::RotationCamera &source,
                                                     const panorama::RotationCamera &destination,
                                                     panorama::Point2d pixel) {
    const auto point = try_reference_camera_projection(source, destination, pixel);
    if (!point)
        throw std::runtime_error("Independent fitting projection has no physical monotone ray");
    return *point;
}
} // namespace verification
