#include "panorama/detail/direct_patch.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama::detail {
namespace {
std::optional<double> sample(const FloatImage &im, double x, double y) {
    if (im.width() < 7 || im.height() < 7 || !std::isfinite(x) || !std::isfinite(y) || x < 3 || y < 3 ||
        x > im.width() - 4 || y > im.height() - 4)
        return {};
    const auto ix = std::size_t(x), iy = std::size_t(y), jx = std::min(ix + 1, im.width() - 1),
               jy = std::min(iy + 1, im.height() - 1);
    const auto u = x - ix, v = y - iy;
    const auto p = im.pixels();
    const auto value = (1 - u) * (1 - v) * p[iy * im.width() + ix] + u * (1 - v) * p[iy * im.width() + jx] +
                       (1 - u) * v * p[jy * im.width() + ix] + u * v * p[jy * im.width() + jx];
    if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("Invalid footprint source luminance");
    return value;
}
} // namespace
Point2d direct_footprint_step(std::size_t width, std::size_t height) {
    if (width < 2 || height < 2 || checked_area(width, height) > 32'000'000)
        throw std::invalid_argument("Invalid direct footprint source extent");
    return {2 * std::sqrt(2.) / (width - 1), 2 * std::sqrt(2.) / (height - 1)};
}
std::optional<CanonicalPatch> sample_footprint_direct_source(const FloatImage &im, Point2d centre,
                                                             const Homography &h, std::size_t radius,
                                                             double minimum_stddev) {
    (void)direct_footprint_step(im.width(), im.height());
    if (radius < 2 || radius > 64 || !std::isfinite(centre.x) || !std::isfinite(centre.y) ||
        !std::isfinite(minimum_stddev) || minimum_stddev <= 0 || minimum_stddev > .5)
        throw std::invalid_argument("Invalid direct footprint source patch configuration");
    double scale = 0;
    for (auto v : h) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite footprint model");
        scale = std::max(scale, std::abs(v));
    }
    if (!scale)
        throw std::invalid_argument("Zero footprint model");
    constexpr std::array<double, 3> weights{.25, .5, .25};
    const auto spacing = std::sqrt(2.);
    std::array<double, 81> values{};
    double mean = 0;
    for (std::size_t i = 0; i < 81; ++i) {
        const auto x = centre.x + (double(i % 9) - 4) * radius / 4,
                   y = centre.y + (double(i / 9) - 4) * radius / 4;
        const auto w = h[6] * x + h[7] * y + h[8];
        if (!std::isfinite(w) || std::abs(w) < 1e-12 * scale)
            return {};
        const auto qx = (h[0] * x + h[1] * y + h[2]) / w, qy = (h[3] * x + h[4] * y + h[5]) / w;
        const auto a = (h[0] - qx * h[6]) / w, b = (h[1] - qx * h[7]) / w, c = (h[3] - qy * h[6]) / w,
                   d = (h[4] - qy * h[7]) / w;
        const auto det = a * d - b * c;
        if (!std::isfinite(det) || std::abs(det) < 1e-12)
            return {};
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const auto u = spacing * dx, v = spacing * dy;
                const auto value = sample(im, x + (d * u - b * v) / det, y + (-c * u + a * v) / det);
                if (!value)
                    return {};
                values[i] += weights[std::size_t(dx + 1)] * weights[std::size_t(dy + 1)] * *value;
            }
        mean += values[i];
    }
    mean /= 81;
    double squared = 0;
    for (auto v : values)
        squared += (v - mean) * (v - mean);
    const auto deviation = std::sqrt(squared / 81);
    if (deviation < minimum_stddev)
        return {};
    CanonicalPatch patch;
    patch.mean = mean;
    patch.stddev = deviation;
    for (std::size_t i = 0; i < 81; ++i)
        patch.values[i] = float((values[i] - mean) / std::sqrt(squared));
    return patch;
}
} // namespace panorama::detail
